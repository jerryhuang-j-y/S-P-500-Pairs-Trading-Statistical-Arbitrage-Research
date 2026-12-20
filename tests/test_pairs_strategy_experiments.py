from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pairs_strategy_experiments import (
    Funding, Pair, Rules, exposure_schedule, fresh_orders, funded_portfolio, replay,
    signal_thresholds, simultaneous_sharpe_bound, weights,
)


class StrategyExperimentTests(unittest.TestCase):
    def test_rolling_target_and_independent_signals(self):
        px = np.ones((5, 2))
        scores = np.array([-2., -1., -.4, -2., -1., 0.])
        pair = Pair('Group', 'A', 'B', 1., 1., 1., .02, 8., .02, px,
                    np.full(6, -2.), np.ones(6, bool), np.ones(6), scores,
                    np.array([1., np.nan, np.nan, np.nan, 0.]), np.zeros(5, bool))
        original = pair.events.copy()
        completed = np.zeros(5, int)
        replay(pair, np.zeros(5), Rules(schedule='Baseline 2', exit='rolling exit'),
               Funding(), completed=completed)
        np.testing.assert_array_equal(completed, [0, 0, 1, 0, 0])
        np.testing.assert_array_equal(pair.events, original)
        orders = fresh_orders(pair, 'rolling center', signal_thresholds('Baseline 2'))
        np.testing.assert_equal(orders, [1., np.nan, 0., 1., 0.])
        np.testing.assert_equal(fresh_orders(pair, 'rolling center'), original)

    def test_rolling_entry_keeps_formation_exit_and_stop(self):
        from types import SimpleNamespace
        pair = SimpleNamespace(
            px=np.ones((7, 2)),
            moving_z=np.array([1.7, 0., 2., -2., 0., 2., 2., 0.]),
            z=np.array([1.2, 1., .4, -.8, -4., 0., 0., 0.]),
        )
        # Ignore rolling convergence at the second close. After a formation
        # stop on the second trade, the next rolling signal cannot reopen it.
        orders = fresh_orders(pair, 'rolling entry', signal_thresholds('Baseline 2'))
        np.testing.assert_equal(orders, [-1., np.nan, 0., 1., 0., np.nan, np.nan])

    def test_pair_cap_leaves_unallocated_capital_in_bills(self):
        np.testing.assert_allclose(weights([None]*4, 'pair cap'), [.10]*4)
        np.testing.assert_allclose(weights([None]*12, 'pair cap'), [1/12]*12)
        self.assertEqual(weights([], 'pair cap').size, 0)

    def test_sector_and_industry_group_budgets(self):
        from types import SimpleNamespace
        book = [SimpleNamespace(sector=code[:2], industry=code)
                for code in ('1010', '1020', '2010')]
        np.testing.assert_allclose(weights(book, 'sector balance'), [.25, .25, .5])
        np.testing.assert_allclose(weights(book, 'industry balance'), [1/3]*3)

    def test_entry_uses_previous_close_and_charges_both_legs(self):
        px = np.array([[100., 100.], [102., 98.], [104., 96.]])
        pair = Pair('Group', 'A', 'B', 1., 1., 1., .02, 8., .02, px,
                    np.array([-2., -3., -2., 0.]), np.ones(4, dtype=bool),
                    np.array([.7, .1, .1, .1]), np.zeros(4),
                    np.array([1., np.nan, 0.]), np.zeros(3, dtype=bool))
        rules = Rules(hedge='equal dollars', gate='recent correlation')
        fund = Funding(.0003, .01, 1.)
        rates = np.array([.001, .01, .01])
        gross = 1.001/(1+fund.fee)
        # Long and short each contribute 2% of gross through liquidation.
        borrow = fund.borrow/252*gross*(.50+.49)
        expected = gross*1.04-borrow-gross*fund.fee
        nav, trades = replay(pair, rates, rules, fund)
        self.assertEqual(trades, 1)
        self.assertAlmostEqual(nav[-1], expected)
        rejected = replace(pair, correlation=np.array([.1, .9, .9, .9]))
        nav, trades = replay(rejected, rates, rules, fund)
        self.assertEqual(trades, 0)
        np.testing.assert_allclose(nav, np.cumprod(1+rates))

    def test_selector_uses_only_completed_sessions_even_while_flat(self):
        idx = pd.date_range('2020-01-01', periods=9)
        windows = pd.DataFrame({'Window':[1]*3+[2]*3+[3]*3}, index=idx)
        rf = pd.Series(.001, index=idx)
        shadow = pd.Series(np.repeat([-.002, .003, -.004], 3), index=idx)
        with patch('pairs_strategy_experiments.calendar', return_value=(windows, rf)):
            result = exposure_schedule(shadow,'trading profit gate',lookback=3)
            np.testing.assert_array_equal(result, [1.,0.,1.])
            shadow.iloc[3:] = -.1
            changed = exposure_schedule(shadow,'trading profit gate',lookback=3)
            np.testing.assert_array_equal(changed.iloc[:2], result.iloc[:2])

    def test_changing_hedge_is_read_only_at_each_entry(self):
        px = np.array([[100., 100.], [105., 100.], [110., 100.],
                       [100., 100.], [110., 100.]])
        pair = Pair('Group', 'A', 'B', 1., 1., 1., .02, 8., .02, px,
                    np.zeros(6), np.ones(6, dtype=bool), np.ones(6), np.zeros(6),
                    np.array([1., np.nan, 0., 1., 0.]), np.zeros(5, dtype=bool))
        ratios = np.array([1., 3., np.nan, 3., np.nan])
        nav, trips = replay(pair, np.zeros(5), Rules(), Funding(fee=0.), entry_hedges=ratios)
        # First trade invests 1/2 of equity in A. Second invests 1/4 of its new equity.
        self.assertEqual(trips, 2)
        np.testing.assert_allclose(nav, [1., 1.025, 1.05, 1.05, 1.05 * 1.025])

    def test_round_trips_follow_funded_windows_and_count_each_close_once(self):
        idx = pd.date_range('2020-01-01', periods=6)
        windows = pd.DataFrame({'Window': [1, 1, 2, 2, 3, 3]}, index=idx)
        bills = pd.Series(.001, index=idx)
        paper = pd.Series(.01, index=idx)
        trading = paper - bills
        closes = pd.Series([0, 1, 1, 2, 1, 1], index=idx)
        schedule = pd.Series([1., 0., .5], index=idx[::2])
        with (patch('pairs_strategy_experiments.calendar', return_value=(windows, bills)),
              patch('pairs_strategy_experiments.pair_history', side_effect=[(paper, closes),(trading, closes)]) as history,
              patch('pairs_strategy_experiments.exposure_schedule', return_value=schedule) as exposure,
              patch('pairs_strategy_experiments.spy_sleeve', return_value=bills)):
            r, actual, _ = funded_portfolio(Rules(), 'trading profit gate', .1)
            self.assertEqual(history.call_args.args[1].sweep, 0.)
            exposure.assert_called_once_with(trading, 'trading profit gate')
            np.testing.assert_array_equal(actual, [0, 1, 0, 0, 1, 1])
            np.testing.assert_allclose(r.iloc[2:4], bills.iloc[2:4])
            self.assertAlmostEqual(r.iloc[4], .45*.01 + .55*.001)

    def test_block_summary_matches_explicit_circular_resampling(self):
        rng = np.random.default_rng(7)
        values = rng.normal(size=(41, 3))
        d = pd.DataFrame(values)
        observed = np.sqrt(252)*values.mean(axis=0)/values.std(axis=0, ddof=1)
        point = observed[:-1]-observed[-1]
        block, draws = 7, 300
        starts = np.random.default_rng(1123).integers(len(d), size=(draws,6))
        idx = ((starts[:,:,None]+np.arange(block))%len(d)).reshape(draws,-1)[:,:len(d)]
        resampled = values[idx]
        scores = np.sqrt(252)*resampled.mean(axis=1)/resampled.std(axis=1,ddof=1)
        errors = (scores[:,:-1]-scores[:,-1:]-point).max(axis=1)
        expected = point-np.quantile(errors,.95)
        np.testing.assert_allclose(simultaneous_sharpe_bound(d[[0,1]], d[2], block, draws), expected)
