from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pairs_strategy_experiments import (
    Funding, Pair, Rules, exposure_schedule, replay, simultaneous_sharpe_bound,
)


class StrategyExperimentTests(unittest.TestCase):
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
        shadow = rf+np.repeat([-.002, .003, -.004], 3)
        with patch('pairs_strategy_experiments.calendar', return_value=(windows, rf)):
            result = exposure_schedule(shadow,'prior-year gate',lookback=3)
            np.testing.assert_array_equal(result, [1.,0.,1.])
            shadow.iloc[3:] = -.1
            changed = exposure_schedule(shadow,'prior-year gate',lookback=3)
            np.testing.assert_array_equal(changed.iloc[:2], result.iloc[:2])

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
