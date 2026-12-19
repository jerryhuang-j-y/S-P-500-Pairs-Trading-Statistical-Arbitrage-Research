import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from allocation_experiments import INDUSTRY_BUDGETS, REPEATED_STOCKS, METHODS, allocation_weights, estimate_pair_features, simulate_allocation


class AllocationExperimentTests(unittest.TestCase):
    def test_rules_are_separate(self):
        f = pd.DataFrame({'Formation annualized hedge volatility': [.1, .2, .4],
                          'Half-life sessions': [5., 25., np.nan]})
        np.testing.assert_allclose(allocation_weights(f, METHODS[0]), [1/3]*3)
        np.testing.assert_allclose(allocation_weights(f, METHODS[1]), [.1]*3)
        np.testing.assert_allclose(allocation_weights(f, METHODS[2]), [4/7, 2/7, 1/7])
        np.testing.assert_allclose(allocation_weights(f, METHODS[3]), [1., 0., 0.])
        f['Half-life sessions'] = [25., np.nan, -1.]
        self.assertEqual(allocation_weights(f, METHODS[3]).sum(), 0.)
        self.assertEqual(len(allocation_weights(f.iloc[:0], METHODS[0])), 0)
        many = pd.concat([f]*4, ignore_index=True)
        np.testing.assert_allclose(allocation_weights(many, METHODS[1]), [1/12]*12)

    def test_discount_repeated_stocks(self):
        pairs = pd.DataFrame({'A': list('ACAEF'), 'B': list('BADCG')}, index=[2, 4, 6, 8, 10])
        # A occurs three times on both sides combined, C twice. F and G are unique.
        weights = allocation_weights(pairs, REPEATED_STOCKS)
        self.assertTrue(weights.index.equals(pairs.index))
        np.testing.assert_allclose(weights, np.array([2, 2, 2, 3, 6]) / 15)
        np.testing.assert_allclose(allocation_weights(pairs.iloc[:3], REPEATED_STOCKS), [1/3]*3)
        self.assertTrue(allocation_weights(pairs.iloc[:0], REPEATED_STOCKS).empty)

    def test_equal_industry_budgets(self):
        pairs = pd.DataFrame({'Industry Group': ['Utilities', 'Banks', 'Utilities']}, index=[3, 5, 9])
        weights = allocation_weights(pairs, INDUSTRY_BUDGETS)
        self.assertTrue(weights.index.equals(pairs.index))
        np.testing.assert_allclose(weights, [.25, .5, .25])
        self.assertTrue(allocation_weights(pairs.iloc[:0], INDUSTRY_BUDGETS).empty)
        pairs.loc[5, 'Industry Group'] = None
        with self.assertRaises(ValueError):
            allocation_weights(pairs, INDUSTRY_BUDGETS)

    def test_half_life_and_return_volatility(self):
        x = np.arange(60.)
        # Exactly AR(1) with phi=.8 and a nonzero equilibrium.
        spread = .02 + .2 * .8**x
        b = 100*np.exp(.001*x)
        p = pd.DataFrame({'A': b*np.exp(spread), 'B': b}, index=pd.date_range('2020-01-01', periods=60))
        f = estimate_pair_features(p, 1.)
        self.assertAlmostEqual(f['AR1 phi'], .8, places=10)
        self.assertAlmostEqual(f['Half-life sessions'], -np.log(2)/np.log(.8), places=9)
        r = p.pct_change(fill_method=None).iloc[1:]
        self.assertAlmostEqual(f['Formation annualized hedge volatility'], ((r.A-r.B)/2).std()*np.sqrt(252))
        with self.assertRaises(ValueError):
            estimate_pair_features(p.assign(A=np.nan), 1.)

    @patch('allocation_experiments.performance_metrics', return_value={})
    def test_compounds_capped_accounts_and_cash_without_daily_rebalance(self, _):
        dates = pd.date_range('2020-01-01', periods=4)
        portfolio = pd.DataFrame({'Window': [1, 1, 2, 2]}, index=dates)
        windows = pd.DataFrame({'Window': [1, 2], 'Initial Capital': [100., 110.], 'Selected Pairs': [1, 1]})
        selected = pd.DataFrame({'Window': [1, 2], 'A': ['A', 'A'], 'B': ['B', 'B']})
        features = selected.assign(**{'Formation annualized hedge volatility': .1, 'Half-life sessions': 5.})
        daily = pd.DataFrame({'Date': dates, 'Window': [1,1,2,2], 'A': 'A', 'B': 'B',
            'Equity': [100.,110.,110.,121.], 'Before Trade Equity': [100.,110.,110.,121.],
            'Costs ($)': 0., 'Traded Value ($)': [100.,110.,110.,121.],
            'Position': [1,0,1,0], 'Blacklisted': False})
        trades = selected.assign(**{'Net P/L ($)': [10.,11.], 'Net Return': .1})
        result, ledger, w, a, metrics = simulate_allocation(portfolio, daily, trades, selected, windows,
            features, METHODS[1], 100.)
        # 10% invested each window earns 10%: total wealth grows 1% per window.
        np.testing.assert_allclose(result.Equity, [100.,101.,101.,102.01])
        np.testing.assert_allclose(w['Reserved cash fraction'], .9)
        np.testing.assert_allclose(ledger['Net P/L ($)'], [1.,1.01])
        # Filter excludes both pairs: hold cash throughout, no trades.
        features['Half-life sessions'] = 30.
        cash, cash_trades, _, _, _ = simulate_allocation(portfolio, daily, trades, selected, windows,
            features, METHODS[3], 100.)
        np.testing.assert_allclose(cash.Equity, 100.)
        self.assertTrue(cash_trades.empty)


if __name__ == '__main__':
    unittest.main()
