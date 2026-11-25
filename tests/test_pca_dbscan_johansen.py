import json
from pathlib import Path
import sys
import unittest
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from basket_backtest import backtest_basket
from joint_grid_search import backtest_pair
from pca_dbscan_johansen import cluster_sector, fit_johansen, knee_eps, select_window, run_experiment


class VectorExecutionTests(unittest.TestCase):
    def test_matches_original_pair_engine(self):
        # Multiple entries/exits, a stop blacklist, and final-window liquidation.
        for beta in (.6, 1.7):
            for zpath in ([2., 1.8, .1, -2., -1.8, -.1, 2., 2.],
                          [2., 2., 5., 2., -2., -2., -2., -2.]):
                dates = pd.bdate_range('2020-01-02', periods=len(zpath))
                b = np.linspace(100, 110, len(dates))
                prices = pd.DataFrame({'A': np.exp(beta*np.log(b)+np.array(zpath)*.1), 'B': b}, index=dates)
                last = pd.Series({'A': np.exp(beta*np.log(100)+.2), 'B': 100}, name=pd.Timestamp('2020-01-01'))
                pair = {'A': 'A', 'B': 'B', 'Beta': beta, 'Spread Mean': 0., 'Spread Std': .1}
                model = {'Basket': 'A|B', 'Tickers': ['A', 'B'],
                         'Weights': np.array([1., -beta])/(1+beta),
                         'Spread Mean': 0., 'Spread Std': .1/(1+beta)}
                for cost in (0, 5):
                    kw = dict(cost_bps=cost, entry_z=1.5, exit_z=.5, stop_z=4.)
                    original, ot = backtest_pair(pair, prices, last, 10000, **kw)
                    vector, vt = backtest_basket(model, prices, last, 10000, **kw)
                    pd.testing.assert_frame_equal(original, vector, check_exact=False, atol=1e-8, rtol=1e-9)
                    for column in ['Net P/L ($)', 'Costs ($)', 'Net Return']:
                        np.testing.assert_allclose(ot[column], vt[column], atol=1e-8)
                    self.assertEqual(ot['Exit Reason'].tolist(), vt['Exit Reason'].tolist())

    def test_three_stock_account_and_final_liquidation(self):
        dates = pd.bdate_range('2020-01-02', periods=4)
        prices = pd.DataFrame({'A': [100., 102, 101, 103], 'B': [100., 100, 99, 101], 'C': [100., 99, 100, 102]}, index=dates)
        weights = np.array([.5, -.3, -.2])
        last = pd.Series({'A': 100., 'B': 100., 'C': 100.}, name=pd.Timestamp('2020-01-01'))
        model = {'Basket': 'A|B|C', 'Tickers': list(prices), 'Weights': weights,
                 'Spread Mean': -.02, 'Spread Std': .01}
        daily, trades = backtest_basket(model, prices, last, 10000, cost_bps=0, entry_z=1.5, exit_z=.5, stop_z=4)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades.iloc[-1]['Exit Reason'], 'End of window')
        self.assertTrue((daily.filter(like='Units ').iloc[-1] == 0).all())
        np.testing.assert_allclose(daily['Equity'].iloc[-1]-10000, trades['Net P/L ($)'].sum())
        holdings = daily.filter(like='Units ').iloc[0].to_numpy()
        np.testing.assert_allclose(daily['Equity'].iloc[-1], 10000 + holdings @ (prices.iloc[-1]-prices.iloc[0]))


class SelectionTests(unittest.TestCase):
    def test_knee_and_no_knee(self):
        self.assertIsNone(knee_eps(np.ones(20))[0])
        self.assertIsNone(knee_eps(np.linspace(.1, 1, 20))[0])
        eps, index, _ = knee_eps(np.r_[np.linspace(.1, .2, 30), np.linspace(.3, 2, 5)])
        self.assertIsNotNone(eps)
        self.assertTrue(20 < index < 34)

    def test_pca_stock_axis_and_eligibility(self):
        rng = np.random.default_rng(3)
        returns = rng.normal(size=(300, 1))*.01 + rng.normal(size=(300, 20))*.001
        formation = pd.DataFrame(100*np.exp(np.cumsum(returns, axis=0)), columns=[f'S{i:02}' for i in range(20)])
        formation['missing'] = np.nan
        formation['constant'] = 100.
        info, detail = cluster_sector(formation)
        self.assertEqual(info['Dimension'], 1)
        self.assertEqual(info['Min Samples'], 2)
        self.assertEqual(detail['loadings'].shape, (20, 1))
        self.assertGreaterEqual(info['Explained Variance'], .8)
        np.testing.assert_allclose(np.sum(detail['loadings']**2), detail['variance_ratio'].sum()*20*300/299, rtol=1e-3)

    def test_small_sector_skips_without_relaxing_min_samples(self):
        rng = np.random.default_rng(1)
        frame = pd.DataFrame(np.exp(rng.normal(0,.01,(400,10)).cumsum(axis=0)))
        info, _ = cluster_sector(frame)
        self.assertGreater(info['Min Samples'], 10)
        self.assertEqual(info['Status'], 'Insufficient stocks')

    def test_parallel_selection_preserves_serial_results(self):
        rng = np.random.default_rng(3)
        returns = rng.normal(size=(120, 1))*.01 + rng.normal(size=(120, 12))*.001
        frame = pd.DataFrame(100*np.exp(returns.cumsum(axis=0)), columns=[f'S{i:02}' for i in range(12)])
        mapping = pd.DataFrame({'Ticker': frame.columns, 'Sector Code': '10'})
        serial = select_window(frame, mapping, workers=1)
        parallel = select_window(frame, mapping, workers=2)
        self.assertGreater(len(serial[2]), 0)
        for index in range(4):
            pd.testing.assert_frame_equal(pd.DataFrame(serial[index]), pd.DataFrame(parallel[index]))

    def test_real_cointegrated_series_survives_complex_dtype(self):
        rng = np.random.default_rng(4)
        common = rng.normal(0, .01, 400).cumsum()
        logs = pd.DataFrame({'A': 4 + common + rng.normal(0, .002, 400), 'B': 4 + common})
        row = fit_johansen(logs)
        self.assertTrue(row['Passed'])
        weights = np.array(json.loads(row['Weights']))
        self.assertGreater(weights[0], 0)
        self.assertLess(weights[1], 0)
        self.assertAlmostEqual(abs(weights).sum(), 1)

    def test_johansen_sequential_rank_and_vector(self):
        from types import SimpleNamespace
        logs = pd.DataFrame({'A': np.linspace(1,2,100), 'B': np.linspace(1,2,100)+np.sin(np.arange(100))*.01})
        result = SimpleNamespace(eig=np.array([.4, .01]), lr1=np.array([30., 2.]), cvt=np.array([[10,15,20],[3,5,8]]), evec=np.array([[2.,1.],[-1.,1.]]))
        with patch('pca_dbscan_johansen.select_order', return_value=SimpleNamespace(bic=2)), patch('pca_dbscan_johansen.coint_johansen', return_value=result):
            row = fit_johansen(logs)
            self.assertTrue(row['Passed'])
            np.testing.assert_allclose(json.loads(row['Weights']), [2/3,-1/3])
            result.lr1 = np.array([2., 30.])
            self.assertEqual(fit_johansen(logs)['Rank'], 0)
            result.lr1 = np.array([30., 30.])
            self.assertEqual(fit_johansen(logs)['Rank'], 2)


class RunnerTests(unittest.TestCase):
    def test_cash_window_then_basket_audit_and_cache_reuse(self):
        from selected_backtest import load_config
        config = load_config(Path(__file__).resolve().parents[1])
        dates = pd.to_datetime(['2016-07-01', '2016-07-05', '2016-07-06', '2016-07-07'])
        history = pd.bdate_range('2016-01-01', '2016-06-30').append(dates)
        prices = pd.DataFrame({'A': 100., 'B': 100.}, index=history)
        windows = pd.DataFrame([
            {'Window': 1, 'Formation Start': history[0], 'Formation End Exclusive': dates[0],
             'Trading Start': dates[0], 'Trading End Exclusive': dates[2]},
            {'Window': 2, 'Formation Start': history[0], 'Formation End Exclusive': dates[2],
             'Trading Start': dates[2], 'Trading End Exclusive': pd.Timestamp('2016-07-08')},
        ])
        class FakeEngine:
            def __init__(self, *args, **kwargs):
                self.run_id = 'fixture'
                self.versions = {}
                self.prices = prices
                self.mapping = pd.DataFrame({'Ticker': ['A', 'B'], 'Sector Code': ['10', '10'],
                                             'Industry Group Code': ['1010', '1010']})
                self.treasury_yields = pd.Series(5., index=pd.date_range('2015-01-01', '2016-07-10'))
            def load_data(self):
                return self
            def schedule(self, *args):
                return windows
            def trading_prices(self, tickers, sessions):
                return self.prices.loc[sessions, tickers]
        model = {'Sector Code': '10', 'Cluster': 0, 'Basket': 'A|B',
                 'Tickers': '["A", "B"]', 'Weights': '[0.5, -0.5]',
                 'Passed': True, 'Spread Mean': -.02, 'Spread Std': .01}
        formations = []
        def selection(formation, mapping, progress):
            formations.append(formation.index.max())
            chosen = [] if len(formations) == 1 else [model]
            return [], [], chosen, chosen, {}
        with tempfile.TemporaryDirectory() as tmp, patch('pca_dbscan_johansen.GridSearch', FakeEngine), patch('pca_dbscan_johansen.load_config', return_value=config), patch('pca_dbscan_johansen.select_window', side_effect=selection) as select:
            result = run_experiment(tmp, progress=lambda message: None)
            self.assertLess(formations[0], dates[0])
            self.assertLess(formations[1], dates[2])
            saved = pd.read_csv(result / 'portfolio_daily.csv', parse_dates=['Date'])
            self.assertEqual(saved['Date'].tolist(), dates.tolist())
            audit = pd.read_csv(result / 'basket_daily.csv.gz')
            self.assertEqual(len(audit), 2)
            self.assertEqual(audit['Window'].tolist(), [2, 2])
            self.assertEqual(json.loads(audit.iloc[-1]['Holdings']), {'A': 0., 'B': 0.})
            self.assertEqual(json.loads((result / 'status.json').read_text())['status'], 'complete')
            self.assertEqual(run_experiment(tmp, progress=lambda message: None), result)
            self.assertEqual(select.call_count, 2)


if __name__ == '__main__':
    unittest.main()
