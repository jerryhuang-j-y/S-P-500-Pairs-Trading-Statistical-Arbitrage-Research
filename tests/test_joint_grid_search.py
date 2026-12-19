import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import joint_grid_search as grid


class GridTests(unittest.TestCase):
    def fixture(self):
        dates = pd.bdate_range('2020-01-02', periods=12)
        z = np.array([-2.5, -2.5, -1, 0, 2.5, 2.5, 3.5, 3.5, 0, -2.5, -2.5, 0])
        prices = pd.DataFrame({'A': 100 * np.exp(z * .01), 'B': 100.}, index=dates)
        pair = {'A': 'A', 'B': 'B', 'Alpha': 0., 'Beta': 1., 'Spread Mean': 0., 'Spread Std': .01,
                'Ticker 1': 'A', 'Ticker 2': 'B', 'Correlation': .85, 'Status': 'OK',
                'EG Statistic': -4., 'EG p-value': .02,
                'EG 1% Critical Value': -4.5, 'EG 5% Critical Value': -3.5}
        seed = pd.Series({'A': 100., 'B': 100.}, name=dates[0] - pd.Timedelta(days=1))
        return dates, prices, pair, seed

    def test_baseline_grid(self):
        from baseline import load_baseline
        config = load_baseline(Path(__file__).resolve().parents[1])
        params = grid.parameter_grid(config['grid'])
        self.assertIn(config['parameters'], params)
        self.assertEqual(len(params), 1560)
        self.assertTrue(all(p['entry_z'] < p['stop_z'] for p in params))
        self.assertTrue(all('reentry_method' not in p for p in params))

    def test_section_02_uses_full_period_and_same_accounting(self):
        from baseline import baseline_engine
        root = Path(__file__).resolve().parents[1]
        with patch('baseline.GridSearch') as engine:
            for is_grid in (False, True):
                baseline_engine(root, grid=is_grid)
                options = engine.call_args.kwargs
                self.assertEqual(pd.Timestamp(options['end_exclusive']), grid.DATA_END_EXCLUSIVE)
                self.assertTrue(options['idle_interest'])
                self.assertEqual(options['cost_bps'], 3.)
                self.assertEqual(options['output'].name,
                                 'baseline_full_grid' if is_grid else 'baseline_2')

    def test_second_baseline_changes_only_entry(self):
        from baseline import load_baseline
        root = Path(__file__).resolve().parents[1]
        first = load_baseline(root, variant=1)
        second = load_baseline(root, variant=2)
        self.assertEqual(load_baseline(root), second)
        self.assertEqual(first['parameters']['entry_z'], 3.)
        self.assertEqual(second['parameters']['entry_z'], 1.5)
        first['parameters']['entry_z'] = 1.5
        self.assertEqual(first, second)
        self.assertIn(second['parameters'], grid.parameter_grid(second['grid']))

    def test_idle_cash_accrual(self):
        dates, prices, pair, seed = self.fixture()
        rates = np.full(len(dates), .001)
        prices['A'] = 100 * np.exp(.01 * np.array([4.2, 3.1, 3.1, .1, 0, -3.2,
                                                   -3.2, -4.3, -3.1, 0, 3.3, 0]))
        daily, trades = grid.backtest_pair(pair, prices, seed, 1000., 3., entry_z=3.,
                                           exit_z=.5, stop_z=4., cash_returns=rates)
        self.assertEqual(list(trades['Entry Date']), [dates[2], dates[6]])
        self.assertEqual(list(trades['Exit Date']), [dates[4], dates[8]])
        self.assertTrue(daily['Blacklisted'].iloc[-1])
        eligible = daily['Position'].shift(fill_value=0).eq(0)
        np.testing.assert_allclose(daily['Interest ($)'],
                                   daily['Equity'].shift(fill_value=1000.) * rates * eligible)
        self.assertAlmostEqual(daily['Equity'].iloc[-1] - 1000.,
                               trades['Net P/L ($)'].sum() + daily['Interest ($)'].sum())
        empty = grid.combine_accounts([], dates, 1000., rates)
        self.assertAlmostEqual(empty['Equity'].iloc[-1], 1000. * 1.001 ** len(dates))
        self.assertAlmostEqual(empty['Interest ($)'].sum(), empty['Equity'].iloc[-1] - 1000.)

    def test_grid(self):
        params = grid.parameter_grid()
        self.assertEqual(len(params), 1248)
        self.assertEqual(len({grid.parameter_id(p) for p in params}), 1248)
        self.assertTrue(all(p['trading_months'] <= p['formation_months'] for p in params))
        schedules = [grid.make_windows(grid.DATA_START, grid.HOLDOUT_START, f, t, t, grid.COMMON_START)
                     for f in grid.FORMATION_GRID for t in grid.TRADING_GRID if t <= f]
        for schedule in schedules:
            self.assertEqual(schedule.iloc[0]['Trading Start'], grid.COMMON_START)
            self.assertEqual(schedule.iloc[-1]['Trading End Exclusive'], grid.HOLDOUT_START)
            self.assertTrue((schedule['Formation Start'] >= grid.DATA_START).all())

    def test_scaling_and_execution(self):
        dates, prices, pair, seed = self.fixture()
        for z in grid.Z_GRID:
            direct = grid.backtest_pair(pair, prices, seed, 12345., 5.,
                                       entry_z=z[0], exit_z=z[1], stop_z=z[2])
            unit = grid.backtest_pair(pair, prices, seed, 1., 5.,
                                     entry_z=z[0], exit_z=z[1], stop_z=z[2])
            scaled = grid.scale_result(unit, 12345.)
            for a, b in zip(direct, scaled):
                pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-8)
        daily, trades = grid.backtest_pair(pair, prices, seed, 1000., 5.)
        self.assertEqual(trades.iloc[0]['Entry Date'], dates[1])
        self.assertTrue(daily.iloc[-1]['Position'] == 0)

    def test_reentry_signals_and_costs(self):
        dates = pd.bdate_range('2020-01-02', periods=18)
        _, _, pair, seed = self.fixture()
        oriented_z = [0, 0, 0, 0, 0, 0, 1, 2, 2.5, 3.5, 5, 6,
                      5.3, 4.8, 7, 8, 2, 0]
        for side in (-1, 1):
            for method, signal in [('retreat_0.5', 12), ('retreat_1', 13), ('quadratic', 12)]:
                with self.subTest(side=side, method=method):
                    path = np.array(oriented_z)
                    if method == 'quadratic':
                        path[12] = 0.9
                    prices = pd.DataFrame({
                        'A': 100 * np.exp(side * path * .01),
                        'B': 100.,
                    }, index=dates)
                    daily, trades = grid.backtest_pair(
                        pair, prices, seed, 1000., 3., reentry_method=method)
                    self.assertEqual(len(trades), 2)
                    stopped, reentry = (trades.iloc[i] for i in (0, 1))
                    self.assertEqual(stopped['Exit Date'], dates[10])
                    self.assertTrue(reentry['Is Re-entry'])
                    self.assertEqual(reentry['Direction'], -side)
                    self.assertEqual(reentry['Original Stop Signal Date'], dates[9])
                    self.assertEqual(reentry['Entry Signal Date'], dates[signal])
                    self.assertEqual(reentry['Entry Date'], dates[signal + 1])
                    self.assertAlmostEqual(reentry['Protective Boundary (oriented z)'], 6.5)
                    self.assertEqual(reentry['Exit Date'], dates[15])
                    self.assertEqual(reentry['Exit Reason'], 'Re-entry stop')
                    np.testing.assert_allclose(daily['Costs ($)'], daily['Traded Value ($)'] * .0003)
                    self.assertAlmostEqual(daily['Equity'].iloc[-1] - 1000, trades['Net P/L ($)'].sum())

    def test_selection(self):
        _, _, pair, _ = self.fixture()
        reverse = pair | {'A': 'B', 'B': 'A', 'EG Statistic': -5., 'EG p-value': .001}
        directions = pd.DataFrame([pair, reverse])
        self.assertEqual(grid.GridSearch.select(directions, .8, .01).iloc[0]['A'], 'B')
        self.assertTrue(grid.GridSearch.select(directions, .9, .05).empty)
        self.assertTrue(grid.GridSearch.select(pd.DataFrame([pair]), .8, .01).empty)
        self.assertEqual(len(grid.GridSearch.select(pd.DataFrame([pair]), .8, .05)), 1)

    def test_exports_resume_no_trades(self):
        for cost_bps in (5., 0.):
            with self.subTest(cost_bps=cost_bps):
                self.check_exports_resume_no_trades(cost_bps)

    def check_exports_resume_no_trades(self, cost_bps):
        dates, prices, pair, seed = self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            search = grid.GridSearch.__new__(grid.GridSearch)
            search.grid = grid.parameter_grid()
            search.grid_ranges = None
            search.idle_interest = False
            search.folder = Path(tmp)
            search.prices = prices
            search.treasury_yields = pd.Series(5., index=pd.date_range('2019-12-20', dates[-1]))
            search.cost_bps, search.initial_capital, search.run_id = cost_bps, 10000., 'fixture'
            window = {'Window': 1, 'Formation Start': pd.Timestamp('2019-01-01'),
                'Formation End Exclusive': dates[0], 'Trading Start': dates[0],
                'Trading End Exclusive': dates[-1] + pd.Timedelta(days=1), 'Shortened': True}
            cached = {'directions': pd.DataFrame([pair]), 'formation_last': seed,
                      'eligibility': pd.DataFrame({'Eligible': [True, True]})}
            search.schedule = lambda f, t: pd.DataFrame([window])
            search.formation = lambda w: cached
            search.trading_prices = lambda tickers, ds: prices.reindex(index=ds, columns=tickers)
            with patch.object(grid, 'COMMON_START', dates[0]):
                result = search.run(max_workers=1, window_settings=[(3, 2)], z_values=[(1.5, .5, 3.)])
                complete = result.loc[result.Status == 'complete']
                self.assertEqual(len(complete), 4)
                self.assertEqual((complete['Number of Trades'] == 0).sum(), 3)
                for _, row in complete.iterrows():
                    folder = Path(row['Output Folder'])
                    pd.read_csv(folder / 'pair_daily.csv.gz')
                    trades = pd.read_csv(folder / 'trades.csv')
                    daily = pd.read_csv(folder / 'portfolio_daily.csv')
                    if cost_bps == 0:
                        self.assertTrue(daily['Costs ($)'].eq(0).all())
                        np.testing.assert_allclose(daily['Equity'], daily['Gross Equity'])
                        self.assertTrue(trades['Costs ($)'].eq(0).all())
                    else:
                        np.testing.assert_allclose(daily['Costs ($)'],
                                                   daily['Traded Value ($)'] * cost_bps / 10000)
                    if len(trades):
                        self.assertTrue(set(grid.EXTRA_TRADE_COLUMNS).issubset(trades.columns))
                        self.assertTrue(trades['Units A'].notna().all())
                mtimes = {p: p.stat().st_mtime_ns for p in Path(tmp).glob('*/summary.csv')}
                search.formation = lambda w: (_ for _ in ()).throw(AssertionError('Must skip completed batch'))
                search.run(max_workers=1, window_settings=[(3, 2)], z_values=[(1.5, .5, 3.)])
                self.assertEqual(mtimes, {p: p.stat().st_mtime_ns for p in mtimes})

    def test_holdout_ingestion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'A.csv'
            path.write_text(f'Date,Adj Close\n2020-01-02,100\n{grid.HOLDOUT_START:%Y-%m-%d},BAD\n')
            self.assertEqual(list(grid.read_training_series(path)), [100.])


if __name__ == '__main__':
    unittest.main()
