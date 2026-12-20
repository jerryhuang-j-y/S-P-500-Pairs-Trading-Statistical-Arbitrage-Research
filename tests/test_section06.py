"""Regression checks for the rolling strategy studies."""
import ast
import json
from pathlib import Path
import re
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from experiment_metrics import moments, paired_blocks, report, sharpe
from experiment_replay import pair_path, replay


class ExperimentTests(unittest.TestCase):
    def test_sharpe_uses_compounded_bills_and_sample_volatility(self):
        r = pd.Series([.01, -.01, .004, -.002])
        rf = pd.Series([.0001, .0002, .0001, .0001])
        expected = ((1 + r).prod() ** 63 - (1 + rf).prod() ** 63) / (r.std() * np.sqrt(252))
        self.assertAlmostEqual(sharpe(r, rf), expected)
        self.assertAlmostEqual(report({'test': r}, rf).at['test', 'Adjusted Sharpe'], expected)
        self.assertTrue(np.isnan(sharpe(r * 0, rf)))

    def test_paired_blocks_resample_identical_windows(self):
        r = pd.Series([.01, -.01, .004, -.002, .005, -.001])
        windows = pd.Series([1, 1, 2, 2, 3, 3])
        stats = moments(r, r * 0, windows).to_numpy()
        diff = paired_blocks(stats, stats, 2, seed=1, draws=100)
        np.testing.assert_array_equal(diff, np.zeros((100, 2)))
        with self.assertRaises(ValueError):
            paired_blocks(stats, stats[:-1], 2, seed=1)

    def test_signal_close_gates_ignore_fill_price(self):
        rng = np.random.default_rng(10)
        prices = pd.DataFrame(np.exp(rng.normal(0, .02, (90, 2)).cumsum(axis=0)),
                              columns=['A','B'])
        pair = pd.Series({'A':'A', 'B':'B', 'Beta':1., 'Spread Mean':0., 'Spread Std':.1})
        history, close = prices.iloc[:80], prices.iloc[80:].copy()
        before = pair_path(history, close, pair)
        close.iloc[0, 0] *= 2
        after = pair_path(history, close, pair)
        for field in ('z', 'quarter', 'volatility', 'correlation'):
            self.assertEqual(before[field][0], after[field][0])
        self.assertNotEqual(before['volatility'][1], after['volatility'][1])

    def test_rejected_entry_earns_cash_and_fees_apply_on_both_fills(self):
        path = dict(close=np.ones((3, 2)), z=np.array([-2., -2., 0.]), beta=1.)
        params = dict(entry_z=1.5, exit_z=.5, stop_z=4.)
        nav, events = replay(path, [.01]*3, params, fee=.0003, gate=[False, True, False])
        self.assertEqual([i for i, _ in events], [1, 2])
        self.assertAlmostEqual(nav[-1], 1.01**2 * (1 - .0003) / (1 + .0003))

    def test_volatility_screen_retries_and_keeps_position_when_volatility_falls(self):
        path = dict(close=np.ones((5, 2)), z=np.array([1.8, 2., 2.2, 1.8, .3]), beta=1.)
        params = dict(entry_z=1.5, exit_z=.5, stop_z=4.)
        vol = np.array([.17, .20, .23, .12, .11])
        _, fills = replay(path, np.zeros(5), params, fee=.0003, gate=vol > .20)
        self.assertEqual([day for day, _ in fills], [2, 4])

    def test_study_cells_separate_computation_from_plots(self):
        for path in (ROOT / 'notebooks').glob('06_*.ipynb'):
            for cell in json.loads(path.read_text())['cells']:
                if cell['cell_type'] != 'code':
                    continue
                with self.subTest(notebook=path.name, cell=cell['id']):
                    tree = ast.parse(''.join(cell['source']))
                    implementations = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                    self.assertFalse(any(isinstance(node, implementations) for node in tree.body))
                    calls = [ast.unparse(node.func).split('.')[-1] for node in ast.walk(tree)
                             if isinstance(node, ast.Call)]
                    if any(name.startswith('plot_') for name in calls):
                        self.assertEqual(len(tree.body), 1)
                        self.assertFalse(any(name.startswith(('load_', 'read_', 'bootstrap_'))
                                             or name in ('paired_blocks', 'quantile', 'report')
                                             for name in calls))

    def test_reading_order_and_notebook_structure(self):
        notebooks = sorted((ROOT / 'notebooks').glob('06_*.ipynb'))
        families = ('market_regime', 'hedge_ratios', 'entry_signal_filtering',
                    'exit_signals', 'pair_budgets', 'pairs_with_spy',
                    'post_stop_reentry', 'execution_timing')
        expected = [f'06_{i:02d}_{name}.ipynb' for i, name in enumerate(families, 1)]
        self.assertEqual([p.name for p in notebooks], expected)
        guide = (ROOT / 'notebooks/README.md').read_text()
        for path in notebooks:
            with self.subTest(path=path):
                self.assertIn(f'({path.name})', guide)
                prefix = path.name[:5]
                cells = json.loads(path.read_text())['cells']
                self.assertEqual(cells[0]['cell_type'], 'markdown')
                self.assertTrue(cells[0]['source'][0].startswith('# ' + prefix))
                for cell in cells:
                    source = ''.join(cell['source'])
                    if cell['cell_type'] == 'code':
                        ast.parse(source)
                    else:
                        for link in re.findall(r'\]\(([^)]+\.ipynb)\)', source):
                            self.assertTrue((path.parent / link).is_file(), link)
                self.assertEqual(cells[-1]['cell_type'], 'code')
                self.assertIn('comparison(', ''.join(cells[-1]['source']))
                outputs = cells[-1]['outputs']
                table = ''.join(outputs[-1]['data']['text/html'])
                for label in ('Round trips', 'Full Sharpe', 'Change vs. EG', 'Early Sharpe',
                              'Late Sharpe', 'CAGR', 'Max drawdown', 'Baseline 2'):
                    self.assertIn(label, table)
                for cell in cells:
                    if cell['cell_type'] == 'code':
                        self.assertIsNotNone(cell['execution_count'])
                        self.assertFalse(any(o['output_type'] == 'error' for o in cell['outputs']))
