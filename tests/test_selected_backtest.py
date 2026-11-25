import sys
import tempfile
import unittest
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from joint_grid_search import read_training_series, make_windows, DATA_START, DATA_END_EXCLUSIVE, COMMON_START
from selected_backtest import load_config

class SelectedBacktestTests(unittest.TestCase):
    def test_explicit_full_period_price_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'A.csv'
            path.write_text('Date,Adj Close\n2023-08-24,100\n2023-08-25,101\n2026-08-24,102\n2026-08-25,bad\n')
            self.assertEqual(len(read_training_series(path)), 1)
            full = read_training_series(path, end=DATA_END_EXCLUSIVE, end_limit=DATA_END_EXCLUSIVE)
            self.assertEqual(len(full), 3)
            self.assertEqual(full.iloc[-1], 102)

    def test_extended_schedule_and_frozen_config(self):
        root = Path(__file__).resolve().parents[1]
        config = load_config(root)
        p = config['parameters']
        windows = make_windows(DATA_START, DATA_END_EXCLUSIVE, p['formation_months'],
                               p['trading_months'], first_trading_start=COMMON_START)
        self.assertEqual(len(windows), 21)
        self.assertEqual(windows.iloc[-1]['Trading End Exclusive'], DATA_END_EXCLUSIVE)
        self.assertTrue((windows['Trading Start'].iloc[1:].to_numpy() ==
                         windows['Trading End Exclusive'].iloc[:-1].to_numpy()).all())
        self.assertEqual(windows.iloc[14]['Trading End Exclusive'], pd.Timestamp('2024-01-01'))
