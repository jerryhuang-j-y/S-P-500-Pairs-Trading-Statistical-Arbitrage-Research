import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from spread_diagnostics import execution_potential, signal_paths


class SpreadDiagnosticsTests(unittest.TestCase):
    def test_fill_distance_retains_direction_and_costs(self):
        trades = pd.DataFrame({'Window': 1, 'A': 'A', 'B': 'B', 'Direction': [-1, 1, 1],
                               'Entry z': [1.5, -1.5, .5], 'Beta': 1., 'Spread Std': .02})
        ledger = trades.assign(z=[-1., 0., 1.])
        result = execution_potential(trades, ledger, .5, 3)
        np.testing.assert_allclose(result['Trading spread std'], .02)
        np.testing.assert_allclose(result['Gross potential'], [.01, .01, -.01])
        np.testing.assert_allclose(result['Net potential'], [.0094, .0094, -.0106])
        np.testing.assert_allclose(result['Profit / cost'], result['Gross potential'] / .0006)

    def test_post_exit_paths_and_window_bounded_excursions(self):
        dates = pd.bdate_range('2020-01-02', periods=6)
        daily = pd.DataFrame({'Window': [1, 1, 1, 1, 2, 2]}, index=dates)
        for direction in (-1, 1):
            logs = pd.DataFrame({'A': direction * np.array([-2, -.4, 1, -4, 8, np.nan]),
                                 'B': 0.}, index=dates)
            trades = pd.DataFrame([{'Window': 1, 'Regime': 'R', 'A': 'A', 'B': 'B',
                'Direction': direction, 'Entry Signal Date': dates[0] - pd.Timedelta(days=1),
                'Entry Signal z': -1.5 * direction, 'Entry Date': dates[0],
                'Entry z': -2 * direction, 'Exit Date': dates[1],
                'Beta': 1., 'Spread Mean': 0., 'Spread Std': 1.}])
            paths, moves = signal_paths(trades, logs, daily, horizon=7)
            np.testing.assert_allclose(paths.iloc[0].abs(), [1.5, 2, .4, 1, 4, 8, np.nan, np.nan])
            self.assertEqual(moves.iloc[0]['Sessions'], 4)
            self.assertEqual(moves.iloc[0]['MAE'], 2.5)
            self.assertEqual(moves.iloc[0]['MFE'], 2.5)
