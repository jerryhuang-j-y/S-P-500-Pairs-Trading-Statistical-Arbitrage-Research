import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from studies import volatility_hedge as study


class VolatilityHedgeTests(unittest.TestCase):
    def test_clip_and_orientation(self):
        pairs = pd.DataFrame({"Window": [1, 2, 3], "A": "X", "B": "Y"})
        frames = []
        for (_, pair), ratio in zip(pairs.iterrows(), [.25, 1.5, 3]):
            returns = np.outer([0, .01, -.01], [ratio, 1])
            frames.append((pair, pd.DataFrame((1 + returns).cumprod(axis=0))))
        with patch.object(study, "formation_frames", return_value=frames):
            book = study.formation_sizing(None, pairs, pd.DataFrame())
        np.testing.assert_allclose(book.VR, [.25, 1.5, 3])
        np.testing.assert_allclose(book.hedge, [.5, 1.5, 2])

    def test_fixed_shares_and_exit_loss(self):
        px = np.array([[100, 100], [110, 100], [90, 110]])
        stats, legs = study.trade_risk(px, np.array([1, -2]), np.array([.02, .01]))
        np.testing.assert_allclose(legs, [[10/300, 0], [-20/310, -20/310]])
        self.assertAlmostEqual(stats["Formation imbalance"], 0)
        self.assertAlmostEqual(stats["MAE"], .1)
        a = (10/300)**2 + (20/310)**2
        self.assertAlmostEqual(stats["Dominance"], a / (a + (20/310)**2))

    def test_one_session_offsetting_legs(self):
        px = np.array([[100, 100], [105, 105]])
        stats, legs = study.trade_risk(px, np.array([-1, 1]), np.array([.01, .01]))
        self.assertEqual(stats["Dominance"], .5)
        self.assertEqual(stats["MAE"], 0)
        self.assertTrue(np.isnan(stats["Realized imbalance"]))
        self.assertTrue(np.isnan(stats["Annualized pair vol"]))

    def test_window_wins_include_negative_returns_and_keep_ties(self):
        windows = pd.DataFrame({"Trading Start": range(5), "Shortened": [False]*4 + [True]})
        ids = pd.Series(np.repeat(windows.index, 2))
        def blocks(values):
            return study.moments(pd.Series(values), pd.Series(np.zeros(10)), ids)
        base = blocks([-.02, 0.] * 5)
        variant = blocks([-.01, -.005] * 4 + [-.02, 0.])
        paired = {study.BASE: base, study.BALANCED: variant}
        changes = study.window_comparison(paired, windows)
        rates = study.window_rates(changes)
        np.testing.assert_allclose(rates["Improved (%)"], [80, 80, 100, 100])
        np.testing.assert_allclose(changes["Net return gain"].iloc[0], .505)
        intervals = study.bootstrap(paired, changes, draws=50)
        np.testing.assert_allclose(intervals["Observed"], intervals["2.5%"])
        np.testing.assert_allclose(intervals["Observed"], intervals["97.5%"])

    def test_identical_portfolios_have_zero_bootstrap_gains(self):
        windows = pd.DataFrame({"Trading Start": range(8), "Shortened": False})
        ids = pd.Series(np.repeat(windows.index, 2))
        base = study.moments(pd.Series(np.linspace(-.01, .01, 16)), pd.Series(np.zeros(16)), ids)
        paired = {study.BASE: base, study.BALANCED: base}
        changes = study.window_comparison(paired, windows)
        np.testing.assert_allclose(study.bootstrap(paired, changes, draws=100), 0)
