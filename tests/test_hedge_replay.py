import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from hedge_replay import replay_account


class HedgeReplayTests(unittest.TestCase):
    def setUp(self):
        self.prices = pd.DataFrame({'A': [100., 110., 120., 120.], 'B': [50., 55., 50., 50.]})
        self.positions = pd.Series([1, 1, 0, 0])
        self.rates = pd.Series([.01, .01, .01, .01])

    def test_neutral_entry_fixed_units_fees_and_idle_interest(self):
        path = replay_account(self.prices, self.positions, self.rates, 1000., .01, 1.)
        np.testing.assert_allclose(path['Units A'], [5., 5., 0., 0.])
        np.testing.assert_allclose(path['Units B'], [-10., -10., 0., 0.])
        np.testing.assert_allclose(path['Net dollars'], 0.)
        np.testing.assert_allclose(path['Costs ($)'], [10., 0., 11., 0.])
        np.testing.assert_allclose(path['Interest ($)'], [10., 0., 0., 10.89])
        np.testing.assert_allclose(path.Equity, [1000., 1000., 1089., 1099.89])

    def test_unequal_short_spread_has_directional_exposure(self):
        path = replay_account(self.prices, -self.positions, self.rates * 0, 1200., 0., .5)
        np.testing.assert_allclose(path['Net dollars'], [-400., -440., 0., 0.])
        np.testing.assert_allclose(path.Equity, [1200., 1160., 1040., 1040.])
