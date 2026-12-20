import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from studies import entry_turn as study


PARAMS = dict(entry_z=1.5, exit_z=.5, stop_z=4.)


def frame(values):
    spread = pd.Series(values)
    return study.features(spread, 0., 1., 1.5, spread * 0 + 20)


class EntryTurnTests(unittest.TestCase):
    def test_same_side_and_clock(self):
        f = frame([1., 2., 1.7, -1.6, -1.6, -1.55, -1., -1.8])
        self.assertEqual(f.inward.tolist(), [False, False, True, False, False, True, True, False])
        self.assertEqual(f.age.tolist(), [0, 0, 1, 0, 1, 2, 0, 0])

    def test_first_touch_caps_mae_but_not_forward_curve(self):
        for sign in [1, -1]:
            result = study.outcomes(sign * np.array([2., 2.2, .4, 4.5]), 0, PARAMS)
            self.assertAlmostEqual(result["mae"], .2)
            self.assertFalse(result["stop"])
            self.assertFalse(result["unresolved"])
            self.assertEqual(result["c3"], -2.5)

    def test_flag_then_first_retreat_below_entry_on_either_side(self):
        for side in (1, -1):
            z = side * np.array([1.3, 1.65, 1.8, 1.8, 1.4, 1., .4, .3])
            path = dict(close=np.ones((len(z), 2)), beta=1., z=z)
            _, events = study.replay(path, np.zeros(len(z)), PARAMS, fee=0.,
                                     entry_rule=study.turn_rule(PARAMS))
            self.assertEqual(events, [(4, "Entry"), (6, "Mean reversion")])
            rows = study.signals(frame(z), PARAMS, ([(1, "Entry")], events))
            self.assertEqual(rows[0]["delay"], 3)
            self.assertTrue(rows[0]["below_entry"])
            self.assertTrue(rows[-1]["waited"])

    def test_flag_expires_at_boundaries_and_requires_new_signal(self):
        for boundary in (.5, -.2, 4.):
            rule = study.turn_rule(PARAMS)
            for i, z in enumerate([1.6, boundary, 1.4, 1.2, 1.8]):
                self.assertIsNone(rule(i, z))
            self.assertEqual(rule(5, 1.3), (-1, "Entry"))

    def test_confirmation_and_next_close_fill(self):
        f = frame([1., 1.6, 2., 1.8, 1.7, .4]).iloc[1:]
        rows = study.signals(f, PARAMS, ([(0, "Entry")], [(2, "Entry")]))
        self.assertEqual(rows[0]["delay"], 2)
        self.assertAlmostEqual(rows[0]["sacrifice"], -.2)
        self.assertAlmostEqual(rows[0]["fill_loss"], .3)
        self.assertEqual(len(rows), 3)

    def test_opportunity_anchors_and_window_cutoff(self):
        rows = []
        for window, values in enumerate([[1., 1.6, 2., 1.8, 1.7, .4], [1., 1.6, 4., 3., 2., 1.]]):
            for row in study.signals(frame(values).iloc[1:], PARAMS, ([(0, "Entry")], [])):
                rows.append(dict(row, window=window, a="X", b="Y"))
        groups = study.opportunities(pd.DataFrame(rows))
        self.assertEqual([len(g) for g in groups.values()], [2, 1, 1])
        self.assertEqual(groups["Never confirmed"].window.tolist(), [1])
        curve = study.trajectory(groups["Wait for turn"])
        self.assertEqual(curve.Mean[0], 1.8)
        self.assertEqual(curve.N[3], 0)

    def test_stop_ends_clock_before_later_turn(self):
        f = frame([1., 1.6, 4., 3., 2., 1.]).iloc[1:]
        first = study.signals(f, PARAMS, ([(0, "Entry")], []))[0]
        self.assertTrue(first["stop"])
        self.assertFalse(first["confirmed"])

    def test_absolute_trajectory_includes_signal_and_mean_crossing(self):
        z = np.r_[2., -.8, np.zeros(29)]
        rows = [dict(study.outcomes(side * z, 0, PARAMS), magnitude=2.)
                for side in (1, -1)]
        curve = study.trajectory(pd.DataFrame(rows))
        np.testing.assert_allclose(curve.Mean, np.r_[2., np.full(30, .5)])
        np.testing.assert_allclose(curve.Median, curve.Mean)
        self.assertEqual(curve.Probability[1], 1.)

    def test_stop_and_expiry_preserve_cumulative_denominator(self):
        rows = [dict(study.outcomes(np.array(z), 0, PARAMS), magnitude=2.)
                for z in [[2., 4.2, .2, 1.], [2., .3, 4.5], [2., 1.8, 1.7, .5]]]
        curve = study.trajectory(pd.DataFrame(rows))
        self.assertEqual(curve.Mean[3], 2.25)
        np.testing.assert_allclose(curve.Probability[:5], [0, 1/3, 1/3, 2/3, 2/3])
        self.assertEqual(curve.N[4], 0)

    def test_matching_restores_pooled_weights_and_drops_unshared_bins(self):
        data = pd.DataFrame(dict(magnitude=[1.51, 1.52, 1.53, 2.01, 2.02, 3.01],
                                 inward=[True, True, False, True, False, True], c30=0.))
        data["in_band"] = True
        data["outward"] = ~data.inward
        for g in study.matched(data).values():
            np.testing.assert_allclose(g.groupby("bin").weight.sum(), [.6, .4])
