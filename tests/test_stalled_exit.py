import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pairs_strategy_experiments import Funding, replay_events


def exits(z, events):
    completed = np.zeros(len(z), dtype=int)
    _, count = replay_events(np.ones((len(z), 2)), np.asarray(z), events, np.zeros(len(z)),
                             1., "stalled exit", Funding(), completed=completed)
    assert count == completed.sum()
    return np.flatnonzero(completed).tolist()


class StalledExitTests(unittest.TestCase):
    def test_entry_fill_counts_as_first_close_both_sides(self):
        for side in (-1, 1):
            z = side * np.array([2.5] + [1.8] * 14)
            events = np.full(len(z), np.nan)
            events[0], events[-1] = -side, 0
            self.assertEqual(exits(z, events), [10])

    def test_improving_at_ten_can_stall_later(self):
        z = [2., 2.] + [1.9] * 10 + [2.1, 1., 1.]
        events = np.full(len(z), np.nan)
        events[0], events[-1] = -1, 0
        self.assertEqual(exits(z, events), [12])

    def test_wait_for_paper_entry_and_reset_clock(self):
        events = np.full(32, np.nan)
        events[[0, 17, 19, 31]] = [-1, 0, -1, 0]
        self.assertEqual(exits([2.] * len(events), events), [10, 29])

    def test_earlier_paper_exit_wins(self):
        events = np.full(16, np.nan)
        events[0], events[6] = -1, 0
        self.assertEqual(exits([2.] * len(events), events), [6])
