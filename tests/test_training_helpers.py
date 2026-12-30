"""Run from the repository root with python -m unittest discover -s tests."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train_shielded import append_observation, sequence_from_observation


class HistoryTests(unittest.TestCase):
    def test_reset_and_roll_forward(self):
        first = np.arange(29, dtype=np.float64)
        history = sequence_from_observation(first, 8)
        self.assertEqual(history.shape, (8, 29))
        self.assertEqual(history.dtype, np.float32)
        np.testing.assert_array_equal(history, np.tile(first, (8, 1)))
        for step in range(1, 10):
            old = history.copy()
            history = append_observation(history, first + step)
            self.assertEqual(history.dtype, np.float32)
            np.testing.assert_array_equal(history[:-1], old[1:])
            np.testing.assert_array_equal(history[-1], first + step)
        np.testing.assert_array_equal(history, first + np.arange(2, 10)[:, None])

    def test_no_aliasing_and_single_row_history(self):
        first = np.array([3, 5], dtype=np.float32)
        old = sequence_from_observation(first, 1)
        latest = np.array([7, 11], dtype=np.float32)
        history = append_observation(old, latest)
        first[:] = latest[:] = 0
        np.testing.assert_array_equal(old, [[3, 5]])
        np.testing.assert_array_equal(history, [[7, 11]])

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            sequence_from_observation(np.ones(29), 0)
        with self.assertRaises(ValueError):
            append_observation(np.ones((8, 29)), np.ones(28))


if __name__ == "__main__":
    unittest.main()
