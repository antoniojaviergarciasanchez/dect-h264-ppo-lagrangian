import math
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from environment import DectH264Env, OBSERVATION_DIM, POWER_LEVELS_DBM


class EnvironmentTests(unittest.TestCase):
    def test_observation_and_cost_shapes(self):
        env = DectH264Env(seed=1, horizon=3, route="static-near")
        obs = env.reset()
        self.assertEqual(obs.shape, (OBSERVATION_DIM,))
        obs, reward, costs, done, info = env.step((0, 4, POWER_LEVELS_DBM.index(13)))
        self.assertEqual(obs.shape, (OBSERVATION_DIM,))
        self.assertEqual(costs.shape, (4,))
        self.assertTrue(math.isfinite(reward))
        self.assertFalse(done)
        self.assertEqual(info["mcs"], 4)

    def test_reproducibility(self):
        actions = [(0, 4, 4), (11, 4, 5), (1, 2, 8)]
        env_a = DectH264Env(seed=22, horizon=3, route="roundtrip-dynamic")
        env_b = DectH264Env(seed=22, horizon=3, route="roundtrip-dynamic")
        for action in actions:
            out_a = env_a.step(action)
            out_b = env_b.step(action)
            np.testing.assert_allclose(out_a[0], out_b[0])
            self.assertAlmostEqual(out_a[1], out_b[1])
            np.testing.assert_allclose(out_a[2], out_b[2])

    def test_power_improves_snr(self):
        env_low = DectH264Env(seed=3, horizon=1, route="static-far")
        env_high = DectH264Env(seed=3, horizon=1, route="static-far")
        low = env_low.step((0, 4, 0))[4]
        high = env_high.step((0, 4, len(POWER_LEVELS_DBM) - 1))[4]
        self.assertGreater(high["mean_snr_db"], low["mean_snr_db"])


if __name__ == "__main__":
    unittest.main()
