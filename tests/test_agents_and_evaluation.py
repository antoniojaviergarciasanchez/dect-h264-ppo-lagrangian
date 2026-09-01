import sys
from pathlib import Path
import unittest

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents import FactorizedActorCritic, QarcActor, QarcCritic  # noqa: E402
from evaluate import summarize_episode  # noqa: E402


class AgentAndEvaluationTests(unittest.TestCase):
    def test_policy_output_shapes(self) -> None:
        ppo = FactorizedActorCritic(19, (12, 9), 4)
        observations = torch.zeros(8, 19)
        actions, log_probability, entropy, value, cost_values = ppo.act(observations)
        self.assertEqual(actions.shape, (8, 2))
        self.assertEqual(log_probability.shape, (8,))
        self.assertEqual(entropy.shape, (8,))
        self.assertEqual(value.shape, (8,))
        self.assertEqual(cost_values.shape, (8, 4))

        qarc_state = torch.zeros(8, 7, 5)
        self.assertEqual(QarcActor(5)(qarc_state).shape, (8, 5))
        self.assertEqual(QarcCritic(5)(qarc_state).shape, (8,))

    def test_episode_energy_is_ratio_of_totals(self) -> None:
        template = {
            "reward": 1.0,
            "psnr_y_db": 35.0,
            "decoded_fps": 8.0,
            "frame_loss_rate": 0.0,
            "mean_latency_ms": 480.0,
            "latency_violation_rate": 0.8,
            "mean_queue_pressure": 0.1,
            "queue_violation_rate": 0.0,
            "gap_count_gt_500ms": 0,
            "cost_continuity": 0.0,
            "target_bitrate_kbps": 200.0,
            "mcs": 4,
            "tx_power_dbm": 13,
            "distance_m": 100.0,
            "scene_complexity": 0.5,
        }
        rows = [
            dict(template, rf_energy_mj=2.0, delivered_bitrate_kbps=100.0),
            dict(template, rf_energy_mj=8.0, delivered_bitrate_kbps=400.0),
        ]
        summary = summarize_episode(rows)
        self.assertTrue(np.isclose(summary["rf_energy_per_delivered_mbit_mj"], 20.0))


if __name__ == "__main__":
    unittest.main()
