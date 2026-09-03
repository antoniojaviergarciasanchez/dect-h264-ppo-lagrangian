import sys
from pathlib import Path
import unittest

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents import (  # noqa: E402
    FactorizedActorCritic,
    JointActorCritic,
    QarcActor,
    QarcCritic,
    RecurrentQuantileDQN,
    RecurrentMaskedActorCritic,
)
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

        joint = JointActorCritic(
            19,
            13,
            9,
            4,
            minimum_snr_margin_db=11.5,
            admissible_profile_indices=(1, 12),
            maximum_power_offset_levels=0,
            profile_logit_prior=(0.0,) * 13,
        )
        joint_actions, joint_logp, joint_entropy, joint_value, joint_costs = joint.act(observations)
        self.assertEqual(joint_actions.shape, (8, 2))
        self.assertEqual(joint_logp.shape, (8,))
        self.assertEqual(joint_entropy.shape, (8,))
        self.assertEqual(joint_value.shape, (8,))
        self.assertEqual(joint_costs.shape, (8, 4))
        far_observation = observations.clone()
        far_observation[:, 0] = 1.0
        far_distribution = joint.distribution(far_observation)
        finite = torch.isfinite(far_distribution.logits) & (far_distribution.logits > -1.0e8)
        self.assertTrue(torch.all(finite.sum(dim=1) == 2))
        far_actions = joint.act(far_observation, deterministic=True)[0]
        self.assertTrue(torch.all(far_actions[:, 1] == 5))  # 16 dBm at 1 km.

        qarc_state = torch.zeros(8, 7, 5)
        self.assertEqual(QarcActor(5)(qarc_state).shape, (8, 5))
        self.assertEqual(QarcCritic(5)(qarc_state).shape, (8,))

        qrdqn = RecurrentQuantileDQN(24, 16, hidden_size=32, n_quantiles=21)
        sequence = torch.zeros(8, 6, 24)
        mask = torch.ones(8, 16, dtype=torch.bool)
        self.assertEqual(qrdqn(sequence).shape, (8, 16, 21))
        self.assertEqual(qrdqn.greedy_actions(sequence, mask).shape, (8,))

        recurrent = RecurrentMaskedActorCritic(29, 20, hidden_size=32)
        budgeted_sequence = torch.zeros(8, 6, 29)
        budgeted_mask = torch.ones(8, 20, dtype=torch.bool)
        budgeted_bias = torch.linspace(-1.0, 1.0, 20).repeat(8, 1)
        distribution, values = recurrent.distribution_and_value(
            budgeted_sequence, budgeted_mask, budgeted_bias
        )
        self.assertEqual(distribution.logits.shape, (8, 20))
        self.assertEqual(values.shape, (8,))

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
