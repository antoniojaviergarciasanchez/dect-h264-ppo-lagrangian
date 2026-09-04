import math
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from environment import (
    DectH264Env,
    LONG_STRESS_ROUTES,
    OBSERVATION_DIM,
    POWER_LEVELS_DBM,
    SHIELDED_OBSERVATION_DIM,
    SHIELDED_POWER_OFFSETS,
    SHIELDED_VIDEO_PROFILES,
)
from budgeted_environment import (
    BUDGETED_ACTIONS,
    BUDGETED_OBSERVATION_DIM,
    CAPABILITY_LEVELS,
    BudgetedDectH264Env,
    capability_action_mask,
)
from train_shielded import load_config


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

    def test_shielded_state_and_action_mask(self):
        env = DectH264Env(seed=12, route="final-burst-motion")
        base = env.reset()
        observation = env.shielded_observation(base)
        mask = env.shielded_action_mask()
        self.assertEqual(observation.shape, (SHIELDED_OBSERVATION_DIM,))
        self.assertEqual(
            mask.shape,
            (len(SHIELDED_VIDEO_PROFILES) * len(SHIELDED_POWER_OFFSETS),),
        )
        self.assertTrue(mask.any())
        action = int(np.flatnonzero(mask)[0])
        next_observation, _, costs, _, metrics = env.step_shielded(action)
        self.assertEqual(next_observation.shape, (SHIELDED_OBSERVATION_DIM,))
        self.assertEqual(costs.shape, (4,))
        self.assertEqual(metrics["shield_intervention"], 0)

    def test_step_uses_the_policy_shield_mask(self):
        env = DectH264Env(seed=14, route="final-outbound-oscillatory")
        env.reset()
        env._route_cache_t = env.t
        env._route_cache_values = (300.0, 0.7)
        mask = env.shielded_action_mask(
            margin_db=11.5,
            maximum_predicted_loss=0.0015,
            maximum_predicted_latency_ms=470.0,
            snr_guard_db=1.0,
        )
        boosted = [index for index in np.flatnonzero(mask) if index % 2 == 1]
        self.assertTrue(boosted)
        _, _, _, _, metrics = env.step_shielded(
            boosted[0], margin_db=11.5, action_mask=mask
        )
        self.assertEqual(metrics["shield_action_index"], boosted[0])
        self.assertEqual(metrics["shield_intervention"], 0)

    def test_budgeted_plan_and_transition(self):
        config = load_config()
        settings = config["budgeted_dmprl"]
        env = BudgetedDectH264Env(seed=16, route="final-burst-motion")
        observation = env.budgeted_observation(env.reset())
        mask, bias, forecasts = env.dynamic_plan(settings)
        self.assertEqual(observation.shape, (BUDGETED_OBSERVATION_DIM,))
        self.assertEqual(mask.shape, (len(BUDGETED_ACTIONS),))
        self.assertEqual(bias.shape, (len(BUDGETED_ACTIONS),))
        self.assertTrue(mask.any())
        action = int(np.argmax(forecasts["planner_score"]))
        next_observation, reward, costs, _, metrics = env.step_budgeted(
            action, settings, mask
        )
        self.assertEqual(next_observation.shape, (BUDGETED_OBSERVATION_DIM,))
        self.assertEqual(costs.shape, (4,))
        self.assertTrue(math.isfinite(reward))
        self.assertIn("remaining_loss_budget", metrics)

    def test_force_idr_action_recovers_decoder(self):
        settings = load_config()["budgeted_dmprl"]
        env = BudgetedDectH264Env(seed=17, route="static-near")
        env.reset()
        env.decoder_synchronized = False
        mask, _, _ = env.dynamic_plan(settings)
        admitted = np.flatnonzero(mask)
        self.assertTrue(all(BUDGETED_ACTIONS[i].force_idr for i in admitted))

    def test_aggregation_respects_mcs_payload_limit(self):
        for action in BUDGETED_ACTIONS:
            profile = action.effective_profile()
            unit_bytes = (
                DectH264Env.h4dx_header_bytes
                + profile.aggregation * DectH264Env.record_bytes
            )
            self.assertLessEqual(unit_bytes, DectH264Env._payload_limit(action.mcs))

    def test_capability_masks_are_nested_and_nonempty(self):
        masks = [capability_action_mask(level) for level in CAPABILITY_LEVELS]
        self.assertTrue(all(mask.any() for mask in masks))
        for narrower, wider in zip(masks, masks[1:]):
            self.assertTrue(np.all(~narrower | wider))
            self.assertGreater(wider.sum(), narrower.sum())

    def test_long_stress_routes_are_bounded(self):
        for route in LONG_STRESS_ROUTES:
            env = DectH264Env(seed=23, horizon=1800, route=route)
            for t in (0, 89, 360, 899, 1799):
                distance, complexity = env._route_values(t)
                self.assertGreaterEqual(distance, 5.0)
                self.assertLessEqual(distance, 1000.0)
                self.assertGreaterEqual(complexity, 0.0)
                self.assertLessEqual(complexity, 1.0)

    def test_stress_events_are_trace_defined(self):
        shadowing = DectH264Env(seed=1, horizon=1800, route="stress-shadowing-outages")
        self.assertEqual(shadowing._path_loss_offset_db(240), 8.0)
        self.assertEqual(shadowing._path_loss_offset_db(260), 0.0)
        uart = DectH264Env(seed=1, horizon=1800, route="stress-uart-congestion")
        self.assertLess(uart._effective_uart_baud(60), uart.uart_baud)
        recovery = DectH264Env(seed=1, horizon=1800, route="stress-decoder-recovery")
        self.assertTrue(recovery._forced_radio_outage(88))
        self.assertFalse(recovery._forced_radio_outage(91))


if __name__ == "__main__":
    unittest.main()
