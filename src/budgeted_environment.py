"""Budget-aware dynamic model-predictive control environment.

This module leaves the earlier shielded controller intact and adds the action
and observation spaces used by the stronger controller.  The planner operates
on the same calibrated event model as the environment; it never observes the
random realization used by the subsequent transition.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from environment import DectH264Env, MCS_TABLE, POWER_LEVELS_DBM, VideoProfile


BUDGETED_VIDEO_PROFILES: tuple[VideoProfile, ...] = (
    VideoProfile("B00", 80, 6, 3, 7, "fresh_idr"),
    VideoProfile("B01", 80, 8, 3, 10, "fresh_idr"),
    VideoProfile("B02", 100, 8, 3, 7, "fresh_idr"),
    VideoProfile("B03", 100, 10, 3, 10, "fresh_idr"),
    VideoProfile("B04", 120, 8, 3, 7, "fresh_idr"),
    VideoProfile("B05", 120, 10, 3, 10, "fresh_idr"),
    VideoProfile("B06", 140, 8, 3, 7, "fresh_idr"),
    VideoProfile("B07", 140, 8, 6, 10, "fresh_idr"),
    VideoProfile("B08", 140, 10, 3, 10, "fresh_idr"),
    VideoProfile("B09", 140, 10, 6, 10, "fresh_idr"),
    VideoProfile("B10", 160, 8, 6, 7, "fresh_idr"),
    VideoProfile("B11", 160, 8, 9, 10, "fresh_idr"),
    VideoProfile("B12", 160, 10, 3, 10, "fresh_idr"),
    VideoProfile("B13", 160, 10, 6, 10, "fresh_idr"),
    VideoProfile("B14", 160, 10, 9, 10, "fresh_idr"),
    VideoProfile("B15", 180, 8, 6, 7, "fresh_idr"),
    VideoProfile("B16", 180, 8, 9, 10, "fresh_idr"),
    VideoProfile("B17", 180, 10, 3, 10, "fresh_idr"),
    VideoProfile("B18", 180, 10, 6, 10, "fresh_idr"),
    VideoProfile("B19", 180, 10, 9, 10, "fresh_idr"),
    VideoProfile("B20", 200, 8, 9, 7, "fresh_idr"),
    VideoProfile("B21", 200, 8, 15, 10, "fresh_idr"),
    VideoProfile("B22", 200, 10, 6, 10, "fresh_idr"),
    VideoProfile("B23", 200, 10, 9, 10, "fresh_idr"),
    VideoProfile("B24", 220, 8, 9, 7, "fresh_idr"),
    VideoProfile("B25", 220, 8, 15, 10, "fresh_idr"),
    VideoProfile("B26", 220, 10, 9, 10, "fresh_idr"),
    VideoProfile("B27", 240, 8, 15, 10, "fresh_idr"),
)

BUDGETED_QARC_BITRATES_KBPS: tuple[int, ...] = (80, 100, 120, 140, 160, 180, 210, 240)
BUDGETED_OBSERVATION_DIM = 29


@dataclass(frozen=True)
class BudgetedAction:
    profile_index: int
    mcs: int
    power_offset: int
    force_idr: bool = False

    @property
    def profile(self) -> VideoProfile:
        return BUDGETED_VIDEO_PROFILES[self.profile_index]

    def effective_profile(self) -> VideoProfile:
        """Adapt H4DX aggregation to the payload ceiling of the selected MCS."""
        base = self.profile
        maximum_records = max(
            1,
            (DectH264Env._payload_limit(self.mcs) - DectH264Env.h4dx_header_bytes)
            // DectH264Env.record_bytes,
        )
        aggregation = min(base.aggregation, maximum_records)
        if aggregation == base.aggregation:
            return base
        return VideoProfile(
            base.name,
            base.bitrate_kbps,
            base.fps,
            base.gop,
            aggregation,
            base.drop_mode,
        )

    @property
    def name(self) -> str:
        suffix = "-IDR" if self.force_idr else ""
        return f"{self.profile.name}-M{self.mcs}-P{self.power_offset}{suffix}"


def _make_actions() -> tuple[BudgetedAction, ...]:
    actions: list[BudgetedAction] = []
    for profile_index, profile in enumerate(BUDGETED_VIDEO_PROFILES):
        for offset in (0, 1):
            actions.append(BudgetedAction(profile_index, 4, offset))
        if profile.bitrate_kbps <= 180 and (profile.fps <= 8 or profile.gop <= 6):
            for offset in (0, 1):
                actions.append(BudgetedAction(profile_index, 3, offset))
        if profile.bitrate_kbps <= 160 and (profile.fps <= 8 or profile.gop <= 6):
            for offset in (0, 1):
                actions.append(BudgetedAction(profile_index, 2, offset))
        if profile.bitrate_kbps <= 140 and profile.fps <= 8:
            for offset in (0, 1):
                actions.append(BudgetedAction(profile_index, 1, offset))
        if profile.bitrate_kbps <= 100 and profile.fps <= 8:
            for offset in (0, 1):
                actions.append(BudgetedAction(profile_index, 0, offset))
    # Explicit resynchronization actions are limited to conservative profiles.
    for profile_index in (1, 2, 4):
        for mcs in (3, 4):
            for offset in (0, 1):
                actions.append(BudgetedAction(profile_index, mcs, offset, True))
    return tuple(actions)


BUDGETED_ACTIONS = _make_actions()
CAPABILITY_LEVELS: tuple[str, ...] = (
    "rate_fps",
    "rate_fps_gop",
    "rate_fps_gop_radio",
    "rate_fps_gop_radio_power",
    "full",
)


def capability_action_mask(level: str) -> np.ndarray:
    """Return the nested action subset used by the capability study."""
    if level not in CAPABILITY_LEVELS:
        raise ValueError(f"unknown capability level: {level}")
    mask = np.ones(len(BUDGETED_ACTIONS), dtype=bool)
    for index, action in enumerate(BUDGETED_ACTIONS):
        profile = action.profile
        if level == "rate_fps":
            mask[index] = (
                not action.force_idr
                and action.mcs == 4
                and action.power_offset == 0
                and profile.gop == 3
                and profile.aggregation == 10
            )
        elif level == "rate_fps_gop":
            mask[index] = (
                not action.force_idr
                and action.mcs == 4
                and action.power_offset == 0
                and profile.aggregation == 10
            )
        elif level == "rate_fps_gop_radio":
            mask[index] = not action.force_idr and action.power_offset == 0
        elif level == "rate_fps_gop_radio_power":
            mask[index] = not action.force_idr
    return mask


class BudgetedDectH264Env(DectH264Env):
    """Event model augmented with episode-level constraint accounting."""

    def __init__(
        self,
        seed: int,
        horizon: int = 180,
        route: str = "train",
        budgets: dict[str, float] | None = None,
    ) -> None:
        self.budgets = budgets or {
            "decoded_frame_loss": 0.005,
            "mean_latency_ms": 459.0,
            "queue_overload": 0.002,
            "continuity_gaps": 1.0,
        }
        super().__init__(seed, horizon=horizon, route=route)

    def reset(self, seed: int | None = None, route: str | None = None) -> np.ndarray:
        base = super().reset(seed=seed, route=route)
        self.cumulative_loss = 0.0
        self.cumulative_latency_ms = 0.0
        self.cumulative_queue = 0.0
        self.cumulative_gaps = 0.0
        self.cumulative_rf_energy_mj = 0.0
        self.cumulative_delivered_mbit = 0.0
        self.previous_budgeted_action = 0
        return base

    def minimum_power_index_for_mcs(
        self, distance_m: float, mcs: int, margin_db: float
    ) -> int:
        required_snr = MCS_TABLE[mcs].snr_threshold_db + margin_db
        for index, power_dbm in enumerate(POWER_LEVELS_DBM):
            effective_snr = self._mean_snr_db(distance_m, power_dbm)
            effective_snr -= self._path_loss_offset_db(self.t)
            if effective_snr >= required_snr:
                return index
        return len(POWER_LEVELS_DBM) - 1

    def resolve_budgeted_action(
        self, action_index: int, margin_db: float
    ) -> tuple[BudgetedAction, tuple[int, int, int]]:
        selected = BUDGETED_ACTIONS[action_index]
        distance_m, _ = self._route_values(self.t)
        base_power = self.minimum_power_index_for_mcs(distance_m, selected.mcs, margin_db)
        power_index = min(base_power + selected.power_offset, len(POWER_LEVELS_DBM) - 1)
        return selected, (selected.profile_index, selected.mcs, power_index)

    def _remaining_budget_features(self) -> np.ndarray:
        remaining_steps = max(self.horizon - self.t, 1)
        time_fraction = remaining_steps / max(self.horizon, 1)
        totals = np.asarray(
            [
                self.budgets["decoded_frame_loss"] * self.horizon,
                self.budgets["mean_latency_ms"] * self.horizon,
                self.budgets["queue_overload"] * self.horizon,
                self.budgets["continuity_gaps"],
            ],
            dtype=np.float64,
        )
        used = np.asarray(
            [
                self.cumulative_loss,
                self.cumulative_latency_ms,
                self.cumulative_queue,
                self.cumulative_gaps,
            ],
            dtype=np.float64,
        )
        # A value of one means that the remaining budget is exactly
        # proportional to the remaining episode duration.
        relative = ((totals - used) / np.maximum(totals, 1e-9)) / time_fraction
        return np.concatenate((np.clip(relative, -3.0, 3.0), [time_fraction])).astype(
            np.float32
        )

    def budgeted_observation(self, base: np.ndarray | None = None) -> np.ndarray:
        return np.concatenate((self.shielded_observation(base), self._remaining_budget_features()))

    def _predict_action(
        self,
        action_index: int,
        settings: dict[str, Any],
    ) -> dict[str, float]:
        selected, (_, mcs, power_index) = self.resolve_budgeted_action(
            action_index, settings["base_margin_db"]
        )
        profile = selected.effective_profile()
        distance_m, complexity = self._route_values(self.t)
        bitrate_bps, encoded_fps, anchor = self._video_process(profile, complexity)
        mean_frame_bytes = bitrate_bps / (8.0 * encoded_fps)
        idr_multiplier = 4.0 + 0.5 * complexity
        representative_bytes = mean_frame_bytes * (idr_multiplier if selected.force_idr else 1.15)
        representative_bytes = max(100, int(round(representative_bytes)))
        units, fragments = self._fragment_count(
            representative_bytes, profile.aggregation, self._payload_limit(mcs)
        )
        frames = max(1.0, encoded_fps)
        radio_load = fragments * self.request_interval_s * frames
        effective_uart_baud = self._effective_uart_baud(self.t)
        uart_load = bitrate_bps * 10.0 / (8.0 * effective_uart_baud)
        nominal_ready = (
            self.absolute_time_s
            + self.capture_encode_s
            + 0.5 / frames
            + 0.006 * complexity
        )
        radio_backlog = max(0.0, self.radio_ready_s - nominal_ready)
        uart_backlog = max(0.0, self.uart_ready_s - nominal_ready)
        horizon_s = settings["planner_horizon_s"]
        projected_radio = max(0.0, radio_backlog + horizon_s * (radio_load - 1.0))
        projected_uart = max(0.0, uart_backlog + horizon_s * (uart_load - 1.0))
        radio_capacity = min(
            self.h4dx_queue_units * self.request_interval_s,
            self.h264d_queue_records
            * self.request_interval_s
            / max(profile.aggregation, 1),
        )
        uart_capacity = self.uart_queue_bytes * 10.0 / effective_uart_baud
        queue_pressure = max(
            projected_radio / max(radio_capacity, 1e-9),
            projected_uart / max(uart_capacity, 1e-9),
        )
        latency_ms = 1000.0 * (
            self.capture_encode_s
            + 0.5 / frames
            + 0.006 * complexity
            + max(radio_backlog, uart_backlog)
            + fragments * self.request_interval_s
            + representative_bytes * 10.0 / effective_uart_baud
            + self.decode_display_s
        )
        mean_snr = self._mean_snr_db(distance_m, POWER_LEVELS_DBM[power_index])
        mean_snr -= self._path_loss_offset_db(self.t)
        bler = self._bler(mean_snr - settings["prediction_snr_guard_db"], mcs)
        frame_failure = 1.0 - (1.0 - bler) ** fragments
        dependency = 1.0 + 0.12 * max(profile.gop - 1, 0)
        loss = min(1.0, frame_failure * dependency)
        if not self.decoder_synchronized:
            if selected.force_idr:
                loss = min(1.0, frame_failure + 1.0 / frames)
            else:
                loss = max(loss, min(1.0, profile.gop / frames))
        anchor_bitrate = (1.0 - complexity) * 165_500.0 + complexity * 261_500.0
        anchor_fps = 8.2 - 0.1 * complexity
        ratio = (bitrate_bps / frames) / (anchor_bitrate / anchor_fps)
        psnr = anchor + 5.5 * math.log10(max(ratio, 0.05)) + 0.22 * math.log2(
            profile.gop / 3.0
        )
        delivered_mbit = bitrate_bps * max(1.0 - loss, 1e-4) / 1_000_000.0
        energy_mj = 10.0 ** (POWER_LEVELS_DBM[power_index] / 10.0) * (
            fragments * frames * self.request_interval_s
        )
        energy_per_mbit = energy_mj / max(delivered_mbit, 1e-6)
        predicted_gap = float((not self.decoder_synchronized) and not selected.force_idr)
        if loss > 0.04:
            predicted_gap = max(predicted_gap, min(1.0, loss * profile.gop))
        return {
            "loss": loss,
            "latency_ms": latency_ms,
            "queue": max(0.0, queue_pressure - 1.0),
            "queue_pressure": queue_pressure,
            "gaps": predicted_gap,
            "psnr_y_db": psnr,
            "decoded_fps": frames * (1.0 - loss),
            "energy_per_mbit_mj": energy_per_mbit,
            "power_dbm": float(POWER_LEVELS_DBM[power_index]),
        }

    @staticmethod
    def _planner_utility(
        forecasts: dict[str, np.ndarray], settings: dict[str, Any]
    ) -> np.ndarray:
        weights = settings["planner_weights"]
        quality = np.clip((forecasts["psnr_y_db"] - 25.0) / 15.0, 0.0, 1.2)
        fps = np.clip(forecasts["decoded_fps"] / 8.2, 0.0, 1.1)
        freshness = np.exp(-np.minimum(forecasts["latency_ms"], 2000.0) / 600.0)
        energy = np.minimum(
            np.log10(1.0 + forecasts["energy_per_mbit_mj"]) / 2.0, 1.5
        )
        return (
            weights["quality"] * quality
            + weights["frame_rate"] * fps
            + weights["freshness"] * freshness
            - weights["energy"] * energy
            - weights["loss"] * forecasts["loss"]
            - weights["queue"] * forecasts["queue"]
            - weights["continuity"] * forecasts["gaps"]
        )

    def dynamic_plan(
        self, settings: dict[str, Any], planner_weight: float | None = None
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Return a physical mask and budget-aware receding-horizon logit bias.

        For each first action, the second stage repeats the best admissible
        recovery action for the rest of the short horizon.  Constraint costs
        are checked against the budget that remains at the current step.
        """
        predicted = [self._predict_action(i, settings) for i in range(len(BUDGETED_ACTIONS))]
        keys = predicted[0].keys()
        forecasts = {key: np.asarray([row[key] for row in predicted]) for key in keys}
        physical = (
            (forecasts["loss"] <= settings["hard_maximum_loss"])
            & (forecasts["latency_ms"] <= settings["hard_maximum_latency_ms"])
            & (forecasts["queue_pressure"] <= settings["hard_maximum_queue_pressure"])
        )
        physical &= capability_action_mask(settings.get("capability_level", "full"))
        # Remove duplicate boosted actions when both offsets reach maximum power.
        resolved = [self.resolve_budgeted_action(i, settings["base_margin_db"])[1] for i in range(len(BUDGETED_ACTIONS))]
        seen: set[tuple[int, int, int, bool]] = set()
        for i, (action, (_, mcs, power_index)) in enumerate(zip(BUDGETED_ACTIONS, resolved)):
            signature = (action.profile_index, mcs, power_index, action.force_idr)
            if signature in seen:
                physical[i] = False
            seen.add(signature)
        if not self.decoder_synchronized:
            force_idr = np.asarray([action.force_idr for action in BUDGETED_ACTIONS])
            if np.any(physical & force_idr):
                physical &= force_idr
        if not np.any(physical):
            eligible = np.flatnonzero(
                capability_action_mask(settings.get("capability_level", "full"))
            )
            fallback_cost = (
                20.0 * forecasts["loss"][eligible]
                + forecasts["latency_ms"][eligible] / 600.0
                + 2.0 * forecasts["queue_pressure"][eligible]
            )
            fallback = int(eligible[np.argmin(fallback_cost)])
            physical[fallback] = True

        utility = self._planner_utility(forecasts, settings)
        horizon = max(2, int(settings["planner_horizon_s"]))
        gamma = float(settings["planner_discount"])
        tail_factor = sum(gamma**k for k in range(1, horizon))
        actions = BUDGETED_ACTIONS
        profile_rate = np.asarray([a.profile.bitrate_kbps for a in actions], dtype=float)
        profile_fps = np.asarray([a.profile.fps for a in actions], dtype=float)
        profile_gop = np.asarray([a.profile.gop for a in actions], dtype=float)
        action_mcs = np.asarray([a.mcs for a in actions], dtype=float)
        action_power = forecasts["power_dbm"]
        transition = (
            np.abs(profile_rate[:, None] - profile_rate[None, :]) / 160.0
            + np.abs(profile_fps[:, None] - profile_fps[None, :]) / 4.0
            + np.abs(profile_gop[:, None] - profile_gop[None, :]) / 12.0
            + np.abs(action_mcs[:, None] - action_mcs[None, :])
            + np.abs(action_power[:, None] - action_power[None, :]) / 13.0
        )

        remaining_steps = max(self.horizon - self.t, 1)
        total_budget = np.asarray(
            [
                self.budgets["decoded_frame_loss"] * self.horizon,
                self.budgets["mean_latency_ms"] * self.horizon,
                self.budgets["queue_overload"] * self.horizon,
                self.budgets["continuity_gaps"],
            ]
        )
        used = np.asarray(
            [self.cumulative_loss, self.cumulative_latency_ms, self.cumulative_queue, self.cumulative_gaps]
        )
        remaining = total_budget - used
        average_allowance = remaining / remaining_steps
        budget_safe = (
            (
                forecasts["loss"]
                <= min(
                    settings["hard_maximum_loss"],
                    max(1e-4, settings["loss_budget_fraction"] * average_allowance[0]),
                )
            )
            & (
                forecasts["latency_ms"]
                <= min(
                    settings["hard_maximum_latency_ms"],
                    average_allowance[1] + settings["latency_budget_slack_ms"],
                )
            )
            & (
                forecasts["queue"]
                <= max(1e-4, settings["queue_budget_fraction"] * average_allowance[2])
            )
            & (forecasts["gaps"] <= max(0.0, average_allowance[3]))
        )
        if np.any(physical & budget_safe):
            physical &= budget_safe
        local_budget = np.maximum(remaining, 0.0) * min(horizon, remaining_steps) / remaining_steps
        costs = np.column_stack(
            (forecasts["loss"], forecasts["latency_ms"], forecasts["queue"], forecasts["gaps"])
        )
        planned = costs[:, None, :] + (horizon - 1) * costs[None, :, :]
        normalized_excess = np.maximum(
            planned / np.maximum(local_budget[None, None, :], np.asarray([1e-4, 1.0, 1e-4, 0.05])) - 1.0,
            0.0,
        )
        budget_penalty = np.sum(
            normalized_excess * np.asarray(settings["budget_penalty_weights"])[None, None, :],
            axis=2,
        )
        pair_score = (
            utility[:, None]
            + tail_factor * utility[None, :]
            - settings["transition_weight"] * transition
            - budget_penalty
        )
        pair_score[:, ~physical] = -1e12
        best_tail = np.argmax(pair_score, axis=1)
        scores = pair_score[np.arange(len(actions)), best_tail]
        scores[~physical] = -1e12

        # During guided learning, retain only the strongest receding-horizon
        # candidates.  The no-planner ablation passes a zero planner weight and
        # therefore keeps the complete physically admissible set.
        if (planner_weight is None or planner_weight > 0.0) and physical.sum() > settings["candidate_top_k"]:
            ranked = np.flatnonzero(physical)[
                np.argsort(scores[physical])[-settings["candidate_top_k"] :]
            ]
            candidate_mask = np.zeros_like(physical)
            candidate_mask[ranked] = True
            physical = candidate_mask

        finite = scores[physical]
        standardized = np.zeros_like(scores)
        if len(finite) > 1:
            standardized[physical] = (finite - finite.mean()) / (finite.std() + 1e-6)
        weight = settings["planner_logit_weight"] if planner_weight is None else planner_weight
        bias = np.clip(weight * standardized, -settings["maximum_logit_bias"], settings["maximum_logit_bias"])
        forecasts["planner_score"] = scores
        forecasts["best_tail_action"] = best_tail
        forecasts["remaining_budget"] = remaining
        return physical, bias.astype(np.float32), forecasts

    def structural_action_mask(self, settings: dict[str, Any]) -> np.ndarray:
        """Mask only duplicate encodings and invalid decoder-state actions."""
        mask = capability_action_mask(settings.get("capability_level", "full"))
        seen: set[tuple[int, int, int, bool]] = set()
        for i, action in enumerate(BUDGETED_ACTIONS):
            _, (_, mcs, power_index) = self.resolve_budgeted_action(
                i, settings["base_margin_db"]
            )
            signature = (action.profile_index, mcs, power_index, action.force_idr)
            if signature in seen:
                mask[i] = False
            seen.add(signature)
        if not self.decoder_synchronized:
            recovery = np.asarray([action.force_idr for action in BUDGETED_ACTIONS])
            if np.any(mask & recovery):
                mask &= recovery
        return mask

    def step_budgeted(
        self,
        action_index: int,
        settings: dict[str, Any],
        action_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, np.ndarray, bool, dict[str, Any]]:
        if action_mask is None:
            action_mask, _, _ = self.dynamic_plan(settings)
        action_mask = np.asarray(action_mask, dtype=bool)
        if action_mask.shape != (len(BUDGETED_ACTIONS),):
            raise ValueError("action_mask has an incompatible shape")
        intervention = not bool(action_mask[action_index])
        if intervention:
            action_index = int(np.flatnonzero(action_mask)[0])
        selected, action = self.resolve_budgeted_action(
            action_index, settings["base_margin_db"]
        )
        if selected.force_idr:
            self.frames_since_idr = 0
        effective_profile = selected.effective_profile()
        base, _, costs, done, metrics = self._step_profile(
            effective_profile, action, source="budgeted_dmprl"
        )
        self.cumulative_loss += float(metrics["frame_loss_rate"])
        self.cumulative_latency_ms += float(metrics["mean_latency_ms"])
        self.cumulative_queue += float(metrics["queue_violation_rate"])
        self.cumulative_gaps += float(metrics["gap_count_gt_500ms"])
        self.cumulative_rf_energy_mj += float(metrics["rf_energy_mj"])
        self.cumulative_delivered_mbit += float(metrics["delivered_bitrate_kbps"]) / 1000.0

        weights = settings["reward"]
        quality = float(np.clip((metrics["psnr_y_db"] - 25.0) / 15.0, 0.0, 1.2))
        fps = float(np.clip(metrics["decoded_fps"] / 8.2, 0.0, 1.1))
        freshness = math.exp(-min(metrics["mean_latency_ms"], 2000.0) / 600.0)
        energy = min(
            math.log10(1.0 + metrics["rf_energy_per_delivered_mbit_mj"]) / 2.0,
            1.5,
        )
        reward = (
            weights["quality"] * quality
            + weights["frame_rate"] * fps
            + weights["freshness"] * freshness
            - weights["energy"] * energy
            - weights["loss"] * metrics["frame_loss_rate"]
            - weights["queue"] * metrics["queue_violation_rate"]
            - weights["continuity"] * metrics["gap_count_gt_500ms"]
            - weights["switch"] * metrics["action_switch_count"]
        )
        remaining_features = self._remaining_budget_features()[:4]
        reward -= weights["budget_deficit"] * float(np.maximum(-remaining_features, 0.0).sum())

        metrics.update(
            budgeted_action_index=action_index,
            budgeted_action=selected.name,
            force_idr=int(selected.force_idr),
            planner_intervention=int(intervention),
            remaining_loss_budget=float(remaining_features[0]),
            remaining_latency_budget=float(remaining_features[1]),
            remaining_queue_budget=float(remaining_features[2]),
            remaining_continuity_budget=float(remaining_features[3]),
            reward=float(reward),
        )
        self.previous_budgeted_action = action_index
        return self.budgeted_observation(base), float(reward), costs, done, metrics

    def budgeted_qarc_profile(self, rate_index: int) -> VideoProfile:
        return VideoProfile(
            f"BQ{rate_index}",
            BUDGETED_QARC_BITRATES_KBPS[rate_index],
            10,
            3,
            10,
            "fresh_idr",
        )

    def budgeted_qarc_state(self, history: np.ndarray) -> np.ndarray:
        state = np.roll(history.copy(), -1, axis=1)
        m = self.previous_metrics
        rate = float(m.get("target_bitrate_kbps", BUDGETED_QARC_BITRATES_KBPS[0]))
        nearest = int(np.argmin(np.abs(np.asarray(BUDGETED_QARC_BITRATES_KBPS) - rate)))
        state[0, -1] = nearest / max(len(BUDGETED_QARC_BITRATES_KBPS) - 1, 1)
        state[1, -1] = min(float(m["delivered_bitrate_kbps"]) / 240.0, 1.5)
        state[2, -1] = min(abs(float(m["delay_gradient_ms"])) / 100.0, 1.0)
        state[3, -1] = float(m["loss"])
        fft = np.fft.fft(state[1])
        state[4] = np.real(fft) / max(state.shape[1], 1)
        state[5] = np.imag(fft) / max(state.shape[1], 1)
        _, complexity = self._route_values(min(self.t, self.horizon - 1))
        for i, candidate_rate in enumerate(BUDGETED_QARC_BITRATES_KBPS):
            profile = self.budgeted_qarc_profile(i)
            _, _, anchor = self._video_process(profile, complexity)
            predicted_psnr = anchor + 5.5 * math.log10(max(candidate_rate / 200.0, 0.05))
            state[6, i] = np.clip((predicted_psnr - 25.0) / 15.0, 0.0, 1.0)
        return state.astype(np.float32)

    def step_budgeted_qarc(
        self, rate_index: int, settings: dict[str, Any]
    ) -> tuple[np.ndarray, float, np.ndarray, bool, dict[str, Any]]:
        profile = self.budgeted_qarc_profile(rate_index)
        distance_m, _ = self._route_values(self.t)
        power_index = self.minimum_power_index_for_mcs(
            distance_m, 4, settings["base_margin_db"]
        )
        base, reward, costs, done, metrics = self._step_profile(
            profile, (rate_index, 4, power_index), source="qarc_dect_extended"
        )
        return base, reward, costs, done, metrics
