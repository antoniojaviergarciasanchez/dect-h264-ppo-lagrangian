"""Sequential H.264-over-DECT NR+ environment used by the RL experiments.

The environment extends the standards-parameterized model used in the
free-space power campaign to one-second control intervals. It is a software
model, not a replacement for over-the-air validation. All random processes are
seeded, and the held-out route profiles are deterministic functions of time.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class VideoProfile:
    name: str
    bitrate_kbps: int
    fps: int
    gop: int
    aggregation: int
    drop_mode: str


@dataclass(frozen=True)
class MCSDefinition:
    index: int
    modulation: str
    bits_per_symbol: int
    code_rate: float
    snr_threshold_db: float

    @property
    def spectral_efficiency(self) -> float:
        return self.bits_per_symbol * self.code_rate


VIDEO_PROFILES: tuple[VideoProfile, ...] = (
    VideoProfile("C0", 200, 10, 3, 10, "idr_gated"),
    VideoProfile("C1", 150, 10, 3, 10, "idr_gated"),
    VideoProfile("C2", 300, 10, 3, 10, "idr_gated"),
    VideoProfile("C3", 200, 6, 3, 10, "idr_gated"),
    VideoProfile("C4", 200, 8, 3, 10, "idr_gated"),
    VideoProfile("C5", 200, 10, 6, 10, "idr_gated"),
    VideoProfile("C6", 200, 10, 10, 10, "idr_gated"),
    VideoProfile("C7", 200, 10, 3, 4, "idr_gated"),
    VideoProfile("C8", 200, 10, 3, 6, "idr_gated"),
    VideoProfile("C9", 200, 10, 3, 10, "retain"),
    VideoProfile("C10", 200, 10, 3, 10, "drop_old"),
    VideoProfile("C11", 300, 10, 10, 4, "drop_old"),
    VideoProfile("C12", 120, 10, 3, 10, "idr_gated"),
)

# Pareto-oriented profiles used by the shielded controller.  Aggregation ten
# is retained because an H4DX unit containing ten 64-byte H264D records and its
# header fits below the 700-byte MCS-4 application limit.  The ``fresh_idr``
# mode combines freshness dropping with mandatory decoder-state gating.
SHIELDED_VIDEO_PROFILES: tuple[VideoProfile, ...] = (
    VideoProfile("S0", 100, 10, 3, 10, "fresh_idr"),
    VideoProfile("S1", 120, 10, 3, 10, "fresh_idr"),
    VideoProfile("S2", 130, 10, 3, 10, "fresh_idr"),
    VideoProfile("S3", 130, 10, 6, 10, "fresh_idr"),
    VideoProfile("S4", 140, 10, 3, 10, "fresh_idr"),
    VideoProfile("S5", 140, 10, 6, 10, "fresh_idr"),
    VideoProfile("S6", 140, 10, 9, 10, "fresh_idr"),
    VideoProfile("S7", 150, 10, 3, 10, "fresh_idr"),
    VideoProfile("S8", 150, 10, 6, 10, "fresh_idr"),
    VideoProfile("S9", 150, 10, 9, 10, "fresh_idr"),
    VideoProfile("S10", 160, 10, 3, 10, "fresh_idr"),
    VideoProfile("S11", 160, 10, 6, 10, "fresh_idr"),
    VideoProfile("S12", 160, 10, 9, 10, "fresh_idr"),
    VideoProfile("S13", 180, 10, 9, 10, "fresh_idr"),
)

SHIELDED_QARC_BITRATES_KBPS: tuple[int, ...] = (100, 120, 130, 140, 150, 160, 180)
SHIELDED_POWER_OFFSETS: tuple[int, ...] = (0, 1)

QARC_BITRATES_KBPS: tuple[int, ...] = (120, 150, 200, 250, 300)
POWER_LEVELS_DBM: tuple[int, ...] = (0, 4, 7, 10, 13, 16, 19, 21, 23)
MCS_TABLE: dict[int, MCSDefinition] = {
    0: MCSDefinition(0, "BPSK", 1, 1 / 2, -2.5),
    1: MCSDefinition(1, "QPSK", 2, 1 / 2, 0.5),
    2: MCSDefinition(2, "QPSK", 2, 3 / 4, 3.5),
    3: MCSDefinition(3, "16-QAM", 4, 1 / 2, 6.5),
    4: MCSDefinition(4, "16-QAM", 4, 3 / 4, 9.5),
}

OBSERVATION_DIM = 19
SHIELDED_OBSERVATION_DIM = 24
N_COSTS = 4
COST_NAMES = ("loss", "latency", "queue", "continuity")


def free_space_path_loss_db(frequency_mhz: float, distance_m: float) -> float:
    return 32.4 + 20.0 * math.log10(frequency_mhz) + 20.0 * math.log10(distance_m / 1000.0)


def _lognormal(rng: np.random.Generator, mean: float, cv: float) -> float:
    sigma2 = math.log(1.0 + cv * cv)
    return float(rng.lognormal(math.log(max(mean, 1e-9)) - sigma2 / 2.0, math.sqrt(sigma2)))


class DectH264Env:
    """Stateful event model with a one-second cross-layer control interval."""

    frequency_mhz = 1893.888
    bandwidth_hz = 1.728e6
    noise_figure_db = 7.0
    request_interval_s = 0.0021
    record_bytes = 64
    record_payload_bytes = 54
    h4dx_header_bytes = 8
    max_application_unit_bytes = 700
    uart_baud = 921_600
    h264d_queue_records = 2_048
    h4dx_queue_units = 128
    uart_queue_bytes = 16_384
    capture_encode_s = 0.280
    decode_display_s = 0.080
    freshness_deadline_s = 0.750
    continuity_gap_s = 0.500
    bler_slope_db = 1.35
    residual_bler = 1e-6
    shadowing_correlation = 0.88
    shadowing_sigma_db = 2.0
    fast_snr_sigma_db = 0.9

    def __init__(
        self,
        seed: int,
        horizon: int = 180,
        route: str = "train",
        reward_energy_weight: float = 0.10,
    ) -> None:
        self.seed = seed
        self.horizon = horizon
        self.route = route
        self.reward_energy_weight = reward_energy_weight
        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed, route=route)

    @property
    def action_sizes(self) -> tuple[int, int, int]:
        return len(VIDEO_PROFILES), len(MCS_TABLE), len(POWER_LEVELS_DBM)

    @property
    def rl_action_sizes(self) -> tuple[int, int]:
        """Action heads retained after the MCS feasibility screening.

        MCS 4 is fixed for adaptive operation because the free-space campaign
        showed that MCS 0--3 violate dynamic end-to-end criteria through their
        smaller application payload ceilings even at ample link margin.
        """
        return len(VIDEO_PROFILES), len(POWER_LEVELS_DBM)

    @staticmethod
    def qarc_profile(rate_index: int) -> VideoProfile:
        return VideoProfile(
            f"Q{rate_index}", QARC_BITRATES_KBPS[rate_index], 10, 3, 10, "idr_gated"
        )

    def reset(self, seed: int | None = None, route: str | None = None) -> np.ndarray:
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)
        if route is not None:
            self.route = route
        self._route_cache_t = None
        self._route_cache_values = None
        self.t = 0
        self.absolute_time_s = 0.0
        self.radio_ready_s = 0.0
        self.uart_ready_s = 0.0
        self.decoder_synchronized = True
        self.decoder_unsynchronized_since_s: float | None = None
        self.last_decoded_s: float | None = None
        self.frames_since_idr = 0
        self.shadowing_db = 0.0
        self.previous_action = (0, 4, 4)  # C0, MCS 4, 13 dBm.
        self.previous_metrics = {
            "loss": 0.0,
            "latency_ms": 480.0,
            "psnr_y_db": 35.0,
            "decoded_fps": 8.1,
            "generated_bitrate_kbps": 200.0,
            "delivered_bitrate_kbps": 200.0,
            "queue_pressure": 0.0,
            "energy_per_mbit_mj": 0.0,
            "gap": 0.0,
            "delay_gradient_ms": 0.0,
            "h264d_pressure": 0.0,
            "h4dx_pressure": 0.0,
            "uart_pressure": 0.0,
            "last_frame_bytes": 0.0,
            "mean_snr_db": 20.0,
            "target_bitrate_kbps": 200.0,
        }
        self._train_distance = float(self.rng.uniform(20.0, 900.0))
        self._train_target_distance = self._train_distance
        self._train_complexity = float(self.rng.uniform(0.15, 0.85))
        self._train_target_complexity = self._train_complexity
        self._last_route_values = self._route_values(0)
        return self._observation(*self._last_route_values, mean_snr_db=20.0)

    def _route_values(self, t: int) -> tuple[float, float]:
        if getattr(self, "_route_cache_t", None) == t:
            return self._route_cache_values
        x = t / max(self.horizon - 1, 1)
        if self.route == "static-near":
            values = (100.0, 0.10)
            self._route_cache_t, self._route_cache_values = t, values
            return values
        if self.route == "static-far":
            values = (1000.0, 0.12)
            self._route_cache_t, self._route_cache_values = t, values
            return values
        if self.route == "outbound-dynamic":
            values = (50.0 + 950.0 * x, min(1.0, 0.55 + 0.35 * x + 0.08 * math.sin(8 * math.pi * x)))
            self._route_cache_t, self._route_cache_values = t, values
            return values
        if self.route == "roundtrip-dynamic":
            distance = 100.0 + 900.0 * (1.0 - abs(2.0 * x - 1.0))
            complexity = 0.58 + 0.32 * (0.5 + 0.5 * math.sin(6 * math.pi * x + 0.4))
            values = (distance, min(1.0, complexity))
            self._route_cache_t, self._route_cache_values = t, values
            return values
        if self.route == "step-stress":
            segment = min(5, int(6 * x))
            distances = (50.0, 500.0, 1000.0, 250.0, 750.0, 1000.0)
            complexities = (0.25, 0.75, 0.95, 0.55, 0.90, 0.70)
            values = (distances[segment], complexities[segment])
            self._route_cache_t, self._route_cache_values = t, values
            return values
        if self.route == "final-outbound-oscillatory":
            distance = 60.0 + 910.0 * x + 35.0 * math.sin(10.0 * math.pi * x)
            complexity = 0.45 + 0.42 * x + 0.10 * math.sin(12.0 * math.pi * x + 0.3)
            values = (float(np.clip(distance, 5.0, 1000.0)), float(np.clip(complexity, 0.0, 1.0)))
            self._route_cache_t, self._route_cache_values = t, values
            return values
        if self.route == "final-multi-leg":
            distance = 100.0 + 850.0 * abs(math.sin(1.5 * math.pi * x))
            complexity = 0.52 + 0.34 * (0.5 + 0.5 * math.sin(8.0 * math.pi * x + 0.8))
            values = (distance, float(np.clip(complexity, 0.0, 1.0)))
            self._route_cache_t, self._route_cache_values = t, values
            return values
        if self.route == "final-burst-motion":
            distance = 280.0 + 540.0 * x + 130.0 * math.sin(4.0 * math.pi * x)
            burst = 0.35 if (0.20 <= x <= 0.35 or 0.62 <= x <= 0.82) else 0.0
            complexity = 0.38 + burst + 0.12 * math.sin(14.0 * math.pi * x)
            values = (float(np.clip(distance, 5.0, 1000.0)), float(np.clip(complexity, 0.0, 1.0)))
            self._route_cache_t, self._route_cache_values = t, values
            return values
        if self.route == "holdout-asymmetric-climb":
            distance = 45.0 + 930.0 * x**1.35 + 22.0 * math.sin(14.0 * math.pi * x)
            complexity = 0.30 + 0.42 * x + 0.13 * math.sin(9.0 * math.pi * x + 0.6)
            values = (
                float(np.clip(distance, 5.0, 1000.0)),
                float(np.clip(complexity, 0.0, 1.0)),
            )
            self._route_cache_t, self._route_cache_values = t, values
            return values
        if self.route == "holdout-offset-orbit":
            distance = 525.0 + 405.0 * math.sin(2.0 * math.pi * x + 0.55)
            complexity = 0.53 + 0.27 * math.sin(10.0 * math.pi * x + 1.1)
            complexity += 0.16 if 0.44 <= x <= 0.58 else 0.0
            values = (
                float(np.clip(distance, 5.0, 1000.0)),
                float(np.clip(complexity, 0.0, 1.0)),
            )
            self._route_cache_t, self._route_cache_values = t, values
            return values
        if self.route == "holdout-return-bursts":
            distance = 85.0 + 890.0 * (1.0 - abs(2.0 * x - 1.0))
            burst = 0.42 if (0.12 <= x <= 0.25 or 0.55 <= x <= 0.66 or 0.86 <= x <= 0.94) else 0.0
            complexity = 0.31 + burst + 0.10 * math.cos(16.0 * math.pi * x + 0.2)
            values = (
                float(np.clip(distance, 5.0, 1000.0)),
                float(np.clip(complexity, 0.0, 1.0)),
            )
            self._route_cache_t, self._route_cache_values = t, values
            return values

        if self.route == "stress-range-sweep":
            phase = (t % 600) / 600.0
            triangle = 1.0 - abs(2.0 * phase - 1.0)
            distance = 50.0 + 950.0 * triangle
            complexity = 0.48 + 0.18 * math.sin(2.0 * math.pi * t / 135.0 + 0.4)
            values = (distance, float(np.clip(complexity, 0.0, 1.0)))
            self._route_cache_t, self._route_cache_values = t, values
            return values
        if self.route == "stress-shadowing-outages":
            distance = 610.0 + 260.0 * math.sin(2.0 * math.pi * t / 420.0 + 0.7)
            complexity = 0.52 + 0.16 * math.sin(2.0 * math.pi * t / 95.0)
            values = (
                float(np.clip(distance, 100.0, 950.0)),
                float(np.clip(complexity, 0.0, 1.0)),
            )
            self._route_cache_t, self._route_cache_values = t, values
            return values
        if self.route == "stress-complexity-bursts":
            distance = 420.0 + 210.0 * math.sin(2.0 * math.pi * t / 510.0)
            burst_phase = t % 180
            burst = 0.58 if 60 <= burst_phase < 95 else 0.0
            complexity = 0.25 + burst + 0.09 * math.sin(2.0 * math.pi * t / 37.0)
            values = (
                float(np.clip(distance, 100.0, 750.0)),
                float(np.clip(complexity, 0.0, 1.0)),
            )
            self._route_cache_t, self._route_cache_values = t, values
            return values
        if self.route == "stress-decoder-recovery":
            distance = 565.0 + 270.0 * math.sin(2.0 * math.pi * t / 480.0 + 0.3)
            complexity = 0.58 + 0.20 * math.sin(2.0 * math.pi * t / 73.0 + 0.8)
            values = (
                float(np.clip(distance, 150.0, 900.0)),
                float(np.clip(complexity, 0.0, 1.0)),
            )
            self._route_cache_t, self._route_cache_values = t, values
            return values
        if self.route == "stress-uart-congestion":
            distance = 370.0 + 180.0 * math.sin(2.0 * math.pi * t / 390.0 + 0.2)
            complexity = 0.55 + 0.22 * math.sin(2.0 * math.pi * t / 81.0)
            values = (
                float(np.clip(distance, 100.0, 650.0)),
                float(np.clip(complexity, 0.0, 1.0)),
            )
            self._route_cache_t, self._route_cache_values = t, values
            return values
        if self.route == "stress-mixed-mobile":
            phase = (t % 720) / 720.0
            distance = 80.0 + 900.0 * (1.0 - abs(2.0 * phase - 1.0))
            burst = 0.34 if 145 <= (t % 360) < 195 else 0.0
            complexity = 0.36 + burst + 0.16 * math.sin(2.0 * math.pi * t / 67.0)
            values = (
                float(np.clip(distance, 5.0, 1000.0)),
                float(np.clip(complexity, 0.0, 1.0)),
            )
            self._route_cache_t, self._route_cache_values = t, values
            return values

        if t % 12 == 0:
            self._train_target_distance = float(self.rng.uniform(5.0, 1000.0))
        self._train_distance += 0.18 * (self._train_target_distance - self._train_distance)
        self._train_distance += float(self.rng.normal(0.0, 8.0))
        self._train_distance = float(np.clip(self._train_distance, 5.0, 1000.0))
        if self.route in ("train-robust", "train-stress"):
            if t % 10 == 0:
                self._train_target_complexity = float(self.rng.beta(0.7, 0.7))
            self._train_complexity += 0.25 * (
                self._train_target_complexity - self._train_complexity
            )
            self._train_complexity += float(self.rng.normal(0.0, 0.025))
        else:
            innovation = float(self.rng.beta(2.0, 2.0))
            self._train_complexity = 0.88 * self._train_complexity + 0.12 * innovation
        self._train_complexity = float(np.clip(self._train_complexity, 0.0, 1.0))
        values = (self._train_distance, self._train_complexity)
        self._route_cache_t, self._route_cache_values = t, values
        return values

    def _path_loss_offset_db(self, t: int) -> float:
        """Deterministic excess attenuation used by the stress protocols."""
        if self.route == "stress-shadowing-outages":
            phase = t % 300
            if 238 <= phase < 250:
                return 8.0
            if 146 <= phase < 152:
                return 5.0
            if 68 <= phase < 71:
                return 3.0
        if self.route == "stress-mixed-mobile":
            phase = t % 360
            if 270 <= phase < 278:
                return 6.0
            if 92 <= phase < 96:
                return 3.5
        if self.route == "train-stress":
            phase = (t + self.seed % 97) % 240
            if 171 <= phase < 177:
                return 5.5
            if 79 <= phase < 82:
                return 3.0
        return 0.0

    def _effective_uart_baud(self, t: int) -> float:
        """Return the UART service rate after exogenous load sharing."""
        factor = 1.0
        if self.route == "stress-uart-congestion":
            phase = t % 240
            if 55 <= phase < 100:
                factor = 0.65
            elif 158 <= phase < 190:
                factor = 0.80
        elif self.route == "stress-mixed-mobile":
            phase = t % 360
            if 145 <= phase < 185:
                factor = 0.72
        elif self.route == "train-stress":
            phase = (t + self.seed % 83) % 210
            if 122 <= phase < 148:
                factor = 0.72
        return self.uart_baud * factor

    def _forced_radio_outage(self, t: int) -> bool:
        """Inject a short trace-defined delivery outage shared by all methods."""
        if self.route == "stress-decoder-recovery":
            phase = t % 180
            return phase in (88, 89 if (t // 180) % 3 == 2 else -1)
        if self.route == "stress-mixed-mobile":
            return t % 360 == 224
        if self.route == "train-stress":
            return (t + self.seed % 109) % 173 == 91
        return False

    def _lose_decoder_synchronization(self, event_time_s: float) -> None:
        if self.decoder_synchronized:
            self.decoder_unsynchronized_since_s = event_time_s
        self.decoder_synchronized = False

    @staticmethod
    def _payload_limit(mcs: int) -> int:
        eta = MCS_TABLE[mcs].spectral_efficiency
        eta_ref = MCS_TABLE[4].spectral_efficiency
        return max(72, int(math.floor(700 * eta / eta_ref)))

    @classmethod
    def _mean_snr_db(cls, distance_m: float, tx_power_dbm: int) -> float:
        noise_dbm = -174.0 + 10.0 * math.log10(cls.bandwidth_hz) + cls.noise_figure_db
        received_dbm = tx_power_dbm - free_space_path_loss_db(cls.frequency_mhz, distance_m)
        return received_dbm - noise_dbm

    @classmethod
    def _bler(cls, snr_db: float, mcs: int) -> float:
        x = (snr_db - MCS_TABLE[mcs].snr_threshold_db) / cls.bler_slope_db
        logistic = math.exp(-x) / (1.0 + math.exp(-x)) if x >= 0 else 1.0 / (1.0 + math.exp(x))
        return min(0.999, cls.residual_bler + (1.0 - cls.residual_bler) * logistic)

    @classmethod
    def minimum_power_index(cls, distance_m: float, margin_db: float = 8.0) -> int:
        required_snr = MCS_TABLE[4].snr_threshold_db + margin_db
        for index, power_dbm in enumerate(POWER_LEVELS_DBM):
            if cls._mean_snr_db(distance_m, power_dbm) >= required_snr:
                return index
        return len(POWER_LEVELS_DBM) - 1

    def _predict_profile_metrics(
        self,
        profile: VideoProfile,
        power_index: int,
        prediction_horizon_s: float,
        snr_guard_db: float = 0.0,
    ) -> dict[str, float]:
        """Deterministic short-horizon forecast used by the runtime shield."""
        distance_m, complexity = self._route_values(self.t)
        bitrate_bps, encoded_fps, _ = self._video_process(profile, complexity)
        mean_frame_bytes = bitrate_bps / (8.0 * encoded_fps)
        representative_bytes = max(100, int(round(1.15 * mean_frame_bytes)))
        _, fragments = self._fragment_count(
            representative_bytes,
            profile.aggregation,
            self._payload_limit(4),
        )
        radio_load = fragments * self.request_interval_s * encoded_fps
        uart_load = bitrate_bps * 10.0 / (8.0 * self.uart_baud)
        nominal_encode_ready = (
            self.absolute_time_s
            + self.capture_encode_s
            + 0.5 / encoded_fps
            + 0.006 * complexity
        )
        radio_backlog_s = max(0.0, self.radio_ready_s - nominal_encode_ready)
        uart_backlog_s = max(0.0, self.uart_ready_s - nominal_encode_ready)
        projected_radio_backlog = max(
            0.0, radio_backlog_s + prediction_horizon_s * (radio_load - 1.0)
        )
        projected_uart_backlog = max(
            0.0, uart_backlog_s + prediction_horizon_s * (uart_load - 1.0)
        )
        radio_capacity_s = min(
            self.h4dx_queue_units * self.request_interval_s,
            self.h264d_queue_records
            * self.request_interval_s
            / max(profile.aggregation, 1),
        )
        uart_capacity_s = self.uart_queue_bytes * 10.0 / self.uart_baud
        queue_pressure = max(
            projected_radio_backlog / max(radio_capacity_s, 1e-9),
            projected_uart_backlog / max(uart_capacity_s, 1e-9),
        )
        latency_s = (
            self.capture_encode_s
            + 0.5 / encoded_fps
            + 0.006 * complexity
            + max(radio_backlog_s, uart_backlog_s)
            + fragments * self.request_interval_s
            + representative_bytes * 10.0 / self.uart_baud
            + self.decode_display_s
        )
        mean_snr = self._mean_snr_db(distance_m, POWER_LEVELS_DBM[power_index])
        fragment_bler = self._bler(mean_snr - snr_guard_db, 4)
        frame_failure = 1.0 - (1.0 - fragment_bler) ** fragments
        dependency_factor = 1.0 + 0.12 * max(profile.gop - 1, 0)
        decoded_loss = min(1.0, frame_failure * dependency_factor)
        return {
            "loss": decoded_loss,
            "latency_ms": 1000.0 * latency_s,
            "queue_pressure": queue_pressure,
            "mean_snr_db": mean_snr,
        }

    def shielded_action_mask(
        self,
        profiles: tuple[VideoProfile, ...] = SHIELDED_VIDEO_PROFILES,
        power_offsets: tuple[int, ...] = SHIELDED_POWER_OFFSETS,
        margin_db: float = 8.0,
        prediction_horizon_s: float = 3.0,
        maximum_predicted_loss: float = 0.03,
        maximum_predicted_latency_ms: float = 485.0,
        maximum_predicted_queue_pressure: float = 0.90,
        snr_guard_db: float = 0.0,
    ) -> np.ndarray:
        """Return the state-dependent action set admitted by the model shield."""
        distance_m, _ = self._route_values(self.t)
        base_power = self.minimum_power_index(distance_m, margin_db)
        mask = np.zeros(len(profiles) * len(power_offsets), dtype=bool)
        for profile_index, profile in enumerate(profiles):
            for offset_index, offset in enumerate(power_offsets):
                flat_index = profile_index * len(power_offsets) + offset_index
                power_index = min(base_power + offset, len(POWER_LEVELS_DBM) - 1)
                if offset_index > 0 and power_index == min(
                    base_power + power_offsets[offset_index - 1],
                    len(POWER_LEVELS_DBM) - 1,
                ):
                    continue
                forecast = self._predict_profile_metrics(
                    profile, power_index, prediction_horizon_s, snr_guard_db
                )
                safe = (
                    forecast["loss"] <= maximum_predicted_loss
                    and forecast["latency_ms"] <= maximum_predicted_latency_ms
                    and forecast["queue_pressure"] <= maximum_predicted_queue_pressure
                )
                if not self.decoder_synchronized and profile.gop > 3:
                    safe = False
                if safe:
                    # Higher-power variants are dominated once this profile
                    # satisfies the predictive reliability constraints.
                    mask[flat_index] = True
                    break
        if not mask.any():
            # The most conservative profile at the larger admissible power is
            # the deterministic fallback when the forecast set is empty.
            fallback = len(power_offsets) - 1
            mask[fallback] = True
        return mask

    def resolve_shielded_action(
        self,
        action_index: int,
        profiles: tuple[VideoProfile, ...] = SHIELDED_VIDEO_PROFILES,
        power_offsets: tuple[int, ...] = SHIELDED_POWER_OFFSETS,
        margin_db: float = 8.0,
    ) -> tuple[VideoProfile, tuple[int, int, int]]:
        profile_index, offset_index = divmod(action_index, len(power_offsets))
        distance_m, _ = self._route_values(self.t)
        base_power = self.minimum_power_index(distance_m, margin_db)
        power_index = min(
            base_power + power_offsets[offset_index], len(POWER_LEVELS_DBM) - 1
        )
        return profiles[profile_index], (profile_index, 4, power_index)

    def step_shielded(
        self,
        action_index: int,
        margin_db: float = 8.0,
        action_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, np.ndarray, bool, dict[str, Any]]:
        mask = (
            self.shielded_action_mask(margin_db=margin_db)
            if action_mask is None
            else np.asarray(action_mask, dtype=bool)
        )
        if mask.shape != (len(SHIELDED_VIDEO_PROFILES) * len(SHIELDED_POWER_OFFSETS),):
            raise ValueError("action_mask has an incompatible shape")
        shield_intervention = not bool(mask[action_index])
        if shield_intervention:
            action_index = int(np.flatnonzero(mask)[0])
        profile, action = self.resolve_shielded_action(action_index, margin_db=margin_db)
        obs, reward, costs, done, metrics = self._step_profile(
            profile, action, source="shielded"
        )
        metrics["shield_action_index"] = action_index
        metrics["shield_intervention"] = int(shield_intervention)
        return self.shielded_observation(obs), reward, costs, done, metrics

    def qarc_shielded_profile(self, rate_index: int) -> VideoProfile:
        return VideoProfile(
            f"QS{rate_index}",
            SHIELDED_QARC_BITRATES_KBPS[rate_index],
            10,
            3,
            10,
            "fresh_idr",
        )

    def qarc_shielded_mask(self, margin_db: float = 8.0) -> np.ndarray:
        profiles = tuple(
            self.qarc_shielded_profile(i)
            for i in range(len(SHIELDED_QARC_BITRATES_KBPS))
        )
        joint = self.shielded_action_mask(profiles=profiles, margin_db=margin_db)
        return joint.reshape(len(profiles), len(SHIELDED_POWER_OFFSETS)).any(axis=1)

    def step_qarc_shielded(
        self, rate_index: int, margin_db: float = 8.0
    ) -> tuple[np.ndarray, float, np.ndarray, bool, dict[str, Any]]:
        profile = self.qarc_shielded_profile(rate_index)
        profiles = tuple(
            self.qarc_shielded_profile(i)
            for i in range(len(SHIELDED_QARC_BITRATES_KBPS))
        )
        joint = self.shielded_action_mask(profiles=profiles, margin_db=margin_db)
        choices = np.flatnonzero(joint.reshape(len(profiles), -1)[rate_index])
        if len(choices) == 0:
            safe_rates = np.flatnonzero(joint.reshape(len(profiles), -1).any(axis=1))
            rate_index = int(safe_rates[0])
            profile = profiles[rate_index]
            choices = np.flatnonzero(joint.reshape(len(profiles), -1)[rate_index])
        offset_index = int(choices[0])
        _, action = self.resolve_shielded_action(
            rate_index * len(SHIELDED_POWER_OFFSETS) + offset_index,
            profiles=profiles,
            margin_db=margin_db,
        )
        obs, reward, costs, done, metrics = self._step_profile(
            profile, action, source="qarc_shielded"
        )
        metrics["shield_action_index"] = rate_index
        metrics["shield_intervention"] = 0
        return obs, reward, costs, done, metrics

    @classmethod
    def _fragment_count(cls, frame_bytes: int, aggregation: int, phy_limit: int) -> tuple[int, int]:
        records = max(1, math.ceil(frame_bytes / cls.record_payload_bytes))
        full_units, remainder = divmod(records, aggregation)
        full_size = cls.h4dx_header_bytes + aggregation * cls.record_bytes
        fragments = full_units * math.ceil(full_size / phy_limit)
        units = full_units
        if remainder:
            final_size = cls.h4dx_header_bytes + remainder * cls.record_bytes
            fragments += math.ceil(final_size / phy_limit)
            units += 1
        return units, fragments

    @staticmethod
    def _video_process(profile: VideoProfile, complexity: float) -> tuple[float, float, float]:
        bitrate_factor = (1.0 - complexity) * (165.5 / 200.0) + complexity * (261.5 / 200.0)
        fps_cap = 8.2 - 0.1 * complexity
        psnr_anchor = 38.5 - 6.0 * complexity
        gop_factor = (3.0 / profile.gop) ** 0.08
        fps_factor = (profile.fps / 10.0) ** 0.08
        bitrate_bps = profile.bitrate_kbps * 1000.0 * bitrate_factor * gop_factor * fps_factor
        processing_cap = fps_cap * (200.0 / profile.bitrate_kbps) ** 0.05 * (profile.gop / 3.0) ** 0.02
        encoded_fps = min(float(profile.fps), processing_cap)
        return bitrate_bps, encoded_fps, psnr_anchor

    def step(self, action: tuple[int, int, int]) -> tuple[np.ndarray, float, np.ndarray, bool, dict[str, Any]]:
        profile = VIDEO_PROFILES[action[0]]
        return self._step_profile(profile, action, source="full")

    def step_qarc(self, rate_index: int) -> tuple[np.ndarray, float, np.ndarray, bool, dict[str, Any]]:
        profile = self.qarc_profile(rate_index)
        # QARC controls bitrate only; MCS 4 and 13 dBm match the reference radio point.
        action = (rate_index, 4, POWER_LEVELS_DBM.index(13))
        return self._step_profile(profile, action, source="qarc")

    def _step_profile(
        self, profile: VideoProfile, action: tuple[int, int, int], source: str
    ) -> tuple[np.ndarray, float, np.ndarray, bool, dict[str, Any]]:
        mcs = action[1]
        tx_power_dbm = POWER_LEVELS_DBM[action[2]]
        distance_m, complexity = self._route_values(self.t)
        bitrate_bps, encoded_fps, psnr_anchor = self._video_process(profile, complexity)
        n_frames = max(1, int(round(encoded_fps)))
        mean_frame_bytes = bitrate_bps / (8.0 * encoded_fps)
        idr_multiplier = 4.0 + 0.5 * complexity
        p_mean = mean_frame_bytes * profile.gop / (idr_multiplier + profile.gop - 1.0)
        idr_mean = idr_multiplier * p_mean
        p_cv = 0.23 + 0.29 * complexity
        idr_cv = 0.30 + 0.15 * complexity
        phy_limit = self._payload_limit(mcs)
        path_loss_offset_db = self._path_loss_offset_db(self.t)
        average_snr = self._mean_snr_db(distance_m, tx_power_dbm) - path_loss_offset_db
        effective_uart_baud = self._effective_uart_baud(self.t)
        forced_radio_outage = self._forced_radio_outage(self.t)

        step_start = self.absolute_time_s
        generated_bytes = delivered_bytes = 0
        decoded_frames = submitted_fragments = 0
        failures = gaps = overflow = stale = gated = 0
        gap_duration_s = 0.0
        recovery_durations_s: list[float] = []
        latencies: list[float] = []
        psnr_values: list[float] = []
        pressures: list[float] = []
        h264d_pressures: list[float] = []
        h4dx_pressures: list[float] = []
        uart_pressures: list[float] = []
        latency_violations = 0
        pressure_violations = 0
        snr_values: list[float] = []
        last_frame_bytes = 0

        for j in range(n_frames):
            capture_s = step_start + j / encoded_fps
            is_idr = self.frames_since_idr >= profile.gop or self.frames_since_idr == 0
            self.frames_since_idr = 1 if is_idr else self.frames_since_idr + 1
            frame_bytes = max(
                100,
                int(round(_lognormal(self.rng, idr_mean if is_idr else p_mean, idr_cv if is_idr else p_cv))),
            )
            last_frame_bytes = frame_bytes
            generated_bytes += frame_bytes
            units, fragments = self._fragment_count(frame_bytes, profile.aggregation, phy_limit)
            encode_ready = capture_s + self.capture_encode_s + 0.5 / encoded_fps + 0.006 * complexity
            radio_start = max(encode_ready, self.radio_ready_s)
            radio_finish = radio_start + fragments * self.request_interval_s

            backlog_requests = max(0.0, self.radio_ready_s - encode_ready) / self.request_interval_s
            fragments_per_unit = max(1.0, fragments / max(units, 1))
            h4dx_backlog = backlog_requests / fragments_per_unit
            h264d_backlog = h4dx_backlog * profile.aggregation
            predicted_uart_start = max(radio_finish, self.uart_ready_s)
            uart_backlog = max(0.0, self.uart_ready_s - radio_finish) * effective_uart_baud / 10.0
            h4dx_pressure = h4dx_backlog / self.h4dx_queue_units
            h264d_pressure = h264d_backlog / self.h264d_queue_records
            uart_pressure = uart_backlog / self.uart_queue_bytes
            pressure = max(h4dx_pressure, h264d_pressure, uart_pressure)
            pressures.append(min(2.0, pressure))
            h264d_pressures.append(min(2.0, h264d_pressure))
            h4dx_pressures.append(min(2.0, h4dx_pressure))
            uart_pressures.append(min(2.0, uart_pressure))
            pressure_violations += int(pressure > 1.0)

            if (
                h4dx_backlog > self.h4dx_queue_units
                or h264d_backlog > self.h264d_queue_records
                or uart_backlog > self.uart_queue_bytes
            ) and not is_idr:
                overflow += 1
                self._lose_decoder_synchronization(encode_ready)
                continue

            predicted_latency = (
                predicted_uart_start + frame_bytes * 10.0 / effective_uart_baud + self.decode_display_s - capture_s
            )
            if (
                profile.drop_mode in ("drop_old", "fresh_idr")
                and predicted_latency > self.freshness_deadline_s
                and not is_idr
            ):
                stale += 1
                self._lose_decoder_synchronization(predicted_uart_start)
                continue
            if (
                profile.drop_mode in ("idr_gated", "fresh_idr")
                and not self.decoder_synchronized
                and not is_idr
            ):
                gated += 1
                continue

            submitted_fragments += fragments
            self.radio_ready_s = radio_finish
            rho = self.shadowing_correlation
            self.shadowing_db = (
                rho * self.shadowing_db
                + math.sqrt(1.0 - rho * rho) * self.shadowing_sigma_db * float(self.rng.normal())
            )
            snr = average_snr + self.shadowing_db + self.fast_snr_sigma_db * float(self.rng.normal())
            snr_values.append(snr)
            bler = self._bler(snr, mcs)
            complete = bool(self.rng.random() < (1.0 - bler) ** fragments)
            if forced_radio_outage:
                complete = False
            if not complete:
                failures += 1
                self._lose_decoder_synchronization(radio_finish)
                continue

            recovery_start_s = None
            if is_idr:
                recovery_start_s = self.decoder_unsynchronized_since_s
                self.decoder_synchronized = True
            elif not self.decoder_synchronized:
                continue

            uart_start = max(radio_finish, self.uart_ready_s)
            uart_finish = uart_start + frame_bytes * 10.0 / effective_uart_baud
            self.uart_ready_s = uart_finish
            display_s = uart_finish + self.decode_display_s
            if recovery_start_s is not None:
                recovery_durations_s.append(max(0.0, display_s - recovery_start_s))
                self.decoder_unsynchronized_since_s = None
            latency_ms = 1000.0 * (display_s - capture_s)
            latencies.append(latency_ms)
            latency_violations += int(latency_ms > 600.0)
            if self.last_decoded_s is not None and display_s - self.last_decoded_s > self.continuity_gap_s:
                gaps += 1
                gap_duration_s += display_s - self.last_decoded_s
            self.last_decoded_s = display_s
            decoded_frames += 1
            delivered_bytes += frame_bytes

            anchor_bitrate = (1.0 - complexity) * 165_500.0 + complexity * 261_500.0
            anchor_fps = 8.2 - 0.1 * complexity
            ratio = (bitrate_bps / encoded_fps) / (anchor_bitrate / anchor_fps)
            psnr = (
                psnr_anchor
                + 5.5 * math.log10(max(ratio, 0.05))
                + 0.22 * math.log2(profile.gop / 3.0)
                + float(self.rng.normal(0.0, 0.45 + 0.20 * complexity))
            )
            psnr_values.append(psnr)

        self.absolute_time_s += 1.0
        generated_bitrate = generated_bytes * 8.0 / 1000.0
        delivered_bitrate = delivered_bytes * 8.0 / 1000.0
        loss = 1.0 - decoded_frames / n_frames
        latency_ms = float(np.mean(latencies)) if latencies else 1200.0
        psnr_db = float(np.mean(psnr_values)) if psnr_values else 0.0
        queue_pressure = float(np.mean(pressures)) if pressures else 0.0
        h264d_pressure = float(np.mean(h264d_pressures)) if h264d_pressures else 0.0
        h4dx_pressure = float(np.mean(h4dx_pressures)) if h4dx_pressures else 0.0
        uart_pressure = float(np.mean(uart_pressures)) if uart_pressures else 0.0
        airtime_s = submitted_fragments * self.request_interval_s
        rf_energy_mj = 10.0 ** (tx_power_dbm / 10.0) * airtime_s
        delivered_mbit = delivered_bytes * 8.0 / 1_000_000.0
        energy_per_mbit = rf_energy_mj / delivered_mbit if delivered_mbit > 0.0 else 500.0
        delay_gradient = latency_ms - float(self.previous_metrics["latency_ms"])
        switch_count = sum(a != b for a, b in zip(action, self.previous_action))

        quality_norm = float(np.clip((psnr_db - 25.0) / 15.0, 0.0, 1.0))
        fps_norm = decoded_frames / 8.2
        freshness = math.exp(-min(latency_ms, 2000.0) / 600.0)
        energy_penalty = min(math.log10(1.0 + energy_per_mbit) / 2.0, 1.5)
        reward = (
            1.40 * quality_norm
            + 0.80 * fps_norm
            + 0.40 * freshness
            - self.reward_energy_weight * energy_penalty
        )
        reward -= 0.025 * switch_count

        costs = np.asarray(
            [
                loss,
                min(latency_ms / 600.0, 2.0),
                pressure_violations / max(n_frames, 1),
                min(1.0, float(gaps)),
            ],
            dtype=np.float32,
        )

        metrics: dict[str, Any] = {
            "source": source,
            "time_s": self.t,
            "route": self.route,
            "distance_m": distance_m,
            "scene_complexity": complexity,
            "profile": profile.name,
            "target_bitrate_kbps": profile.bitrate_kbps,
            "target_fps": profile.fps,
            "gop": profile.gop,
            "aggregation": profile.aggregation,
            "drop_mode": profile.drop_mode,
            "mcs": mcs,
            "tx_power_dbm": tx_power_dbm,
            "mean_snr_db": float(np.mean(snr_values)) if snr_values else average_snr,
            "path_loss_offset_db": path_loss_offset_db,
            "effective_uart_baud": effective_uart_baud,
            "forced_radio_outage": int(forced_radio_outage),
            "generated_bitrate_kbps": generated_bitrate,
            "delivered_bitrate_kbps": delivered_bitrate,
            "decoded_fps": float(decoded_frames),
            "generated_frames": n_frames,
            "decoded_frames": decoded_frames,
            "lost_frames": n_frames - decoded_frames,
            "frame_loss_rate": loss,
            "mean_latency_ms": latency_ms,
            "latency_violation_rate": float(costs[1]),
            "mean_queue_pressure": queue_pressure,
            "h264d_pressure": h264d_pressure,
            "h4dx_pressure": h4dx_pressure,
            "uart_pressure": uart_pressure,
            "queue_violation_rate": float(costs[2]),
            "gap_count_gt_500ms": gaps,
            "gap_duration_s": gap_duration_s,
            "recovery_count": len(recovery_durations_s),
            "recovery_times_s": tuple(recovery_durations_s),
            "mean_recovery_time_s": (
                float(np.mean(recovery_durations_s)) if recovery_durations_s else 0.0
            ),
            "max_recovery_time_s": (
                float(np.max(recovery_durations_s)) if recovery_durations_s else 0.0
            ),
            "psnr_y_db": psnr_db,
            "rf_energy_mj": rf_energy_mj,
            "rf_energy_per_delivered_mbit_mj": energy_per_mbit,
            "transmission_failures": failures,
            "dropped_overflow": overflow,
            "dropped_stale": stale,
            "dropped_gated": gated,
            "decoder_synchronized": int(self.decoder_synchronized),
            "reward": reward,
            "cost_loss": float(costs[0]),
            "cost_latency": float(costs[1]),
            "cost_queue": float(costs[2]),
            "cost_continuity": float(costs[3]),
            "delay_gradient_ms": delay_gradient,
            "last_frame_bytes": last_frame_bytes,
            "action_switch_count": switch_count,
        }
        self.previous_metrics = {
            "loss": loss,
            "latency_ms": latency_ms,
            "psnr_y_db": psnr_db,
            "decoded_fps": float(decoded_frames),
            "generated_bitrate_kbps": generated_bitrate,
            "delivered_bitrate_kbps": delivered_bitrate,
            "queue_pressure": queue_pressure,
            "energy_per_mbit_mj": energy_per_mbit,
            "gap": float(gaps),
            "delay_gradient_ms": delay_gradient,
            "h264d_pressure": h264d_pressure,
            "h4dx_pressure": h4dx_pressure,
            "uart_pressure": uart_pressure,
            "last_frame_bytes": float(last_frame_bytes),
            "mean_snr_db": float(metrics["mean_snr_db"]),
            "target_bitrate_kbps": float(profile.bitrate_kbps),
        }
        self.previous_action = action
        self.t += 1
        done = self.t >= self.horizon
        next_distance, next_complexity = self._route_values(min(self.t, self.horizon - 1))
        obs = self._observation(next_distance, next_complexity, metrics["mean_snr_db"])
        return obs, float(reward), costs, done, metrics

    def _observation(self, distance_m: float, complexity: float, mean_snr_db: float) -> np.ndarray:
        m = self.previous_metrics
        a = self.previous_action
        return np.asarray(
            [
                distance_m / 1000.0,
                complexity,
                float(np.clip((mean_snr_db + 10.0) / 50.0, 0.0, 1.5)),
                float(self.decoder_synchronized),
                float(np.clip(m["queue_pressure"] / 1.5, 0.0, 1.5)),
                float(np.clip(m["loss"], 0.0, 1.0)),
                float(np.clip(m["latency_ms"] / 1000.0, 0.0, 2.0)),
                float(np.clip(m["psnr_y_db"] / 45.0, 0.0, 1.2)),
                float(np.clip(m["decoded_fps"] / 10.0, 0.0, 1.0)),
                float(np.clip(m["generated_bitrate_kbps"] / 400.0, 0.0, 2.0)),
                float(np.clip(m["delivered_bitrate_kbps"] / 400.0, 0.0, 2.0)),
                float(np.clip(math.log10(1.0 + m["energy_per_mbit_mj"]) / 3.0, 0.0, 1.5)),
                float(np.clip(m["delay_gradient_ms"] / 500.0, -2.0, 2.0)),
                float(np.clip(m["gap"], 0.0, 1.0)),
                a[0] / max(len(VIDEO_PROFILES) - 1, 1),
                a[1] / 4.0,
                a[2] / max(len(POWER_LEVELS_DBM) - 1, 1),
                min(1.0, max(0.0, self.radio_ready_s - self.absolute_time_s)),
                min(1.0, max(0.0, self.uart_ready_s - self.absolute_time_s)),
            ],
            dtype=np.float32,
        )

    def shielded_observation(self, base: np.ndarray | None = None) -> np.ndarray:
        """Return the base observation plus queue, GOP, and frame-size telemetry."""
        if base is None:
            distance_m, complexity = self._route_values(self.t)
            base = self._observation(
                distance_m,
                complexity,
                float(self.previous_metrics.get("mean_snr_db", 20.0)),
            )
        m = self.previous_metrics
        extra = np.asarray(
            [
                float(np.clip(m.get("h264d_pressure", 0.0), 0.0, 2.0)),
                float(np.clip(m.get("h4dx_pressure", 0.0), 0.0, 2.0)),
                float(np.clip(m.get("uart_pressure", 0.0), 0.0, 2.0)),
                float(np.clip(self.frames_since_idr / 10.0, 0.0, 1.0)),
                float(np.clip(m.get("last_frame_bytes", 0.0) / 40_000.0, 0.0, 2.0)),
            ],
            dtype=np.float32,
        )
        return np.concatenate((base.astype(np.float32, copy=False), extra))

    def qarc_state(self, history: np.ndarray) -> np.ndarray:
        """Update QARC's seven-channel history using the last transition."""
        state = np.roll(history.copy(), -1, axis=1)
        m = self.previous_metrics
        last_rate = self.previous_action[0] / max(len(QARC_BITRATES_KBPS) - 1, 1)
        state[0, -1] = last_rate
        state[1, -1] = min(float(m["delivered_bitrate_kbps"]) / 350.0, 1.5)
        state[2, -1] = min(abs(float(m["delay_gradient_ms"])) / 100.0, 1.0)
        state[3, -1] = float(m["loss"])
        fft = np.fft.fft(state[1])
        state[4] = np.real(fft) / max(state.shape[1], 1)
        state[5] = np.imag(fft) / max(state.shape[1], 1)
        _, complexity = self._route_values(min(self.t, self.horizon - 1))
        for i, rate in enumerate(QARC_BITRATES_KBPS):
            profile = self.qarc_profile(i)
            _, _, anchor = self._video_process(profile, complexity)
            ratio = rate / 200.0
            predicted_psnr = anchor + 5.5 * math.log10(max(ratio, 0.05))
            state[6, i] = np.clip((predicted_psnr - 25.0) / 15.0, 0.0, 1.0)
        if len(QARC_BITRATES_KBPS) < state.shape[1]:
            state[6, len(QARC_BITRATES_KBPS) :] = state[6, len(QARC_BITRATES_KBPS) - 1]
        return state.astype(np.float32)

    def qarc_shielded_state(self, history: np.ndarray) -> np.ndarray:
        """QARC state with the bitrate candidates used in the fair baseline."""
        state = np.roll(history.copy(), -1, axis=1)
        m = self.previous_metrics
        rate = float(m.get("target_bitrate_kbps", SHIELDED_QARC_BITRATES_KBPS[0]))
        nearest = int(np.argmin(np.abs(np.asarray(SHIELDED_QARC_BITRATES_KBPS) - rate)))
        state[0, -1] = nearest / max(len(SHIELDED_QARC_BITRATES_KBPS) - 1, 1)
        state[1, -1] = min(float(m["delivered_bitrate_kbps"]) / 200.0, 1.5)
        state[2, -1] = min(abs(float(m["delay_gradient_ms"])) / 100.0, 1.0)
        state[3, -1] = float(m["loss"])
        fft = np.fft.fft(state[1])
        state[4] = np.real(fft) / max(state.shape[1], 1)
        state[5] = np.imag(fft) / max(state.shape[1], 1)
        _, complexity = self._route_values(min(self.t, self.horizon - 1))
        for i, candidate_rate in enumerate(SHIELDED_QARC_BITRATES_KBPS):
            profile = self.qarc_shielded_profile(i)
            _, _, anchor = self._video_process(profile, complexity)
            predicted_psnr = anchor + 5.5 * math.log10(max(candidate_rate / 200.0, 0.05))
            state[6, i] = np.clip((predicted_psnr - 25.0) / 15.0, 0.0, 1.0)
        return state.astype(np.float32)


TEST_ROUTES = (
    "static-near",
    "static-far",
    "outbound-dynamic",
    "roundtrip-dynamic",
    "step-stress",
)

FINAL_TEST_ROUTES = (
    "final-outbound-oscillatory",
    "final-multi-leg",
    "final-burst-motion",
)

FINAL_HOLDOUT_ROUTES = (
    "holdout-asymmetric-climb",
    "holdout-offset-orbit",
    "holdout-return-bursts",
)

LONG_STRESS_ROUTES = (
    "stress-range-sweep",
    "stress-shadowing-outages",
    "stress-complexity-bursts",
    "stress-decoder-recovery",
    "stress-uart-congestion",
    "stress-mixed-mobile",
)
