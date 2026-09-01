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
)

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

    def __init__(self, seed: int, horizon: int = 180, route: str = "train") -> None:
        self.seed = seed
        self.horizon = horizon
        self.route = route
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
        self.t = 0
        self.absolute_time_s = 0.0
        self.radio_ready_s = 0.0
        self.uart_ready_s = 0.0
        self.decoder_synchronized = True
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
        }
        self._train_distance = float(self.rng.uniform(20.0, 900.0))
        self._train_target_distance = self._train_distance
        self._train_complexity = float(self.rng.uniform(0.15, 0.85))
        self._last_route_values = self._route_values(0)
        return self._observation(*self._last_route_values, mean_snr_db=20.0)

    def _route_values(self, t: int) -> tuple[float, float]:
        x = t / max(self.horizon - 1, 1)
        if self.route == "static-near":
            return 100.0, 0.10
        if self.route == "static-far":
            return 1000.0, 0.12
        if self.route == "outbound-dynamic":
            return 50.0 + 950.0 * x, min(1.0, 0.55 + 0.35 * x + 0.08 * math.sin(8 * math.pi * x))
        if self.route == "roundtrip-dynamic":
            distance = 100.0 + 900.0 * (1.0 - abs(2.0 * x - 1.0))
            complexity = 0.58 + 0.32 * (0.5 + 0.5 * math.sin(6 * math.pi * x + 0.4))
            return distance, min(1.0, complexity)
        if self.route == "step-stress":
            segment = min(5, int(6 * x))
            distances = (50.0, 500.0, 1000.0, 250.0, 750.0, 1000.0)
            complexities = (0.25, 0.75, 0.95, 0.55, 0.90, 0.70)
            return distances[segment], complexities[segment]

        if t % 12 == 0:
            self._train_target_distance = float(self.rng.uniform(5.0, 1000.0))
        self._train_distance += 0.18 * (self._train_target_distance - self._train_distance)
        self._train_distance += float(self.rng.normal(0.0, 8.0))
        self._train_distance = float(np.clip(self._train_distance, 5.0, 1000.0))
        innovation = float(self.rng.beta(2.0, 2.0))
        self._train_complexity = float(np.clip(0.88 * self._train_complexity + 0.12 * innovation, 0.0, 1.0))
        return self._train_distance, self._train_complexity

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
        average_snr = self._mean_snr_db(distance_m, tx_power_dbm)

        step_start = self.absolute_time_s
        generated_bytes = delivered_bytes = 0
        decoded_frames = submitted_fragments = 0
        failures = gaps = overflow = stale = gated = 0
        latencies: list[float] = []
        psnr_values: list[float] = []
        pressures: list[float] = []
        latency_violations = 0
        pressure_violations = 0
        snr_values: list[float] = []

        for j in range(n_frames):
            capture_s = step_start + j / encoded_fps
            is_idr = self.frames_since_idr >= profile.gop or self.frames_since_idr == 0
            self.frames_since_idr = 1 if is_idr else self.frames_since_idr + 1
            frame_bytes = max(
                100,
                int(round(_lognormal(self.rng, idr_mean if is_idr else p_mean, idr_cv if is_idr else p_cv))),
            )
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
            uart_backlog = max(0.0, self.uart_ready_s - radio_finish) * self.uart_baud / 10.0
            pressure = max(
                h4dx_backlog / self.h4dx_queue_units,
                h264d_backlog / self.h264d_queue_records,
                uart_backlog / self.uart_queue_bytes,
            )
            pressures.append(min(2.0, pressure))
            pressure_violations += int(pressure > 1.0)

            if (
                h4dx_backlog > self.h4dx_queue_units
                or h264d_backlog > self.h264d_queue_records
                or uart_backlog > self.uart_queue_bytes
            ) and not is_idr:
                overflow += 1
                self.decoder_synchronized = False
                continue

            predicted_latency = (
                predicted_uart_start + frame_bytes * 10.0 / self.uart_baud + self.decode_display_s - capture_s
            )
            if profile.drop_mode == "drop_old" and predicted_latency > self.freshness_deadline_s and not is_idr:
                stale += 1
                self.decoder_synchronized = False
                continue
            if profile.drop_mode == "idr_gated" and not self.decoder_synchronized and not is_idr:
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
            if not complete:
                failures += 1
                self.decoder_synchronized = False
                continue

            if is_idr:
                self.decoder_synchronized = True
            elif not self.decoder_synchronized:
                continue

            uart_start = max(radio_finish, self.uart_ready_s)
            uart_finish = uart_start + frame_bytes * 10.0 / self.uart_baud
            self.uart_ready_s = uart_finish
            display_s = uart_finish + self.decode_display_s
            latency_ms = 1000.0 * (display_s - capture_s)
            latencies.append(latency_ms)
            latency_violations += int(latency_ms > 600.0)
            if self.last_decoded_s is not None and display_s - self.last_decoded_s > self.continuity_gap_s:
                gaps += 1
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
        reward = 1.40 * quality_norm + 0.80 * fps_norm + 0.40 * freshness - 0.10 * energy_penalty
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
            "generated_bitrate_kbps": generated_bitrate,
            "delivered_bitrate_kbps": delivered_bitrate,
            "decoded_fps": float(decoded_frames),
            "frame_loss_rate": loss,
            "mean_latency_ms": latency_ms,
            "latency_violation_rate": float(costs[1]),
            "mean_queue_pressure": queue_pressure,
            "queue_violation_rate": float(costs[2]),
            "gap_count_gt_500ms": gaps,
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


TEST_ROUTES = (
    "static-near",
    "static-far",
    "outbound-dynamic",
    "roundtrip-dynamic",
    "step-stress",
)
