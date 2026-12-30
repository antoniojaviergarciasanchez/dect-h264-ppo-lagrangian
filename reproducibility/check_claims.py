"""Audit the stress-study prose in Sections VI.B-E and VII (24-page IoT paper).

Run python reproducibility/check_claims.py from the repository root.
Only the standard library and four archived CSV files are needed. Decimal
strings preserve printed precision. Differences use matched episodes before
rounding. The 95% intervals are read from the archive and checked for sign
and printed endpoints. Use check_long_horizon.py to rerun the bootstrap.
No episode-level file can independently verify individual recovery events,
the cause of infeasibility in each window or the separate physical trials.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import fmean, median, quantiles

ROOT = Path(__file__).resolve().parents[1]
BASE, RATE, GOP, RADIO, POWER, FULL = METHODS = (
    "qarc_dect", "rate_fps", "rate_fps_gop", "rate_fps_gop_radio",
    "rate_fps_gop_radio_power", "full",
)
SWEEP, RF, BURST, DECODER, UART, MIXED = ROUTES = (
    "stress-range-sweep", "stress-shadowing-outages", "stress-complexity-bursts",
    "stress-decoder-recovery", "stress-uart-congestion", "stress-mixed-mobile",
)
QUALITY, LOSS, GAPS = "psnr_y_db", "frame_loss_rate", "interruptions_per_hour"
WINDOWS, EPISODES = "rolling_feasible_fraction", "feasible"
LATENCY, TAIL, PRESSURE = "mean_latency_ms", "p99_latency_ms", "p99_queue_pressure"
ENERGY = "rf_energy_per_delivered_mbit_mj"
RECOVERY, P95 = "mean_recovery_time_s", "p95_recovery_time_s"
SCALE = {LOSS: 100, WINDOWS: 100, EPISODES: 100}  # percentages or percentage points


def require(condition, message):
    if not condition:
        raise ValueError(message)


def printed(label, value, target):
    precision = len(target.partition(".")[2])
    actual = f"{value:.{precision}f}"
    require(actual == target, f"{label}: computed {actual}, manuscript {target}")


def load(results):
    def read(name):
        path = results / f"long_horizon_stress_{name}.csv"
        with path.open(newline="", encoding="utf-8-sig") as stream:
            yield from csv.DictReader(stream)

    keys = set(product((101, 202, 303, 404, 505), range(4101, 4111), ROUTES))
    data = {method: {} for method in METHODS}
    for row in read("episodes"):
        method = row.pop("algorithm")
        key = int(row.pop("training_seed")), int(row.pop("evaluation_seed")), row.pop("route")
        require(key not in data[method], f"Duplicate episode {method} {key}")
        values = {k: float(v) for k, v in row.items()}
        require(values["episode_horizon_s"] == 1800, f"Wrong horizon {key}")
        require(all(map(math.isfinite, values.values())), f"Invalid episode {key}")
        data[method][key] = values
    for method, episodes in data.items():
        require(episodes.keys() == keys, f"Unmatched episodes for {method}")
        require(sum(r["episode_horizon_s"] for r in episodes.values()) == 150 * 3600,
                f"Wrong simulated hours for {method}")

    intervals = {}
    for name in ("paired_vs_qarc", "paired_by_route", "incremental"):
        for row in read(name):
            left, right, field = row["left"], row["right"], row["metric"]
            route = row.get("route")
            label = left, right, field, route
            require(label not in intervals, f"Duplicate interval {label}")
            delta = fmean(data[left][k][field] - data[right][k][field]
                          for k in keys if route is None or k[2] == route)
            lo, hi = float(row["ci95_low"]), float(row["ci95_high"])
            require(math.isclose(delta, float(row["mean_difference"]), abs_tol=1e-12, rel_tol=0),
                    f"Archived difference disagrees with episode pairs {label}")
            require(math.isfinite(lo) and math.isfinite(hi) and lo <= hi, f"Invalid CI {label}")
            intervals[label] = delta, lo, hi
    require(len(intervals) == 143, "Incomplete contrast archive")
    print("PASS  300 matched episodes and 150 simulated hours per method, 143 paired means")
    return data, intervals


def audit(data, intervals):
    def values(method, field, route=None):
        return [r[field] for k, r in data[method].items() if route is None or k[2] == route]

    def means(field, baseline, comparison, route=None, other=FULL):
        scale = SCALE.get(field, 1)
        for method, target in ((BASE, baseline), (other, comparison)):
            printed((method, field, route), scale * fmean(values(method, field, route)), target)

    def contrast(field, target=None, sign=None, bounds=None, *, left=FULL, right=BASE,
                 route=None, scale=None):
        # A negative sign denotes a strictly negative CI, zero an interval containing zero.
        key = left, right, field, route
        delta, lo, hi = intervals[key]
        factor = SCALE.get(field, 1) if scale is None else scale
        if target is not None:
            printed(key, factor * delta, target)
        if sign is not None:
            actual = 1 if lo > 0 else -1 if hi < 0 else 0
            require(sign == actual, f"{key}: CI [{lo}, {hi}] has unexpected sign")
        if bounds:
            for endpoint, target_value in zip((lo, hi), bounds):
                printed(key, factor * endpoint, target_value)

    # VI.B and the aggregate stress claims in VII. Signed differences are full minus QARC.
    for field, targets in {
        QUALITY: ("34.55", "34.74"), LOSS: ("0.508", "0.351"), GAPS: ("27.91", "14.22"),
        "interruption_duration_per_hour_s": ("20.35", "13.08"),
        "time_to_first_interruption_s": ("132.0", "255.3"),
        WINDOWS: ("44.7", "57.1"), EPISODES: ("28.7", "72.0"),
        LATENCY: ("457.18", "458.53"), TAIL: ("483.13", "484.73"),
        PRESSURE: ("0.028", "0.053"), ENERGY: ("7.11", "9.09"),
    }.items():
        means(field, *targets)
    for field, target in ((LOSS, "-30.9"), (GAPS, "-49.0"), (ENERGY, "28.0")):
        relative = 100 * (fmean(values(FULL, field)) / fmean(values(BASE, field)) - 1)
        printed(f"Relative change in {field} (%)", relative, target)
    contrast(QUALITY, "0.194", 1, ("0.039", "0.357"))
    contrast(LOSS, "-0.157", -1, ("-0.189", "-0.122"))
    contrast(GAPS, "-13.69", -1, ("-15.86", "-11.36"))
    contrast(WINDOWS, "12.4", 1, ("4.9", "20.1"))
    contrast(EPISODES, "43.3", 1, ("31.0", "55.0"))
    for field in (LATENCY, TAIL, PRESSURE, ENERGY):
        contrast(field, sign=0 if field in (LATENCY, TAIL) else 1)
    print("PASS  VI.B and VII: means, relative changes, paired gains and interval signs")

    # VI.C. The archive starts its adjacent PPO contrasts at GOP versus rate/FPS.
    means(GAPS, "27.91", "23.07", other=RATE)
    means(WINDOWS, "44.7", "56.8", other=RATE)
    printed("Rate/FPS vs QARC", fmean(values(RATE, QUALITY)) - fmean(values(BASE, QUALITY)), "-0.285")
    contrast(QUALITY, "0.159", 1, ("0.099", "0.219"), left=GOP, right=RATE)
    for left, right, effects in (
        (GOP, RATE, {LOSS: "0.049", GAPS: "1.57"}),
        (RADIO, GOP, {LOSS: "-0.033", GAPS: "-2.29", ENERGY: "-0.595", LATENCY: "1.74"}),
        (POWER, RADIO, {QUALITY: "0.287", LOSS: "-0.082", GAPS: "-6.06", EPISODES: "19.7",
                        ENERGY: "2.47", PRESSURE: "0.010"}),
        (FULL, POWER, {LOSS: "-0.026", GAPS: "-2.07", RECOVERY: "-44", P95: "-62", EPISODES: "5.7"}),
    ):
        for field, target in effects.items():
            contrast(field, target, -1 if target.startswith("-") else 1, left=left, right=right,
                     scale=1000 if field in (RECOVERY, P95) else None)
    contrast(PRESSURE, sign=1, left=RADIO, right=GOP)
    contrast(GAPS, bounds=("-2.99", "-1.19"), right=POWER)
    contrast(QUALITY, "-0.011", 0, ("-0.034", "0.012"), right=POWER)
    contrast(ENERGY, "-0.054", 0, ("-0.414", "0.361"), right=POWER)
    reductions = {b: fmean(values(a, GAPS)) - fmean(values(b, GAPS))
                  for a, b in zip(METHODS, METHODS[1:])}
    require(max(reductions, key=reductions.get) == POWER, "Largest continuity gain changed")
    print("PASS  VI.C and VII: nested capabilities, largest incremental gain and IDR effects")

    # VI.D. The P90 uses linear interpolation across the ordered episode values.
    for method, med, p90, coverage in ((BASE, "26", "44", "49.9"), (FULL, "12", "24", "66.9")):
        gaps = values(method, GAPS)
        printed(f"{method} median interruptions", median(gaps), med)
        printed(f"{method} P90 interruptions", quantiles(gaps, n=10, method="inclusive")[-1], p90)
        printed(f"{method} median coverage", 100 * median(values(method, WINDOWS)), coverage)
        zeros = Counter(k[2] for k, r in data[method].items() if r[WINDOWS] == 0)
        expected = {DECODER: 50, UART: 30} if method == BASE else {DECODER: 50}
        require(zeros == expected, f"{method} zero-window distribution changed: {zeros}")
    means(RECOVERY, "0.529", "0.639")
    contrast(RECOVERY, sign=1)
    require(set(values(BASE, "mean_gop")) == {3}, "Unexpected baseline GOP")
    require(max(values(FULL, "mean_gop")) > 3, "No evidence of longer GOPs")
    print("PASS  VI.D: medians, P90, mean recovery and IDR comparison")
    print("NOTE  Zero feasible-window coverage: all 50 decoder-recovery episodes in each")
    print("      method, plus 30 of the 50 UART-congestion episodes for QARC-DECT only.")

    # VI.E. Route-specific differences pair 5 training seeds with 10 evaluation seeds.
    for route, gaps, quality, before, after in (
        (SWEEP, "-9.20", "0.36", "58", "98"),
        (RF, "-17.24", "0.31", "34", "98"),
        (BURST, "-9.84", "0.52", "52", "98"),
        (DECODER, "-23.44", "-0.33", "0", "0"),
        (UART, "-11.12", None, "24", "96"),
        (MIXED, "-11.28", "0.35", "4", "42"),
    ):
        contrast(GAPS, gaps, -1, route=route)
        contrast(LOSS, sign=-1, route=route)
        contrast(QUALITY, quality, {UART: 0, DECODER: -1}.get(route, 1), route=route)
        means(EPISODES, before, after, route)
    means(LOSS, "1.218", "0.826", DECODER)
    means(GAPS, "48.96", "25.52", DECODER)
    means(ENERGY, "7.08", "12.17", DECODER)
    means(WINDOWS, "73.1", "71.3", SWEEP)
    contrast(WINDOWS, sign=0, bounds=("-7.1", "3.5"), route=SWEEP)
    for method in METHODS:
        for field in (EPISODES, WINDOWS):
            require(set(values(method, field, DECODER)) == {0}, f"{method} recovery {field}")
        require(min(values(method, LOSS, DECODER)) > 0.005, f"{method} recovery loss")
    print("PASS  VI.E and VII: route effects, interval signs, window and episode feasibility")
    print("Scope: archived episode summaries and interval endpoints. No new bootstrap or policy replay.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results", help="Archived CSV directory")
    audit(*load(parser.parse_args().results))
