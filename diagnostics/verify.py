"""Verify Tables VI and XIII and the supplementary planner diagnostics."""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from itertools import product
from pathlib import Path
import math
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REF = HERE / "runs"
ROOT = HERE.parent
NAMES = ("legacy", "current", "matched", "fixed_fallback", "planner_counts")
HORIZONS = (3, 6, 9, 12, 18, 24)
ROUTES = ("static-near", "static-far", "outbound-dynamic", "roundtrip-dynamic",
          "step-stress", "stress-complexity-bursts")
PRINTED = {
    "legacy": [("0.248", "0.0081", "0.73", "34.90")] + [("0.265", "0.0069", "0.80", "34.88")] * 5,
    "current": [("0.260", "0.0081", "0.77", "35.07")] + [("0.271", "0.0069", "0.82", "35.06")] * 5,
}
FEASIBLE = {"legacy": (41, 40, 40, 40, 40, 39), "current": (46, 46, 46, 46, 46, 45)}
COUNTS = [
    ("88.89", 90, "7947.55", "64.68"), ("67.37", 83, "4923.53", "78.12"),
    ("16.65", 34, "324.35", "98.56"), ("17.16", 32, "330.71", "98.53"),
    ("23.02", 64, "866.49", "96.15"), ("43.51", 84, "2422.92", "89.23"),
    ("42.77", 90, "2802.59", "87.54"),
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    data = {(r["route"], int(r["seed"]), int(r["H"])): r for r in rows}
    require(len(data) == len(rows), f"Duplicate keys: {path}")
    return data


def close_rows(a, b, label, keys=None):
    require(a.keys() == b.keys(), f"Different episode keys: {label}")
    for k, row in a.items():
        ref = b[k]
        if keys is None:
            require(row.keys() == ref.keys(), f"Different columns: {label}")
        for field in (keys or row.keys()):
            if field != "route":
                require(math.isclose(float(row[field]), float(ref[field]), abs_tol=1e-10, rel_tol=0),
                        f"Different value: {label} {k} {field}")


def run(legacy, out, workers):
    out.mkdir(parents=True, exist_ok=False)
    for name in NAMES:
        script = "planner_counts.py" if name == "planner_counts" else "horizon_sweep.py"
        cmd = [sys.executable, str(HERE / script), "--workers", str(workers),
               "--repo", str(legacy if name == "legacy" else ROOT), "--output", str(out / (name + ".csv"))]
        if name != "planner_counts":
            cmd.extend(["--protocol", "legacy" if name == "legacy" else "current"])
        if name in {"matched", "fixed_fallback"}:
            cmd.extend(["--burst-route", "final-burst-motion", "--horizons", "6"])
        if name == "fixed_fallback":
            cmd.append("--fixed-fallback")
        subprocess.run(cmd, check=True)


def check(inputs):
    data = {}
    for name in NAMES:
        filename = name + ".csv"
        data[name] = read(inputs / filename)
        routes = ROUTES if name in {"current", "planner_counts"} else ROUTES[:-1] + ("final-burst-motion",)
        required = set(product(routes, range(4101, 4111), HORIZONS if name in PRINTED else (6,)))
        require(data[name].keys() == required, f"Incorrect episode grid: {name}")
        if inputs.resolve() != REF.resolve():
            close_rows(data[name], read(REF / filename), filename)
            print(f"PASS {name}: {len(required)} generated rows match reference files")
        for key, row in data[name].items():
            expected = (float(row["loss"]) <= 0.5 and float(row["lat"]) <= 459
                        and float(row["queue"]) <= 0.2 and float(row["gaps"]) <= 1)
            require(int(row["feasible"]) == expected, f"Feasibility error: {name} {key}")
    for name in PRINTED:
        label = "Table VI (v2.0.0, legacy)" if name == "legacy" else "Supplementary horizon sweep (current)"
        for i, h in enumerate(HORIZONS):
            group = [v for k, v in data[name].items() if k[2] == h]
            entries = tuple(format(statistics.mean(float(r[c]) for r in group), f".{precision}f")
                            for c, precision in zip(("loss", "queue", "gaps", "psnr"), (3, 4, 2, 2)))
            feasible = sum(int(r["feasible"]) for r in group)
            require(entries == PRINTED[name][i] and feasible == FEASIBLE[name][i], f"{label} H={h}")
            require(round(sum(0.94 ** j for j in range(1, h)), 2) ==
                    (1.82, 4.17, 6.12, 7.73, 10.19, 11.89)[i], f"Discount sum at H={h}")
        print(f"PASS {label}: {FEASIBLE[name]} feasible out of 60 at horizons {HORIZONS} s")
    six = {key: value for key, value in data["legacy"].items() if key[2] == 6}
    close_rows(six, data["fixed_fallback"], "legacy versus matched fixed fallback")
    changes = [int(data["matched"][k]["feasible"]) - int(v["feasible"]) for k, v in six.items()]
    require(changes.count(1) == 6 and not changes.count(-1), "Incorrect matched comparison")
    print("PASS Matched routes at 6 s: 40/60 (fixed fallback) -> 46/60 (minimum-cost fallback)")
    counts = data["planner_counts"]
    close_rows(counts, {k: v for k, v in data["current"].items() if k[2] == 6},
               "workload versus current", ("loss", "lat", "queue", "gaps", "psnr", "feasible"))
    for route, expected in zip((*ROUTES, None), COUNTS):
        sub = [v for k, v in counts.items() if not route or k[0] == route]
        def total(field):
            return sum(int(r[field]) for r in sub)
        n = total("decisions")
        pairs = Decimal(total("sum_pairs")) / n
        result = (f'{total("sum_B")/n:.2f}', max(int(r["max_B"]) for r in sub),
                  str(pairs.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
                  f"{100-pairs/225:.2f}")
        require(result == expected, f"Table XIII: {route} {result}")
        if not route:
            require((n, total("sum_pairs"), total("capped"), total("singletons"),
                     total("sum_comparisons")) == (10800, 30267978, 8008, 75, 29806108),
                    "Incorrect screening counts")
    print("PASS Table XIII: 30,267,978 pairs, 87.54% potentially excluded (no timing claim)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=REF, help="CSV directory, defaults to archival checks only")
    parser.add_argument("--rerun", type=Path, help="Generate all CSVs in this NEW directory")
    parser.add_argument("--legacy-repo", type=Path, help="Unpacked v2 checkout at fb866829")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.rerun:
        if not args.legacy_repo or args.workers < 1:
            parser.error("--rerun requires --legacy-repo and a positive worker count")
        run(args.legacy_repo, args.rerun, args.workers)
    if not args.rerun and args.inputs == REF:
        print("Checking archived diagnostic data only. Use --rerun for a fresh simulation.")
    check(args.rerun or args.inputs)


if __name__ == "__main__":
    main()
