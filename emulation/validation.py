"""Recalculate paired metrics from independent run summaries and action logs."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
KEYS = {(capture, gop, seed) for capture in "DE" for gop in (3, 6, 9)
        for seed in (101, 202, 303, 404, 505)}


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["capture"], int(row["initial_gop"]), int(row["training_seed"])


def load_branch(folder):
    runs = {}
    actions = {}
    for row in rows(folder / "runs.csv"):
        k = key(row)
        values = float(row["received_kbps"]), float(row["mean_recovery_ms"])
        if k not in KEYS or k in runs or not all(math.isfinite(x) and x >= 0 for x in values):
            raise ValueError(f"Invalid or duplicate run: {k}")
        runs[k] = values
    for row in rows(folder / "actions.csv"):
        k = key(row)
        t, a = int(row["epoch"]), int(row["action_index"])
        if k not in KEYS or (k,t) in actions or t not in range(60) or a not in range(150):
            raise ValueError(f"Invalid or duplicate decision: {k}, {t}")
        actions[k,t] = a
    if runs.keys() != KEYS or len(actions) != 60 * len(KEYS):
        raise ValueError("Expected 30 runs and 1,800 unique decisions per branch")
    return runs, actions


def compare(reference, simulator):
    ref, a = load_branch(reference)
    sim, b = load_branch(simulator)
    for capture in "DE":
        for gop in (3, 6, 9, None):
            keys = sorted(k for k in KEYS if k[0] == capture and gop in (None, k[1]))
            matches = sum(a[k,t] == b[k,t] for k in keys for t in range(60))
            errors = [mean(abs(ref[k][i] - sim[k][i]) for k in keys) for i in (0,1)]
            print(capture, gop or "All", *errors, matches, 60*len(keys))
    return sum(a[k] == b[k] for k in a), len(a)


def reported():
    data = rows(HERE / "closed_loop.csv")
    if len(data) != 6 or {(r["capture"], int(r["initial_gop"])) for r in data} != {k[:2] for k in KEYS}:
        raise ValueError("Missing or repeated capture/GOP combination")
    if any(not 0 <= int(r["matches"]) <= int(r["decisions"]) == 300 for r in data):
        raise ValueError("Unexpected count")
    return sum(int(r["matches"]) for r in data), sum(int(r["decisions"]) for r in data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--simulator", type=Path)
    args = parser.parse_args()
    if bool(args.reference) != bool(args.simulator):
        parser.error("Provide both branch folders or neither")
    if args.reference:
        print("capture initial_gop bitrate_mae_kbps recovery_mae_ms matches decisions")
        matches, total = compare(args.reference, args.simulator)
    else:
        print("Reported counts from Tables X and XI (aggregate check only)")
        matches, total = reported()
    print(f"Agreement: {matches}/{total} ({100*matches/total:.1f}%)")
