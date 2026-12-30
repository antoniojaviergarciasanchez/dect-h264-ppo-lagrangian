"""Audit a new training run relative to the archived paper data, with paired keys."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from run_training import ROOT, PROTOCOLS, SEEDS, names

sys.path.insert(0, str(ROOT / "src"))
from environment import LONG_STRESS_ROUTES
from budgeted_environment import CAPABILITY_LEVELS

METHODS = (*CAPABILITY_LEVELS, "qarc_dect")
KEYS = ["algorithm", "training_seed", "evaluation_seed", "route"]


def compare_logs(run, budget):
    details = []
    for seed in SEEDS:
        for stem in names(seed):
            filename = "training_" + stem + ".csv"
            new = pd.read_csv(run / "results" / filename, float_precision="round_trip")
            ref = pd.read_csv(ROOT / "results" / filename, float_precision="round_trip")
            step = 160 if "qarc" in stem else 1024
            if (list(new.columns) != list(ref.columns)
                    or not np.array_equal(new.interactions, np.arange(step, budget + 1, step))
                    or not np.array_equal(ref.interactions, np.arange(step, 327681, step))):
                raise ValueError(f"{filename}: unexpected columns or update grid")
            if "variant" in new and not (new.variant == "proposed").all():
                raise ValueError(f"Incorrect controller for {stem}")
            columns = (["mean_reward", "actor_loss", "critic_loss", "entropy"]
                       if "qarc" in stem else ["mean_reward", "mean_psnr_y_db", "mean_frame_loss",
                                              "policy_loss", "value_loss", "entropy",
                                              "mean_admissible_actions"])
            if set(new.columns) - {"interactions", "variant"} != set(columns):
                raise ValueError(f"{filename}: unexpected metrics")
            for column in columns:
                a = new[column].to_numpy()
                b = ref[column].to_numpy()[:len(a)]
                if not (np.isfinite(a).all() and np.isfinite(b).all()):
                    raise ValueError(f"{filename}: non-finite {column}")
                different = np.flatnonzero(~np.isclose(a, b, atol=1e-10, rtol=1e-10))
                details.append(dict(model=stem, metric=column, samples=len(a),
                                    mismatches=len(different), max_abs_delta=float(abs(a-b).max()),
                                    first_differing_interaction=(
                                        int(new.interactions.iloc[different[0]]) if len(different) else None)))
    return pd.DataFrame(details)


def episode_data(path, test_seeds, horizon):
    frame = pd.read_csv(path, float_precision="round_trip")
    index = pd.MultiIndex.from_product([METHODS, SEEDS, test_seeds, LONG_STRESS_ROUTES], names=KEYS)
    if (frame.duplicated(KEYS).any() or len(frame) != len(index)
            or not (frame.episode_horizon_s == horizon).all()):
        raise ValueError(f"Missing, duplicate or wrong-duration episodes in {path}")
    frame = frame.set_index(KEYS).sort_index()
    if not frame.index.equals(index.sort_values()):
        raise ValueError(f"Incorrect policy, route or seed grid in {path}")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite values in {path}")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--mode", choices=(*PROTOCOLS, "archive"), required=True)
    args = parser.parse_args()
    if args.mode == "archive":
        if args.run:
            parser.error("Use --mode archive without --run")
        logs = compare_logs(ROOT, PROTOCOLS["full"][0])
        if logs.model.nunique() != 30 or logs.samples.sum() != 96960:
            raise ValueError("Unexpected archive grid")
        print("PASS 30 archived training logs, 18,240 updates, 96,960 finite metric values.")
        print("This is an archive integrity check only. No new training has taken place.")
        return
    if not args.run:
        parser.error("A training run directory is required")
    run = args.run.resolve()
    if run == ROOT:
        parser.error("Use a fresh run, not the reference directory")
    budget, test_seeds, horizon = PROTOCOLS[args.mode]
    logs = compare_logs(run, budget)
    prefix = "long_horizon_stress" if args.mode == "full" else "pilot"
    episodes = episode_data(run / "results" / f"{prefix}_episodes.csv", test_seeds, horizon)
    report = {"mode": args.mode, "policies": int(logs.model.nunique()),
              "training_interactions_per_policy": budget, "episode_seconds": horizon,
              "episodes": len(episodes), "log_entries": int(logs.samples.sum()),
              "log_mismatches": int(logs.mismatches.sum()),
              "atol": 1e-10, "rtol": 1e-10, "compared_historical_episodes": False}
    for label, selection in (
        ("trajectory", logs.metric.str.startswith("mean_")),
        ("optimizer_and_entropy", ~logs.metric.str.startswith("mean_")),
    ):
        report[label] = {"samples": int(logs.samples[selection].sum()),
                         "mismatches": int(logs.mismatches[selection].sum())}
    logs.to_csv(run / "training_deltas.csv", index=False)
    if args.mode == "full":
        original = episode_data(ROOT / "results" / f"{prefix}_episodes.csv", test_seeds, horizon)
        if set(episodes.columns) != set(original.columns):
            raise ValueError("Different episode fields")
        delta = (episodes - original).abs()
        aggregate = episodes.groupby(level="algorithm").mean() - original.groupby(level="algorithm").mean()
        aggregate.to_csv(run / "method_mean_deltas.csv")
        rows = []
        for field in original.columns:
            diff = ~np.isclose(episodes[field], original[field], atol=1e-10, rtol=1e-10)
            rows.append(dict(metric=field, mismatches=int(diff.sum()),
                             max_abs_delta=float(delta[field].max())))
        pd.DataFrame(rows).to_csv(run / "episode_deltas.csv", index=False)
        report.update(compared_historical_episodes=True,
                      episode_mismatches=sum(r["mismatches"] for r in rows))
    else:
        print("PILOT ONLY. The training log comparison covers a prefix of each log.")
        print("The 180-second pilot outcomes are not compared to 1,800-second paper episodes.")
    result = json.dumps(report, indent=2)
    print(result)
    (run / "comparison.json").write_text(result + "\n", encoding="utf-8")
    if args.mode == "full" and (report["log_mismatches"] or report["episode_mismatches"]):
        raise SystemExit("Full run differs from the archive. Inspect the two delta files.")


if __name__ == "__main__":
    main()
