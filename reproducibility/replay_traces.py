"""Replay the released action traces through the simulator, without learned weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from budgeted_environment import (BUDGETED_ACTIONS, BUDGETED_QARC_BITRATES_KBPS,
                                  BudgetedDectH264Env)
from environment import LONG_STRESS_ROUTES
from evaluate_long_horizon import long_budgets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-mask", action="store_true",
                        help="Also rerun the predictive planner for the logged PPO actions")
    parser.add_argument("--check-summary", action="store_true",
                        help="Also compare 40 fields per replayed episode (requires PyTorch imports)")
    args = parser.parse_args()
    settings = json.loads((ROOT / "configs/experiment.json").read_text(encoding="utf-8"))
    ppo, qarc = settings["budgeted_dmprl"], settings["budgeted_qarc"]
    trace = pd.read_csv(ROOT / "results/long_horizon_stress_representative_traces.csv.gz",
                        float_precision="round_trip")
    fields = ["algorithm", "training_seed", "evaluation_seed", "route"]
    if args.check_summary:
        from evaluate_budgeted import extended_summary, mark_feasible
        episodes = pd.read_csv(ROOT / "results/long_horizon_stress_episodes.csv",
                               float_precision="round_trip").set_index(fields, verify_integrity=True)
    groups = trace.groupby(fields, sort=False)
    expected = {(m, 101, 4101, r) for m in ("full", "qarc_dect") for r in LONG_STRESS_ROUTES}
    if set(groups.groups) != expected or len(trace) != 21600:
        raise ValueError("Unexpected representative trace grid")
    horizon = 1800
    count = 0
    for (method, training_seed, seed, route), part in groups:
        part = part.sort_values("time_s").reset_index(drop=True)
        np.testing.assert_array_equal(part.time_s.to_numpy(), np.arange(horizon))
        env = BudgetedDectH264Env(seed, horizon=horizon, route=route, budgets=long_budgets(horizon))
        env.reset()
        rows = []
        for t, item in enumerate(part.itertuples(index=False)):
            if method == "full":
                # These are the executed actions. In replay mode, do not infer
                # choices or substitute a new policy for the missing originals.
                action = int(item.budgeted_action_index)
                if not 0 <= action < len(BUDGETED_ACTIONS) or item.budgeted_action_index != action:
                    raise ValueError(f"Bad action index at {route}, epoch {t}")
                if args.check_mask:
                    mask, _, _ = env.dynamic_plan(ppo)
                    if not mask[action]:
                        raise ValueError(f"Archived action excluded at {route}, epoch {t}")
                else:
                    mask = np.ones(len(BUDGETED_ACTIONS), dtype=bool)
                _, _, _, done, metrics = env.step_budgeted(action, ppo, action_mask=mask)
            else:
                index = BUDGETED_QARC_BITRATES_KBPS.index(item.target_bitrate_kbps)
                _, _, _, done, metrics = env.step_budgeted_qarc(index, qarc)
            if bool(done) != (t == horizon - 1):
                raise ValueError(f"Unexpected episode end at {route}, epoch {t}")
            rows.append(metrics)
        generated = pd.DataFrame(rows)
        numeric = list(generated.select_dtypes(include="number"))
        if not {"mean_latency_ms", "lost_frames", "psnr_y_db", "rf_energy_mj",
                "gap_count_gt_500ms", "generated_frames"} <= set(numeric):
            raise ValueError("Required simulation fields missing")
        for field in numeric:
            np.testing.assert_allclose(generated[field], part[field], rtol=1e-10, atol=1e-10,
                                       equal_nan=False, err_msg=f"{method}, {route}, {field}")
        for field in ("source", "profile", "drop_mode", "route"):
            np.testing.assert_array_equal(generated[field], part[field])
        if args.check_summary:
            if method == "full":
                # In the standard evaluation the actor is invoked every second.
                # This flag says nothing about which action that actor would choose.
                np.testing.assert_array_equal(part.rl_intervention, np.ones(horizon))
                for row in rows:
                    row["rl_intervention"] = 1
            summary = extended_summary(rows)
            summary["episode_horizon_s"] = horizon
            summary["feasible"] = mark_feasible(pd.DataFrame([summary]), long_budgets(horizon)).iloc[0]
            ref = episodes.loc[(method, training_seed, seed, route)]
            if set(ref.index) != set(summary) or len(summary) != 40:
                raise ValueError(f"Unexpected episode schema for {route}")
            for field, value in summary.items():
                np.testing.assert_allclose(value, ref[field], rtol=1e-10, atol=1e-10,
                                           equal_nan=False, err_msg=f"{method}, {route}, {field}")
        count += len(numeric) * horizon
        print(f"PASS {method} {route}: {horizon} steps, {len(numeric)} numeric fields", flush=True)
    print(f"PASS {len(trace):,} steps and {count:,} numeric comparisons. Planner check: {args.check_mask}.")
    if args.check_summary:
        print("PASS 12 episode summaries, 40 fields each.")
    print("This verifies environment responses to logged inputs, not learned action selection.")


if __name__ == "__main__":
    main()
