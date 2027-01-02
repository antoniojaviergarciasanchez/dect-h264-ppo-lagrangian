"""Run a deterministic planner-only diagnostic on the repository event model."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from budgeted_environment import BudgetedDectH264Env

ROUTES = ("static-near", "static-far", "outbound-dynamic", "roundtrip-dynamic",
          "step-stress", "stress-complexity-bursts")


def simulate(route, seed, horizon):
    settings = json.loads((ROOT / "configs/experiment.json").read_text())["budgeted_dmprl"]
    settings["planner_horizon_s"] = horizon
    env = BudgetedDectH264Env(seed=seed, horizon=180, route=route)
    env.reset(seed=seed, route=route)
    for t in range(180):
        env.rng = np.random.default_rng([seed, t])
        mask, _, forecast = env.dynamic_plan(settings)
        action = int(np.argmax(np.where(mask, forecast["planner_score"], -np.inf)))
        _, _, _, done, m = env.step_budgeted(action, settings, mask)
        yield [route, seed, horizon, t, action, m["frame_loss_rate"], m["mean_latency_ms"],
               m["queue_violation_rate"], m["gap_count_gt_500ms"], m["psnr_y_db"]]
        if done:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=ROUTES, default="static-near")
    parser.add_argument("--seed", type=int, default=4101)
    parser.add_argument("--horizon", type=int, choices=(3,6,9,12,18,24), default=6)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow("route seed horizon_s epoch action_index loss latency_ms overload gaps psnr_y_db".split())
    writer.writerows(simulate(args.route, args.seed, args.horizon))
