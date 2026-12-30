"""Measure admissible set sizes in the six-second, planner-only current protocol."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np
import horizon_sweep as sweep

H = 6
A = 150
BASE = Path(__file__).resolve().parent
METRICS = ("loss", "lat", "queue", "gaps", "psnr", "feasible")


def count_episode(task):
    route, seed = task
    cfg = dict(sweep.settings, planner_horizon_s=H)
    k = cfg["candidate_top_k"]
    # candidate_top_k is first read after scoring. Temporarily remove that cap,
    # then apply the original NumPy ranking and deterministic action selection.
    all_scores_cfg = dict(cfg, candidate_top_k=A)
    env = sweep.Environment(seed=seed, horizon=sweep.EPOCHS, route=route)
    env.reset(seed=seed, route=route)
    samples = np.empty((sweep.EPOCHS, 5), dtype=np.float64)
    counts = np.empty((sweep.EPOCHS, 2), dtype=np.int64)
    for t in range(sweep.EPOCHS):
        env.rng = np.random.default_rng([seed, t])
        mask, _, forecast = env.dynamic_plan(all_scores_cfg)
        scores = forecast["planner_score"]
        b = int(mask.sum())
        if len(mask) != A or not b or not np.isfinite(scores[mask]).all():
            raise ValueError(f"Invalid candidate set for {task} at {t}")
        if b > k:
            keep = np.flatnonzero(mask)[np.argsort(scores[mask])[-k:]]
            mask = np.zeros_like(mask)
            mask[keep] = True
        counts[t] = b, int(mask.sum())
        action = int(np.argmax(np.where(mask, scores, -np.inf)))
        _, _, _, done, m = env.step_budgeted(action, cfg, mask)
        if bool(done) != (t == sweep.EPOCHS - 1):
            raise ValueError(f"Unexpected episode length for {task} at {t}")
        samples[t] = (m["frame_loss_rate"], m["mean_latency_ms"],
                      m["queue_violation_rate"], m["gap_count_gt_500ms"], m["psnr_y_db"])
    loss, delay, queue, _, psnr = (np.mean(column) for column in samples.T)
    gaps = int(samples[:, 3].sum())
    feasible = int(loss <= 0.005 and delay <= 459 and queue <= 0.002 and gaps <= 1)
    b, retained = counts.T
    return dict(route=route, seed=seed, H=H, loss=100*loss, lat=delay, queue=100*queue,
                gaps=gaps, psnr=psnr, feasible=feasible, decisions=len(b),
                sum_B=b.sum(), mean_B=b.mean(), max_B=b.max(),
                sum_retained=retained.sum(), mean_retained=retained.mean(),
                max_retained=retained.max(), singletons=(b == 1).sum(),
                capped=(b > k).sum(), sum_pairs=(b*b).sum(),
                sum_comparisons=(b*(b-1)).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--reference", type=Path, default=BASE / "runs" / "current.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists():
        parser.error("Use a positive worker count and a new output file")
    repo = args.repo.resolve()
    sweep.verify_repo(repo, "current")
    routes = sweep.load_model(repo) + (sweep.BURST["current"],)
    tasks = [(r, s) for r in routes for s in sweep.SEEDS]
    with args.reference.open(encoding="utf-8", newline="") as stream:
        data = [x for x in csv.DictReader(stream) if int(x["H"]) == H]
    reference = {(x["route"], int(x["seed"])): x for x in data}
    if len(data) != len(tasks) or set(reference) != set(tasks):
        parser.error("Reference must contain exactly the 60 current H=6 episodes")
    with ProcessPoolExecutor(max_workers=args.workers, initializer=sweep.load_model,
                             initargs=(repo,)) as pool:
        rows = list(pool.map(count_episode, tasks))
    for task, row in zip(tasks, rows):
        for key in METRICS:
            if not np.isclose(row[key], float(reference[task][key]), atol=1e-10, rtol=0):
                raise ValueError(f"Reference mismatch for {task}, metric {key}")
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def total(field):
        return sum(int(row[field]) for row in rows)

    n = total("decisions")
    print(f"Verified {len(tasks)} episodes, {n} decisions, {len(METRICS)} metrics per episode")
    for key in ("B", "retained"):
        print(f"{key}: mean {total('sum_'+key)/n:.8f}, max {max(row['max_'+key] for row in rows)}")
    for key in ("singletons", "capped"):
        print(f"{key}: {total(key)} ({100*total(key)/n:.6f}%)")
    for key in ("sum_pairs", "sum_comparisons"):
        print(f"{key}: {total(key)}, mean {total(key)/n:.8f}")
    print(f"Potential pair reduction: {100*(1-total('sum_pairs')/(A*A*n)):.8f}%")


if __name__ == "__main__":
    main()
