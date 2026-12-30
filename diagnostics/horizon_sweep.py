"""Reproduce the planner-only horizon sweep with a versioned simulator."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np


HORIZONS = (3, 6, 9, 12, 18, 24)
SEEDS = range(4101, 4111)
EPOCHS = 180
BURST = {"legacy": "final-burst-motion", "current": "stress-complexity-bursts"}
FILES = ("src/environment.py", "src/budgeted_environment.py", "configs/experiment.json")
# SHA-256 after decoding UTF-8, normalizing line endings and trimming trailing whitespace.
DIGESTS = {
    "legacy": (
        "8aca8dfa91777105ce73c1bc275bfd8fba91d67fd11ab131d0441baf8f89bbfc",
        "fa5bbc1c7e4f49cba554cac762e6c5114b141385810c8671fd9dcd2ce20bec82",
        "e9a13df6102480e88010a419bbce6f07eea8245cf21e37e972ebf68c857e8963",
    ),
    "current": (
        "9d08f24f60a53baf2c1fe71ad7f458ae6561b6732633d7ecc3ca78cbc0f683e8",
        "caba70392e110c6e99285ff171613328da90b633c2568183eaff9da0b0aed928",
        "f69b1a1fe94bc93ff7ee3872160aa73b8f4481beaf2b7dbf25a7f34487136d4e",
    ),
}


def verify_repo(repo, protocol):
    for name, digest in zip(FILES, DIGESTS[protocol]):
        content = (repo / name).read_text(encoding="utf-8").rstrip()
        if hashlib.sha256(content.encode("utf-8")).hexdigest() != digest:
            raise ValueError(f"{name} does not match the {protocol} model")


def load_model(repo):
    global Environment, settings
    sys.path.insert(0, str(repo / "src"))
    from budgeted_environment import BudgetedDectH264Env
    from environment import TEST_ROUTES

    Environment = BudgetedDectH264Env
    settings = json.loads((repo / FILES[2]).read_text(encoding="utf-8"))["budgeted_dmprl"]
    return tuple(TEST_ROUTES)


def episode(task):
    route, seed, horizon, fixed = task
    cfg = dict(settings, planner_horizon_s=horizon)
    env = Environment(seed=seed, horizon=EPOCHS, route=route)
    env.reset(seed=seed, route=route)
    samples = np.empty((EPOCHS, 5), dtype=np.float64)
    for t in range(EPOCHS):
        env.rng = np.random.default_rng([seed, t])
        mask, _, forecast = env.dynamic_plan(cfg)
        # In this full-capability controller a duplicate has identical PHY
        # forecasts to its representative, and IDR filtering never empties
        # a nonempty set. A fallback is the only possible action if all
        # candidates fail the three tests, so its score cannot affect selection.
        if fixed and not np.any(
            (forecast["loss"] <= cfg["hard_maximum_loss"])
            & (forecast["latency_ms"] <= cfg["hard_maximum_latency_ms"])
            & (forecast["queue_pressure"] <= cfg["hard_maximum_queue_pressure"])
        ):
            from budgeted_environment import BUDGETED_ACTIONS
            fallback = next(i for i, a in enumerate(BUDGETED_ACTIONS)
                            if a.profile_index == 1 and a.mcs == 3 and a.force_idr)
            mask[:] = False
            mask[fallback] = True
        score = np.where(mask, forecast["planner_score"], -np.inf)
        if not np.isfinite(score).any():
            raise RuntimeError(f"No finite admissible score for {task} at epoch {t}")
        action = int(np.argmax(score))
        _, _, _, done, m = env.step_budgeted(action, cfg, mask)
        if bool(done) != (t == EPOCHS - 1):
            raise RuntimeError(f"Unexpected episode length for {task} at epoch {t}")
        samples[t] = (m["frame_loss_rate"], m["mean_latency_ms"],
                      m["queue_violation_rate"], m["gap_count_gt_500ms"], m["psnr_y_db"])
    loss, delay, queue, _, psnr = (np.mean(column) for column in samples.T)
    gaps = int(samples[:, 3].sum())
    feasible = int(loss <= 0.005 and delay <= 459 and queue <= 0.002 and gaps <= 1)
    return (route, seed, horizon, 100 * loss, delay, 100 * queue, gaps, psnr, feasible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Local repository root")
    parser.add_argument("--protocol", choices=tuple(BURST), required=True)
    parser.add_argument("--burst-route", choices=tuple(BURST.values()),
                        help="Override the sixth route for a matched-route comparison")
    parser.add_argument("--horizons", type=int, nargs="+", choices=HORIZONS, default=HORIZONS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, help="New CSV for episode-level observations")
    parser.add_argument("--fixed-fallback", action="store_true",
                        help="Use the v2 forced IDR action if all physical tests fail")
    args = parser.parse_args()
    if args.fixed_fallback and args.protocol != "current":
        parser.error("Use --fixed-fallback with --protocol current")
    if args.workers < 1 or len(set(args.horizons)) != len(args.horizons):
        parser.error("Use a positive worker count and distinct horizons")
    burst = args.burst_route or BURST[args.protocol]
    if args.protocol == "legacy" and burst != BURST["legacy"]:
        parser.error("The legacy simulator does not implement stress-complexity-bursts")
    if args.output and args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new output file")
    repo = args.repo.resolve()
    try:
        verify_repo(repo, args.protocol)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    routes = load_model(repo) + (burst,)
    tasks = [(r, s, h, args.fixed_fallback) for h in args.horizons for r in routes for s in SEEDS]
    if args.workers == 1:
        rows = list(map(episode, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=load_model,
                                 initargs=(repo,)) as pool:
            rows = list(pool.map(episode, tasks))
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            out = csv.writer(stream)
            out.writerow("route seed H loss lat queue gaps psnr feasible".split())
            out.writerows(rows)

    gamma = settings["planner_discount"]
    summary = csv.writer(sys.stdout, lineterminator="\n")
    summary.writerow("protocol burst_route H weight loss_pct latency_ms queue_pct gaps psnr_db feasible episodes".split())
    for h in args.horizons:
        results = np.array([row[3:] for row in rows if row[2] == h])
        weight = sum(gamma ** k for k in range(1, h))
        summary.writerow(["current-fixed" if args.fixed_fallback else args.protocol, burst, h, weight, *results[:, :5].mean(axis=0),
                          int(results[:, 5].sum()), len(results)])


if __name__ == "__main__":
    main()
