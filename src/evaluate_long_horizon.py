"""Long-horizon paired stress evaluation and nested capability analysis."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from budgeted_environment import CAPABILITY_LEVELS
from environment import LONG_STRESS_ROUTES


METHOD_ORDER = ("qarc_dect",) + CAPABILITY_LEVELS
PAIR_KEYS = ["training_seed", "evaluation_seed", "route"]
SUMMARY_METRICS = (
    "psnr_y_db",
    "decoded_fps",
    "frame_loss_rate",
    "mean_latency_ms",
    "p95_latency_ms",
    "p99_latency_ms",
    "p95_queue_pressure",
    "p99_queue_pressure",
    "gap_count_gt_500ms",
    "interruptions_per_hour",
    "interruption_duration_per_hour_s",
    "time_to_first_interruption_s",
    "mean_recovery_time_s",
    "p95_recovery_time_s",
    "rolling_feasible_fraction",
    "rf_energy_per_delivered_mbit_mj",
    "feasible",
    "target_bitrate_kbps",
    "tx_power_dbm",
    "mean_target_fps",
    "mean_gop",
    "mean_aggregation",
    "forced_idr_rate",
)


def long_budgets(horizon: int) -> dict[str, float]:
    return {
        "decoded_frame_loss": 0.005,
        "mean_latency_ms": 459.0,
        "queue_overload": 0.002,
        "continuity_gaps": horizon / 180.0,
    }


def paired_table(
    episodes: pd.DataFrame,
    left: str,
    right: str,
    metrics: tuple[str, ...],
    rng: np.random.Generator,
) -> list[dict[str, float | str]]:
    left_frame = episodes[episodes.algorithm == left].sort_values(PAIR_KEYS)
    right_frame = episodes[episodes.algorithm == right].sort_values(PAIR_KEYS)
    if left_frame[PAIR_KEYS].to_records(index=False).tolist() != right_frame[
        PAIR_KEYS
    ].to_records(index=False).tolist():
        raise ValueError(f"unmatched episodes for {left} and {right}")
    rows: list[dict[str, float | str]] = []
    for metric in metrics:
        difference = left_frame[metric].to_numpy() - right_frame[metric].to_numpy()
        clusters = left_frame["training_seed"].to_numpy()
        low, high = hierarchical_bootstrap_interval(difference, clusters, rng)
        rows.append(
            {
                "left": left,
                "right": right,
                "metric": metric,
                "mean_difference": float(difference.mean()),
                "ci95_low": low,
                "ci95_high": high,
            }
        )
    return rows


def hierarchical_bootstrap_interval(
    difference: np.ndarray,
    clusters: np.ndarray,
    rng: np.random.Generator,
    samples: int = 10_000,
) -> tuple[float, float]:
    """Paired two-stage bootstrap over policies and episodes within policies."""
    cluster_ids = np.unique(clusters)
    grouped = {cluster: difference[clusters == cluster] for cluster in cluster_ids}
    estimates = np.empty(samples, dtype=float)
    for index in range(samples):
        selected_clusters = rng.choice(cluster_ids, size=len(cluster_ids), replace=True)
        cluster_means = []
        for cluster in selected_clusters:
            values = grouped[cluster]
            sampled = rng.choice(values, size=len(values), replace=True)
            cluster_means.append(float(sampled.mean()))
        estimates[index] = float(np.mean(cluster_means))
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def aggregate_summary(episodes: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    for algorithm in METHOD_ORDER:
        group = episodes[episodes.algorithm == algorithm]
        row: dict[str, float | str | int] = {
            "algorithm": algorithm,
            "episodes": len(group),
            "modeled_hours": len(group) * group.episode_horizon_s.iloc[0] / 3600.0,
        }
        for metric in SUMMARY_METRICS:
            row[metric] = float(group[metric].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def route_summary(episodes: pd.DataFrame) -> pd.DataFrame:
    metrics = (
        "psnr_y_db",
        "frame_loss_rate",
        "interruptions_per_hour",
        "mean_recovery_time_s",
        "p99_latency_ms",
        "rolling_feasible_fraction",
        "rf_energy_per_delivered_mbit_mj",
        "feasible",
    )
    return (
        episodes.groupby(["algorithm", "route"], sort=False)[list(metrics)]
        .mean()
        .reset_index()
    )


def evaluate_training_seed(
    training_seed: int,
    evaluation_seeds: list[int],
    routes: list[str],
    horizon: int,
    budgets: dict[str, float],
    representative: bool,
) -> tuple[list[dict], list[dict]]:
    """Evaluate all controllers for one training seed in an isolated process."""
    # Only the checkpoint replay path requires the policy and training modules.
    import torch

    from evaluate import add_identifiers
    from evaluate_budgeted import (
        evaluate_ppo_controller,
        evaluate_qarc,
        load_budgeted_ppo,
        load_budgeted_qarc,
    )
    from train_budgeted import ROOT

    torch.set_num_threads(1)
    checkpoint_dir = ROOT / "results" / "checkpoints"
    policies = {}
    for capability in CAPABILITY_LEVELS:
        model, _, settings = load_budgeted_ppo(
            checkpoint_dir
            / f"budgeted_dmprl_stress_{capability}_seed{training_seed}.pt"
        )
        policies[capability] = (model, settings)
    qarc, _, qarc_settings = load_budgeted_qarc(
        checkpoint_dir / f"budgeted_stress_qarc_seed{training_seed}.pt"
    )

    episodes: list[dict] = []
    trace_rows: list[dict] = []
    for route in routes:
        for evaluation_seed in evaluation_seeds:
            for capability in CAPABILITY_LEVELS:
                model, settings = policies[capability]
                rows, episode = evaluate_ppo_controller(
                    capability,
                    model,
                    training_seed,
                    evaluation_seed,
                    route,
                    horizon,
                    settings,
                    budgets,
                    settings["effective_planner_logit_weight"],
                )
                episode["episode_horizon_s"] = horizon
                episodes.append(episode)
                if representative and evaluation_seed == evaluation_seeds[0] and capability == "full":
                    add_identifiers(rows, capability, training_seed, evaluation_seed, route)
                    trace_rows.extend(rows)

            rows, episode = evaluate_qarc(
                qarc,
                training_seed,
                evaluation_seed,
                route,
                horizon,
                qarc_settings,
                budgets,
            )
            episode["algorithm"] = "qarc_dect"
            episode["episode_horizon_s"] = horizon
            episodes.append(episode)
            if representative and evaluation_seed == evaluation_seeds[0]:
                add_identifiers(rows, "qarc_dect", training_seed, evaluation_seed, route)
                trace_rows.extend(rows)
    return episodes, trace_rows


def run_evaluation(
    training_seeds: list[int],
    evaluation_seeds: list[int],
    routes: list[str],
    horizon: int,
    output_prefix: str,
    workers: int = 1,
    episodes_only: bool = False,
) -> pd.DataFrame:
    from evaluate_budgeted import mark_feasible
    from train_budgeted import ROOT

    budgets = long_budgets(horizon)
    episodes: list[dict] = []
    trace_rows: list[dict] = []
    jobs = [
        (
            training_seed,
            evaluation_seeds,
            routes,
            horizon,
            budgets,
            training_seed == training_seeds[0],
        )
        for training_seed in training_seeds
    ]
    if workers <= 1:
        results = [evaluate_training_seed(*job) for job in jobs]
        for index, (seed_episodes, seed_traces) in enumerate(results, start=1):
            episodes.extend(seed_episodes)
            trace_rows.extend(seed_traces)
            print(f"completed training seed {index}/{len(jobs)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as executor:
            futures = {executor.submit(evaluate_training_seed, *job): job[0] for job in jobs}
            for completed, future in enumerate(as_completed(futures), start=1):
                seed_episodes, seed_traces = future.result()
                episodes.extend(seed_episodes)
                trace_rows.extend(seed_traces)
                print(
                    f"completed training seed {completed}/{len(jobs)} "
                    f"(seed={futures[future]})",
                    flush=True,
                )

    frame = pd.DataFrame(episodes)
    frame["feasible"] = mark_feasible(frame, budgets)
    results_dir = ROOT / "results"
    frame.to_csv(results_dir / f"{output_prefix}_episodes.csv", index=False)
    pd.DataFrame(trace_rows).to_csv(
        results_dir / f"{output_prefix}_representative_traces.csv.gz",
        index=False,
        compression="gzip",
    )
    if episodes_only:
        return aggregate_summary(frame)
    return write_statistics(frame, routes, results_dir, output_prefix)


def write_statistics(
    frame: pd.DataFrame,
    routes: list[str],
    results_dir: Path,
    output_prefix: str,
) -> pd.DataFrame:
    """Write all five aggregates from episode rows in the original RNG order."""
    rng = np.random.default_rng(20260904)
    paired_metrics = (
        "psnr_y_db",
        "frame_loss_rate",
        "mean_latency_ms",
        "p99_latency_ms",
        "p99_queue_pressure",
        "interruptions_per_hour",
        "interruption_duration_per_hour_s",
        "time_to_first_interruption_s",
        "mean_recovery_time_s",
        "p95_recovery_time_s",
        "rolling_feasible_fraction",
        "rf_energy_per_delivered_mbit_mj",
        "feasible",
    )
    paired_rows = paired_table(frame, "full", "qarc_dect", paired_metrics, rng)
    route_paired_rows: list[dict[str, float | str]] = []
    for route in routes:
        rows = paired_table(
            frame[frame.route == route], "full", "qarc_dect", paired_metrics, rng
        )
        for row in rows:
            row["route"] = route
        route_paired_rows.extend(rows)
    incremental_rows: list[dict[str, float | str]] = []
    for left, right in zip(CAPABILITY_LEVELS[1:], CAPABILITY_LEVELS[:-1]):
        incremental_rows.extend(paired_table(frame, left, right, paired_metrics, rng))

    summary = aggregate_summary(frame)
    summary.to_csv(results_dir / f"{output_prefix}_summary.csv", index=False)
    route_summary(frame).to_csv(
        results_dir / f"{output_prefix}_routes.csv", index=False
    )
    pd.DataFrame(paired_rows).to_csv(
        results_dir / f"{output_prefix}_paired_vs_qarc.csv", index=False
    )
    pd.DataFrame(route_paired_rows).to_csv(
        results_dir / f"{output_prefix}_paired_by_route.csv", index=False
    )
    pd.DataFrame(incremental_rows).to_csv(
        results_dir / f"{output_prefix}_incremental.csv", index=False
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-seeds", default="101,202,303,404,505")
    parser.add_argument(
        "--evaluation-seeds",
        default="4101,4102,4103,4104,4105,4106,4107,4108,4109,4110",
    )
    parser.add_argument("--routes", default=",".join(LONG_STRESS_ROUTES))
    parser.add_argument("--horizon", type=int, default=1800)
    parser.add_argument("--output-prefix", default="long_horizon_stress")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--episodes-only", action="store_true",
                        help="Save episodes and traces without the publication bootstrap")
    args = parser.parse_args()
    training_seeds = [int(value) for value in args.training_seeds.split(",") if value]
    evaluation_seeds = [int(value) for value in args.evaluation_seeds.split(",") if value]
    routes = [value for value in args.routes.split(",") if value]
    print(
        run_evaluation(
            training_seeds,
            evaluation_seeds,
            routes,
            args.horizon,
            args.output_prefix,
            args.workers,
            args.episodes_only,
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
