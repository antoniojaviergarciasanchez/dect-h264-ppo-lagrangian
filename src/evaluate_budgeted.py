"""Paired evaluation of budget-aware DMPRL and matched baselines."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from agents import QarcActor, RecurrentMaskedActorCritic
from budgeted_environment import (
    BUDGETED_ACTIONS,
    BUDGETED_OBSERVATION_DIM,
    BUDGETED_QARC_BITRATES_KBPS,
    BudgetedDectH264Env,
)
from environment import FINAL_HOLDOUT_ROUTES
from evaluate import add_identifiers, summarize_episode
from train_budgeted import ROOT, _budgets, controller_plan
from train_shielded import append_observation, load_config, sequence_from_observation


def load_budgeted_ppo(path: Path) -> tuple[RecurrentMaskedActorCritic, int, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    settings = checkpoint["configuration"]
    model = RecurrentMaskedActorCritic(
        BUDGETED_OBSERVATION_DIM,
        len(BUDGETED_ACTIONS),
        settings["hidden_size"],
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, int(checkpoint["seed"]), settings


def load_budgeted_qarc(path: Path) -> tuple[QarcActor, int, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    settings = checkpoint["configuration"]
    model = QarcActor(
        settings["history_length"], action_dim=len(BUDGETED_QARC_BITRATES_KBPS)
    )
    model.load_state_dict(checkpoint["actor_state"])
    model.eval()
    return model, int(checkpoint["seed"]), settings


def extended_summary(
    rows: list[dict], rolling_window_s: int = 180
) -> dict[str, float]:
    summary = summarize_episode(rows)
    generated_frames = float(np.sum([row.get("generated_frames", 0) for row in rows]))
    lost_frames = float(np.sum([row.get("lost_frames", 0) for row in rows]))
    recovery_times = [
        float(value)
        for row in rows
        for value in row.get("recovery_times_s", ())
    ]
    gap_epochs = [
        index for index, row in enumerate(rows) if row["gap_count_gt_500ms"] > 0
    ]
    window = min(rolling_window_s, len(rows))
    rolling_feasible: list[float] = []
    if window > 0:
        for end in range(window, len(rows) + 1):
            block = rows[end - window : end]
            block_generated = float(
                np.sum([row.get("generated_frames", 0) for row in block])
            )
            block_lost = float(
                np.sum([row.get("lost_frames", 0) for row in block])
            )
            block_loss = block_lost / block_generated if block_generated else 0.0
            rolling_feasible.append(
                float(
                    block_loss <= 0.005
                    and np.mean([row["mean_latency_ms"] for row in block]) <= 459.0
                    and np.mean([row["queue_violation_rate"] for row in block]) <= 0.002
                    and np.sum([row["gap_count_gt_500ms"] for row in block]) <= 1.0
                )
            )
    summary.update(
        frame_loss_rate=(lost_frames / generated_frames if generated_frames else 0.0),
        total_generated_frames=generated_frames,
        total_lost_frames=lost_frames,
        p95_latency_ms=float(np.percentile([row["mean_latency_ms"] for row in rows], 95)),
        p99_latency_ms=float(np.percentile([row["mean_latency_ms"] for row in rows], 99)),
        p95_frame_loss=float(np.percentile([row["frame_loss_rate"] for row in rows], 95)),
        p95_queue_pressure=float(
            np.percentile([row["mean_queue_pressure"] for row in rows], 95)
        ),
        p99_queue_pressure=float(
            np.percentile([row["mean_queue_pressure"] for row in rows], 99)
        ),
        interruptions_per_hour=(
            3600.0
            * np.sum([row["gap_count_gt_500ms"] for row in rows])
            / max(len(rows), 1)
        ),
        interruption_duration_per_hour_s=(
            3600.0
            * np.sum([row.get("gap_duration_s", 0.0) for row in rows])
            / max(len(rows), 1)
        ),
        time_to_first_interruption_s=float(gap_epochs[0] if gap_epochs else len(rows)),
        mean_recovery_time_s=float(np.mean(recovery_times)) if recovery_times else 0.0,
        p95_recovery_time_s=(
            float(np.percentile(recovery_times, 95)) if recovery_times else 0.0
        ),
        rolling_feasible_fraction=(
            float(np.mean(rolling_feasible)) if rolling_feasible else 0.0
        ),
        attenuation_event_fraction=float(
            np.mean([row.get("path_loss_offset_db", 0.0) > 0.0 for row in rows])
        ),
        uart_congestion_fraction=float(
            np.mean([row.get("effective_uart_baud", 921_600.0) < 921_600.0 for row in rows])
        ),
        forced_idr_rate=float(np.mean([row.get("force_idr", 0) for row in rows])),
        planner_intervention_rate=float(
            np.mean([row.get("planner_intervention", 0) for row in rows])
        ),
        mean_aggregation=float(np.mean([row["aggregation"] for row in rows])),
        mean_gop=float(np.mean([row["gop"] for row in rows])),
        mean_target_fps=float(np.mean([row["target_fps"] for row in rows])),
        rl_intervention_rate=float(
            np.mean([row.get("rl_intervention", 0) for row in rows])
        ),
    )
    return summary


def evaluate_ppo_controller(
    algorithm: str,
    model: RecurrentMaskedActorCritic,
    training_seed: int,
    evaluation_seed: int,
    route: str,
    horizon: int,
    settings: dict,
    budgets: dict[str, float],
    planner_weight: float,
    recovery_gate: bool = False,
) -> tuple[list[dict], dict]:
    env = BudgetedDectH264Env(
        evaluation_seed, horizon=horizon, route=route, budgets=budgets
    )
    observation = env.budgeted_observation(env.reset())
    history = sequence_from_observation(observation, settings["history_length"])
    rows = []
    for _ in range(horizon):
        if recovery_gate:
            mask, bias, forecasts = env.dynamic_plan(
                settings, planner_weight=planner_weight
            )
            planner_action = int(np.argmax(forecasts["planner_score"]))
            remaining = env._remaining_budget_features()[:4]
            invoke_rl = bool(
                remaining.min() < settings["gate_budget_threshold"]
                or not env.decoder_synchronized
                or env.previous_metrics["loss"] > 0.0
                or env.previous_metrics["gap"] > 0.0
                or env.previous_metrics["queue_pressure"]
                > settings["gate_queue_pressure"]
            )
        else:
            mask, bias = controller_plan(env, settings, planner_weight)
            planner_action = -1
            invoke_rl = True
        with torch.no_grad():
            distribution, _ = model.distribution_and_value(
                torch.as_tensor(history[None, :], dtype=torch.float32),
                torch.as_tensor(mask[None, :], dtype=torch.bool),
                torch.as_tensor(bias[None, :], dtype=torch.float32),
            )
            actor_action = int(torch.argmax(distribution.logits, dim=-1).item())
        action = actor_action if invoke_rl else planner_action
        observation, _, _, done, metrics = env.step_budgeted(
            action, settings, action_mask=mask
        )
        metrics["rl_intervention"] = int(invoke_rl)
        history = append_observation(history, observation)
        rows.append(metrics)
        if done:
            break
    summary = extended_summary(rows)
    summary.update(
        algorithm=algorithm,
        training_seed=training_seed,
        evaluation_seed=evaluation_seed,
        route=route,
    )
    return rows, summary


def evaluate_planner(
    training_seed: int,
    evaluation_seed: int,
    route: str,
    horizon: int,
    settings: dict,
    budgets: dict[str, float],
) -> tuple[list[dict], dict]:
    env = BudgetedDectH264Env(
        evaluation_seed, horizon=horizon, route=route, budgets=budgets
    )
    env.reset()
    rows = []
    for _ in range(horizon):
        mask, _, forecasts = env.dynamic_plan(settings)
        action = int(np.argmax(forecasts["planner_score"]))
        _, _, _, done, metrics = env.step_budgeted(action, settings, action_mask=mask)
        rows.append(metrics)
        if done:
            break
    summary = extended_summary(rows)
    summary.update(
        algorithm="dynamic_planner_only",
        training_seed=training_seed,
        evaluation_seed=evaluation_seed,
        route=route,
    )
    return rows, summary


def evaluate_qarc(
    model: QarcActor,
    training_seed: int,
    evaluation_seed: int,
    route: str,
    horizon: int,
    settings: dict,
    budgets: dict[str, float],
) -> tuple[list[dict], dict]:
    env = BudgetedDectH264Env(
        evaluation_seed, horizon=horizon, route=route, budgets=budgets
    )
    env.reset()
    history = np.zeros((7, settings["history_length"]), dtype=np.float32)
    history = env.budgeted_qarc_state(history)
    rows = []
    for _ in range(horizon):
        with torch.no_grad():
            logits = model(torch.as_tensor(history[None, :], dtype=torch.float32))
            action = int(torch.argmax(logits, dim=-1).item())
        _, _, _, done, metrics = env.step_budgeted_qarc(action, settings)
        history = env.budgeted_qarc_state(history)
        rows.append(metrics)
        if done:
            break
    summary = extended_summary(rows)
    summary.update(
        algorithm="qarc_dect_extended",
        training_seed=training_seed,
        evaluation_seed=evaluation_seed,
        route=route,
    )
    return rows, summary


def mark_feasible(frame: pd.DataFrame, budget: dict[str, float]) -> pd.Series:
    return (
        (frame["frame_loss_rate"] <= budget["decoded_frame_loss"])
        & (frame["mean_latency_ms"] <= budget["mean_latency_ms"])
        & (frame["queue_violation_rate"] <= budget["queue_overload"])
        & (frame["gap_count_gt_500ms"] <= budget["continuity_gaps"])
    ).astype(float)


def bootstrap_interval(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    indices = rng.integers(0, len(values), size=(10_000, len(values)))
    samples = values[indices].mean(axis=1)
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def run_evaluation(
    training_seeds: list[int], evaluation_seeds: list[int], output_prefix: str
) -> pd.DataFrame:
    config = load_config()
    horizon = int(config["episode_horizon"])
    budgets = _budgets(config)
    checkpoint_dir = ROOT / "results" / "checkpoints"
    episodes: list[dict] = []
    steps: list[dict] = []
    for training_seed in training_seeds:
        proposed, _, proposed_settings = load_budgeted_ppo(
            checkpoint_dir / f"budgeted_dmprl_proposed_seed{training_seed}.pt"
        )
        for key in (
            "gate_budget_threshold",
            "gate_queue_pressure",
        ):
            proposed_settings[key] = config["budgeted_dmprl"][key]
        no_planner, _, no_planner_settings = load_budgeted_ppo(
            checkpoint_dir / f"budgeted_dmprl_no_planner_seed{training_seed}.pt"
        )
        qarc, _, qarc_settings = load_budgeted_qarc(
            checkpoint_dir / f"budgeted_qarc_seed{training_seed}.pt"
        )
        for route in FINAL_HOLDOUT_ROUTES:
            for evaluation_seed in evaluation_seeds:
                evaluations = (
                    evaluate_ppo_controller(
                        "budgeted_dmprl",
                        proposed,
                        training_seed,
                        evaluation_seed,
                        route,
                        horizon,
                        proposed_settings,
                        budgets,
                        proposed_settings["effective_planner_logit_weight"],
                        bool(config["budgeted_dmprl"]["inference_recovery_gate"]),
                    ),
                    evaluate_ppo_controller(
                        "recurrent_ppo_no_planner",
                        no_planner,
                        training_seed,
                        evaluation_seed,
                        route,
                        horizon,
                        no_planner_settings,
                        budgets,
                        0.0,
                        False,
                    ),
                    evaluate_planner(
                        training_seed,
                        evaluation_seed,
                        route,
                        horizon,
                        proposed_settings,
                        budgets,
                    ),
                    evaluate_qarc(
                        qarc,
                        training_seed,
                        evaluation_seed,
                        route,
                        horizon,
                        qarc_settings,
                        budgets,
                    ),
                )
                for rows, episode in evaluations:
                    add_identifiers(
                        rows,
                        str(episode["algorithm"]),
                        training_seed,
                        evaluation_seed,
                        route,
                    )
                    steps.extend(rows)
                    episodes.append(episode)

    frame = pd.DataFrame(episodes)
    frame["feasible"] = mark_feasible(frame, budgets)
    step_frame = pd.DataFrame(steps)
    metrics = (
        "psnr_y_db",
        "decoded_fps",
        "frame_loss_rate",
        "mean_latency_ms",
        "p95_latency_ms",
        "gap_count_gt_500ms",
        "rf_energy_per_delivered_mbit_mj",
        "feasible",
        "target_bitrate_kbps",
        "tx_power_dbm",
        "mean_target_fps",
        "mean_gop",
        "mean_aggregation",
        "forced_idr_rate",
        "rl_intervention_rate",
    )
    summary_rows = []
    for algorithm, group in frame.groupby("algorithm", sort=False):
        row: dict[str, float | int | str] = {"algorithm": algorithm, "episodes": len(group)}
        for metric in metrics:
            row[metric] = float(group[metric].mean())
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)

    reference = frame[frame.algorithm == "qarc_dect_extended"].sort_values(
        ["training_seed", "evaluation_seed", "route"]
    )
    proposed = frame[frame.algorithm == "budgeted_dmprl"].sort_values(
        ["training_seed", "evaluation_seed", "route"]
    )
    rng = np.random.default_rng(20260903)
    paired_rows = []
    for metric in metrics:
        difference = proposed[metric].to_numpy() - reference[metric].to_numpy()
        low, high = bootstrap_interval(difference, rng)
        paired_rows.append(
            {
                "metric": metric,
                "mean_difference": float(difference.mean()),
                "ci95_low": low,
                "ci95_high": high,
            }
        )

    results_dir = ROOT / "results"
    frame.to_csv(results_dir / f"{output_prefix}_episodes.csv", index=False)
    step_frame.to_csv(
        results_dir / f"{output_prefix}_steps.csv.gz", index=False, compression="gzip"
    )
    summary.to_csv(results_dir / f"{output_prefix}_summary.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(
        results_dir / f"{output_prefix}_paired_vs_qarc.csv", index=False
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-seeds", default="101,202,303,404,505")
    parser.add_argument("--evaluation-seeds", default="3101,3102,3103,3104,3105,3106,3107,3108,3109,3110")
    parser.add_argument("--output-prefix", default="budgeted_evaluation")
    args = parser.parse_args()
    training_seeds = [int(value) for value in args.training_seeds.split(",")]
    evaluation_seeds = [int(value) for value in args.evaluation_seeds.split(",")]
    print(run_evaluation(training_seeds, evaluation_seeds, args.output_prefix).to_string(index=False))


if __name__ == "__main__":
    main()
