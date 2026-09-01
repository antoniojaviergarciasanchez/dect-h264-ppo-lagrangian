"""Evaluate trained policies on held-out deterministic route profiles."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch

from agents import FactorizedActorCritic, QarcActor
from environment import (
    DectH264Env,
    N_COSTS,
    OBSERVATION_DIM,
    POWER_LEVELS_DBM,
    TEST_ROUTES,
)


ROOT = Path(__file__).resolve().parents[1]


def load_configuration() -> dict[str, Any]:
    with (ROOT / "configs" / "experiment.json").open(encoding="utf-8") as stream:
        return json.load(stream)


def load_ppo(path: Path) -> tuple[FactorizedActorCritic, int]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    probe = DectH264Env(0)
    model = FactorizedActorCritic(OBSERVATION_DIM, probe.rl_action_sizes, N_COSTS)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, int(checkpoint["seed"])


def load_qarc(path: Path, history_length: int) -> tuple[QarcActor, int]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = QarcActor(history_length)
    model.load_state_dict(checkpoint["actor_state"])
    model.eval()
    return model, int(checkpoint["seed"])


def summarize_episode(rows: list[dict[str, Any]]) -> dict[str, float]:
    valid_psnr = [row["psnr_y_db"] for row in rows if row["psnr_y_db"] > 0.0]
    total_rf_energy_mj = float(np.sum([row["rf_energy_mj"] for row in rows]))
    total_delivered_mbit = float(np.sum([row["delivered_bitrate_kbps"] for row in rows])) / 1000.0
    return {
        "reward": float(np.mean([row["reward"] for row in rows])),
        "psnr_y_db": float(np.mean(valid_psnr)) if valid_psnr else 0.0,
        "decoded_fps": float(np.mean([row["decoded_fps"] for row in rows])),
        "frame_loss_rate": float(np.mean([row["frame_loss_rate"] for row in rows])),
        "mean_latency_ms": float(np.mean([row["mean_latency_ms"] for row in rows])),
        "latency_violation_rate": float(np.mean([row["latency_violation_rate"] for row in rows])),
        "mean_queue_pressure": float(np.mean([row["mean_queue_pressure"] for row in rows])),
        "queue_violation_rate": float(np.mean([row["queue_violation_rate"] for row in rows])),
        "gap_count_gt_500ms": float(np.sum([row["gap_count_gt_500ms"] for row in rows])),
        "continuity_cost": float(np.mean([row["cost_continuity"] for row in rows])),
        "rf_energy_mj": total_rf_energy_mj,
        "rf_energy_per_delivered_mbit_mj": (
            total_rf_energy_mj / total_delivered_mbit if total_delivered_mbit > 0.0 else 500.0
        ),
        "target_bitrate_kbps": float(np.mean([row["target_bitrate_kbps"] for row in rows])),
        "mcs": float(np.mean([row["mcs"] for row in rows])),
        "tx_power_dbm": float(np.mean([row["tx_power_dbm"] for row in rows])),
        "distance_m": float(np.mean([row["distance_m"] for row in rows])),
        "scene_complexity": float(np.mean([row["scene_complexity"] for row in rows])),
    }


def evaluate_ppo(
    algorithm: str,
    model: FactorizedActorCritic,
    training_seed: int,
    evaluation_seed: int,
    route: str,
    horizon: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    env = DectH264Env(evaluation_seed, horizon=horizon, route=route)
    obs = env.reset()
    rows = []
    for _ in range(horizon):
        with torch.no_grad():
            action, _, _, _, _ = model.act(torch.as_tensor(obs[None, :], dtype=torch.float32), deterministic=True)
        profile_index, power_index = (int(x) for x in action[0].numpy())
        obs, _, _, done, metrics = env.step((profile_index, 4, power_index))
        rows.append(metrics)
        if done:
            break
    summary = summarize_episode(rows)
    summary.update(
        algorithm=algorithm,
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
    history_length: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    env = DectH264Env(evaluation_seed, horizon=horizon, route=route)
    env.reset()
    history = np.zeros((7, history_length), dtype=np.float32)
    history = env.qarc_state(history)
    rows = []
    for _ in range(horizon):
        with torch.no_grad():
            logits = model(torch.as_tensor(history[None, :], dtype=torch.float32))
            action = int(torch.argmax(logits, dim=-1).item())
        _, _, _, done, metrics = env.step_qarc(action)
        history = env.qarc_state(history)
        rows.append(metrics)
        if done:
            break
    summary = summarize_episode(rows)
    summary.update(
        algorithm="qarc_dect",
        training_seed=training_seed,
        evaluation_seed=evaluation_seed,
        route=route,
    )
    return rows, summary


def evaluate_fixed(
    evaluation_seed: int, route: str, horizon: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    env = DectH264Env(evaluation_seed, horizon=horizon, route=route)
    env.reset()
    action = (0, 4, POWER_LEVELS_DBM.index(13))
    rows = []
    for _ in range(horizon):
        _, _, _, done, metrics = env.step(action)
        rows.append(metrics)
        if done:
            break
    summary = summarize_episode(rows)
    summary.update(
        algorithm="fixed",
        training_seed=0,
        evaluation_seed=evaluation_seed,
        route=route,
    )
    return rows, summary


def add_identifiers(
    rows: list[dict[str, Any]], algorithm: str, training_seed: int, evaluation_seed: int, route: str
) -> None:
    for row in rows:
        row.update(
            algorithm=algorithm,
            training_seed=training_seed,
            evaluation_seed=evaluation_seed,
            route=route,
        )


def confidence_interval(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    if len(values) <= 1:
        return mean, mean, mean
    half = 1.96 * float(np.std(values, ddof=1)) / np.sqrt(len(values))
    return mean, mean - half, mean + half


def create_summary(episodes: pd.DataFrame, budgets: dict[str, float]) -> pd.DataFrame:
    metrics = [
        "reward",
        "psnr_y_db",
        "decoded_fps",
        "frame_loss_rate",
        "mean_latency_ms",
        "latency_violation_rate",
        "mean_queue_pressure",
        "queue_violation_rate",
        "gap_count_gt_500ms",
        "rf_energy_per_delivered_mbit_mj",
        "target_bitrate_kbps",
        "mcs",
        "tx_power_dbm",
    ]
    rows = []
    for (algorithm, route), group in episodes.groupby(["algorithm", "route"], sort=False):
        row: dict[str, Any] = {"algorithm": algorithm, "route": route, "episodes": len(group)}
        for metric in metrics:
            mean, low, high = confidence_interval(group[metric].to_numpy())
            row[metric] = mean
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        row["constraint_satisfaction_rate"] = float(
            np.mean(
                (group["frame_loss_rate"] <= budgets["decoded_frame_loss"])
                & (group["mean_latency_ms"] <= 600.0 * budgets["normalized_mean_latency"])
                & (group["queue_violation_rate"] <= budgets["queue_overload"])
                & (group["continuity_cost"] <= budgets["continuity_gap"])
            )
        )
        rows.append(row)
    return pd.DataFrame(rows)


def paired_differences(episodes: pd.DataFrame, budgets: dict[str, float]) -> pd.DataFrame:
    metrics = (
        "psnr_y_db",
        "decoded_fps",
        "frame_loss_rate",
        "mean_latency_ms",
        "gap_count_gt_500ms",
        "rf_energy_per_delivered_mbit_mj",
    )
    rng = np.random.default_rng(20260901)
    rows = []
    scopes = {
        "all_routes": episodes,
        "dynamic_routes": episodes[
            episodes.route.isin(("outbound-dynamic", "roundtrip-dynamic", "step-stress"))
        ],
    }
    for scope, scoped_episodes in scopes.items():
        proposed = scoped_episodes[scoped_episodes.algorithm == "ppo_lagrangian"].copy()
        reference = scoped_episodes[scoped_episodes.algorithm == "qarc_dect"].copy()
        for frame in (proposed, reference):
            frame["constraint_satisfaction"] = (
                (frame["frame_loss_rate"] <= budgets["decoded_frame_loss"])
                & (frame["mean_latency_ms"] <= 600.0 * budgets["normalized_mean_latency"])
                & (frame["queue_violation_rate"] <= budgets["queue_overload"])
                & (frame["continuity_cost"] <= budgets["continuity_gap"])
            ).astype(float)
        merged = proposed.merge(
            reference,
            on=["training_seed", "evaluation_seed", "route"],
            suffixes=("_proposed", "_qarc"),
        )
        for metric in metrics + ("constraint_satisfaction",):
            difference = (
                merged[f"{metric}_proposed"].to_numpy()
                - merged[f"{metric}_qarc"].to_numpy()
            )
            bootstrap = np.empty(10000)
            for index in range(len(bootstrap)):
                sample = rng.integers(0, len(difference), len(difference))
                bootstrap[index] = np.mean(difference[sample])
            rows.append(
                {
                    "scope": scope,
                    "metric": metric,
                    "paired_episodes": len(difference),
                    "mean_difference_proposed_minus_qarc": float(np.mean(difference)),
                    "bootstrap_ci_low": float(np.percentile(bootstrap, 2.5)),
                    "bootstrap_ci_high": float(np.percentile(bootstrap, 97.5)),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "results" / "checkpoints")
    args = parser.parse_args()
    config = load_configuration()
    horizon = config["episode_horizon"]
    eval_seeds = config["evaluation_seeds"]
    history_length = config["qarc_adaptation"]["history_length"]

    all_steps: list[dict[str, Any]] = []
    all_episodes: list[dict[str, Any]] = []
    selected_training_seeds = set(config["training_seeds"])
    ppo_paths = [path for path in sorted(args.checkpoint_dir.glob("ppo_lagrangian_seed*.pt")) if int(path.stem.split("seed")[-1]) in selected_training_seeds]
    unconstrained_paths = [path for path in sorted(args.checkpoint_dir.glob("ppo_unconstrained_seed*.pt")) if int(path.stem.split("seed")[-1]) in selected_training_seeds]
    qarc_paths = [path for path in sorted(args.checkpoint_dir.glob("qarc_dect_seed*.pt")) if int(path.stem.split("seed")[-1]) in selected_training_seeds]
    if not ppo_paths or not qarc_paths:
        raise RuntimeError("Train PPO-Lagrangian and QARC-DECT checkpoints before evaluation")

    for path in ppo_paths + unconstrained_paths:
        model, training_seed = load_ppo(path)
        algorithm = "ppo_lagrangian" if "ppo_lagrangian" in path.name else "ppo_unconstrained"
        for route in TEST_ROUTES:
            for evaluation_seed in eval_seeds:
                steps, episode = evaluate_ppo(
                    algorithm, model, training_seed, evaluation_seed, route, horizon
                )
                add_identifiers(steps, algorithm, training_seed, evaluation_seed, route)
                all_steps.extend(steps)
                all_episodes.append(episode)

    for path in qarc_paths:
        model, training_seed = load_qarc(path, history_length)
        for route in TEST_ROUTES:
            for evaluation_seed in eval_seeds:
                steps, episode = evaluate_qarc(
                    model, training_seed, evaluation_seed, route, horizon, history_length
                )
                add_identifiers(steps, "qarc_dect", training_seed, evaluation_seed, route)
                all_steps.extend(steps)
                all_episodes.append(episode)

    for route in TEST_ROUTES:
        for evaluation_seed in eval_seeds:
            steps, episode = evaluate_fixed(evaluation_seed, route, horizon)
            add_identifiers(steps, "fixed", 0, evaluation_seed, route)
            all_steps.extend(steps)
            all_episodes.append(episode)

    results_dir = ROOT / "results"
    steps_frame = pd.DataFrame(all_steps)
    episodes_frame = pd.DataFrame(all_episodes)
    summary_frame = create_summary(episodes_frame, config["constraint_budgets"])
    paired_frame = paired_differences(episodes_frame, config["constraint_budgets"])
    steps_frame.to_csv(results_dir / "evaluation_steps.csv", index=False)
    episodes_frame.to_csv(results_dir / "evaluation_episodes.csv", index=False)
    summary_frame.to_csv(results_dir / "evaluation_summary.csv", index=False)
    paired_frame.to_csv(results_dir / "paired_ppo_lagrangian_vs_qarc.csv", index=False)
    print(summary_frame[["algorithm", "route", "psnr_y_db", "frame_loss_rate", "mean_latency_ms", "constraint_satisfaction_rate"]].to_string(index=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
