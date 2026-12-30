"""Train the budget-aware dynamic model-predictive PPO and QARC baseline."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from agents import QarcActor, QarcCritic, RecurrentMaskedActorCritic
from budgeted_environment import (
    BUDGETED_ACTIONS,
    BUDGETED_OBSERVATION_DIM,
    BUDGETED_QARC_BITRATES_KBPS,
    BUDGETED_VIDEO_PROFILES,
    BudgetedDectH264Env,
)
from train import generalized_advantage
from train_shielded import (
    ROOT,
    append_observation,
    load_config,
    seed_everything,
    sequence_from_observation,
)


def _budgets(config: dict) -> dict[str, float]:
    raw = config["enhanced_constraint_budgets"]
    horizon = int(config["episode_horizon"])
    return {
        "decoded_frame_loss": float(raw["decoded_frame_loss"]),
        "mean_latency_ms": 600.0 * float(raw["normalized_mean_latency"]),
        "queue_overload": float(raw["queue_overload"]),
        "continuity_gaps": horizon * float(raw["continuity_gap"]),
    }


def controller_plan(
    env: BudgetedDectH264Env, settings: dict, planner_weight: float
) -> tuple[np.ndarray, np.ndarray]:
    if planner_weight == 0.0:
        return env.structural_action_mask(settings), np.zeros(
            len(BUDGETED_ACTIONS), dtype=np.float32
        )
    mask, bias, _ = env.dynamic_plan(settings, planner_weight=planner_weight)
    return mask, bias


def train_budgeted_ppo(
    seed: int,
    interactions_override: int | None = None,
    variant: str = "proposed",
    training_route: str = "train-robust",
    capability_level: str = "full",
    output_tag: str | None = None,
) -> Path:
    config = load_config()
    settings = dict(config["budgeted_dmprl"])
    if variant not in ("proposed", "no_planner"):
        raise ValueError(f"unknown variant: {variant}")
    planner_weight = settings["planner_logit_weight"] if variant == "proposed" else 0.0
    settings["training_variant"] = variant
    settings["effective_planner_logit_weight"] = planner_weight
    settings["training_route"] = training_route
    settings["capability_level"] = capability_level
    interaction_budget = settings["interaction_budget"] if interactions_override is None else interactions_override
    n_envs = settings["parallel_environments"]
    rollout_steps = settings["rollout_steps"]
    batch = n_envs * rollout_steps
    if interaction_budget <= 0 or interaction_budget % batch:
        raise ValueError(f"interactions must be a positive multiple of {batch}")
    settings["interaction_budget"] = interaction_budget
    updates = interaction_budget // batch
    horizon = int(config["episode_horizon"])
    history_length = settings["history_length"]
    action_dim = len(BUDGETED_ACTIONS)
    seed_everything(seed)

    envs = [
        BudgetedDectH264Env(
            seed * 70_000 + i,
            horizon=horizon,
            route=training_route,
            budgets=_budgets(config),
        )
        for i in range(n_envs)
    ]
    histories: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    biases: list[np.ndarray] = []
    for env in envs:
        observation = env.budgeted_observation(env.reset())
        histories.append(sequence_from_observation(observation, history_length))
        mask, bias = controller_plan(env, settings, planner_weight)
        masks.append(mask)
        biases.append(bias)
    histories_array = np.stack(histories)
    masks_array = np.stack(masks)
    biases_array = np.stack(biases)

    model = RecurrentMaskedActorCritic(
        BUDGETED_OBSERVATION_DIM, action_dim, settings["hidden_size"]
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"], eps=1e-5)
    log_rows: list[dict[str, float | int | str]] = []

    for update in range(updates):
        states = np.zeros(
            (rollout_steps, n_envs, history_length, BUDGETED_OBSERVATION_DIM),
            dtype=np.float32,
        )
        action_masks = np.zeros((rollout_steps, n_envs, action_dim), dtype=np.bool_)
        action_biases = np.zeros((rollout_steps, n_envs, action_dim), dtype=np.float32)
        actions = np.zeros((rollout_steps, n_envs), dtype=np.int64)
        old_log_probs = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        rewards = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        dones = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        values = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        selected_psnr = []
        selected_loss = []

        for step in range(rollout_steps):
            state_tensor = torch.as_tensor(histories_array, dtype=torch.float32)
            mask_tensor = torch.as_tensor(masks_array, dtype=torch.bool)
            bias_tensor = torch.as_tensor(biases_array, dtype=torch.float32)
            with torch.no_grad():
                distribution, value = model.distribution_and_value(
                    state_tensor, mask_tensor, bias_tensor
                )
                selected = distribution.sample()
            states[step] = histories_array
            action_masks[step] = masks_array
            action_biases[step] = biases_array
            actions[step] = selected.numpy()
            old_log_probs[step] = distribution.log_prob(selected).numpy()
            values[step] = value.numpy()

            next_histories = []
            next_masks = []
            next_biases = []
            for i, env in enumerate(envs):
                observation, reward, _, done, metrics = env.step_budgeted(
                    int(actions[step, i]), settings, action_mask=masks_array[i]
                )
                rewards[step, i] = reward
                dones[step, i] = float(done)
                selected_psnr.append(float(metrics["psnr_y_db"]))
                selected_loss.append(float(metrics["frame_loss_rate"]))
                history = append_observation(histories_array[i], observation)
                mask, bias = controller_plan(env, settings, planner_weight)
                if done:
                    observation = env.budgeted_observation(
                        env.reset(
                            seed=seed * 70_000 + update * n_envs + i + 1,
                            route=training_route,
                        )
                    )
                    history = sequence_from_observation(observation, history_length)
                    mask, bias = controller_plan(env, settings, planner_weight)
                next_histories.append(history)
                next_masks.append(mask)
                next_biases.append(bias)
            histories_array = np.stack(next_histories)
            masks_array = np.stack(next_masks)
            biases_array = np.stack(next_biases)

        with torch.no_grad():
            _, next_values = model.distribution_and_value(
                torch.as_tensor(histories_array, dtype=torch.float32),
                torch.as_tensor(masks_array, dtype=torch.bool),
                torch.as_tensor(biases_array, dtype=torch.float32),
            )
        advantages, returns = generalized_advantage(
            rewards,
            values,
            next_values.numpy(),
            dones,
            settings["discount"],
            settings["gae_lambda"],
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        flat_states = torch.as_tensor(
            states.reshape(-1, history_length, BUDGETED_OBSERVATION_DIM),
            dtype=torch.float32,
        )
        flat_masks = torch.as_tensor(
            action_masks.reshape(-1, action_dim), dtype=torch.bool
        )
        flat_biases = torch.as_tensor(
            action_biases.reshape(-1, action_dim), dtype=torch.float32
        )
        flat_actions = torch.as_tensor(actions.reshape(-1), dtype=torch.long)
        flat_old_log_probs = torch.as_tensor(old_log_probs.reshape(-1), dtype=torch.float32)
        flat_advantages = torch.as_tensor(advantages.reshape(-1), dtype=torch.float32)
        flat_returns = torch.as_tensor(returns.reshape(-1), dtype=torch.float32)
        indices = np.arange(flat_actions.shape[0])
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []

        for _ in range(settings["update_epochs"]):
            np.random.shuffle(indices)
            for start in range(0, len(indices), settings["minibatch_size"]):
                batch = indices[start : start + settings["minibatch_size"]]
                distribution, value = model.distribution_and_value(
                    flat_states[batch], flat_masks[batch], flat_biases[batch]
                )
                log_prob = distribution.log_prob(flat_actions[batch])
                ratio = torch.exp(log_prob - flat_old_log_probs[batch])
                unclipped = ratio * flat_advantages[batch]
                clipped = torch.clamp(
                    ratio, 1.0 - settings["clip_ratio"], 1.0 + settings["clip_ratio"]
                ) * flat_advantages[batch]
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = 0.5 * (value - flat_returns[batch]).pow(2).mean()
                entropy = distribution.entropy().mean()
                loss = (
                    policy_loss
                    + settings["value_coefficient"] * value_loss
                    - settings["entropy_coefficient"] * entropy
                )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
                optimizer.step()
                policy_losses.append(float(policy_loss.detach()))
                value_losses.append(float(value_loss.detach()))
                entropies.append(float(entropy.detach()))

        log_rows.append(
            {
                "variant": variant,
                "interactions": (update + 1) * n_envs * rollout_steps,
                "mean_reward": float(rewards.mean()),
                "mean_psnr_y_db": float(np.mean(selected_psnr)),
                "mean_frame_loss": float(np.mean(selected_loss)),
                "policy_loss": float(np.mean(policy_losses)),
                "value_loss": float(np.mean(value_losses)),
                "entropy": float(np.mean(entropies)),
                "mean_admissible_actions": float(action_masks.sum(axis=-1).mean()),
            }
        )
        if update == 0 or (update + 1) % 32 == 0:
            row = log_rows[-1]
            print(
                f"Budgeted PPO ({variant}) seed={seed} "
                f"interactions={row['interactions']}/{interaction_budget} "
                f"reward={row['mean_reward']:.3f} PSNR={row['mean_psnr_y_db']:.2f}",
                flush=True,
            )

    checkpoint_dir = ROOT / "results" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tag = output_tag or variant
    checkpoint_path = checkpoint_dir / f"budgeted_dmprl_{tag}_seed{seed}.pt"
    torch.save(
        {
            "algorithm": f"budgeted_dmprl_{variant}",
            "seed": seed,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "configuration": settings,
            "actions": [action.__dict__ for action in BUDGETED_ACTIONS],
            "profiles": [profile.__dict__ for profile in BUDGETED_VIDEO_PROFILES],
        },
        checkpoint_path,
    )
    log_path = ROOT / "results" / f"training_budgeted_dmprl_{tag}_seed{seed}.csv"
    with log_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(log_rows[0]))
        writer.writeheader()
        writer.writerows(log_rows)
    return checkpoint_path


def train_budgeted_qarc(
    seed: int,
    interactions_override: int | None = None,
    training_route: str = "train-robust",
    output_tag: str | None = None,
) -> Path:
    config = load_config()
    settings = dict(config["budgeted_qarc"])
    settings["training_route"] = training_route
    interaction_budget = settings["interaction_budget"] if interactions_override is None else interactions_override
    n_envs = settings["parallel_agents"]
    n_step = settings["n_step"]
    batch = n_envs * n_step
    if interaction_budget <= 0 or interaction_budget % batch:
        raise ValueError(f"interactions must be a positive multiple of {batch}")
    settings["interaction_budget"] = interaction_budget
    updates = interaction_budget // batch
    history_length = settings["history_length"]
    action_dim = len(BUDGETED_QARC_BITRATES_KBPS)
    horizon = int(config["episode_horizon"])
    seed_everything(seed)
    envs = [
        BudgetedDectH264Env(
            seed * 80_000 + i,
            horizon=horizon,
            route=training_route,
            budgets=_budgets(config),
        )
        for i in range(n_envs)
    ]
    histories = np.zeros((n_envs, 7, history_length), dtype=np.float32)
    for i, env in enumerate(envs):
        env.reset()
        histories[i] = env.budgeted_qarc_state(histories[i])
    previous_quality = np.zeros(n_envs, dtype=np.float32)
    actor = QarcActor(history_length, action_dim=action_dim)
    critic = QarcCritic(history_length)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=settings["actor_learning_rate"])
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=settings["critic_learning_rate"])
    log_rows: list[dict[str, float | int]] = []

    for update in range(updates):
        states = np.zeros((n_step, n_envs, 7, history_length), dtype=np.float32)
        actions = np.zeros((n_step, n_envs), dtype=np.int64)
        rewards = np.zeros((n_step, n_envs), dtype=np.float32)
        dones = np.zeros((n_step, n_envs), dtype=np.float32)
        values = np.zeros((n_step, n_envs), dtype=np.float32)
        entropy_values = []
        for t in range(n_step):
            states[t] = histories
            state_tensor = torch.as_tensor(histories, dtype=torch.float32)
            with torch.no_grad():
                distribution = Categorical(logits=actor(state_tensor))
                selected = distribution.sample()
                values[t] = critic(state_tensor).numpy()
            actions[t] = selected.numpy()
            entropy_values.append(float(distribution.entropy().mean()))
            for i, env in enumerate(envs):
                _, _, _, done, metrics = env.step_budgeted_qarc(
                    int(actions[t, i]), settings
                )
                quality = float(np.clip((metrics["psnr_y_db"] - 25.0) / 15.0, 0.0, 1.0))
                send_rate = actions[t, i] / max(action_dim - 1, 1)
                latency = min(metrics["mean_latency_ms"] / 1000.0, 2.0)
                delay_gradient = min(abs(metrics["delay_gradient_ms"]) / 100.0, 1.0)
                smoothness = abs(quality - previous_quality[i]) if previous_quality[i] > 0 else 0.0
                rewards[t, i] = quality - 0.2 * send_rate - latency - delay_gradient - smoothness
                previous_quality[i] = quality
                dones[t, i] = float(done)
                histories[i] = env.budgeted_qarc_state(histories[i])
                if done:
                    env.reset(
                        seed=seed * 80_000 + update * n_envs + i + 1,
                        route=training_route,
                    )
                    histories[i].fill(0.0)
                    histories[i] = env.budgeted_qarc_state(histories[i])
                    previous_quality[i] = 0.0

        with torch.no_grad():
            next_values = critic(torch.as_tensor(histories, dtype=torch.float32)).numpy()
        returns = np.zeros_like(rewards)
        advantages = np.zeros_like(rewards)
        running = next_values
        for t in reversed(range(n_step)):
            running = rewards[t] + settings["discount"] * running * (1.0 - dones[t])
            returns[t] = running
            advantages[t] = returns[t] - values[t]
        flat_states = torch.as_tensor(states.reshape(-1, 7, history_length), dtype=torch.float32)
        flat_actions = torch.as_tensor(actions.reshape(-1), dtype=torch.long)
        flat_advantages = torch.as_tensor(advantages.reshape(-1), dtype=torch.float32)
        flat_returns = torch.as_tensor(returns.reshape(-1), dtype=torch.float32)
        flat_advantages = (flat_advantages - flat_advantages.mean()) / (flat_advantages.std() + 1e-8)
        distribution = Categorical(logits=actor(flat_states))
        actor_loss = -(distribution.log_prob(flat_actions) * flat_advantages.detach()).mean()
        actor_loss -= settings["entropy_coefficient"] * distribution.entropy().mean()
        actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
        actor_optimizer.step()
        critic_loss = 0.5 * (critic(flat_states) - flat_returns).pow(2).mean()
        critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
        critic_optimizer.step()
        log_rows.append(
            {
                "interactions": (update + 1) * n_envs * n_step,
                "mean_reward": float(rewards.mean()),
                "actor_loss": float(actor_loss.detach()),
                "critic_loss": float(critic_loss.detach()),
                "entropy": float(np.mean(entropy_values)),
            }
        )
        if update == 0 or (update + 1) % 256 == 0:
            print(
                f"Extended QARC seed={seed} interactions={log_rows[-1]['interactions']}/"
                f"{interaction_budget} reward={rewards.mean():.3f}",
                flush=True,
            )

    checkpoint_dir = ROOT / "results" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tag = output_tag or "qarc"
    checkpoint_path = checkpoint_dir / f"budgeted_{tag}_seed{seed}.pt"
    torch.save(
        {
            "algorithm": "budgeted_qarc",
            "seed": seed,
            "actor_state": actor.state_dict(),
            "critic_state": critic.state_dict(),
            "configuration": settings,
        },
        checkpoint_path,
    )
    log_path = ROOT / "results" / f"training_budgeted_{tag}_seed{seed}.csv"
    with log_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(log_rows[0]))
        writer.writeheader()
        writer.writerows(log_rows)
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--algorithm", choices=("proposed", "no_planner", "qarc", "all"), default="all"
    )
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--interactions", type=int)
    parser.add_argument("--training-route", default="train-robust")
    parser.add_argument("--capability-level", default="full")
    parser.add_argument("--output-tag")
    args = parser.parse_args()
    if args.algorithm in ("proposed", "all"):
        print(
            train_budgeted_ppo(
                args.seed,
                args.interactions,
                "proposed",
                args.training_route,
                args.capability_level,
                args.output_tag,
            )
        )
    if args.algorithm in ("no_planner", "all"):
        print(
            train_budgeted_ppo(
                args.seed,
                args.interactions,
                "no_planner",
                args.training_route,
                args.capability_level,
                args.output_tag,
            )
        )
    if args.algorithm in ("qarc", "all"):
        print(
            train_budgeted_qarc(
                args.seed,
                args.interactions,
                args.training_route,
                args.output_tag,
            )
        )


if __name__ == "__main__":
    main()
