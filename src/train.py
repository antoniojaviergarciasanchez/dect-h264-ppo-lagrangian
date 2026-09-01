"""Train PPO-Lagrangian, unconstrained PPO, and QARC-DECT policies."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from agents import FactorizedActorCritic, QarcActor, QarcCritic
from environment import DectH264Env, N_COSTS, OBSERVATION_DIM


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "experiment.json"


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def generalized_advantage(
    rewards: np.ndarray,
    values: np.ndarray,
    next_value: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    steps, environments = rewards.shape[:2]
    tail_shape = rewards.shape[2:]
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last_gae = np.zeros((environments,) + tail_shape, dtype=np.float32)
    for t in reversed(range(steps)):
        next_nonterminal = 1.0 - dones[t]
        if tail_shape:
            next_nonterminal = next_nonterminal[..., None]
        next_values = next_value if t == steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_values * next_nonterminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values


def train_ppo(seed: int, constrained: bool, updates_override: int | None = None) -> Path:
    config = load_config()
    ppo = config["ppo_lagrangian"]
    updates = updates_override or config["training_updates"]
    n_envs = config["parallel_environments"]
    rollout_steps = config["rollout_steps"]
    horizon = config["episode_horizon"]
    budgets = np.asarray(list(config["constraint_budgets"].values()), dtype=np.float32)
    seed_everything(seed)

    envs = [DectH264Env(seed * 10_000 + i, horizon=horizon, route="train") for i in range(n_envs)]
    observations = np.stack([env.reset() for env in envs])
    model = FactorizedActorCritic(OBSERVATION_DIM, envs[0].rl_action_sizes, N_COSTS)
    optimizer = torch.optim.Adam(
        [
            {"params": list(model.actor_body.parameters()) + list(model.actor_heads.parameters()), "lr": ppo["actor_learning_rate"]},
            {"params": list(model.critic_body.parameters()) + list(model.reward_head.parameters()) + list(model.cost_head.parameters()), "lr": ppo["critic_learning_rate"]},
        ],
        eps=1e-5,
    )
    multipliers = np.zeros(N_COSTS, dtype=np.float32)
    log_rows: list[dict[str, float | int]] = []

    for update in range(updates):
        obs_buffer = np.zeros((rollout_steps, n_envs, OBSERVATION_DIM), dtype=np.float32)
        action_buffer = np.zeros((rollout_steps, n_envs, 2), dtype=np.int64)
        logp_buffer = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        reward_buffer = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        cost_buffer = np.zeros((rollout_steps, n_envs, N_COSTS), dtype=np.float32)
        done_buffer = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        value_buffer = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        cost_value_buffer = np.zeros((rollout_steps, n_envs, N_COSTS), dtype=np.float32)

        for step in range(rollout_steps):
            obs_tensor = torch.as_tensor(observations, dtype=torch.float32)
            with torch.no_grad():
                actions, logp, _, values, cost_values = model.act(obs_tensor)
            obs_buffer[step] = observations
            action_buffer[step] = actions.numpy()
            logp_buffer[step] = logp.numpy()
            value_buffer[step] = values.numpy()
            cost_value_buffer[step] = cost_values.numpy()

            next_observations = []
            for index, env in enumerate(envs):
                profile_index, power_index = (int(x) for x in action_buffer[step, index])
                obs, reward, costs, done, _ = env.step((profile_index, 4, power_index))
                reward_buffer[step, index] = reward
                cost_buffer[step, index] = costs
                done_buffer[step, index] = float(done)
                if done:
                    obs = env.reset(seed=seed * 10_000 + update * n_envs + index + 1, route="train")
                next_observations.append(obs)
            observations = np.stack(next_observations)

        with torch.no_grad():
            next_values, next_cost_values = model.values(torch.as_tensor(observations, dtype=torch.float32))
        reward_advantage, reward_returns = generalized_advantage(
            reward_buffer,
            value_buffer,
            next_values.numpy(),
            done_buffer,
            ppo["discount"],
            ppo["gae_lambda"],
        )
        cost_advantage, cost_returns = generalized_advantage(
            cost_buffer,
            cost_value_buffer,
            next_cost_values.numpy(),
            done_buffer,
            ppo["discount"],
            ppo["gae_lambda"],
        )
        combined_advantage = reward_advantage.copy()
        if constrained:
            combined_advantage -= np.sum(cost_advantage * multipliers[None, None, :], axis=-1)
        combined_advantage = (combined_advantage - combined_advantage.mean()) / (combined_advantage.std() + 1e-8)

        flat_obs = torch.as_tensor(obs_buffer.reshape(-1, OBSERVATION_DIM), dtype=torch.float32)
        flat_actions = torch.as_tensor(action_buffer.reshape(-1, 2), dtype=torch.long)
        flat_old_logp = torch.as_tensor(logp_buffer.reshape(-1), dtype=torch.float32)
        flat_advantage = torch.as_tensor(combined_advantage.reshape(-1), dtype=torch.float32)
        flat_reward_returns = torch.as_tensor(reward_returns.reshape(-1), dtype=torch.float32)
        flat_cost_returns = torch.as_tensor(cost_returns.reshape(-1, N_COSTS), dtype=torch.float32)
        batch_size = flat_obs.shape[0]
        indices = np.arange(batch_size)

        policy_losses = []
        value_losses = []
        entropies = []
        for _ in range(ppo["update_epochs"]):
            np.random.shuffle(indices)
            for start in range(0, batch_size, ppo["minibatch_size"]):
                mb = indices[start : start + ppo["minibatch_size"]]
                new_logp, entropy, reward_value, cost_values = model.evaluate_actions(flat_obs[mb], flat_actions[mb])
                ratio = torch.exp(new_logp - flat_old_logp[mb])
                unclipped = ratio * flat_advantage[mb]
                clipped = torch.clamp(ratio, 1.0 - ppo["clip_ratio"], 1.0 + ppo["clip_ratio"]) * flat_advantage[mb]
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                reward_value_loss = 0.5 * (reward_value - flat_reward_returns[mb]).pow(2).mean()
                cost_value_loss = 0.5 * (cost_values - flat_cost_returns[mb]).pow(2).mean()
                value_loss = reward_value_loss + cost_value_loss
                loss = policy_loss + ppo["value_coefficient"] * value_loss - ppo["entropy_coefficient"] * entropy.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
                policy_losses.append(float(policy_loss.detach()))
                value_losses.append(float(value_loss.detach()))
                entropies.append(float(entropy.mean().detach()))

        mean_costs = cost_buffer.mean(axis=(0, 1))
        if constrained:
            multipliers = np.clip(
                multipliers + ppo["dual_learning_rate"] * (mean_costs - budgets),
                0.0,
                ppo["maximum_multiplier"],
            )
        log_rows.append(
            {
                "update": update + 1,
                "mean_reward": float(reward_buffer.mean()),
                "loss_cost": float(mean_costs[0]),
                "latency_cost": float(mean_costs[1]),
                "queue_cost": float(mean_costs[2]),
                "continuity_cost": float(mean_costs[3]),
                "lambda_loss": float(multipliers[0]),
                "lambda_latency": float(multipliers[1]),
                "lambda_queue": float(multipliers[2]),
                "lambda_continuity": float(multipliers[3]),
                "policy_loss": float(np.mean(policy_losses)),
                "value_loss": float(np.mean(value_losses)),
                "entropy": float(np.mean(entropies)),
            }
        )
        if (update + 1) % 20 == 0 or update == 0:
            label = "PPO-Lag" if constrained else "PPO"
            print(
                f"{label} seed={seed} update={update + 1}/{updates} "
                f"reward={reward_buffer.mean():.3f} costs={mean_costs.round(3)} "
                f"lambda={multipliers.round(3)}",
                flush=True,
            )

    algorithm = "ppo_lagrangian" if constrained else "ppo_unconstrained"
    checkpoint_dir = ROOT / "results" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{algorithm}_seed{seed}.pt"
    torch.save(
        {
            "algorithm": algorithm,
            "seed": seed,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "multipliers": multipliers.tolist(),
            "config": config,
        },
        checkpoint_path,
    )
    log_path = ROOT / "results" / f"training_{algorithm}_seed{seed}.csv"
    with log_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(log_rows[0]))
        writer.writeheader()
        writer.writerows(log_rows)
    return checkpoint_path


def train_qarc(seed: int, updates_override: int | None = None) -> Path:
    config = load_config()
    qarc = config["qarc_adaptation"]
    updates = updates_override or qarc["training_updates"]
    n_envs = qarc["parallel_agents"]
    n_step = qarc["n_step"]
    history_length = qarc["history_length"]
    horizon = config["episode_horizon"]
    gamma = 0.99
    seed_everything(seed)

    envs = [DectH264Env(seed * 20_000 + i, horizon=horizon, route="train") for i in range(n_envs)]
    histories = np.zeros((n_envs, 7, history_length), dtype=np.float32)
    for i, env in enumerate(envs):
        env.reset()
        histories[i] = env.qarc_state(histories[i])
    previous_quality = np.zeros(n_envs, dtype=np.float32)

    actor = QarcActor(history_length)
    critic = QarcCritic(history_length)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=qarc["actor_learning_rate"])
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=qarc["critic_learning_rate"])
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
                logits = actor(state_tensor)
                distribution = Categorical(logits=logits)
                selected = distribution.sample()
                values[t] = critic(state_tensor).numpy()
            actions[t] = selected.numpy()
            entropy_values.append(float(distribution.entropy().mean()))
            for i, env in enumerate(envs):
                _, _, _, done, metrics = env.step_qarc(int(actions[t, i]))
                quality = float(np.clip((metrics["psnr_y_db"] - 25.0) / 15.0, 0.0, 1.0))
                send_rate = actions[t, i] / 5.0
                latency = min(metrics["mean_latency_ms"] / 1000.0, 2.0)
                delay_gradient = min(abs(metrics["delay_gradient_ms"]) / 100.0, 1.0)
                smoothness = abs(quality - previous_quality[i]) if previous_quality[i] > 0 else 0.0
                rewards[t, i] = quality - 0.2 * send_rate - latency - delay_gradient - smoothness
                previous_quality[i] = quality
                dones[t, i] = float(done)
                histories[i] = env.qarc_state(histories[i])
                if done:
                    env.reset(seed=seed * 20_000 + update * n_envs + i + 1, route="train")
                    histories[i].fill(0.0)
                    histories[i] = env.qarc_state(histories[i])
                    previous_quality[i] = 0.0

        with torch.no_grad():
            next_values = critic(torch.as_tensor(histories, dtype=torch.float32)).numpy()
        advantages, returns = generalized_advantage(rewards, values, next_values, dones, gamma, 1.0)
        flat_states = torch.as_tensor(states.reshape(-1, 7, history_length), dtype=torch.float32)
        flat_actions = torch.as_tensor(actions.reshape(-1), dtype=torch.long)
        flat_advantages = torch.as_tensor(advantages.reshape(-1), dtype=torch.float32)
        flat_returns = torch.as_tensor(returns.reshape(-1), dtype=torch.float32)
        flat_advantages = (flat_advantages - flat_advantages.mean()) / (flat_advantages.std() + 1e-8)

        logits = actor(flat_states)
        distribution = Categorical(logits=logits)
        actor_loss = -(distribution.log_prob(flat_actions) * flat_advantages.detach()).mean()
        actor_loss -= qarc["entropy_coefficient"] * distribution.entropy().mean()
        actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
        actor_optimizer.step()

        value_prediction = critic(flat_states)
        critic_loss = 0.5 * (value_prediction - flat_returns).pow(2).mean()
        critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
        critic_optimizer.step()

        log_rows.append(
            {
                "update": update + 1,
                "mean_reward": float(rewards.mean()),
                "actor_loss": float(actor_loss.detach()),
                "critic_loss": float(critic_loss.detach()),
                "entropy": float(np.mean(entropy_values)),
            }
        )
        if (update + 1) % 256 == 0 or update == 0:
            print(
                f"QARC-DECT seed={seed} update={update + 1}/{updates} "
                f"reward={rewards.mean():.3f} entropy={np.mean(entropy_values):.3f}",
                flush=True,
            )

    checkpoint_dir = ROOT / "results" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"qarc_dect_seed{seed}.pt"
    torch.save(
        {
            "algorithm": "qarc_dect",
            "seed": seed,
            "actor_state": actor.state_dict(),
            "critic_state": critic.state_dict(),
            "actor_optimizer_state": actor_optimizer.state_dict(),
            "critic_optimizer_state": critic_optimizer.state_dict(),
            "config": config,
        },
        checkpoint_path,
    )
    log_path = ROOT / "results" / f"training_qarc_dect_seed{seed}.csv"
    with log_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(log_rows[0]))
        writer.writeheader()
        writer.writerows(log_rows)
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=("ppo_lagrangian", "ppo_unconstrained", "qarc_dect", "all"), default="all")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--updates", type=int)
    args = parser.parse_args()
    algorithms = (
        ("ppo_lagrangian", lambda: train_ppo(args.seed, constrained=True, updates_override=args.updates)),
        ("ppo_unconstrained", lambda: train_ppo(args.seed, constrained=False, updates_override=args.updates)),
        ("qarc_dect", lambda: train_qarc(args.seed, updates_override=args.updates)),
    )
    for name, function in algorithms:
        if args.algorithm in (name, "all"):
            print(function())


if __name__ == "__main__":
    main()
