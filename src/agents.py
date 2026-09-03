"""Neural policies used in the PPO-Lagrangian and QARC-DECT experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from environment import DectH264Env, MCS_TABLE, POWER_LEVELS_DBM


def initialize_layer(layer: nn.Linear | nn.Conv1d, gain: float = np.sqrt(2.0)) -> None:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, 0.0)


class FactorizedActorCritic(nn.Module):
    """Factorized categorical actor with one reward and several cost critics."""

    def __init__(self, observation_dim: int, action_sizes: tuple[int, ...], n_costs: int) -> None:
        super().__init__()
        self.action_sizes = action_sizes
        self.n_costs = n_costs
        self.actor_body = nn.Sequential(
            nn.Linear(observation_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        self.critic_body = nn.Sequential(
            nn.Linear(observation_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        self.actor_heads = nn.ModuleList(nn.Linear(128, n) for n in action_sizes)
        self.reward_head = nn.Linear(128, 1)
        self.cost_head = nn.Linear(128, n_costs)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                initialize_layer(module)
        for head in self.actor_heads:
            initialize_layer(head, gain=0.01)
        initialize_layer(self.reward_head, gain=1.0)
        initialize_layer(self.cost_head, gain=1.0)

    def distributions(self, obs: torch.Tensor) -> list[Categorical]:
        hidden = self.actor_body(obs)
        return [Categorical(logits=head(hidden)) for head in self.actor_heads]

    def values(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.critic_body(obs)
        return self.reward_head(hidden).squeeze(-1), self.cost_head(hidden)

    def act(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        distributions = self.distributions(obs)
        if deterministic:
            actions = torch.stack([torch.argmax(dist.logits, dim=-1) for dist in distributions], dim=-1)
        else:
            actions = torch.stack([dist.sample() for dist in distributions], dim=-1)
        log_prob = sum(dist.log_prob(actions[:, i]) for i, dist in enumerate(distributions))
        entropy = sum(dist.entropy() for dist in distributions)
        reward_value, cost_values = self.values(obs)
        return actions, log_prob, entropy, reward_value, cost_values

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        distributions = self.distributions(obs)
        log_prob = sum(dist.log_prob(actions[:, i]) for i, dist in enumerate(distributions))
        entropy = sum(dist.entropy() for dist in distributions)
        reward_value, cost_values = self.values(obs)
        return log_prob, entropy, reward_value, cost_values


class JointActorCritic(nn.Module):
    """Joint profile--power actor with a model-informed radio-feasibility mask."""

    def __init__(
        self,
        observation_dim: int,
        n_profiles: int,
        n_powers: int,
        n_costs: int,
        minimum_snr_margin_db: float,
        admissible_profile_indices: tuple[int, ...],
        maximum_power_offset_levels: int,
        profile_logit_prior: tuple[float, ...],
    ) -> None:
        super().__init__()
        self.n_profiles = n_profiles
        self.n_powers = n_powers
        self.n_costs = n_costs
        self.minimum_snr_margin_db = minimum_snr_margin_db
        self.admissible_profile_indices = admissible_profile_indices
        self.maximum_power_offset_levels = maximum_power_offset_levels
        if len(profile_logit_prior) != n_profiles:
            raise ValueError("profile_logit_prior must contain one value per video profile")
        self.actor_body = nn.Sequential(
            nn.Linear(observation_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        self.critic_body = nn.Sequential(
            nn.Linear(observation_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        self.actor_head = nn.Linear(128, n_profiles * n_powers)
        self.reward_head = nn.Linear(128, 1)
        self.cost_head = nn.Linear(128, n_costs)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                initialize_layer(module)
        initialize_layer(self.actor_head, gain=0.01)
        with torch.no_grad():
            prior = torch.as_tensor(profile_logit_prior, dtype=self.actor_head.bias.dtype)
            self.actor_head.bias.copy_(prior.repeat_interleave(n_powers))
        initialize_layer(self.reward_head, gain=1.0)
        initialize_layer(self.cost_head, gain=1.0)

    def _feasible_logits(self, obs: torch.Tensor) -> torch.Tensor:
        logits = self.actor_head(self.actor_body(obs)).reshape(-1, self.n_profiles, self.n_powers)
        distance_m = torch.clamp(obs[:, 0] * 1000.0, min=1.0)
        path_loss = (
            32.4
            + 20.0 * np.log10(DectH264Env.frequency_mhz)
            + 20.0 * torch.log10(distance_m / 1000.0)
        )
        noise_dbm = (
            -174.0
            + 10.0 * np.log10(DectH264Env.bandwidth_hz)
            + DectH264Env.noise_figure_db
        )
        powers = torch.as_tensor(POWER_LEVELS_DBM, dtype=obs.dtype, device=obs.device)
        mean_snr = powers[None, :] - path_loss[:, None] - noise_dbm
        required_snr = MCS_TABLE[4].snr_threshold_db + self.minimum_snr_margin_db
        feasible_power = mean_snr >= required_snr
        feasible_power[:, -1] = True
        minimum_power_index = feasible_power.to(torch.int64).argmax(dim=1)
        power_index = torch.arange(self.n_powers, device=obs.device)[None, :]
        feasible_power &= power_index <= (
            minimum_power_index[:, None] + self.maximum_power_offset_levels
        )
        feasible_profile = torch.zeros(self.n_profiles, dtype=torch.bool, device=obs.device)
        feasible_profile[list(self.admissible_profile_indices)] = True
        feasible = feasible_profile[None, :, None] & feasible_power[:, None, :]
        return logits.masked_fill(~feasible, -1.0e9).reshape(-1, self.n_profiles * self.n_powers)

    def distribution(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self._feasible_logits(obs))

    def values(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.critic_body(obs)
        return self.reward_head(hidden).squeeze(-1), self.cost_head(hidden)

    def _decode(self, joint_action: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            (joint_action // self.n_powers, joint_action % self.n_powers), dim=-1
        )

    def act(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution = self.distribution(obs)
        joint_action = (
            torch.argmax(distribution.logits, dim=-1)
            if deterministic
            else distribution.sample()
        )
        reward_value, cost_values = self.values(obs)
        return (
            self._decode(joint_action),
            distribution.log_prob(joint_action),
            distribution.entropy(),
            reward_value,
            cost_values,
        )

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution = self.distribution(obs)
        joint_action = actions[:, 0] * self.n_powers + actions[:, 1]
        reward_value, cost_values = self.values(obs)
        return (
            distribution.log_prob(joint_action),
            distribution.entropy(),
            reward_value,
            cost_values,
        )


class RecurrentQuantileDQN(nn.Module):
    """Recurrent distributional Q-network for the shielded discrete policy."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_size: int = 128,
        n_quantiles: int = 51,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        self.n_quantiles = n_quantiles
        self.encoder = nn.Sequential(
            nn.Linear(observation_dim, hidden_size),
            nn.ReLU(),
            nn.LayerNorm(hidden_size),
        )
        self.recurrent = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.advantage = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_dim * n_quantiles),
        )
        self.value = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_quantiles),
        )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                initialize_layer(module)
        initialize_layer(self.advantage[-1], gain=0.01)
        initialize_layer(self.value[-1], gain=0.01)

    def forward(self, observation_sequence: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(observation_sequence)
        recurrent, _ = self.recurrent(encoded)
        hidden = recurrent[:, -1]
        advantage = self.advantage(hidden).reshape(
            -1, self.action_dim, self.n_quantiles
        )
        value = self.value(hidden).unsqueeze(1)
        return value + advantage - advantage.mean(dim=1, keepdim=True)

    def risk_values(
        self, observation_sequence: torch.Tensor, risk_fraction: float = 0.25
    ) -> torch.Tensor:
        quantiles = self(observation_sequence)
        count = max(1, int(round(self.n_quantiles * risk_fraction)))
        return quantiles[:, :, :count].mean(dim=-1)

    def greedy_actions(
        self,
        observation_sequence: torch.Tensor,
        action_mask: torch.Tensor,
        risk_fraction: float = 0.25,
    ) -> torch.Tensor:
        values = self.risk_values(observation_sequence, risk_fraction)
        return values.masked_fill(~action_mask, -1.0e9).argmax(dim=1)


class RecurrentMaskedActorCritic(nn.Module):
    """Recurrent actor--critic whose categorical support is shield-defined."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_size: int = 128,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(observation_dim, hidden_size),
            nn.ReLU(),
            nn.LayerNorm(hidden_size),
        )
        self.recurrent = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.actor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                initialize_layer(module)
        initialize_layer(self.actor[-1], gain=0.01)
        initialize_layer(self.critic[-1], gain=1.0)

    def forward(
        self, observation_sequence: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(observation_sequence)
        recurrent, _ = self.recurrent(encoded)
        hidden = recurrent[:, -1]
        return self.actor(hidden), self.critic(hidden).squeeze(-1)

    def distribution_and_value(
        self,
        observation_sequence: torch.Tensor,
        action_mask: torch.Tensor,
        action_bias: torch.Tensor | None = None,
    ) -> tuple[Categorical, torch.Tensor]:
        logits, value = self(observation_sequence)
        if action_bias is not None:
            logits = logits + action_bias
        return Categorical(logits=logits.masked_fill(~action_mask, -1.0e9)), value


class QarcActor(nn.Module):
    """Seven-channel QARC actor adapted from the public A3C implementation."""

    def __init__(self, history_length: int, action_dim: int = 5) -> None:
        super().__init__()
        self.history_length = history_length
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.output = nn.Linear(64, action_dim)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                initialize_layer(module)
        initialize_layer(self.output, gain=0.01)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.output(self.features(state.unsqueeze(1)))


class QarcCritic(nn.Module):
    def __init__(self, history_length: int) -> None:
        super().__init__()
        self.history_length = history_length
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.output = nn.Linear(64, 1)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                initialize_layer(module)
        initialize_layer(self.output, gain=1.0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.output(self.features(state.unsqueeze(1))).squeeze(-1)


@dataclass
class TrainingCheckpoint:
    algorithm: str
    seed: int
    model_state: dict
    optimizer_state: dict | None = None
    actor_state: dict | None = None
    critic_state: dict | None = None
    actor_optimizer_state: dict | None = None
    critic_optimizer_state: dict | None = None
    multipliers: list[float] | None = None
    configuration: dict | None = None
