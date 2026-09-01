"""Neural policies used in the PPO-Lagrangian and QARC-DECT experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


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
