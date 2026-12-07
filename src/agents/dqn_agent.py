"""Unified Deep Q-Network agent supporting Exercises 1, 2, and 3."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Literal, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from src.networks.q_networks import StateDim, build_q_network
from src.utils.replay_memory import ReplayMemory, Uint8ReplayMemory
from src.utils.seed import get_device, set_seed


class DQNAgent:
    """Deep Q-Network agent with configurable target updates, replay, Double DQN, and Dueling heads."""

    def __init__(
        self,
        state_dim: StateDim,
        action_dim: int,
        hidden_dim: int = 64,
        lr: float = 5e-4,
        gamma: float = 0.99,
        buffer_size: int = 100_000,
        batch_size: int = 64,
        learn_every: int = 1,
        learning_starts: int = 64,
        target_update: Literal["hard", "soft"] = "hard",
        target_update_every: int = 100,
        tau: float = 0.01,
        use_replay: bool = True,
        use_target_network: bool = True,
        double_dqn: bool = False,
        dueling: bool = False,
        loss_type: Literal["mse", "huber"] = "mse",
        grad_clip: Optional[float] = None,
        seed: int = 0,
        device: Optional[torch.device] = None,
    ) -> None:
        if target_update not in ("hard", "soft"):
            raise ValueError(f"target_update must be 'hard' or 'soft', got {target_update!r}")
        if loss_type not in ("mse", "huber"):
            raise ValueError(f"loss_type must be 'mse' or 'huber', got {loss_type!r}")
        if not 0.0 < tau <= 1.0:
            raise ValueError(f"tau must be in (0, 1], got {tau}")

        set_seed(seed)

        self.device = device or get_device()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.learn_every = learn_every
        self.learning_starts = learning_starts
        self.target_update = target_update
        self.target_update_every = target_update_every
        self.tau = tau
        self.use_replay = use_replay
        self.use_target_network = use_target_network
        self.double_dqn = double_dqn
        self.dueling = dueling
        self.loss_type = loss_type
        self.grad_clip = grad_clip
        self.is_image = isinstance(state_dim, (tuple, list)) and len(state_dim) == 3

        self.q_net = build_q_network(state_dim, action_dim, hidden_dim, dueling=dueling).to(self.device)
        self.target_net = build_q_network(state_dim, action_dim, hidden_dim, dueling=dueling).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)

        effective_capacity = buffer_size if use_replay else batch_size
        if self.is_image:
            self.memory: Union[ReplayMemory, Uint8ReplayMemory] = Uint8ReplayMemory(
                capacity=effective_capacity,
                state_shape=tuple(state_dim),  # type: ignore[arg-type]
                shuffle=use_replay,
                device=self.device,
            )
        else:
            self.memory = ReplayMemory(
                capacity=effective_capacity,
                shuffle=use_replay,
                device=self.device,
            )

        self.env_steps = 0
        self.updates = 0
        self.losses: list[float] = []
        self.q_means: list[float] = []
        self.q_per_episode: list[float] = []

    def act(self, state: np.ndarray | Sequence[float], epsilon: float = 0.0) -> int:
        """Select an action using an epsilon-greedy policy over `q_net`."""
        if random.random() < epsilon:
            return random.randrange(self.action_dim)

        with torch.no_grad():
            dtype = torch.uint8 if self.is_image else torch.float32
            state_t = torch.as_tensor(state, dtype=dtype, device=self.device).unsqueeze(0)
            return int(self.q_net(state_t).argmax(dim=1).item())

    def step(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool | float,
    ) -> None:
        """Record a transition and trigger a learning update when scheduled."""
        self.memory.push(state, action, reward, next_state, terminated)
        self.env_steps += 1

        if (
            self.env_steps % self.learn_every == 0
            and self.env_steps >= self.learning_starts
            and len(self.memory) >= self.batch_size
        ):
            batch = self.memory.sample(self.batch_size)
            self.learn(batch)

    def compute_targets(
        self,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        terminateds: torch.Tensor,
    ) -> torch.Tensor:
        """Compute TD targets using standard DQN, Double DQN, or online-network ablation."""
        eval_net = self.target_net if self.use_target_network else self.q_net
        if self.double_dqn:
            best_actions = self.q_net(next_states).argmax(dim=1, keepdim=True)
            next_q = eval_net(next_states).gather(1, best_actions).squeeze(1)
        else:
            next_q = eval_net(next_states).max(dim=1).values
        return rewards + self.gamma * (1.0 - terminateds) * next_q

    def learn(self, batch: tuple[torch.Tensor, ...]) -> float:
        """Perform a single semi-gradient TD optimization step and log metrics."""
        states, actions, rewards, next_states, terminateds = batch

        with torch.no_grad():
            targets = self.compute_targets(rewards, next_states, terminateds)

        q_values = self.q_net(states)
        q_sa = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        if self.loss_type == "huber":
            loss = F.smooth_l1_loss(q_sa, targets)
        else:
            loss = F.mse_loss(q_sa, targets)

        loss_val = float(loss.item())
        self.losses.append(loss_val)
        self.q_means.append(float(q_sa.mean().item()))

        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip is not None:
            nn.utils.clip_grad_norm_(self.q_net.parameters(), self.grad_clip)
        self.optimizer.step()

        self.updates += 1
        self.update_target_network()
        return loss_val

    def update_target_network(self) -> None:
        """Synchronize target network via hard copy every C steps or Polyak soft update."""
        if not self.use_target_network:
            return

        if self.target_update == "hard":
            if self.updates % self.target_update_every == 0:
                self.target_net.load_state_dict(self.q_net.state_dict())
        else:
            with torch.no_grad():
                for p_target, p_online in zip(self.target_net.parameters(), self.q_net.parameters()):
                    p_target.mul_(1.0 - self.tau).add_(self.tau * p_online)

    def save_checkpoint(self, path: str | Path) -> Path:
        """Persist `q_net` state dictionary to `path`."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.q_net.state_dict(), target_path)
        return target_path

    def load_checkpoint(self, path: str | Path, weights_only: bool = True) -> None:
        """Load saved `q_net` weights into both online and target networks."""
        state_dict = torch.load(path, map_location=self.device, weights_only=weights_only)
        self.q_net.load_state_dict(state_dict)
        self.target_net.load_state_dict(state_dict)
