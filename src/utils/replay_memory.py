"""Replay buffers for vector observations and uint8 Atari frame stacks."""

from __future__ import annotations

import random
from collections import deque, namedtuple
from typing import Optional

import numpy as np
import torch


Transition = namedtuple("Transition", ("state", "action", "reward", "next_state", "terminated"))


class ReplayMemory:
    """Experience replay buffer backed by a bounded deque for vector states."""

    def __init__(
        self,
        capacity: int,
        shuffle: bool = True,
        device: Optional[torch.device] = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self.memory: deque[Transition] = deque(maxlen=capacity)
        self.shuffle = shuffle
        self.device = device or torch.device("cpu")

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool | float,
    ) -> None:
        """Append a transition, evicting the oldest if at capacity."""
        self.memory.append(Transition(state, action, reward, next_state, terminated))

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        """Sample a minibatch uniformly (shuffle=True) or return the most recent transitions in order."""
        if batch_size > len(self.memory):
            raise ValueError(f"Cannot sample {batch_size} transitions from buffer of size {len(self.memory)}")
        if self.shuffle:
            batch = random.sample(self.memory, batch_size)
        else:
            batch = list(self.memory)[-batch_size:]
        states, actions, rewards, next_states, terminateds = zip(*batch)
        return (
            torch.as_tensor(np.array(states), dtype=torch.float32, device=self.device),
            torch.as_tensor(actions, dtype=torch.int64, device=self.device),
            torch.as_tensor(rewards, dtype=torch.float32, device=self.device),
            torch.as_tensor(np.array(next_states), dtype=torch.float32, device=self.device),
            torch.as_tensor(terminateds, dtype=torch.float32, device=self.device),
        )

    def __len__(self) -> int:
        return len(self.memory)


class Uint8ReplayMemory:
    """Pre-allocated circular replay buffer storing pixel stacks as uint8 (~56 KB/transition for 4x84x84)."""

    def __init__(
        self,
        capacity: int,
        state_shape: tuple[int, ...] = (4, 84, 84),
        shuffle: bool = True,
        device: Optional[torch.device] = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self.capacity = capacity
        self.shuffle = shuffle
        self.device = device or torch.device("cpu")
        self.states = np.zeros((capacity, *state_shape), dtype=np.uint8)
        self.next_states = np.zeros((capacity, *state_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminateds = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool | float,
    ) -> None:
        """Write transition into the circular buffer."""
        i = self.pos
        self.states[i] = state
        self.next_states[i] = next_state
        self.actions[i] = action
        self.rewards[i] = reward
        self.terminateds[i] = float(terminated)
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        """Sample uint8 states and transition metadata as tensors on target device."""
        if batch_size > self.size:
            raise ValueError(f"Cannot sample {batch_size} transitions from buffer of size {self.size}")
        if self.shuffle:
            idx = np.array(random.sample(range(self.size), batch_size), dtype=np.int64)
        else:
            idx = (self.pos - batch_size + np.arange(batch_size)) % self.capacity
        return (
            torch.as_tensor(self.states[idx], device=self.device),
            torch.as_tensor(self.actions[idx], device=self.device),
            torch.as_tensor(self.rewards[idx], device=self.device),
            torch.as_tensor(self.next_states[idx], device=self.device),
            torch.as_tensor(self.terminateds[idx], device=self.device),
        )

    def __len__(self) -> int:
        return self.size
