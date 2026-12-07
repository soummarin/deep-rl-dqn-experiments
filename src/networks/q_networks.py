"""Neural network architectures for standard and dueling Deep Q-Learning.

Attribute names (`fc1`, `fc2`, `out`, `body`, `v1`, `v2`, `a1`, `a2`, `conv1`, `conv2`, `conv3`)
preserve exact `state_dict` compatibility with all saved `.pth` model checkpoints.
"""

from __future__ import annotations

from typing import Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


StateDim = Union[int, Sequence[int]]


def _resolve_vector_dim(state_dim: StateDim) -> int:
    if isinstance(state_dim, int):
        return state_dim
    if len(state_dim) == 1:
        return int(state_dim[0])
    raise ValueError(f"Expected scalar or 1D state_dim for MLP, got {state_dim!r}")


class QNetwork(nn.Module):
    """Two-hidden-layer MLP Q-network (`state_dim -> hidden_dim -> hidden_dim -> action_dim`)."""

    def __init__(self, state_dim: StateDim, action_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        in_dim = _resolve_vector_dim(state_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, action_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.out(x)


class DuelingQNetwork(nn.Module):
    """Dueling MLP Q-network combining state value V(s) and mean-centered advantage A(s, a)."""

    def __init__(self, state_dim: StateDim, action_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        in_dim = _resolve_vector_dim(state_dim)
        self.body = nn.Linear(in_dim, hidden_dim)
        self.v1 = nn.Linear(hidden_dim, hidden_dim)
        self.v2 = nn.Linear(hidden_dim, 1)
        self.a1 = nn.Linear(hidden_dim, hidden_dim)
        self.a2 = nn.Linear(hidden_dim, action_dim)

    def value_advantage(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return separate state-value V(s) and action-advantage A(s, a) tensors."""
        h = F.relu(self.body(state))
        v = self.v2(F.relu(self.v1(h)))
        a = self.a2(F.relu(self.a1(h)))
        return v, a

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        v, a = self.value_advantage(state)
        return v + a - a.mean(dim=1, keepdim=True)


class NatureCNNQNetwork(nn.Module):
    """Nature DQN CNN (Mnih et al., 2015) for stacked 84x84 uint8 Atari frames (1,687,206 params)."""

    def __init__(self, state_dim: Sequence[int], action_dim: int, hidden_dim: int = 512) -> None:
        super().__init__()
        if len(state_dim) != 3:
            raise ValueError(f"Expected 3D (C, H, W) state_dim for CNN, got {state_dim!r}")
        in_channels = int(state_dim[0])
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.fc1 = nn.Linear(64 * 7 * 7, hidden_dim)
        self.out = nn.Linear(hidden_dim, action_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = state.float() / 255.0
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.fc1(x.flatten(start_dim=1)))
        return self.out(x)


class DuelingCNNQNetwork(nn.Module):
    """Dueling Nature CNN sharing 3 convolutional layers before separate V(s) and A(s, a) heads."""

    def __init__(self, state_dim: Sequence[int], action_dim: int, hidden_dim: int = 512) -> None:
        super().__init__()
        if len(state_dim) != 3:
            raise ValueError(f"Expected 3D (C, H, W) state_dim for CNN, got {state_dim!r}")
        in_channels = int(state_dim[0])
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.v1 = nn.Linear(64 * 7 * 7, hidden_dim)
        self.v2 = nn.Linear(hidden_dim, 1)
        self.a1 = nn.Linear(64 * 7 * 7, hidden_dim)
        self.a2 = nn.Linear(hidden_dim, action_dim)

    def value_advantage(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return separate state-value V(s) and action-advantage A(s, a) tensors."""
        x = state.float() / 255.0
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x)).flatten(start_dim=1)
        v = self.v2(F.relu(self.v1(x)))
        a = self.a2(F.relu(self.a1(x)))
        return v, a

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        v, a = self.value_advantage(state)
        return v + a - a.mean(dim=1, keepdim=True)


CNNQNetwork = NatureCNNQNetwork


def build_q_network(
    state_dim: StateDim,
    action_dim: int,
    hidden_dim: int,
    dueling: bool = False,
) -> nn.Module:
    """Instantiate the appropriate MLP or CNN Q-network given `state_dim` and `dueling`."""
    is_image = isinstance(state_dim, (tuple, list)) and len(state_dim) == 3
    if is_image:
        cls = DuelingCNNQNetwork if dueling else NatureCNNQNetwork
        return cls(state_dim, action_dim, hidden_dim)
    cls = DuelingQNetwork if dueling else QNetwork
    return cls(state_dim, action_dim, hidden_dim)


def count_parameters(model: nn.Module) -> int:
    """Return total number of learnable scalar parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters())
