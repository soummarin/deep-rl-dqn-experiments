"""Canonical experimental configurations and exploration schedules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional


TRAIN_SEEDS: tuple[int, ...] = (0, 1, 2)
EVAL_EPISODES: int = 20
EVAL_SEED: int = 100_000


@dataclass(frozen=True)
class ExperimentConfig:
    """Hyperparameter specification for a benchmark environment."""

    env_id: str
    hidden_dim: int
    lr: float
    gamma: float
    buffer_size: int
    batch_size: int
    learn_every: int
    learning_starts: int
    target_update_every: int
    tau: float
    eps_start: float
    eps_end: float
    eps_decay_steps: int
    loss_type: Literal["mse", "huber"] = "mse"
    grad_clip: Optional[float] = None
    n_episodes: Optional[int] = None
    total_steps: Optional[int] = None
    max_steps_per_episode: Optional[int] = None
    target_score: Optional[float] = None


ENV_CONFIGS: dict[str, ExperimentConfig] = {
    "CartPole-v1": ExperimentConfig(
        env_id="CartPole-v1",
        hidden_dim=64,
        lr=5e-4,
        gamma=0.99,
        buffer_size=100_000,
        batch_size=64,
        learn_every=1,
        learning_starts=64,
        target_update_every=100,
        tau=0.01,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay_steps=10_000,
        loss_type="mse",
        grad_clip=None,
        n_episodes=300,
        max_steps_per_episode=500,
        target_score=475.0,
    ),
    "LunarLander-v3": ExperimentConfig(
        env_id="LunarLander-v3",
        hidden_dim=128,
        lr=5e-4,
        gamma=0.99,
        buffer_size=100_000,
        batch_size=64,
        learn_every=4,
        learning_starts=64,
        target_update_every=250,
        tau=0.01,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay_steps=25_000,
        loss_type="mse",
        grad_clip=None,
        n_episodes=800,
        max_steps_per_episode=1_000,
        target_score=200.0,
    ),
    # Reported experimental Pong runs used a shared 300,000-step budget across all variants.
    "ALE/Pong-v5": ExperimentConfig(
        env_id="ALE/Pong-v5",
        hidden_dim=512,
        lr=1e-4,
        gamma=0.99,
        buffer_size=100_000,
        batch_size=32,
        learn_every=1,
        learning_starts=10_000,
        target_update_every=1_000,
        tau=0.01,
        eps_start=1.0,
        eps_end=0.01,
        eps_decay_steps=300_000,
        loss_type="huber",
        grad_clip=10.0,
        total_steps=300_000,
        target_score=18.0,
    ),
    "TreasureGrid": ExperimentConfig(
        env_id="TreasureGrid-v0",
        hidden_dim=64,
        lr=5e-4,
        gamma=0.99,
        buffer_size=100_000,
        batch_size=64,
        learn_every=1,
        learning_starts=64,
        target_update_every=100,
        tau=0.01,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay_steps=15_000,
        loss_type="mse",
        grad_clip=None,
        n_episodes=600,
        max_steps_per_episode=144,
        target_score=None,
    ),
}


def epsilon_at(
    step: int,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    decay_steps: int = 10_000,
) -> float:
    """Compute linear epsilon-greedy exploration rate at a given environment step."""
    if decay_steps <= 0:
        return float(eps_end)
    fraction = min(1.0, max(0, step) / decay_steps)
    return float(eps_start + fraction * (eps_end - eps_start))
