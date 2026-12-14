"""Unit tests for training loops, greedy evaluation, and value-bias metrics."""

from __future__ import annotations

import numpy as np
import pytest

from src.agents import DQNAgent
from src.evaluation import (
    discounted_returns,
    evaluate_greedy,
    exceeds_minmax_band,
    measure_value_bias,
    train_episodic,
    usable_states,
)


class _DummyVectorEnv:
    """Minimal Gymnasium-like environment for testing loops without external deps."""

    def __init__(self, max_len: int = 5, terminate_at_end: bool = True) -> None:
        self.max_len = max_len
        self.terminate_at_end = terminate_at_end
        self._step = 0

    def reset(self, seed: int | None = None):
        self._step = 0
        rng = np.random.default_rng(seed)
        return rng.standard_normal(4).astype(np.float32), {"bfs_length": 3}

    def step(self, action: int):
        self._step += 1
        done_step = self._step >= self.max_len
        terminated = done_step and self.terminate_at_end
        truncated = done_step and not self.terminate_at_end
        obs = np.full(4, float(self._step), dtype=np.float32)
        return obs, 1.0, terminated, truncated, {"success": terminated}


def test_discounted_returns_and_usable_states() -> None:
    rewards = [1.0, 1.0, 1.0]
    g = discounted_returns(rewards, gamma=0.5)
    assert np.allclose(g, [1.75, 1.5, 1.0])

    assert np.array_equal(usable_states(10, terminated=True, min_horizon=400), np.arange(10))
    assert np.array_equal(usable_states(500, terminated=False, min_horizon=400), np.arange(100))
    assert len(usable_states(200, terminated=False, min_horizon=400)) == 0


def test_exceeds_minmax_band() -> None:
    # Difference = 150, candidate band = 30, ref band = 50 -> True
    assert exceeds_minmax_band([470.0, 490.0, 500.0], [300.0, 340.0, 350.0]) is True
    # Difference = 180, ref band = 344.2 -> False (matches CartPole soft vs hard greedy rule)
    assert exceeds_minmax_band([500.0, 500.0, 469.0], [271.6, 500.0, 155.8]) is False


def test_episodic_train_eval_and_bias_pipeline() -> None:
    env = _DummyVectorEnv(max_len=6, terminate_at_end=True)
    agent = DQNAgent(4, 2, hidden_dim=16, batch_size=4, learning_starts=4, seed=0)
    out = train_episodic(agent, env, n_episodes=5, eps_decay_steps=10, verbose=False)
    assert len(out["scores"]) == 5
    assert all(s == pytest.approx(6.0) for s in out["scores"])
    assert len(agent.q_per_episode) == 5

    ev = evaluate_greedy(agent, env, n_episodes=4, seed=100_000)
    assert ev["returns"].shape == (4,)
    assert ev["mean_bfs"] == pytest.approx(3.0)
    assert ev["successes"].mean() == pytest.approx(1.0)

    bias = measure_value_bias(agent, env, gamma=0.99, n_episodes=4, seed=100_000)
    assert bias["q"].shape == (24,)
    assert bias["g"].shape == (24,)
    assert bias["q0"].shape == (4,)
    assert bias["g0"].shape == (4,)
