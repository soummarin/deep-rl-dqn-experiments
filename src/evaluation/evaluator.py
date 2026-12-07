"""Evaluation protocols, training loops, and value-estimation bias metrics."""

from __future__ import annotations

from collections import deque
from typing import Any, Optional, Sequence

import numpy as np
import torch
from tqdm import tqdm

from src.agents.dqn_agent import DQNAgent
from src.utils.config import epsilon_at


def discounted_returns(rewards: Sequence[float], gamma: float) -> np.ndarray:
    """Compute Monte Carlo returns-to-go G_t = r_t + gamma * G_{t+1} for a trajectory."""
    g_vals = np.zeros(len(rewards), dtype=np.float64)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = float(rewards[t]) + gamma * running
        g_vals[t] = running
    return g_vals


def usable_states(total_steps: int, terminated: bool, min_horizon: int = 400) -> np.ndarray:
    """Return step indices whose truncated tail contributes at most gamma^min_horizon."""
    if terminated:
        return np.arange(total_steps)
    return np.arange(max(total_steps - min_horizon, 0))


def train_episodic(
    agent: DQNAgent,
    env: Any,
    n_episodes: int = 300,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    eps_decay_steps: int = 10_000,
    seed: int = 0,
    target_score: Optional[float] = None,
    verbose: bool = True,
) -> dict[str, list[float] | list[int]]:
    """Train an agent for a fixed episode budget (CartPole, LunarLander, TreasureGrid)."""
    scores: list[float] = []
    lengths: list[int] = []
    successes: list[float] = []
    window: deque[float] = deque(maxlen=100)
    progress = tqdm(range(1, n_episodes + 1), disable=not verbose, leave=False)

    for episode in progress:
        state, _ = env.reset(seed=seed * 10_000 + episode)
        score, done, steps = 0.0, False, 0
        n_before = len(agent.q_means)
        success = False

        while not done:
            eps = epsilon_at(agent.env_steps, eps_start, eps_end, eps_decay_steps)
            action = agent.act(state, eps)
            next_state, reward, terminated, truncated, info = env.step(action)
            agent.step(state, action, float(reward), next_state, terminated)
            done = bool(terminated or truncated)
            state = next_state
            score += float(reward)
            steps += 1
            if isinstance(info, dict):
                success = bool(info.get("success", False))

        scores.append(score)
        lengths.append(steps)
        successes.append(float(success))
        window.append(score)
        new_q = agent.q_means[n_before:]
        agent.q_per_episode.append(float(np.mean(new_q)) if new_q else float("nan"))
        progress.set_postfix(avg100=f"{np.mean(window):.1f}", eps=f"{eps:.2f}")

        if target_score is not None and len(window) == 100 and float(np.mean(window)) >= target_score:
            break

    return {"scores": scores, "lengths": lengths, "successes": successes}


def train_steps(
    agent: DQNAgent,
    env: Any,
    total_steps: int = 300_000,
    eps_start: float = 1.0,
    eps_end: float = 0.01,
    eps_decay_steps: int = 300_000,
    seed: int = 0,
    clip_reward: bool = True,
    verbose: bool = True,
) -> tuple[list[float], list[int]]:
    """Train an agent for a fixed environment-step budget (Atari Pong)."""
    scores: list[float] = []
    ep_steps: list[int] = []
    progress = tqdm(total=total_steps, disable=not verbose, leave=False)
    episode = 0

    while agent.env_steps < total_steps:
        episode += 1
        state, _ = env.reset(seed=seed * 10_000 + episode)
        score, done = 0.0, False
        while not done and agent.env_steps < total_steps:
            eps = epsilon_at(agent.env_steps, eps_start, eps_end, eps_decay_steps)
            action = agent.act(state, eps)
            next_state, reward, terminated, truncated, _ = env.step(action)
            train_reward = float(np.sign(reward)) if clip_reward else float(reward)
            agent.step(state, action, train_reward, next_state, terminated)
            done = bool(terminated or truncated)
            state = next_state
            score += float(reward)
            progress.update(1)

        if done:
            scores.append(score)
            ep_steps.append(agent.env_steps)
            progress.set_postfix(last20=f"{np.mean(scores[-20:]):.1f}", eps=f"{eps:.2f}", games=len(scores))

    progress.close()
    return scores, ep_steps


def evaluate_greedy(
    agent: DQNAgent,
    env: Any,
    n_episodes: int = 20,
    seed: int = 100_000,
) -> dict[str, Any]:
    """Evaluate greedy policy (epsilon=0) on fresh held-out seeds."""
    agent.q_net.eval()
    returns = np.zeros(n_episodes, dtype=np.float64)
    lengths = np.zeros(n_episodes, dtype=np.float64)
    successes = np.zeros(n_episodes, dtype=np.float64)
    bfs_lens: list[int] = []

    for i in range(n_episodes):
        state, info = env.reset(seed=seed + i)
        if isinstance(info, dict) and info.get("bfs_length") is not None:
            bfs_lens.append(int(info["bfs_length"]))
        done, ep_len = False, 0
        while not done:
            action = agent.act(state, epsilon=0.0)
            state, reward, terminated, truncated, info = env.step(action)
            returns[i] += float(reward)
            ep_len += 1
            done = bool(terminated or truncated)
        lengths[i] = ep_len
        if isinstance(info, dict):
            successes[i] = float(info.get("success", False))

    return {
        "returns": returns,
        "lengths": lengths,
        "successes": successes,
        "mean_bfs": float(np.mean(bfs_lens)) if bfs_lens else float("nan"),
    }


def measure_value_bias(
    agent: DQNAgent,
    env: Any,
    gamma: float,
    n_episodes: int = 20,
    seed: int = 100_000,
    clip: bool = False,
    min_horizon: int = 400,
) -> dict[str, np.ndarray]:
    """Measure overestimation bias mean(max_a Q(s, a) - G_t) over greedy trajectories."""
    agent.q_net.eval()
    q_all, g_all, q0, g0 = [], [], [], []
    dtype = torch.uint8 if agent.is_image else torch.float32

    for i in range(n_episodes):
        state, _ = env.reset(seed=seed + i)
        q_pred: list[float] = []
        rewards: list[float] = []
        done = False
        terminated = False

        while not done:
            with torch.no_grad():
                state_t = torch.as_tensor(state, dtype=dtype, device=agent.device).unsqueeze(0)
                q = agent.q_net(state_t)
            q_pred.append(float(q.max().item()))
            state, reward, terminated, truncated, _ = env.step(int(q.argmax(dim=1).item()))
            rewards.append(float(np.sign(reward)) if clip else float(reward))
            done = bool(terminated or truncated)

        g_vals = discounted_returns(rewards, gamma)
        keep = usable_states(len(rewards), bool(terminated), min_horizon=min_horizon)
        q_arr = np.asarray(q_pred, dtype=np.float64)
        if len(keep) > 0:
            q_all.append(q_arr[keep])
            g_all.append(g_vals[keep])
        q0.append(q_arr[0])
        g0.append(float(g_vals[0]))

    return {
        "q": np.concatenate(q_all) if q_all else np.array([], dtype=np.float64),
        "g": np.concatenate(g_all) if g_all else np.array([], dtype=np.float64),
        "q0": np.asarray(q0, dtype=np.float64),
        "g0": np.asarray(g0, dtype=np.float64),
    }


def exceeds_minmax_band(candidate_values: Sequence[float], reference_values: Sequence[float]) -> bool:
    """Return True iff |mean_cand - mean_ref| exceeds max(band_cand, band_ref)."""
    cand_band = float(max(candidate_values) - min(candidate_values))
    ref_band = float(max(reference_values) - min(reference_values))
    gap = abs(float(np.mean(candidate_values)) - float(np.mean(reference_values)))
    return gap > max(cand_band, ref_band)
