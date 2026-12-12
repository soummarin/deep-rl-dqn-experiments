#!/usr/bin/env python3
"""Evaluate saved `.pth` checkpoints greedily on held-out Gymnasium seeds."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents import DQNAgent
from src.evaluation import evaluate_greedy
from src.utils import EVAL_EPISODES, EVAL_SEED


def _make_eval_env(env_name: str):
    import gymnasium as gym

    if env_name.startswith("TreasureGrid-"):
        from src.environments.treasure_grid import make_env

        version = env_name.split("-", 1)[1]
        return make_env(version=version, n=6)
    return gym.make(env_name)


def _agent_kwargs(env_name: str, arch: str) -> dict:
    dueling = "Dueling" in arch
    if env_name == "CartPole-v1":
        return dict(state_dim=4, action_dim=2, hidden_dim=64, dueling=dueling)
    if env_name == "LunarLander-v3":
        return dict(state_dim=8, action_dim=4, hidden_dim=128, dueling=dueling)
    if env_name in {"TreasureGrid-v0", "TreasureGrid-v1"}:
        return dict(state_dim=8, action_dim=4, hidden_dim=64, dueling=dueling)
    if env_name == "TreasureGrid-v2":
        return dict(state_dim=144, action_dim=4, hidden_dim=64, dueling=dueling)
    raise ValueError(f"Unsupported environment for local checkpoint evaluation: {env_name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate local DQN/DDQN/Dueling checkpoints.")
    parser.add_argument("--episodes", type=int, default=EVAL_EPISODES, help="Greedy evaluation episodes.")
    parser.add_argument("--seed", type=int, default=EVAL_SEED, help="Base evaluation seed.")
    parser.add_argument("--env-filter", type=str, default="", help="Optional substring filter on environment.")
    args = parser.parse_args()

    try:
        import gymnasium  # noqa: F401
    except ImportError as exc:
        print(f"Cannot run live environment evaluation: {exc}. Install dependencies from requirements.txt.")
        return 1

    inv_path = ROOT / "models" / "checkpoint_inventory.csv"
    with inv_path.open() as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        if row["local_status"] != "Present":
            continue
        env_name = row["environment"]
        if args.env_filter and args.env_filter.lower() not in env_name.lower():
            continue
        ckpt_path = ROOT / row["path"]
        try:
            env = _make_eval_env(env_name)
        except Exception as exc:
            print(f"SKIP {row['filename']:40s} | {env_name}: {exc}")
            continue

        agent = DQNAgent(**_agent_kwargs(env_name, row["architecture"]))
        agent.load_checkpoint(ckpt_path)
        ev = evaluate_greedy(agent, env, n_episodes=args.episodes, seed=args.seed)
        env.close()
        extra = f" | succ {ev['successes'].mean():.2f}" if env_name.startswith("TreasureGrid-") else ""
        print(
            f"{row['filename']:42s} | {env_name:15s} | "
            f"greedy {ev['returns'].mean():7.2f} +/- {ev['returns'].std():5.2f}{extra}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
