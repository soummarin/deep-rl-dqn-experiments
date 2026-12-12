#!/usr/bin/env python3
"""Run random and BFS shortest-path baselines across TreasureGrid versions v0, v1, and v2."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark random vs. BFS baselines on TreasureGrid.")
    parser.add_argument("--episodes", type=int, default=50, help="Number of episodes per baseline.")
    parser.add_argument("--seed", type=int, default=1234, help="Base seed.")
    parser.add_argument("--grid-size", type=int, default=6, help="Grid side length N.")
    args = parser.parse_args()

    try:
        from src.environments.treasure_grid import bfs_shortest_action, make_env
    except ImportError as exc:
        print(f"Cannot run TreasureGrid baselines: {exc}. Install dependencies from requirements.txt.")
        return 1

    for version in ("v0", "v1", "v2"):
        for policy in ("random", "bfs"):
            env = make_env(version=version, n=args.grid_size)
            returns, lengths, successes, ratios = [], [], [], []
            for i in range(args.episodes):
                _, info = env.reset(seed=args.seed + i)
                bfs0 = info.get("bfs_length")
                done, total_r, steps = False, 0.0, 0
                while not done:
                    if policy == "random":
                        action = env.action_space.sample()
                    else:
                        action = bfs_shortest_action(env.n, env.walls, env.agent, env.treasure, set(env.traps))
                        if action is None:
                            action = env.action_space.sample()
                    _, r, term, trunc, info = env.step(action)
                    total_r += float(r)
                    steps += 1
                    done = bool(term or trunc)
                returns.append(total_r)
                lengths.append(steps)
                successes.append(float(info.get("success", False)))
                if bfs0 and bfs0 > 0:
                    ratios.append(steps / bfs0)
            env.close()
            print(
                f"{version} | {policy:6s} | return {np.mean(returns):+.3f} | "
                f"success {np.mean(successes):.2f} | len {np.mean(lengths):5.2f} | "
                f"len/BFS {np.mean(ratios):.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
