"""Tests for TreasureGrid environment and BFS optimal path baselines.

Requires `gymnasium`; automatically skipped if `gymnasium` is not installed.
"""

from __future__ import annotations

import pytest

gym = pytest.importorskip("gymnasium")
from gymnasium.utils.env_checker import check_env

from src.environments.treasure_grid import (
    TreasureGridEnv,
    bfs_shortest_action,
    bfs_shortest_length,
    default_walls,
    make_env,
)


@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
def test_treasure_grid_check_env_and_reset(version: str) -> None:
    env = make_env(version=version, n=6)
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=0)
    expected_dim = 8 if version in {"v0", "v1"} else 4 * 6 * 6
    assert obs.shape == (expected_dim,)
    assert info["bfs_length"] is not None
    env.close()


def test_bfs_reaches_treasure_in_optimal_steps() -> None:
    env = TreasureGridEnv(n=6, version="v0")
    obs, info = env.reset(seed=0, options={"agent": (5, 0), "treasure": (5, 5), "traps": [(0, 5), (3, 0)]})
    optimal_len = bfs_shortest_length(env.n, env.walls, env.agent, env.treasure, set(env.traps))
    assert optimal_len == 5

    steps = 0
    done = False
    while not done:
        action = bfs_shortest_action(env.n, env.walls, env.agent, env.treasure, set(env.traps))
        assert action is not None
        _, _, term, trunc, info = env.step(action)
        steps += 1
        done = term or trunc

    assert info["success"] is True
    assert steps == optimal_len
    assert len(default_walls(6)) == 4
    env.close()
