"""Environment factories and custom Gymnasium environments."""

from typing import Any

__all__ = [
    "TreasureGridEnv",
    "bfs_shortest_action",
    "bfs_shortest_length",
    "make_atari_pong_env",
    "make_treasure_grid_env",
]


def __getattr__(name: str) -> Any:
    if name in {"TreasureGridEnv", "bfs_shortest_action", "bfs_shortest_length"}:
        from src.environments import treasure_grid

        return getattr(treasure_grid, name)
    if name == "make_treasure_grid_env":
        from src.environments.treasure_grid import make_env

        return make_env
    if name == "make_atari_pong_env":
        from src.environments.atari_wrappers import make_atari_pong_env

        return make_atari_pong_env
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
