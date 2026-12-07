"""TreasureGrid: custom Gymnasium grid-world environment with sparse, shaped, and dynamic variants.

Reference (TreasureGrid-v0)
---------------------------
N×N grid (default N=6) with fixed walls, 2 traps and 1 treasure.
Actions: 0=up, 1=down, 2=left, 3=right (bumping a wall = stay).
Terminated on treasure (+1) or trap (−1). Truncated after 4·N² steps.

Variants (reward / state / dynamics) are selected with `version`:
  v0  sparse reward, coordinate obs, fixed treasure + fixed traps, random start
  v1  shaped reward (Manhattan progress), same observation / layout as v0
  v2  sparse reward, flat multi-channel grid obs, random treasure & traps at
      reset, traps that move randomly each step (dynamic)
"""

from __future__ import annotations

from collections import deque
from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces


# action → (dr, dc)  — row increases downward
ACTION_DELTAS = {
    0: (-1, 0),  # up
    1: (1, 0),   # down
    2: (0, -1),  # left
    3: (0, 1),   # right
}


def default_walls(n: int) -> set[tuple[int, int]]:
    """Light interior walls that keep the grid well connected (corridor gaps)."""
    if n < 5:
        return set()
    # Two short wall segments with gaps — enough structure, easy to navigate.
    mid = n // 2
    return {(mid, 1), (mid, 2), (1, mid), (2, mid)}


class TreasureGridEnv(gym.Env):
    """Gymnasium TreasureGrid environment (see module docstring)."""

    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        n: int = 6,
        version: str = "v0",
        max_steps: Optional[int] = None,
        render_mode: Optional[str] = None,
        walls: Optional[set[tuple[int, int]]] = None,
        fixed_treasure: Optional[tuple[int, int]] = None,
    ):
        super().__init__()
        if version not in {"v0", "v1", "v2"}:
            raise ValueError(f"unknown version {version!r}")
        if int(n) < 2:
            raise ValueError(f"grid size n must be >= 2, got {n}")
        self.n = int(n)
        self.version = version
        self.render_mode = render_mode
        self.max_steps = int(max_steps) if max_steps is not None else 4 * self.n * self.n
        self.walls = set(walls) if walls is not None else default_walls(self.n)

        # Fixed treasure / traps used by v0 / v1 (only the agent start is random).
        if fixed_treasure is None:
            fixed_treasure = (self.n - 1, self.n - 1)
            if fixed_treasure in self.walls:
                fixed_treasure = (self.n - 1, self.n - 2)
        self.fixed_treasure = fixed_treasure
        # Default traps: top-right-ish and mid-left free cells.
        candidates = [
            c for c in [(0, self.n - 1), (self.n // 2, 0), (0, self.n // 2), (2, 2)]
            if c not in self.walls and c != self.fixed_treasure
        ]
        self.fixed_traps = candidates[:2]
        while len(self.fixed_traps) < 2:
            available = self._free_cells({self.fixed_treasure, *self.fixed_traps})
            if not available:
                raise ValueError(f"Not enough free cells in {self.n}x{self.n} grid to place 2 traps")
            self.fixed_traps.append(available[0])

        self.action_space = spaces.Discrete(4)

        if version in {"v0", "v1"}:
            # [ax, ay, tx, ty, t1x, t1y, t2x, t2y] scaled to [0, 1]
            self.observation_space = spaces.Box(
                low=0.0, high=1.0, shape=(8,), dtype=np.float32
            )
        else:
            # channels: wall, agent, treasure, trap  → flat vector of length 4·N²
            self.observation_space = spaces.Box(
                low=0.0, high=1.0, shape=(4 * self.n * self.n,), dtype=np.float32
            )

        self.agent: tuple[int, int] = (0, 0)
        self.treasure: tuple[int, int] = self.fixed_treasure
        self.traps: list[tuple[int, int]] = []
        self.steps = 0
        self._np_random: np.random.Generator = np.random.default_rng()

    # ------------------------------------------------------------------ utils
    def _free_cells(self, forbidden: set[tuple[int, int]] | None = None) -> list[tuple[int, int]]:
        forbidden = forbidden or set()
        return [
            (r, c)
            for r in range(self.n)
            for c in range(self.n)
            if (r, c) not in self.walls and (r, c) not in forbidden
        ]

    def _obs(self) -> np.ndarray:
        if self.version in {"v0", "v1"}:
            coords = [
                self.agent[0], self.agent[1],
                self.treasure[0], self.treasure[1],
                self.traps[0][0], self.traps[0][1],
                self.traps[1][0], self.traps[1][1],
            ]
            return (np.asarray(coords, dtype=np.float32) / max(self.n - 1, 1)).astype(np.float32)

        grid = np.zeros((4, self.n, self.n), dtype=np.float32)
        for r, c in self.walls:
            grid[0, r, c] = 1.0
        grid[1, self.agent[0], self.agent[1]] = 1.0
        grid[2, self.treasure[0], self.treasure[1]] = 1.0
        for tr, tc in self.traps:
            grid[3, tr, tc] = 1.0
        return grid.reshape(-1)

    def _manhattan(self, a: tuple[int, int], b: tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _move(self, pos: tuple[int, int], action: int) -> tuple[int, int]:
        dr, dc = ACTION_DELTAS[int(action)]
        nr, nc = pos[0] + dr, pos[1] + dc
        if not (0 <= nr < self.n and 0 <= nc < self.n):
            return pos
        if (nr, nc) in self.walls:
            return pos
        return (nr, nc)

    def _move_traps(self) -> None:
        """Each trap takes one random legal step (or stays). Used by v2."""
        new_traps: list[tuple[int, int]] = []
        occupied = {self.agent, self.treasure, *self.walls}
        for trap in self.traps:
            candidates = [trap]
            for a in range(4):
                nxt = self._move(trap, a)
                if nxt not in occupied and nxt not in new_traps:
                    candidates.append(nxt)
            choice = candidates[int(self._np_random.integers(0, len(candidates)))]
            new_traps.append(choice)
            occupied.add(choice)
        self.traps = new_traps

    # --------------------------------------------------------------- Gym API
    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self._np_random = np.random.default_rng(seed)

        options = options or {}
        self.steps = 0

        # Optional deterministic layout (used by unit tests / demos).
        if {"treasure", "traps", "agent"} <= set(options):
            self.treasure = tuple(options["treasure"])  # type: ignore[assignment]
            self.traps = [tuple(t) for t in options["traps"]]  # type: ignore[misc]
            self.agent = tuple(options["agent"])  # type: ignore[assignment]
            return self._obs(), self._info(success=False, hit_trap=False)

        if self.version == "v2":
            # Random treasure + traps each episode; keep a reachable start.
            for _ in range(200):
                free = self._free_cells()
                self.treasure = free[int(self._np_random.integers(0, len(free)))]
                free = self._free_cells({self.treasure})
                self._np_random.shuffle(free)
                if len(free) < 3:
                    continue
                self.traps = [free[0], free[1]]
                starts = self._free_cells({self.treasure, *self.traps})
                if not starts:
                    continue
                self.agent = starts[int(self._np_random.integers(0, len(starts)))]
                if bfs_shortest_length(
                    self.n, self.walls, self.agent, self.treasure, set(self.traps)
                ) is not None:
                    break
        else:
            # v0 / v1: fixed treasure & traps; only the start cell is random.
            self.treasure = self.fixed_treasure
            self.traps = list(self.fixed_traps)
            starts = [
                s for s in self._free_cells({self.treasure, *self.traps})
                if bfs_shortest_length(self.n, self.walls, s, self.treasure, set(self.traps)) is not None
            ]
            if not starts:  # should not happen with the default layout
                starts = self._free_cells({self.treasure, *self.traps}) or [(0, 0)]
            self.agent = starts[int(self._np_random.integers(0, len(starts)))]

        return self._obs(), self._info(success=False, hit_trap=False)

    def step(self, action: int):
        assert self.action_space.contains(action), f"invalid action {action}"
        prev_dist = self._manhattan(self.agent, self.treasure)
        prev_agent = self.agent
        self.agent = self._move(self.agent, action)
        bumped = self.agent == prev_agent
        self.steps += 1

        if self.version == "v2":
            self._move_traps()

        hit_treasure = self.agent == self.treasure
        hit_trap = self.agent in self.traps
        terminated = bool(hit_treasure or hit_trap)
        truncated = bool(self.steps >= self.max_steps and not terminated)

        if hit_treasure:
            reward = 1.0
        elif hit_trap:
            reward = -1.0
        elif self.version == "v1":
            # Mild Manhattan shaping (kept small so it does not drown +1/−1).
            new_dist = self._manhattan(self.agent, self.treasure)
            reward = 0.05 * float(prev_dist - new_dist) - 0.01 - (0.05 if bumped else 0.0)
        else:
            # Sparse (v0 / v2): small step cost + bump penalty (avoids wall-spinning).
            reward = -0.01 - (0.05 if bumped else 0.0)

        return (
            self._obs(),
            float(reward),
            terminated,
            truncated,
            self._info(success=hit_treasure, hit_trap=hit_trap),
        )

    def _info(self, success: bool, hit_trap: bool) -> dict:
        return {
            "success": success,
            "hit_trap": hit_trap,
            "steps": self.steps,
            "agent": self.agent,
            "treasure": self.treasure,
            "traps": list(self.traps),
            "bfs_length": bfs_shortest_length(
                self.n, self.walls, self.agent, self.treasure, set(self.traps)
            ),
        }

    def render(self):
        cells = [["." for _ in range(self.n)] for _ in range(self.n)]
        for r, c in self.walls:
            cells[r][c] = "#"
        for r, c in self.traps:
            cells[r][c] = "X"
        tr, tc = self.treasure
        cells[tr][tc] = "T"
        ar, ac = self.agent
        cells[ar][ac] = "A"
        text = "\n".join(" ".join(row) for row in cells)
        if self.render_mode == "ansi" or self.render_mode is None:
            return text
        # Simple RGB visualisation (one pixel per cell).
        rgb = np.zeros((self.n, self.n, 3), dtype=np.uint8)
        rgb[:, :] = (240, 240, 240)
        for r, c in self.walls:
            rgb[r, c] = (40, 40, 40)
        for r, c in self.traps:
            rgb[r, c] = (200, 40, 40)
        rgb[tr, tc] = (40, 180, 40)
        rgb[ar, ac] = (40, 40, 200)
        return rgb

    def get_wrapper_attr(self, name: str):
        return getattr(self, name)


# ------------------------------------------------------------------ baselines
def bfs_shortest_length(
    n: int,
    walls: set[tuple[int, int]],
    start: tuple[int, int],
    goal: tuple[int, int],
    traps: set[tuple[int, int]],
) -> Optional[int]:
    """Length of the shortest path start→goal avoiding walls and traps, or None."""
    if start == goal:
        return 0
    blocked = walls | traps
    q: deque[tuple[tuple[int, int], int]] = deque([(start, 0)])
    seen = {start}
    while q:
        (r, c), dist = q.popleft()
        for dr, dc in ACTION_DELTAS.values():
            nr, nc = r + dr, c + dc
            if not (0 <= nr < n and 0 <= nc < n):
                continue
            nxt = (nr, nc)
            if nxt in blocked or nxt in seen:
                continue
            if nxt == goal:
                return dist + 1
            seen.add(nxt)
            q.append((nxt, dist + 1))
    return None


def bfs_shortest_action(
    n: int,
    walls: set[tuple[int, int]],
    start: tuple[int, int],
    goal: tuple[int, int],
    traps: set[tuple[int, int]],
) -> Optional[int]:
    """First action of a shortest path, or None if unreachable."""
    if start == goal:
        return 0
    blocked = walls | traps
    q: deque[tuple[int, int]] = deque([start])
    parent: dict[tuple[int, int], tuple[tuple[int, int], int]] = {}
    seen = {start}
    found = None
    while q and found is None:
        r, c = q.popleft()
        for action, (dr, dc) in ACTION_DELTAS.items():
            nr, nc = r + dr, c + dc
            if not (0 <= nr < n and 0 <= nc < n):
                continue
            nxt = (nr, nc)
            if nxt in blocked or nxt in seen:
                continue
            parent[nxt] = ((r, c), action)
            if nxt == goal:
                found = nxt
                break
            seen.add(nxt)
            q.append(nxt)
    if found is None:
        return None
    node = found
    first_action = None
    while node != start:
        node, first_action = parent[node]
    return first_action


def make_env(version: str = "v0", n: int = 6, **kwargs) -> TreasureGridEnv:
    """Factory used by the notebook."""
    return TreasureGridEnv(n=n, version=version, **kwargs)


# Register Gymnasium ids so `gym.make("TreasureGrid-v0")` works after import.
for _v in ("v0", "v1", "v2"):
    _env_id = f"TreasureGrid-{_v}"
    if _env_id not in gym.envs.registry:
        gym.register(
            id=_env_id,
            entry_point="src.environments.treasure_grid:TreasureGridEnv",
            kwargs={"version": _v, "n": 6},
        )


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    for ver in ("v0", "v1", "v2"):
        env = TreasureGridEnv(version=ver)
        check_env(env, skip_render_check=True)
        obs, info = env.reset(seed=0)
        print(f"{ver}: obs_shape={obs.shape}, info_bfs={info['bfs_length']}")
        for _ in range(5):
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            if term or trunc:
                obs, info = env.reset()
        print(env.render())
        print("---")
