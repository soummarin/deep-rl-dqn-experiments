"""Atari Pong preprocessing wrappers matching Mnih et al. (2015)."""

from __future__ import annotations

from typing import Optional

import ale_py
import gymnasium as gym


def make_atari_pong_env(render_mode: Optional[str] = None) -> gym.Env:
    """Create `ALE/Pong-v5` with 4-frame skip, 84x84 grayscale, no-ops, and 4-frame stacking."""
    gym.register_envs(ale_py)
    env = gym.make(
        "ALE/Pong-v5",
        frameskip=1,
        repeat_action_probability=0.0,
        render_mode=render_mode,
    )
    env = gym.wrappers.AtariPreprocessing(
        env,
        noop_max=30,
        frame_skip=4,
        screen_size=84,
        grayscale_obs=True,
        scale_obs=False,
    )
    return gym.wrappers.FrameStackObservation(env, stack_size=4)
