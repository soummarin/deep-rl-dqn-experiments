"""Unit tests for ReplayMemory and Uint8ReplayMemory."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.utils.replay_memory import ReplayMemory, Uint8ReplayMemory


def test_replay_memory_uniform_and_noreplay_modes() -> None:
    mem_ordered = ReplayMemory(capacity=32, shuffle=False)
    for i in range(100):
        mem_ordered.push(np.full(4, i, dtype=np.float32), i % 2, 1.0, np.full(4, i + 1, dtype=np.float32), False)
    assert len(mem_ordered) == 32
    states, actions, rewards, next_states, terminateds = mem_ordered.sample(32)
    assert states.dtype == torch.float32
    assert actions.dtype == torch.int64
    assert terminateds.dtype == torch.float32
    assert np.array_equal(states[:, 0].numpy(), np.arange(68, 100, dtype=np.float32))
    assert np.array_equal(next_states[:, 0].numpy(), np.arange(69, 101, dtype=np.float32))

    mem_random = ReplayMemory(capacity=500, shuffle=True)
    for i in range(200):
        mem_random.push(np.full(4, i, dtype=np.float32), 0, 0.0, np.full(4, i + 1, dtype=np.float32), 0.0)
    ids = mem_random.sample(64)[0][:, 0].numpy()
    assert not np.all(np.diff(ids) == 1)


def test_uint8_replay_memory_wrap_around_and_order() -> None:
    shape = (4, 84, 84)
    mem_ordered = Uint8ReplayMemory(capacity=16, state_shape=shape, shuffle=False)
    for i in range(50):
        mem_ordered.push(
            np.full(shape, i, dtype=np.uint8),
            i % 6,
            float(i),
            np.full(shape, i + 1, dtype=np.uint8),
            i % 5 == 0,
        )
    assert len(mem_ordered) == 16
    states, actions, rewards, next_states, terminateds = mem_ordered.sample(16)
    assert states.dtype == torch.uint8
    assert np.array_equal(states[:, 0, 0, 0].numpy(), np.arange(34, 50, dtype=np.uint8))

    mem_random = Uint8ReplayMemory(capacity=200, state_shape=shape, shuffle=True)
    for i in range(120):
        mem_random.push(np.full(shape, i, dtype=np.uint8), 0, 0.0, np.full(shape, i + 1, dtype=np.uint8), 0.0)
    ids = mem_random.sample(32)[0][:, 0, 0, 0].numpy()
    assert not np.all(np.diff(ids) == 1)


def test_replay_memory_validation_errors() -> None:
    with pytest.raises(ValueError):
        ReplayMemory(0)
    with pytest.raises(ValueError):
        Uint8ReplayMemory(-5)

    mem = ReplayMemory(10)
    mem.push(np.zeros(4, dtype=np.float32), 0, 0.0, np.zeros(4, dtype=np.float32), False)
    with pytest.raises(ValueError):
        mem.sample(5)
