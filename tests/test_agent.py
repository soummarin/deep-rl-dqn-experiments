"""Unit tests for DQNAgent switches, Double DQN targets, and training mechanics."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.agents import DQNAgent
from src.networks import DuelingCNNQNetwork, DuelingQNetwork, QNetwork
from src.utils.config import epsilon_at


def _perturb(net: torch.nn.Module, scale: float = 0.5) -> None:
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * scale + 0.25)


def test_epsilon_linear_schedule() -> None:
    assert epsilon_at(0, 1.0, 0.05, 10_000) == pytest.approx(1.0)
    assert epsilon_at(5_000, 1.0, 0.05, 10_000) == pytest.approx(0.525)
    assert epsilon_at(10_000, 1.0, 0.05, 10_000) == pytest.approx(0.05)
    assert epsilon_at(50_000, 1.0, 0.05, 10_000) == pytest.approx(0.05)


def test_agent_ablation_switches_and_updates() -> None:
    # No replay: capacity == batch_size, ordered sampling
    ag_nr = DQNAgent(4, 2, batch_size=16, use_replay=False, seed=0)
    for i in range(40):
        ag_nr.memory.push(np.full(4, i, dtype=np.float32), 0, 0.0, np.full(4, i + 1, dtype=np.float32), 0.0)
    assert len(ag_nr.memory) == 16
    assert np.array_equal(ag_nr.memory.sample(16)[0][:, 0].numpy(), np.arange(24, 40, dtype=np.float32))

    # No target network: targets follow q_net
    ag_nt = DQNAgent(4, 2, use_target_network=False, seed=0)
    _perturb(ag_nt.q_net)
    r = torch.tensor([1.0, 1.0])
    ns = torch.randn(2, 4)
    te = torch.tensor([1.0, 0.0])
    y = ag_nt.compute_targets(r, ns, te)
    assert y[0].item() == pytest.approx(1.0)
    assert torch.isclose(y[1], 1.0 + ag_nt.gamma * ag_nt.q_net(ns)[1].max())

    # Hard update only fires on multiples of C
    ag_hard = DQNAgent(4, 2, target_update="hard", target_update_every=10, seed=0)
    _perturb(ag_hard.q_net)
    ag_hard.updates = 9
    ag_hard.update_target_network()
    assert not torch.equal(ag_hard.target_net.fc1.weight, ag_hard.q_net.fc1.weight)
    ag_hard.updates = 10
    ag_hard.update_target_network()
    assert torch.equal(ag_hard.target_net.fc1.weight, ag_hard.q_net.fc1.weight)

    # Soft Polyak update
    ag_soft = DQNAgent(4, 2, target_update="soft", tau=0.01, seed=0)
    w_old = ag_soft.target_net.fc1.weight.detach().clone()
    _perturb(ag_soft.q_net)
    ag_soft.updates = 1
    ag_soft.update_target_network()
    expected = 0.99 * w_old + 0.01 * ag_soft.q_net.fc1.weight.detach()
    assert torch.allclose(ag_soft.target_net.fc1.weight, expected, atol=1e-6)


def test_double_dqn_target_inequality_and_dueling_dispatch() -> None:
    ag = DQNAgent(8, 4, hidden_dim=64, double_dqn=True, dueling=True, seed=1)
    assert isinstance(ag.q_net, DuelingQNetwork)
    assert type(DQNAgent(8, 4, dueling=False).q_net) is QNetwork
    assert isinstance(DQNAgent((4, 84, 84), 6, hidden_dim=512, buffer_size=64, dueling=True).q_net, DuelingCNNQNetwork)

    _perturb(ag.q_net)
    r = torch.rand(128)
    ns = torch.randn(128, 8)
    te = (torch.rand(128) < 0.25).float()

    y_double = ag.compute_targets(r, ns, te)
    a_star = ag.q_net(ns).argmax(dim=1, keepdim=True)
    y_manual = r + ag.gamma * (1.0 - te) * ag.target_net(ns).gather(1, a_star).squeeze(1)
    assert torch.allclose(y_double, y_manual, atol=1e-5)

    ag.double_dqn = False
    y_dqn = ag.compute_targets(r, ns, te)
    assert (y_double <= y_dqn + 1e-5).all()
    assert (y_double != y_dqn).any()
    assert torch.allclose(y_double[te == 1], r[te == 1])


def test_huber_loss_grad_clip_and_checkpoint_roundtrip(tmp_path) -> None:
    ag = DQNAgent(
        (4, 84, 84),
        6,
        hidden_dim=512,
        buffer_size=64,
        batch_size=8,
        learning_starts=8,
        loss_type="huber",
        grad_clip=10.0,
        double_dqn=True,
        dueling=False,
        seed=0,
    )
    for i in range(10):
        s = np.random.randint(0, 256, (4, 84, 84), dtype=np.uint8)
        ns = np.random.randint(0, 256, (4, 84, 84), dtype=np.uint8)
        ag.step(s, i % 6, 1.0, ns, i == 9)

    assert len(ag.losses) == 3
    assert len(ag.q_means) == 3

    ckpt = tmp_path / "test_model.pth"
    ag.save_checkpoint(ckpt)
    ag2 = DQNAgent(
        (4, 84, 84),
        6,
        hidden_dim=512,
        buffer_size=64,
        double_dqn=True,
        dueling=False,
        seed=99,
    )
    ag2.load_checkpoint(ckpt)
    for p1, p2 in zip(ag.q_net.parameters(), ag2.q_net.parameters()):
        assert torch.equal(p1, p2)


def test_agent_invalid_args() -> None:
    with pytest.raises(ValueError):
        DQNAgent(4, 2, target_update="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DQNAgent(4, 2, loss_type="l1")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DQNAgent(4, 2, tau=0.0)
