"""Unit tests for standard and dueling MLP / Nature CNN Q-networks."""

from __future__ import annotations

import pytest
import torch

from src.networks import (
    DuelingCNNQNetwork,
    DuelingQNetwork,
    NatureCNNQNetwork,
    QNetwork,
    build_q_network,
    count_parameters,
)


def test_mlp_parameter_counts_and_shapes() -> None:
    cartpole_std = QNetwork(4, 2, hidden_dim=64)
    cartpole_duel = DuelingQNetwork(4, 2, hidden_dim=64)
    lander_std = QNetwork(8, 4, hidden_dim=128)
    lander_duel = DuelingQNetwork(8, 4, hidden_dim=128)

    assert count_parameters(cartpole_std) == 4_610
    assert count_parameters(cartpole_duel) == 8_835
    assert count_parameters(lander_std) == 18_180
    assert count_parameters(lander_duel) == 34_821

    x = torch.randn(5, 4)
    assert cartpole_std(x).shape == (5, 2)
    assert cartpole_duel(x).shape == (5, 2)


def test_cnn_parameter_counts_and_uint8_scaling() -> None:
    cnn_std = NatureCNNQNetwork((4, 84, 84), 6, hidden_dim=512)
    cnn_duel = DuelingCNNQNetwork((4, 84, 84), 6, hidden_dim=512)

    assert count_parameters(cnn_std) == 1_687_206
    assert count_parameters(cnn_duel) == 3_293_863

    x_uint8 = torch.randint(0, 256, (3, 4, 84, 84), dtype=torch.uint8)
    assert cnn_std(x_uint8).shape == (3, 6)
    assert cnn_duel(x_uint8).shape == (3, 6)


@pytest.mark.parametrize(
    ("cls", "state_dim", "action_dim", "hidden_dim", "is_uint8"),
    [
        (DuelingQNetwork, 4, 2, 64, False),
        (DuelingQNetwork, 8, 4, 128, False),
        (DuelingCNNQNetwork, (4, 84, 84), 6, 512, True),
    ],
)
def test_dueling_identifiability_and_action_ranking(cls, state_dim, action_dim, hidden_dim, is_uint8) -> None:
    net = cls(state_dim, action_dim, hidden_dim=hidden_dim)
    if is_uint8:
        x = torch.randint(0, 256, (6, *state_dim), dtype=torch.uint8)
    else:
        x = torch.randn(6, state_dim)

    q = net(x)
    v, adv = net.value_advantage(x)

    assert q.shape == (6, action_dim)
    assert torch.allclose(q.mean(dim=1), v.squeeze(1), atol=1e-5)
    assert torch.allclose(q - q.mean(dim=1, keepdim=True), adv - adv.mean(dim=1, keepdim=True), atol=1e-5)
    assert torch.equal(q.argmax(dim=1), adv.argmax(dim=1))


def test_build_q_network_dispatch_and_validation() -> None:
    assert isinstance(build_q_network(4, 2, 64, dueling=False), QNetwork)
    assert isinstance(build_q_network((8,), 4, 64, dueling=True), DuelingQNetwork)
    assert isinstance(build_q_network((4, 84, 84), 6, 512, dueling=False), NatureCNNQNetwork)
    assert isinstance(build_q_network((4, 84, 84), 6, 512, dueling=True), DuelingCNNQNetwork)

    with pytest.raises(ValueError):
        QNetwork((4, 84, 84), 6)
    with pytest.raises(ValueError):
        NatureCNNQNetwork((8,), 4)
