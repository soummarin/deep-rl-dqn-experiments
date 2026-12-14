"""Integrity tests verifying all 25 local checkpoints and inventory metadata."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import torch

from src.networks import DuelingQNetwork, QNetwork

ROOT = Path(__file__).resolve().parents[1]


def test_all_local_checkpoints_load_and_infer() -> None:
    inv_path = ROOT / "models" / "checkpoint_inventory.csv"
    assert inv_path.exists()

    with inv_path.open() as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 33
    present_rows = [r for r in rows if r["local_status"] == "Present"]
    missing_rows = [r for r in rows if r["local_status"] != "Present"]
    assert len(present_rows) == 25
    assert len(missing_rows) == 8
    assert all("Pong" in r["environment"] for r in missing_rows)

    for row in present_rows:
        ckpt_path = ROOT / row["path"]
        assert ckpt_path.exists(), f"Missing checkpoint {ckpt_path}"
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert not any(torch.isnan(v).any() or torch.isinf(v).any() for v in sd.values())

        dueling = "Dueling" in row["architecture"]
        in_dim = int(row["architecture"].split("->")[0].split("(")[-1].strip().split()[-1])
        act_dim = int(row["architecture"].split("->")[-1].rstrip(")"))
        hidden_dim = 128 if "LunarLander" in row["environment"] else 64

        net = (DuelingQNetwork if dueling else QNetwork)(in_dim, act_dim, hidden_dim)
        net.load_state_dict(sd, strict=True)
        assert sum(p.numel() for p in net.parameters()) == int(row["parameters"])

        with torch.no_grad():
            q_vals = net(torch.zeros((2, in_dim), dtype=torch.float32))
        assert q_vals.shape == (2, act_dim)
        assert torch.isfinite(q_vals).all()

        sha12 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()[:12]
        assert sha12 == row["sha256_prefix"]


def test_reused_ex1_ex2_dqn_checkpoints_match() -> None:
    ex1_cp = ROOT / "models/checkpoints/exercise_1/dqn_cartpole_hard_best.pth"
    ex2_cp = ROOT / "models/checkpoints/exercise_2/dqn_ex2_cartpole_dqn_best.pth"
    ex1_ll = ROOT / "models/checkpoints/exercise_1/dqn_lunarlander_hard_best.pth"
    ex2_ll = ROOT / "models/checkpoints/exercise_2/dqn_ex2_lunarlander_dqn_best.pth"
    assert ex1_cp.read_bytes() == ex2_cp.read_bytes()
    assert ex1_ll.read_bytes() == ex2_ll.read_bytes()
