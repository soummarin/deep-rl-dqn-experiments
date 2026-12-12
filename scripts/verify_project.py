#!/usr/bin/env python3
"""Verify repository structure, checkpoints, figures, tables, notebooks, and documentation links."""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import nbformat
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.networks import DuelingQNetwork, QNetwork


def check_checkpoints() -> int:
    inv_path = ROOT / "models" / "checkpoint_inventory.csv"
    with inv_path.open() as f:
        rows = list(csv.DictReader(f))

    present = 0
    for row in rows:
        if row["local_status"] != "Present":
            continue
        ckpt = ROOT / row["path"]
        assert ckpt.exists(), f"Missing checkpoint listed as Present: {ckpt}"
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        assert not any(torch.isnan(v).any() or torch.isinf(v).any() for v in sd.values())
        dueling = "Dueling" in row["architecture"]
        in_dim = int(row["architecture"].split("->")[0].split("(")[-1].strip().split()[-1])
        act_dim = int(row["architecture"].split("->")[-1].rstrip(")"))
        hidden_dim = 128 if "LunarLander" in row["environment"] else 64
        net = (DuelingQNetwork if dueling else QNetwork)(in_dim, act_dim, hidden_dim)
        net.load_state_dict(sd, strict=True)
        out = net(torch.zeros((1, in_dim), dtype=torch.float32))
        assert out.shape == (1, act_dim)
        present += 1
    assert present == 25, f"Expected 25 local checkpoints, verified {present}"
    return present


def check_notebooks() -> int:
    nbs = sorted((ROOT / "notebooks").glob("**/*.ipynb"))
    assert len(nbs) == 7, f"Expected 7 notebooks, found {len(nbs)}"
    for nb_path in nbs:
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)
        for idx, cell in enumerate(nb.cells):
            for out in cell.get("outputs", []):
                assert out.get("output_type") != "error", f"Error output in {nb_path} cell {idx}"
    return len(nbs)


def check_markdown_links() -> int:
    md_files = [ROOT / "README.md", ROOT / "models" / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    link_re = re.compile(r"(?:\[[^\]]+\]\(|src=\")([^)\"#]+)")
    checked = 0
    for md in md_files:
        text = md.read_text()
        # strip fenced code blocks before checking links
        text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for match in link_re.findall(text):
            if match.startswith(("http://", "https://", "mailto:")):
                continue
            target = (md.parent / match).resolve()
            assert target.exists(), f"Broken relative link {match!r} in {md}"
            checked += 1
    return checked


def check_assets() -> tuple[int, int]:
    figs = list((ROOT / "results" / "figures").glob("**/*.png"))
    tables = list((ROOT / "results" / "tables").glob("*.csv"))
    assert len(figs) == 38, f"Expected 38 figures, found {len(figs)}"
    assert len(tables) >= 7, f"Expected >= 7 CSV tables, found {len(tables)}"
    assert (ROOT / "results" / "videos" / "pong_random_vs_dueling_seed2.mp4").exists()
    assert (ROOT / "reports" / "research_report.pdf").exists()
    return len(figs), len(tables)


def main() -> int:
    n_ckpt = check_checkpoints()
    n_nb = check_notebooks()
    n_links = check_markdown_links()
    n_figs, n_tabs = check_assets()
    print(
        f"PASS: {n_ckpt} checkpoints loaded, {n_nb} notebooks validated, "
        f"{n_figs} figures, {n_tabs} CSV tables, {n_links} relative links verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
