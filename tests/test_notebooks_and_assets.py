"""Validation tests for notebooks, extracted figures/tables, report PDF, and docs links."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def test_notebooks_valid_and_preserve_outputs() -> None:
    notebooks = sorted((ROOT / "notebooks").glob("**/*.ipynb"))
    assert len(notebooks) == 7

    total_pngs = 0
    for nb_path in notebooks:
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)
        for idx, cell in enumerate(nb.cells):
            for out in cell.get("outputs", []):
                assert out.get("output_type") != "error", f"Error output in {nb_path} cell {idx}"
                if "image/png" in out.get("data", {}):
                    total_pngs += 1

    assert total_pngs == 38


def test_extracted_results_and_report_exist() -> None:
    figs = list((ROOT / "results" / "figures").glob("**/*.png"))
    assert len(figs) == 38

    video = ROOT / "results" / "videos" / "pong_random_vs_dueling_seed2.mp4"
    assert video.exists() and video.stat().st_size > 100_000

    for csv_name in (
        "ex1_ablation_summary.csv",
        "ex1_per_seed_scores.csv",
        "ex2_extensions_summary.csv",
        "ex2_bias_summary.csv",
        "ex2_per_seed_scores.csv",
        "ex3_baselines.csv",
        "ex3_evaluation_summary.csv",
        "ex3_per_seed_evaluation.csv",
    ):
        path = ROOT / "results" / "tables" / csv_name
        assert path.exists(), f"Missing CSV table: {path}"
        with path.open() as f:
            rows = list(csv.reader(f))
        assert len(rows) > 1

    report = ROOT / "reports" / "research_report.pdf"
    assert report.exists() and report.stat().st_size > 100_000
    assert (ROOT / "reports" / "archive" / "report_soummar_inas.pdf").exists()


def test_markdown_relative_links_resolve() -> None:
    md_files = [ROOT / "README.md", ROOT / "models" / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    link_re = re.compile(r"(?:\[[^\]]+\]\(|src=\")([^)\"#]+)")
    for md in md_files:
        text = re.sub(r"```.*?```", "", md.read_text(), flags=re.DOTALL)
        for target_rel in link_re.findall(text):
            if target_rel.startswith(("http://", "https://", "mailto:")):
                continue
            target = (md.parent / target_rel).resolve()
            assert target.exists(), f"Broken link {target_rel!r} in {md}"
