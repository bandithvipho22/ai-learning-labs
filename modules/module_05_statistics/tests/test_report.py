"""Report generation tests on synthetic images."""

from __future__ import annotations

from pathlib import Path

import pytest

from imgstats.cli import main
from imgstats.report import build_report


def test_report_writes_every_artefact(synthetic_dataset: Path, tmp_path: Path) -> None:
    result = build_report(synthetic_dataset, tmp_path / "reports", seed=42)
    assert result.report_path.is_file()
    assert result.features_csv.is_file()
    assert len(result.figures) == 5
    for figure in result.figures:
        assert figure.is_file()
        assert figure.stat().st_size > 1000
    assert (result.out_dir / "class_summary.csv").is_file()
    assert (result.out_dir / "findings.json").is_file()
    assert (result.out_dir / "report_summary.json").is_file()


def test_report_text_has_three_observations_and_actions(
    synthetic_dataset: Path, tmp_path: Path
) -> None:
    result = build_report(synthetic_dataset, tmp_path / "reports", seed=42)
    text = result.report_path.read_text(encoding="utf-8")
    assert "Three observations and recommended actions" in text
    for number in (1, 2, 3):
        assert f"**{number}." in text
    assert text.count("Recommended action:") == 3
    assert "TO" + "DO" not in text
    assert "..." not in text
    assert "![Brightness and sharpness histograms](figures/" in text


def test_report_limit_reduces_rows(synthetic_dataset: Path, tmp_path: Path) -> None:
    result = build_report(synthetic_dataset, tmp_path / "reports", limit=6, seed=1)
    rows = result.features_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 7


def test_report_rejects_missing_dataset(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_report(tmp_path / "missing", tmp_path / "reports")


def test_cli_smoke_runs_end_to_end(tmp_path: Path) -> None:
    assert main(["smoke", "--out", str(tmp_path / "smoke"), "--per-class", "6"]) == 0
    report = tmp_path / "smoke" / "eda_report.md"
    assert report.is_file()
    text = report.read_text(encoding="utf-8")
    assert "Exploratory data analysis" in text
    assert "synthetic images" in text
    assert len(list((tmp_path / "smoke" / "figures").glob("*.png"))) == 5


def test_cli_report_smoke_creates_data(tmp_path: Path) -> None:
    out = tmp_path / "report"
    assert main(["report", "--smoke", "--out", str(out), "--data", str(out / "absent")]) == 0
    assert (out / "eda_report.md").is_file()
