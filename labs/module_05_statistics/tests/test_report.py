"""Report generation tests on synthetic images."""

from __future__ import annotations

from pathlib import Path

import pytest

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
