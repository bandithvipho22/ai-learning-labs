"""End-to-end tests for the CLI using the synthetic smoke path only."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from dlfund.cli import main


@pytest.fixture(scope="module")
def comparison_output(tmp_path_factory) -> Path:
    base = tmp_path_factory.mktemp("cli")
    out = base / "results"
    exit_code = main(
        [
            "compare",
            "--smoke",
            "--epochs",
            "1",
            "--data-root",
            str(base / "data"),
            "--out",
            str(out),
        ]
    )
    assert exit_code == 0
    return out


def test_compare_writes_every_artifact(comparison_output: Path) -> None:
    for name in ("comparison.csv", "comparison.json", "accuracy.png", "when-to-use-what.md"):
        assert (comparison_output / name).is_file(), name
    for model in ("mlp", "cnn", "gru", "vit"):
        assert (comparison_output / model / "run_summary.json").is_file()


def test_compare_csv_has_four_models_under_budget(comparison_output: Path) -> None:
    with (comparison_output / "comparison.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert {row["architecture"] for row in rows} == {"mlp", "cnn", "gru", "vit"}
    for row in rows:
        assert int(row["parameters"]) <= 2_000_000
        assert 0.0 <= float(row["val_accuracy"]) <= 1.0
        assert float(row["seconds"]) > 0


def test_comparison_json_and_summary_are_valid(comparison_output: Path) -> None:
    rows = json.loads((comparison_output / "comparison.json").read_text(encoding="utf-8"))
    assert len(rows) == 4
    summary = json.loads(
        (comparison_output / "cnn" / "run_summary.json").read_text(encoding="utf-8")
    )
    assert summary["metrics"]["val_accuracy"] == pytest.approx(
        next(row["val_accuracy"] for row in rows if row["architecture"] == "cnn")
    )
    assert summary["batch_size"] <= 128
    assert summary["image_size"] == 32
    assert summary["epochs"] == 1
    assert "git_commit" in summary


def test_guide_mentions_all_architectures(comparison_output: Path) -> None:
    text = (comparison_output / "when-to-use-what.md").read_text(encoding="utf-8")
    for name in ("MLP", "CNN", "GRU", "VIT"):
        assert name in text
    assert "2,000,000" in text


def test_params_verb_prints_counts(capsys) -> None:
    assert main(["params", "--model", "cnn", "--no-torchinfo"]) == 0
    output = capsys.readouterr().out
    assert "CNN" in output
    assert "Total parameters" in output


def test_oversized_batch_is_rejected(capsys, tmp_path: Path) -> None:
    exit_code = main(
        [
            "compare",
            "--smoke",
            "--batch-size",
            "256",
            "--data-root",
            str(tmp_path / "data"),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert exit_code == 2
    assert "128" in capsys.readouterr().out
