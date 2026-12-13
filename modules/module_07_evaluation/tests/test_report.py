"""End-to-end report tests, including TestSetGuard behaviour."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaltk.cli import main
from evaltk.predictions import (
    make_synthetic_predictions,
    save_predictions,
)
from evaltk.report import TestSetAlreadyUsedError as GuardError
from evaltk.report import build_report

REQUIRED_SECTIONS = [
    "1. Goal and data",
    "2. Metrics with intervals",
    "3. Confusion matrices",
    "4. Error analysis",
    "5. Model comparison",
    "6. Limitations",
]


def test_report_writes_markdown_html_and_figures(prediction_file: Path, tmp_path: Path) -> None:
    result = build_report(
        prediction_file, tmp_path / "reports", n_boot=200, seed=42, gallery_size=8
    )
    assert result.report_md.is_file()
    assert result.report_html.is_file()
    assert len(result.figures) >= 9
    assert len(list((result.out_dir / "figures").glob("*.png"))) == len(result.figures)
    text = result.report_md.read_text(encoding="utf-8")
    for section in REQUIRED_SECTIONS:
        assert section in text
    assert "TO" + "DO" not in text
    assert "..." not in text
    assert "Majority baseline" in text
    assert "Recommended action:" in text
    html = result.report_html.read_text(encoding="utf-8")
    assert "<!doctype html>" in html
    assert "<table>" in html
    assert "figures/confusion_raw.png" in html
    for name in (
        "per_class_metrics.csv",
        "confidence_sweep.csv",
        "calibration_bins.csv",
        "error_tags.csv",
        "error_tag_summary.csv",
        "model_comparison.csv",
        "run_summary.json",
        "test_set_guard.json",
    ):
        assert (result.out_dir / name).is_file(), name


def test_binary_report_includes_threshold_sweep(tmp_path: Path) -> None:
    predictions = make_synthetic_predictions(n_per_class=50, classes=("cat", "dog"), seed=12)
    pred_path = save_predictions(
        tmp_path / "binary.npz",
        y_true=predictions.y_true,
        y_pred=predictions.y_pred,
        probs=predictions.probs,
        classes=predictions.classes,
        files=predictions.files,
        meta=predictions.meta,
    )
    result = build_report(pred_path, tmp_path / "reports", n_boot=150, seed=4)
    assert (result.out_dir / "threshold_sweep.csv").is_file()
    assert (result.out_dir / "figures" / "threshold_sweep.png").is_file()
    text = result.report_md.read_text(encoding="utf-8")
    assert "Binary threshold sweep" in text
    assert "Threshold" in text


def test_guard_refuses_second_evaluation(prediction_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "reports"
    first = build_report(prediction_file, out, n_boot=150, seed=1)
    assert first.guard["count"] == 1
    with pytest.raises(GuardError, match="already evaluated"):
        build_report(prediction_file, out, n_boot=150, seed=1)
    forced = build_report(prediction_file, out, n_boot=150, seed=1, force=True)
    assert forced.guard["count"] == 2
    assert forced.guard["forced"] is True
    guard = json.loads((out / "test_set_guard.json").read_text(encoding="utf-8"))
    assert len(guard["evaluations"]) == 2
    summary = json.loads((out / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["test_set_guard"]["count"] == 2
    assert summary["test_set_guard"]["forced"] is True
    assert summary["metrics"]["accuracy"] > 0.0
    assert summary["seconds"] > 0.0


def test_report_with_second_model(
    prediction_file: Path, weaker_predictions, tmp_path: Path
) -> None:
    weaker_path = save_predictions(
        tmp_path / "weaker.npz",
        y_true=weaker_predictions.y_true,
        y_pred=weaker_predictions.y_pred,
        probs=weaker_predictions.probs,
        classes=weaker_predictions.classes,
        files=weaker_predictions.files,
        meta=weaker_predictions.meta,
    )
    result = build_report(
        prediction_file,
        tmp_path / "reports",
        compare_path=weaker_path,
        compare_name="Weaker baseline",
        n_boot=150,
        seed=2,
    )
    assert len(result.comparison) == 3
    text = result.report_md.read_text(encoding="utf-8")
    assert "Paired bootstrap on accuracy" in text
    assert "McNemar test" in text
    assert "Weaker baseline" in text
    assert "could not" not in text.lower()


def test_report_respects_explicit_class_order(prediction_file: Path, tmp_path: Path) -> None:
    result = build_report(
        prediction_file,
        tmp_path / "reports",
        classes=["bird", "dog", "cat"],
        n_boot=150,
        seed=3,
    )
    assert result.metrics["classes"] == ["bird", "dog", "cat"]
    assert list(result.comparison["model"])[0].startswith("SmallCNN")


def test_cli_smoke_end_to_end(tmp_path: Path) -> None:
    out = tmp_path / "smoke"
    assert main(["smoke", "--out", str(out), "--per-class", "15", "--n-boot", "200"]) == 0
    assert (out / "predictions.npz").is_file()
    assert (out / "reports" / "evaluation_report.md").is_file()
    assert (out / "reports" / "evaluation_report.html").is_file()
    assert (out / "reports" / "test_set_guard.json").is_file()


def test_cli_refuses_repeated_report(tmp_path: Path, synthetic_predictions) -> None:
    pred_path = tmp_path / "predictions.npz"
    save_predictions(
        pred_path,
        y_true=synthetic_predictions.y_true,
        y_pred=synthetic_predictions.y_pred,
        probs=synthetic_predictions.probs,
        classes=synthetic_predictions.classes,
        files=synthetic_predictions.files,
        meta=synthetic_predictions.meta,
    )
    out = tmp_path / "reports"
    base = [
        "report",
        "--pred",
        str(pred_path),
        "--out",
        str(out),
        "--n-boot",
        "150",
        "--model-name",
        "Test model",
    ]
    assert main(base) == 0
    assert main(base) == 3
    assert main([*base, "--force"]) == 0


def test_missing_prediction_returns_error(tmp_path: Path) -> None:
    assert main(["report", "--pred", str(tmp_path / "missing.npz"), "--out", str(tmp_path)]) == 2
