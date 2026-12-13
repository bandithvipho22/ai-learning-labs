"""CLI smoke test: the documented end-to-end path on synthetic data."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from imgprep import cli


@pytest.fixture(scope="module")
def smoke_output(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Run the CLI smoke once for the whole module."""
    output = tmp_path_factory.mktemp("imgprep_smoke")
    code = cli.main(["smoke", "--out", str(output)])
    assert code == 0
    return output


def test_smoke_writes_dataset_and_reports(smoke_output: Path) -> None:
    """Every stage left the file the README promises."""
    dataset = smoke_output / "dataset"
    for name in (
        "labels.csv",
        "labels_clean.csv",
        "labels_final.csv",
        "cleaning_log.csv",
        "quality.csv",
        "split_summary.json",
    ):
        assert (dataset / name).exists(), name
    assert (dataset / "splits" / "train.csv").exists()
    assert (dataset / "splits" / "val.csv").exists()
    assert (dataset / "splits" / "test.csv").exists()
    assert (smoke_output / "data_quality.md").exists()
    assert (smoke_output / "data_quality.json").exists()
    assert (smoke_output / "quality_contact_sheet.png").exists()
    assert (smoke_output / "figures" / "class_balance.png").exists()


def test_smoke_labels_have_required_columns(smoke_output: Path) -> None:
    """labels.csv carries the story of every image."""
    labels = pd.read_csv(smoke_output / "dataset" / "labels.csv")
    assert list(labels.columns) == ["file", "label", "source", "date", "camera", "annotator"]
    assert set(labels["label"]) == {"cat", "dog"}
    assert (labels["source"] == "synthetic").all()
    assert labels["camera"].nunique() >= 4
    final = pd.read_csv(smoke_output / "dataset" / "labels_final.csv")
    assert final["file"].str.startswith(("train/", "val/", "test/")).all()


def test_smoke_cleaning_found_planted_faults(smoke_output: Path) -> None:
    """The smoke run proves the cleaning code path really ran."""
    log = pd.read_csv(smoke_output / "dataset" / "cleaning_log.csv")
    removed = log[log["action"] == "removed"]
    assert len(removed) >= 4
    assert {"corrupt", "exact_duplicate", "near_duplicate", "too_small"} <= set(removed["reason"])


def test_smoke_quality_flags_dark_and_blurry(smoke_output: Path) -> None:
    """The injected dark and blurry images are flagged, not deleted."""
    quality = pd.read_csv(smoke_output / "dataset" / "quality.csv")
    flags = "; ".join(quality["flags"].fillna("").astype(str))
    assert "too_dark" in flags
    assert "blurry" in flags
    assert len(quality) >= 60


def test_smoke_splits_are_balanced_and_leak_free(smoke_output: Path) -> None:
    """No file appears in two splits; proportions are close to 70/15/15."""
    final = pd.read_csv(smoke_output / "dataset" / "labels_final.csv")
    assert final["file"].is_unique
    counts = final["split"].value_counts(normalize=True)
    assert counts["train"] == pytest.approx(0.70, abs=0.06)
    assert counts["val"] == pytest.approx(0.15, abs=0.05)
    assert counts["test"] == pytest.approx(0.15, abs=0.05)
    summary = json.loads((smoke_output / "dataset" / "split_summary.json").read_text())
    assert summary["total"] == len(final)


def test_report_mentions_counts_and_gaps(smoke_output: Path) -> None:
    """The markdown report is readable and specific."""
    text = (smoke_output / "data_quality.md").read_text(encoding="utf-8")
    assert "# Image dataset quality report" in text
    assert "## 2. Cleaning" in text
    assert "corrupt" in text
    assert "## 4. Known gaps" in text
    assert "Contact sheet" in text


def test_inspect_verb_runs(smoke_output: Path) -> None:
    """The inspect verb counts an ImageFolder tree."""
    code = cli.main(["inspect", "--data", str(smoke_output / "dataset")])
    assert code == 0


def test_stage_verbs_run_in_order(tmp_path: Path) -> None:
    """build -> clean -> split -> quality -> report works one verb at a time."""
    config = {
        "source": "synthetic",
        "dest": str(tmp_path / "dataset"),
        "classes": ["cat", "dog"],
        "per_class": 8,
        "image_size": 64,
        "split": {"train": 0.7, "val": 0.15, "test": 0.15},
        "strategy": "stratified",
        "group_column": "camera",
        "quality": {"min_side": 32, "min_sharpness": 1, "min_brightness": 1},
        "near_duplicate_threshold": 6,
        "seed": 5,
        "overwrite": True,
    }
    path = tmp_path / "config.yaml"
    import yaml

    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    for verb in ("build", "clean", "split", "quality"):
        assert cli.main([verb, "--config", str(path)]) == 0
    assert cli.main(["report", "--config", str(path), "--out", str(tmp_path / "reports")]) == 0
    assert (tmp_path / "reports" / "data_quality.md").exists()
    assert (tmp_path / "dataset" / "quality.csv").exists()
    assert (tmp_path / "dataset" / "train" / "cat").is_dir()
