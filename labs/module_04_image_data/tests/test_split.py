"""Split tests: proportions, stratification, group purity, leakage."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from imgprep.build import build_synthetic
from imgprep.clean import clean_dataset
from imgprep.split import (
    LeakageError,
    assert_no_leakage,
    check_leakage,
    group_split,
    materialize_splits,
    split_summary,
    stratified_split,
    write_split_csvs,
)


@pytest.fixture()
def frame(tmp_path: Path) -> pd.DataFrame:
    """Cleaned metadata for 20 images per class."""
    root = tmp_path / "dataset"
    build_synthetic(root, classes=("cat", "dog"), per_class=20, size=64, seed=4)
    report = clean_dataset(root / "raw", root, labels=None, min_side=32)
    report.kept_frame.attrs["workspace"] = str(root)
    return report.kept_frame


def test_stratified_proportions_and_class_balance(frame: pd.DataFrame) -> None:
    """Each split is close to 70/15/15 and keeps both classes."""
    planned = stratified_split(frame, seed=42)
    summary = split_summary(planned)
    assert abs(summary["proportions"]["train"] - 0.7) <= 0.05
    assert abs(summary["proportions"]["val"] - 0.15) <= 0.05
    assert abs(summary["proportions"]["test"] - 0.15) <= 0.05
    for split in ("train", "val", "test"):
        shares = planned[planned["split"] == split]["label"].value_counts(normalize=True)
        assert len(shares) == 2
        assert shares.max() - shares.min() < 0.25
    assert set(planned["split"]) == {"train", "val", "test"}


def test_split_is_repeatable(frame: pd.DataFrame) -> None:
    """Same seed, same plan."""
    first = stratified_split(frame, seed=11)
    second = stratified_split(frame, seed=11)
    assert first["split"].tolist() == second["split"].tolist()


def test_group_split_keeps_cameras_whole(frame: pd.DataFrame) -> None:
    """A camera never appears in two splits."""
    planned = group_split(frame, seed=42, group_column="camera")
    per_group = planned.groupby("camera")["split"].nunique()
    assert per_group.max() == 1
    report = check_leakage(planned, group_column="camera")
    assert report["ok"]
    assert set(planned["split"]) == {"train", "val", "test"}
    assert len(planned) == len(frame)


def test_stratified_has_no_file_leak_but_group_risk(frame: pd.DataFrame) -> None:
    """The honest report: unique files, shared cameras."""
    planned = stratified_split(frame, seed=42)
    report = check_leakage(planned, group_column="camera", check_groups=False)
    assert report["overlap_files"] == []
    assert report["duplicate_files"] == []
    assert report["overlap_groups"]


def test_assert_no_leakage_catches_duplicate_file(frame: pd.DataFrame) -> None:
    """A duplicated row in two splits is file leakage."""
    planned = stratified_split(frame, seed=42)
    row = planned.iloc[0].to_dict()
    row["split"] = "test" if row["split"] != "test" else "train"
    leaked = pd.concat([planned, pd.DataFrame([row])], ignore_index=True)
    report = check_leakage(leaked, group_column="camera", check_groups=False)
    assert report["overlap_files"]
    with pytest.raises(LeakageError):
        assert_no_leakage(leaked, group_column="camera", check_groups=False)


def test_assert_no_leakage_catches_shared_group(frame: pd.DataFrame) -> None:
    """Moving one image of a camera to another split is group leakage."""
    planned = group_split(frame, seed=42, group_column="camera")
    group = planned["camera"].iloc[0]
    index = planned.index[planned["camera"] == group][0]
    current = str(planned.loc[index, "split"])
    planned.loc[index, "split"] = "test" if current != "test" else "train"
    report = check_leakage(planned, group_column="camera")
    assert report["overlap_groups"]
    with pytest.raises(LeakageError):
        assert_no_leakage(planned, group_column="camera")


def test_group_column_is_required(frame: pd.DataFrame) -> None:
    """No group column, no group split."""
    with pytest.raises(ValueError, match="camera"):
        group_split(frame.drop(columns=["camera"]), group_column="camera")


def test_fractions_must_sum_to_one(frame: pd.DataFrame) -> None:
    """A split that does not cover the data is rejected."""
    with pytest.raises(ValueError, match="sum to 1.0"):
        stratified_split(frame, {"train": 0.8, "val": 0.1, "test": 0.2})


def test_write_split_csvs(tmp_path: Path, frame: pd.DataFrame) -> None:
    """Three CSVs plus a combined audit file."""
    planned = stratified_split(frame, seed=42)
    written = write_split_csvs(planned, tmp_path / "splits")
    assert set(written) == {"train", "val", "test", "all"}
    total = sum(len(pd.read_csv(written[split])) for split in ("train", "val", "test"))
    assert total == len(planned)


def test_materialize_builds_imagefolder_tree(frame: pd.DataFrame) -> None:
    """Copies become train/val/test class folders with labels_final.csv."""
    root = Path(frame.attrs["workspace"])
    planned = stratified_split(frame, seed=42)
    result = materialize_splits(planned, root, check_groups=False)
    for split in ("train", "val", "test"):
        assert (root / split).is_dir()
        assert list((root / split).glob("*/*"))
    assert (root / "labels_final.csv").exists()
    assert (root / "split_summary.json").exists()
    final = pd.read_csv(root / "labels_final.csv")
    assert set(final["file"].str.split("/").str[0]) == {"train", "val", "test"}
    assert result["summary"]["total"] == len(frame)


def test_materialize_refuses_group_leak(frame: pd.DataFrame) -> None:
    """A plan that splits a camera is rejected before copying."""
    root = Path(frame.attrs["workspace"])
    planned = group_split(frame, seed=42, group_column="camera")
    group = planned["camera"].iloc[0]
    index = planned.index[planned["camera"] == group][0]
    planned.loc[index, "split"] = "test" if planned.loc[index, "split"] != "test" else "train"
    with pytest.raises(LeakageError):
        materialize_splits(planned, root, check_groups=True)
