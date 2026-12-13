"""Split planner, leakage and checklist tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml
from blueprint.splits import (
    LeakageError,
    apply_split,
    check_leakage,
    load_metadata,
    plan_split,
    split_summary,
    validate_checklist,
    write_split_csvs,
)

MODULE_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = MODULE_ROOT / "configs"


def make_metadata(per_class: int = 30, groups: int = 6) -> pd.DataFrame:
    """Build a balanced metadata table with groups and unique dates."""
    rows = []
    counter = 0
    for label in ("cat", "dog"):
        for index in range(per_class):
            group = f"cam_{(counter % groups) + 1:02d}"
            rows.append(
                {
                    "file": f"raw/{label}/{label}_{index:03d}.png",
                    "label": label,
                    "group": group,
                    "date": f"2025-{(counter // 5) + 1:02d}-{(counter % 27) + 1:02d}",
                }
            )
            counter += 1
    return pd.DataFrame(rows)


def test_random_split_is_repeatable_and_complete() -> None:
    """The same seed gives the same plan; every row gets a split."""
    frame = make_metadata()
    first, _ = plan_split(frame, strategy="random", seed=7)
    second, _ = plan_split(frame, strategy="random", seed=7)
    assert first["split"].tolist() == second["split"].tolist()
    assert set(first["split"]) == {"train", "val", "test"}
    assert len(first) == len(frame)
    assert not first["split"].isna().any()


def test_stratified_keeps_class_proportions() -> None:
    """Each split has roughly the same share of each class."""
    planned, reason = plan_split(make_metadata(), strategy="stratified", seed=42)
    assert "proportions" in reason
    for split in ("train", "val", "test"):
        subset = planned[planned["split"] == split]
        assert not subset.empty
        shares = subset["label"].value_counts(normalize=True)
        assert shares.max() - shares.min() < 0.1
    summary = split_summary(planned)
    assert summary["counts"]["train"] == 42
    assert abs(summary["proportions"]["train"] - 0.7) < 0.03


def test_group_split_never_splits_a_group() -> None:
    """Every image of one camera lands in exactly one split."""
    planned, reason = plan_split(make_metadata(), strategy="group", seed=42)
    assert "Group-aware" in reason
    group_splits = planned.groupby("group")["split"].nunique()
    assert group_splits.max() == 1
    assert set(planned["split"]) == {"train", "val", "test"}
    report = check_leakage(planned, group_column="group")
    assert report["ok"]
    assert report["overlap_groups"] == []


def test_time_split_uses_oldest_for_training() -> None:
    """The training dates are earlier than the validation and test dates."""
    planned, reason = plan_split(make_metadata(), strategy="time", seed=42)
    assert "Time-based" in reason
    dates = planned.groupby("split", observed=True)["date"].agg(["min", "max"])
    assert dates.loc["train", "max"] <= dates.loc["val", "min"]
    assert dates.loc["val", "max"] <= dates.loc["test", "min"]


def test_stratified_does_not_overlap_files() -> None:
    """Stratification alone never duplicates a file name."""
    planned, _ = plan_split(make_metadata(), strategy="stratified", seed=42)
    report = check_leakage(planned, group_column="group")
    assert report["overlap_files"] == []
    assert report["duplicate_files"] == []
    # Groups may cross splits under a non-group strategy; that is reported.
    assert report["overlap_groups"]


def test_leakage_detection_and_strict_mode() -> None:
    """Plant the same file and group in two splits and catch both."""
    planned, _ = plan_split(make_metadata(per_class=10), strategy="stratified", seed=1)
    leaked = planned.copy()
    first_train = leaked.index[leaked["split"] == "train"][0]
    first_test = leaked.index[leaked["split"] == "test"][0]
    leaked.loc[first_test, "file"] = leaked.loc[first_train, "file"]
    leaked.loc[first_test, "group"] = leaked.loc[first_train, "group"]

    report = check_leakage(leaked, group_column="group")
    assert not report["ok"]
    assert report["overlap_files"]
    assert report["overlap_groups"]
    with pytest.raises(LeakageError):
        check_leakage(leaked, group_column="group", raise_on_error=True)


def test_leakage_ignores_missing_group_column() -> None:
    """A file can still be checked when no group metadata exists."""
    planned, _ = plan_split(make_metadata(), strategy="stratified", seed=3)
    report = check_leakage(planned.drop(columns=["group"]), group_column="group")
    assert report["overlap_groups"] == []


def test_write_split_csvs(tmp_path: Path) -> None:
    """Three split files plus a combined audit file are written."""
    planned, _ = plan_split(make_metadata(), strategy="stratified", seed=42)
    written = write_split_csvs(planned, tmp_path / "splits")
    assert set(written) == {"train", "val", "test", "all"}
    total = 0
    for split in ("train", "val", "test"):
        table = pd.read_csv(written[split])
        assert set(table["split"]) == {split}
        total += len(table)
    assert total == len(planned)


def test_unknown_strategy_and_missing_columns_raise() -> None:
    """Bad input fails loudly with a useful message."""
    frame = make_metadata()
    with pytest.raises(ValueError, match="strategy"):
        plan_split(frame, strategy="magic")
    with pytest.raises(ValueError, match="group"):
        plan_split(frame.drop(columns=["group"]), strategy="group")
    with pytest.raises(ValueError, match="date"):
        plan_split(frame.drop(columns=["date"]), strategy="time")
    with pytest.raises(ValueError, match="sum to 1.0"):
        plan_split(frame, fractions={"train": 0.8, "val": 0.1, "test": 0.2})


def test_apply_split_wrapper() -> None:
    """The convenience wrapper returns only the frame."""
    planned = apply_split(make_metadata(), strategy="stratified", seed=5)
    assert "split" in planned.columns
    assert len(planned) == 60


def test_load_metadata_validates_columns(tmp_path: Path) -> None:
    """Missing columns and duplicate files are rejected."""
    good = tmp_path / "good.csv"
    make_metadata().to_csv(good, index=False)
    assert len(load_metadata(good)) == 60

    bad = tmp_path / "bad.csv"
    pd.DataFrame({"path": ["a"], "label": ["cat"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing"):
        load_metadata(bad)

    duplicate = make_metadata()
    duplicate.loc[1, "file"] = duplicate.loc[0, "file"]
    path = tmp_path / "dup.csv"
    duplicate.to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_metadata(path)


def test_valid_checklist_passes() -> None:
    """The shipped checklist is complete."""
    with (CONFIGS / "data_checklist.yaml").open(encoding="utf-8") as handle:
        checklist = yaml.safe_load(handle)
    validation = validate_checklist(checklist)
    assert validation["ok"], validation["errors"]
    assert not validation["warnings"]


def test_invalid_checklist_lists_every_problem() -> None:
    """Rights, pilot size and split fractions are all checked."""
    with (CONFIGS / "data_checklist.yaml").open(encoding="utf-8") as handle:
        checklist = yaml.safe_load(handle)
    checklist["rights"]["licence_checked"] = False
    checklist["enough"]["pilot_per_class"] = 20
    checklist["split"]["fractions"] = {"train": 0.8, "val": 0.1, "test": 0.2}
    validation = validate_checklist(checklist)
    assert not validation["ok"]
    assert any("licence_checked" in message for message in validation["errors"])
    assert any("pilot_per_class" in message for message in validation["errors"])
    assert any("sum to 1.0" in message for message in validation["errors"])


def test_checklist_missing_sections() -> None:
    """An empty mapping reports every missing section."""
    validation = validate_checklist({})
    assert not validation["ok"]
    assert len([message for message in validation["errors"] if "Missing section" in message]) == 5
