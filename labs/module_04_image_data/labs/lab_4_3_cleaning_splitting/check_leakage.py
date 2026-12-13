"""Lab 4.3: prove that no file or group sits in two splits, and catch a leak.

Run from the module folder::

    python labs/lab_4_3_cleaning_splitting/check_leakage.py

The script asserts three things:

1. a group-aware split has no file or group overlap;
2. duplicating a file into two splits is detected;
3. moving one row of a group to another split is detected as group leakage.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from imgprep.build import build_synthetic
from imgprep.clean import clean_dataset
from imgprep.split import (
    LeakageError,
    assert_no_leakage,
    check_leakage,
    group_split,
    stratified_split,
)

MODULE_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = MODULE_ROOT / "outputs" / "lab_4_3"


def main() -> int:
    """Run the leakage checks and write a short report."""
    dataset = OUTPUT / "dataset_leakage"
    if dataset.exists():
        shutil.rmtree(dataset)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    build_synthetic(dataset, per_class=24, size=64, seed=11)
    report = clean_dataset(dataset / "raw", dataset, labels=None, min_side=32)
    frame = report.kept_frame

    grouped = group_split(frame, seed=42, group_column="camera")
    clean_report = check_leakage(grouped, group_column="camera")
    assert_not_leaked = clean_report["ok"]
    print(f"Group-aware split leakage check: {clean_report}")
    assert assert_not_leaked, "group-aware split must not leak"
    assert_no_leakage(grouped, group_column="camera")
    print("PASS: group-aware split has no shared file and no shared camera.")

    # 1. Duplicate one row with a different split name: classic accidental leak.
    leaked_file = grouped.copy()
    row_index = leaked_file.index[leaked_file["split"] == "train"][0]
    duplicate = leaked_file.loc[[row_index]].copy()
    duplicate["split"] = "test"
    leaked_file = pd.concat([leaked_file, duplicate], ignore_index=True)
    file_report = check_leakage(leaked_file, group_column="camera", check_groups=False)
    print(f"\nPlanted duplicate-file leak: files={file_report['overlap_files']}")
    assert file_report["overlap_files"], "duplicate file must be detected"
    try:
        assert_no_leakage(leaked_file, group_column="camera", check_groups=False)
    except LeakageError as exc:
        print(f"PASS: LeakageError raised for the duplicate file ({exc}).")

    # 2. Move one image of a camera group to another split: group leak.
    leaked_group = grouped.copy()
    group_name = leaked_group["camera"].iloc[0]
    position = leaked_group.index[leaked_group["camera"] == group_name][0]
    original_split = str(leaked_group.loc[position, "split"])
    leaked_group.loc[position, "split"] = "test" if original_split != "test" else "train"
    group_report = check_leakage(leaked_group, group_column="camera")
    print(f"\nPlanted cross-split group: {group_report['overlap_groups']}")
    assert group_report["overlap_groups"], "split camera must be detected"
    try:
        assert_no_leakage(leaked_group, group_column="camera")
    except LeakageError as exc:
        print(f"PASS: LeakageError raised for the shared camera ({exc}).")

    # 3. A stratified plan is honest about files but exposes group overlap.
    stratified = stratified_split(frame, seed=42)
    stratified_report = check_leakage(stratified, group_column="camera", check_groups=False)
    print(
        "\nStratified plan: "
        f"{len(stratified_report['overlap_files'])} file overlaps, "
        f"{len(stratified_report['overlap_groups'])} camera overlaps (expected risk)."
    )
    assert not stratified_report["overlap_files"]

    lines = [
        "# Leakage check report",
        "",
        "- Group-aware split: PASS (no shared file, no shared camera).",
        f"- Duplicate file planted: detected ({len(file_report['overlap_files'])} file).",
        f"- Camera split across splits: detected ({len(group_report['overlap_groups'])} group).",
        f"- Stratified split: {len(stratified_report['overlap_groups'])} cameras cross splits; "
        "no duplicate files.",
        "",
        "Run this check before every training run. A single leaked near-duplicate can "
        "turn a 0.70 model into a 0.95 report.",
        "",
    ]
    path = OUTPUT / "leakage_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
