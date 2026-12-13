"""Lab 4.3: compare a stratified split with a group-aware split.

Run from the module folder::

    python labs/lab_4_3_cleaning_splitting/split_demo.py

The synthetic pool carries eight camera groups. A stratified split spreads the
same camera across train, validation and test; the group-aware split keeps each
camera whole. The printed leakage table shows the difference.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from imgprep.build import build_synthetic
from imgprep.clean import clean_dataset
from imgprep.split import (
    check_leakage,
    group_split,
    split_summary,
    stratified_split,
    write_split_csvs,
)
from labkit.plotting import PALETTE, save_figure, set_style

MODULE_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = MODULE_ROOT / "outputs" / "lab_4_3"


def main() -> int:
    """Build, clean and split the same pool two ways."""
    dataset = OUTPUT / "dataset_splits"
    if dataset.exists():
        shutil.rmtree(dataset)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    build_synthetic(dataset, per_class=60, size=96, seed=7)
    report = clean_dataset(dataset / "raw", dataset, labels=None, min_side=48)
    frame = report.kept_frame
    print(f"Images available: {len(frame)}")
    print(f"Cameras         : {sorted(frame['camera'].unique())}")

    fractions = {"train": 0.70, "val": 0.15, "test": 0.15}
    results = {
        "stratified": stratified_split(frame, fractions, seed=42),
        "group": group_split(frame, fractions, seed=42, group_column="camera"),
    }
    summaries: dict[str, dict] = {}
    print(f"\n{'Strategy':<12}{'Counts':<32}{'Files leak':<12}{'Groups leak':<12}")
    for name, planned in results.items():
        summary = split_summary(planned)
        leakage = check_leakage(
            planned,
            group_column="camera",
            check_groups=(name == "group"),
        )
        summaries[name] = summary
        write_split_csvs(planned, OUTPUT / "splits" / name)
        print(
            f"{name:<12}{str(summary['counts']):<32}"
            f"{len(leakage['overlap_files']):<12}{len(leakage['overlap_groups']):<12}"
        )
        print(f"  per-class counts: {summary['classes']}")
        print(f"  reason: cameras kept whole = {len(leakage['overlap_groups']) == 0}")

    print(
        "\nThe stratified plan has no duplicate files but the same camera appears "
        "in several splits. If those photos are near-duplicates, the test score is "
        "inflated. The group-aware plan pays a small ratio penalty for honesty."
    )

    set_style()
    figure, axis = plt.subplots(figsize=(8, 4))
    labels = ["train", "val", "test"]
    width = 0.36
    for position, (name, summary) in enumerate(summaries.items()):
        counts = [summary["counts"].get(split, 0) for split in labels]
        offsets = [index + (position - 0.5) * width for index in range(len(labels))]
        bars = axis.bar(offsets, counts, width=width, label=name, color=PALETTE[position])
        axis.bar_label(bars, padding=2, fontsize=8)
    axis.set_xticks(range(len(labels)), labels)
    axis.set_ylabel("Images")
    axis.set_title("Same pool, two split strategies")
    axis.legend()
    path = save_figure(figure, OUTPUT / "split_comparison.png")
    print(f"\nChart: {path}")
    print(f"CSV files: {OUTPUT / 'splits'}")

    table = pd.DataFrame(
        [
            {
                "strategy": name,
                "train": summary["counts"].get("train", 0),
                "val": summary["counts"].get("val", 0),
                "test": summary["counts"].get("test", 0),
            }
            for name, summary in summaries.items()
        ]
    )
    table.to_csv(OUTPUT / "split_comparison.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
