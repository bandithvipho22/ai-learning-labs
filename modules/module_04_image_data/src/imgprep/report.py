"""Write the human-readable data quality report.

The report follows the handbook's list: counts per class and split, removed
files with reasons, distributions of size/brightness/sharpness, and known gaps.
It is markdown so it can live next to the code in git.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def _class_balance_figure(summary: dict[str, Any], path: Path) -> Path | None:
    """Draw a grouped bar chart of class counts per split."""
    import matplotlib.pyplot as plt
    from labkit.plotting import PALETTE, save_figure, set_style

    classes = sorted({name for counts in summary.get("classes", {}).values() for name in counts})
    if not classes:
        return None
    set_style()
    splits = ("train", "val", "test")
    width = 0.8 / len(splits)
    figure, axis = plt.subplots(figsize=(8, 4))
    for position, split in enumerate(splits):
        counts = summary.get("classes", {}).get(split, {})
        values = [int(counts.get(name, 0)) for name in classes]
        offsets = [index + position * width for index in range(len(classes))]
        axis.bar(offsets, values, width=width, label=split, color=PALETTE[position])
    axis.set_xticks([index + width for index in range(len(classes))], classes)
    axis.set_ylabel("Images")
    axis.set_title("Class balance per split")
    axis.legend()
    return save_figure(figure, path)


def write_report(
    *,
    dataset_root: str | Path,
    quality_frame: pd.DataFrame,
    clean_summary: dict[str, Any],
    split_summary: dict[str, Any],
    out_dir: str | Path,
    contact_sheet_path: str | Path | None = None,
    title: str = "Image dataset quality report",
) -> Path:
    """Write ``data_quality.md`` plus figures.

    Args:
        dataset_root: Prepared dataset folder.
        quality_frame: Output of :func:`imgprep.quality.quality_table`.
        clean_summary: Output of ``CleanReport.summary()``.
        split_summary: Output of :func:`imgprep.split.split_summary`.
        out_dir: Report folder.
        contact_sheet_path: Optional contact sheet to link.
        title: Report title.

    Returns:
        Path of the written markdown report.
    """
    folder = Path(out_dir)
    figures = folder / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    balance_path = _class_balance_figure(split_summary, figures / "class_balance.png")

    from imgprep.quality import flag_counts, quality_histograms

    histogram_path = None
    if not quality_frame.empty:
        histogram_path = quality_histograms(quality_frame, figures / "quality_histograms.png")

    total = split_summary.get("total", 0)
    counts = split_summary.get("counts", {})
    class_counts = split_summary.get("classes", {})
    removed = int(clean_summary.get("removed", 0))
    reasons = clean_summary.get("reasons", {})
    flags = flag_counts(quality_frame) if not quality_frame.empty else {}
    flagged = int((~quality_frame["ok"]).sum()) if not quality_frame.empty else 0

    gaps: list[str] = []
    for split in ("train", "val", "test"):
        for name, value in class_counts.get(split, {}).items():
            if split == "val" and value < 10:
                gaps.append(f"Only {value} validation images for class '{name}'.")
            if split == "test" and value < 10:
                gaps.append(f"Only {value} test images for class '{name}'.")
    if total and counts:
        class_totals: dict[str, int] = {}
        for per_split in class_counts.values():
            for name, value in per_split.items():
                class_totals[name] = class_totals.get(name, 0) + int(value)
        if class_totals:
            smallest = min(class_totals.values())
            largest = max(class_totals.values())
            if smallest and largest / smallest > 1.5:
                gaps.append(
                    "Class totals are imbalanced; collect more images for the smallest class."
                )
    for split in ("val", "test"):
        proportion = split_summary.get("proportions", {}).get(split, 0)
        if total >= 50 and proportion < 0.10:
            gaps.append(f"The {split} split holds only {proportion:.1%} of the images.")
    if flags.get("too_dark"):
        gaps.append(f"{flags['too_dark']} images are dark; night coverage may still be thin.")
    if flags.get("blurry"):
        gaps.append(
            f"{flags['blurry']} images are blurry; decide whether real use looks like this."
        )

    lines = [
        f"# {title}",
        "",
        f"Dataset: `{Path(dataset_root)}`",
        "",
        "## 1. Overview",
        "",
        f"- Images after cleaning: **{total}**",
        f"- Classes: {', '.join(sorted({name for counts in class_counts.values() for name in counts}))}",
        f"- Split counts: {counts}",
        "",
        "| Split | Images | Share | Per class |",
        "|---|---|---|---|",
    ]
    for split in ("train", "val", "test"):
        per_class = class_counts.get(split, {})
        share = split_summary.get("proportions", {}).get(split, 0)
        lines.append(
            f"| {split} | {counts.get(split, 0)} | {share:.1%} | "
            f"{', '.join(f'{k}: {v}' for k, v in per_class.items())} |"
        )

    lines += [
        "",
        "## 2. Cleaning",
        "",
        f"- Inspected: **{clean_summary.get('total', 0)}**",
        f"- Kept: **{clean_summary.get('kept', 0)}**",
        f"- Removed: **{removed}**",
    ]
    if reasons:
        lines.append("")
        lines.append("| Reason | Count |")
        lines.append("|---|---|")
        for reason, count in reasons.items():
            lines.append(f"| {reason} | {count} |")
    lines += [
        "",
        f"Audit trail: `{clean_summary.get('log_path', 'cleaning_log.csv')}`. "
        "Raw files were not modified.",
        "",
        "## 3. Quality flags",
        "",
    ]
    if quality_frame.empty:
        lines.append("No quality table was produced.")
    else:
        lines += [
            f"- Images measured: **{len(quality_frame)}**",
            f"- Flagged for review: **{flagged}** ({flagged / len(quality_frame):.1%})",
            f"- Median brightness: {quality_frame['brightness'].median():.1f}",
            f"- Median sharpness: {quality_frame['sharpness'].median():.1f}",
            "",
        ]
        if flags:
            lines += ["| Flag | Images |", "|---|---|"]
            lines += [f"| {name} | {value} |" for name, value in flags.items()]
            lines.append("")
        if contact_sheet_path is not None:
            lines += [f"Contact sheet of the 24 most suspicious images: `{contact_sheet_path}`", ""]

    lines += ["## 4. Known gaps", ""]
    lines += (
        [f"- {gap}" for gap in gaps]
        if gaps
        else ["- No automatic gaps found. Review a random sample by eye anyway."]
    )
    lines += [
        "",
        "## 5. Next actions",
        "",
        "- Review the contact sheet with a second person; keep, relabel or remove each flagged image.",
        "- If a class is under 10 images in validation or test, collect more before training.",
        "- Do not delete blurry images automatically: they may match production conditions.",
        "- Record every change in the labelling guideline version and labels.csv.",
        "",
        "## Figures",
        "",
    ]
    if balance_path:
        lines.append(f"- `{balance_path}`")
    if histogram_path:
        lines.append(f"- `{histogram_path}`")
    lines.append("")

    report_path = folder / "data_quality.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    summary_path = folder / "data_quality.json"
    summary_path.write_text(
        json.dumps(
            {
                "dataset_root": str(dataset_root),
                "splits": split_summary,
                "cleaning": clean_summary,
                "quality": {
                    "images": int(len(quality_frame)),
                    "flagged": flagged,
                    "flags": flags,
                    "median_brightness": float(quality_frame["brightness"].median())
                    if not quality_frame.empty
                    else None,
                    "median_sharpness": float(quality_frame["sharpness"].median())
                    if not quality_frame.empty
                    else None,
                },
                "gaps": gaps,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    logger.info("Wrote data quality report to %s", report_path)
    return report_path


__all__ = ["write_report"]
