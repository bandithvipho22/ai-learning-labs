"""Build the one-command EDA report for an ImageFolder dataset.

The report is generated, never hand-edited. It contains the feature table, the
summary statistics, six figures and three prioritised observations with a
recommended action for each one.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from labkit.io import git_commit, save_json, utc_timestamp
from labkit.plotting import PALETTE, save_figure, set_style

from imgstats.describe import (
    class_balance,
    class_summary,
    describe_frame,
    prioritised_findings,
    rule_based_findings,
    split_balance,
)
from imgstats.features import extract_features, mean_image_per_class, save_features

logger = logging.getLogger(__name__)


@dataclass
class ReportResult:
    """Paths and findings produced by :func:`build_report`.

    Attributes:
        out_dir: Report folder.
        features_csv: The per-image feature table.
        report_path: The generated Markdown report.
        figures: Every figure that was written.
        findings: All rule-based findings.
    """

    out_dir: Path
    features_csv: Path
    report_path: Path
    figures: list[Path] = field(default_factory=list)
    findings: list[dict[str, str]] = field(default_factory=list)


def _preferred_split(frame: pd.DataFrame) -> str:
    """Return the split used for mean images, preferring ``train``."""
    splits = list(frame["split"].unique())
    return "train" if "train" in splits else splits[0]


def _plot_histograms(frame: pd.DataFrame, path: Path) -> Path:
    """Histogram of brightness and sharpness, one colour per class."""
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, group in frame.groupby("label", sort=True, observed=True):
        axes[0].hist(group["brightness"], bins=20, alpha=0.55, label=str(label), edgecolor="white")
        axes[1].hist(group["sharpness"], bins=20, alpha=0.55, label=str(label), edgecolor="white")
    axes[0].set_title("Brightness by class")
    axes[0].set_xlabel("Mean brightness (0-255)")
    axes[0].set_ylabel("Number of images")
    axes[0].legend(title="Class")
    axes[1].set_title("Sharpness by class")
    axes[1].set_xlabel("Laplacian variance (higher is sharper)")
    axes[1].set_ylabel("Number of images")
    axes[1].legend(title="Class")
    return save_figure(fig, path)


def _plot_boxplots(frame: pd.DataFrame, path: Path) -> Path:
    """Box plots of brightness and sharpness per class."""
    set_style()
    labels = sorted(frame["label"].astype(str).unique())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, column, title in (
        (axes[0], "brightness", "Brightness"),
        (axes[1], "sharpness", "Sharpness"),
    ):
        data = [
            frame.loc[frame["label"].astype(str) == label, column].to_numpy() for label in labels
        ]
        axis.boxplot(data, tick_labels=labels, patch_artist=True, boxprops={"alpha": 0.7})
        axis.set_title(f"{title} by class")
        axis.set_ylabel(column.capitalize())
        axis.set_xlabel("Class")
    return save_figure(fig, path)


def _plot_class_balance(frame: pd.DataFrame, path: Path) -> Path:
    """Stacked bars: images per class, separated by split."""
    set_style()
    table = frame.groupby(["label", "split"], observed=True).size().unstack(fill_value=0)
    table = table.sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = np.zeros(len(table), dtype=float)
    for position, split in enumerate(table.columns):
        values = table[split].to_numpy(dtype=float)
        ax.bar(
            table.index.astype(str),
            values,
            bottom=bottom,
            label=str(split),
            color=PALETTE[position % len(PALETTE)],
        )
        bottom += values
    ax.set_title("Class balance by split")
    ax.set_ylabel("Number of images")
    ax.set_xlabel("Class")
    ax.legend(title="Split")
    for index, total in enumerate(bottom):
        ax.text(index, total, f"{int(total)}", ha="center", va="bottom")
    ax.margins(y=0.15)
    return save_figure(fig, path)


def _plot_size_scatter(frame: pd.DataFrame, path: Path) -> Path:
    """Width against height, one colour per class."""
    set_style()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for position, (label, group) in enumerate(frame.groupby("label", sort=True, observed=True)):
        ax.scatter(
            group["width"],
            group["height"],
            s=22,
            alpha=0.7,
            label=str(label),
            color=PALETTE[position % len(PALETTE)],
        )
    ax.set_title("Image sizes by class")
    ax.set_xlabel("Width (pixels)")
    ax.set_ylabel("Height (pixels)")
    ax.legend(title="Class")
    return save_figure(fig, path)


def _plot_mean_images(
    data_dir: Path,
    split: str,
    classes: list[str],
    path: Path,
) -> Path:
    """One average image per class on a common 64 pixel grid."""
    set_style()
    averages = mean_image_per_class(data_dir, split=split, image_size=64, classes=classes)
    names = sorted(averages)
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.4), squeeze=False)
    for axis, name in zip(axes[0], names, strict=True):
        axis.imshow(np.clip(averages[name], 0.0, 1.0))
        axis.set_title(f"Mean image: {name}")
        axis.axis("off")
    return save_figure(fig, path)


def _figure_block(caption: str, relative_path: str) -> str:
    """Return a Markdown image with a caption."""
    return f"![{caption}]({relative_path})\n\n*{caption}*"


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    """Render a simple GitHub-flavoured Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def _format_number(value: Any, digits: int = 2) -> str:
    """Format a number for a table, keeping integers readable."""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "n/a"
        return f"{float(value):.{digits}f}"
    return str(value)


def _findings_table(findings: list[dict[str, str]]) -> str:
    """Render every finding as a Markdown table."""
    rows = [
        [
            finding["severity"],
            finding["observation"],
            finding["evidence"],
            finding["action"],
        ]
        for finding in findings
    ]
    return _markdown_table(["Severity", "Observation", "Evidence", "Recommended action"], rows)


def _build_markdown(
    *,
    frame: pd.DataFrame,
    data_dir: Path,
    figures: dict[str, Path],
    findings: list[dict[str, str]],
    seed: int,
    smoke: bool,
) -> str:
    """Assemble the full Markdown report."""
    description = describe_frame(frame)
    per_class = class_summary(frame)
    balance = class_balance(frame)
    splits = split_balance(frame)
    top_three = prioritised_findings(findings, count=3)
    dataset_name = data_dir.name or str(data_dir)

    summary_rows = [
        [
            row["feature"],
            _format_number(row["count"]),
            _format_number(row["mean"]),
            _format_number(row["median"]),
            _format_number(row["std"]),
            _format_number(row["iqr"]),
            _format_number(row["skew"]),
        ]
        for _, row in description.iterrows()
    ]

    brightness_rows = [
        [
            row["label"],
            _format_number(row["mean"]),
            _format_number(row["median"]),
            _format_number(row["std"]),
            _format_number(row["iqr"]),
            _format_number(row["skew"]),
        ]
        for _, row in per_class.loc[per_class["feature"] == "brightness"].iterrows()
    ]
    sharpness_rows = [
        [
            row["label"],
            _format_number(row["mean"]),
            _format_number(row["median"]),
            _format_number(row["std"]),
            _format_number(row["iqr"]),
            _format_number(row["skew"]),
        ]
        for _, row in per_class.loc[per_class["feature"] == "sharpness"].iterrows()
    ]

    balance_rows = [
        [
            row["label"],
            _format_number(row["count"]),
            f"{row['share'] * 100:.1f}%",
            _format_number(row["ratio_to_largest"]),
        ]
        for _, row in balance.iterrows()
    ]

    split_rows = [
        [row["split"], *[_format_number(value) for value in row.drop(labels="split")]]
        for _, row in splits.iterrows()
    ]
    split_headers = ["Split", *[str(column) for column in splits.columns if column != "split"]]

    darkest = frame.nsmallest(5, "brightness")[["file", "label", "brightness"]]
    largest = frame.assign(short_side=frame[["width", "height"]].min(axis=1)).nlargest(
        5, "short_side"
    )[["file", "label", "width", "height"]]
    darkest_rows = [
        [row["file"], row["label"], _format_number(row["brightness"])]
        for _, row in darkest.iterrows()
    ]
    largest_rows = [
        [
            row["file"],
            row["label"],
            _format_number(row["width"], 0),
            _format_number(row["height"], 0),
        ]
        for _, row in largest.iterrows()
    ]

    observations = []
    for index, finding in enumerate(top_three, start=1):
        observations.append(
            f"**{index}. {finding['observation']}** ({finding['severity']})\n\n"
            f"Evidence: {finding['evidence']}\n\n"
            f"Recommended action: {finding['action']}"
        )
    observations_text = "\n\n".join(observations)

    preferred_split = _preferred_split(frame)
    figure_lines = [
        ("Brightness and sharpness histograms", figures["histograms"]),
        ("Brightness and sharpness box plots", figures["boxplots"]),
        ("Class balance by split", figures["balance"]),
        ("Image size scatter", figures["sizes"]),
        ("Mean image per class", figures["mean_images"]),
    ]
    figure_markdown = "\n\n".join(
        _figure_block(caption, path.relative_to(figures["histograms"].parents[1]).as_posix())
        for caption, path in figure_lines
    )

    smoke_note = (
        "\n> This run used synthetic images and a reduced sample. It shows the "
        "mechanics of the report, not real dataset conclusions.\n"
        if smoke
        else ""
    )

    return f"""# Exploratory data analysis: {dataset_name}

Generated by `imgstats` on {utc_timestamp()} with seed {seed}.
{smoke_note}
## 1. What this report answers

Before training a model, describe the data: centre, spread and shape of each
feature, the balance of the classes, and the image sizes. The report ends with
three observations and one recommended action for each. Thresholds are
examples, not laws; edit `configs/eda.yaml` and rerun the command.

## 2. Dataset at a glance

- Images: **{len(frame)}**
- Classes: **{frame["label"].nunique()}** ({", ".join(sorted(frame["label"].astype(str).unique()))})
- Splits: **{", ".join(sorted(frame["split"].astype(str).unique()))}**
- Mean image grid uses the **{preferred_split}** split.

{_markdown_table(split_headers, split_rows)}

{_markdown_table(["Class", "Images", "Share", "Ratio to largest"], balance_rows)}

## 3. Feature summary

{_markdown_table(["Feature", "Count", "Mean", "Median", "Std", "IQR", "Skew"], summary_rows)}

The IQR (interquartile range) is the width of the middle half of the data. When
the mean and median differ a lot, or skew is far from zero, report the median:
one very large image should not define the typical image.

## 4. Class comparison

Brightness:

{_markdown_table(["Class", "Mean", "Median", "Std", "IQR", "Skew"], brightness_rows)}

Sharpness:

{_markdown_table(["Class", "Mean", "Median", "Std", "IQR", "Skew"], sharpness_rows)}

## 5. Figures

{figure_markdown}

## 6. Three observations and recommended actions

{observations_text}

## 7. All rule-based checks

{_findings_table(findings)}

## 8. Images to open next

Five darkest images (open them and decide whether they are valid examples):

{_markdown_table(["File", "Class", "Brightness"], darkest_rows)}

Five largest images by short side (check what resizing would do to them):

{_markdown_table(["File", "Class", "Width", "Height"], largest_rows)}

## 9. How this file was produced

The command extracts seven features per image and writes `features.csv` next to
this report. Statistics use pandas, figures use matplotlib, and every finding
comes from a named rule in `imgstats.describe`. The sample was selected with
seed {seed}, so rerunning the command reproduces the same rows. A summary of
class means is in `class_summary.csv`; the raw feature table is in
`features.csv`.
"""


def build_report(
    data_dir: str | Path,
    out_dir: str | Path,
    *,
    smoke: bool = False,
    seed: int = 42,
    limit: int | None = None,
    thresholds: dict[str, float] | None = None,
) -> ReportResult:
    """Run feature extraction, statistics, figures and the Markdown report.

    Args:
        data_dir: ImageFolder dataset root in ``split/class/image`` layout (a
            flat ``class/image`` layout also works).
        out_dir: Report folder. Created when missing.
        smoke: Mark a reduced synthetic run in the report.
        seed: Sampling and simulation seed.
        limit: Optional maximum number of images. Smoke runs default to 90 when
            this is left as ``None``.
        thresholds: Optional overrides for the rule thresholds.

    Returns:
        A :class:`ReportResult` with the paths that were written.

    Raises:
        FileNotFoundError: If ``data_dir`` does not exist.
        ValueError: If no readable images are found.
    """
    dataset = Path(data_dir)
    if not dataset.is_dir():
        raise FileNotFoundError(
            f"dataset folder not found: {dataset}. Run `python -m imgstats.cli data` "
            "to prepare the mini pets dataset, or use `python -m imgstats.cli smoke`."
        )
    output = Path(out_dir)
    figures_dir = output / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    sample_limit = limit
    if sample_limit is None and smoke:
        sample_limit = 90

    frame = extract_features(dataset, limit=sample_limit, seed=seed)
    features_csv = save_features(frame, output / "features.csv")
    describe_frame(frame).to_csv(output / "summary.csv", index=False)
    class_summary(frame).to_csv(output / "class_summary.csv", index=False)
    class_balance(frame).to_csv(output / "class_balance.csv", index=False)
    split_balance(frame).to_csv(output / "split_balance.csv", index=False)

    findings = rule_based_findings(frame, thresholds)
    save_json(output / "findings.json", findings)

    fig_histograms = _plot_histograms(frame, figures_dir / "brightness_sharpness_hist.png")
    fig_boxplots = _plot_boxplots(frame, figures_dir / "brightness_sharpness_box.png")
    fig_balance = _plot_class_balance(frame, figures_dir / "class_balance.png")
    fig_sizes = _plot_size_scatter(frame, figures_dir / "size_scatter.png")
    classes = sorted(frame["label"].astype(str).unique())
    fig_mean = _plot_mean_images(
        dataset, _preferred_split(frame), classes, figures_dir / "mean_images.png"
    )
    figures = {
        "histograms": fig_histograms,
        "boxplots": fig_boxplots,
        "balance": fig_balance,
        "sizes": fig_sizes,
        "mean_images": fig_mean,
    }

    markdown = _build_markdown(
        frame=frame,
        data_dir=dataset,
        figures=figures,
        findings=findings,
        seed=seed,
        smoke=smoke,
    )
    report_path = output / "eda_report.md"
    report_path.write_text(markdown, encoding="utf-8")

    save_json(
        output / "report_summary.json",
        {
            "created_utc": utc_timestamp(),
            "dataset": str(dataset),
            "images": int(len(frame)),
            "classes": classes,
            "splits": sorted(frame["split"].astype(str).unique()),
            "seed": seed,
            "smoke": smoke,
            "figures": [path.name for path in figures.values()],
            "findings": len(findings),
            "severity_counts": {
                "warning": sum(1 for item in findings if item["severity"] == "warning"),
                "info": sum(1 for item in findings if item["severity"] == "info"),
            },
            "git_commit": git_commit(),
        },
    )

    logger.info("Wrote EDA report for %d images to %s", len(frame), report_path)
    return ReportResult(
        out_dir=output,
        features_csv=features_csv,
        report_path=report_path,
        figures=list(figures.values()),
        findings=findings,
    )
