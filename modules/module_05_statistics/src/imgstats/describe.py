"""Descriptive statistics and rule-based exploratory checks.

The functions here turn the per-image ``features.csv`` table into the numbers a
one-page EDA report needs: centre, spread, shape, class balance and a short list
of findings written in plain English.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from imgstats.features import FEATURE_COLUMNS

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLDS: dict[str, float] = {
    "imbalance_ratio": 3.0,
    "brightness_shift_std": 1.0,
    "dark": 40.0,
    "bright": 215.0,
    "sharpness": 50.0,
    "min_side": 64.0,
    "outlier_z": 3.0,
    "extreme_share": 0.05,
}


def _numeric_columns(frame: pd.DataFrame, columns: Sequence[str] | None) -> list[str]:
    """Return the requested numeric columns that exist in ``frame``."""
    if columns is not None:
        return [column for column in columns if column in frame.columns]
    return [column for column in FEATURE_COLUMNS if column in frame.columns]


def describe_frame(
    frame: pd.DataFrame,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Describe centre, spread and shape for each numeric column.

    Args:
        frame: Feature table, usually the output of ``extract_features``.
        columns: Columns to describe. Defaults to the seven image features.

    Returns:
        One row per feature with count, missing, mean, standard deviation,
        minimum, quartiles, maximum, IQR and sample skewness.

    Raises:
        ValueError: If none of the requested columns exist.
    """
    chosen = _numeric_columns(frame, columns)
    if not chosen:
        raise ValueError("no numeric feature columns found")

    rows: list[dict[str, Any]] = []
    for column in chosen:
        values = pd.to_numeric(frame[column], errors="coerce")
        clean = values.dropna()
        if clean.empty:
            q1 = q3 = median = float("nan")
        else:
            q1 = float(clean.quantile(0.25))
            q3 = float(clean.quantile(0.75))
            median = float(clean.median())
        skewness = float(clean.skew()) if len(clean) > 2 else 0.0
        if not np.isfinite(skewness):
            skewness = 0.0
        rows.append(
            {
                "feature": column,
                "count": int(clean.size),
                "missing": int(values.isna().sum()),
                "mean": float(clean.mean()) if not clean.empty else float("nan"),
                "std": float(clean.std(ddof=1)) if clean.size > 1 else 0.0,
                "min": float(clean.min()) if not clean.empty else float("nan"),
                "q1": q1,
                "median": median,
                "q3": q3,
                "max": float(clean.max()) if not clean.empty else float("nan"),
                "iqr": (q3 - q1) if clean.size else float("nan"),
                "skew": skewness,
            }
        )
    return pd.DataFrame(rows)


def class_summary(
    frame: pd.DataFrame,
    columns: Sequence[str] | None = None,
    group_column: str = "label",
) -> pd.DataFrame:
    """Summarise each feature per class in a tidy (long) table.

    Args:
        frame: Feature table.
        columns: Feature columns to summarise. Defaults to all seven.
        group_column: Column holding the class name.

    Returns:
        DataFrame with one row per class and feature, including count, mean,
        median, standard deviation, IQR and skewness.

    Raises:
        ValueError: If ``group_column`` or every requested feature is missing.
    """
    if group_column not in frame.columns:
        raise ValueError(f"missing group column: {group_column}")
    chosen = _numeric_columns(frame, columns)
    if not chosen:
        raise ValueError("no numeric feature columns found")

    rows: list[dict[str, Any]] = []
    for label, group in frame.groupby(group_column, sort=True, observed=True):
        for column in chosen:
            values = pd.to_numeric(group[column], errors="coerce").dropna()
            if values.empty:
                continue
            q1 = float(values.quantile(0.25))
            q3 = float(values.quantile(0.75))
            skewness = float(values.skew()) if len(values) > 2 else 0.0
            if not np.isfinite(skewness):
                skewness = 0.0
            rows.append(
                {
                    "label": str(label),
                    "feature": column,
                    "count": int(values.size),
                    "mean": float(values.mean()),
                    "median": float(values.median()),
                    "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                    "iqr": q3 - q1,
                    "skew": skewness,
                }
            )
    return pd.DataFrame(rows)


def class_balance(frame: pd.DataFrame, group_column: str = "label") -> pd.DataFrame:
    """Count images per class and show the imbalance ratio.

    Args:
        frame: Feature table with one row per image.
        group_column: Column holding the class name.

    Returns:
        DataFrame with count, share and ratio-to-largest for every class,
        largest first.
    """
    counts = frame[group_column].value_counts()
    if counts.empty:
        return pd.DataFrame(columns=[group_column, "count", "share", "ratio_to_largest"])
    largest = int(counts.max())
    table = pd.DataFrame(
        {
            group_column: counts.index.astype(str),
            "count": counts.to_numpy(dtype=int),
            "share": counts.to_numpy(dtype=float) / float(counts.sum()),
            "ratio_to_largest": counts.to_numpy(dtype=float) / float(largest),
        }
    )
    return table.sort_values("count", ascending=False).reset_index(drop=True)


def split_balance(frame: pd.DataFrame, group_column: str = "label") -> pd.DataFrame:
    """Cross-tabulate image counts by split and class.

    Args:
        frame: Feature table.
        group_column: Column holding the class name.

    Returns:
        Table with one row per split and one column per class. Missing cells
        are filled with zero.
    """
    table = pd.crosstab(frame["split"], frame[group_column])
    return table.fillna(0).astype(int).rename_axis("split").reset_index()


def zscore_outliers(
    frame: pd.DataFrame,
    column: str,
    threshold: float = 3.0,
) -> pd.DataFrame:
    """Flag values more than ``threshold`` standard deviations from the mean.

    Args:
        frame: Feature table.
        column: Numeric column to check.
        threshold: Absolute z-score cut-off. Values must be positive.

    Returns:
        Rows containing ``file``, ``label``, the value and its z-score, most
        extreme first. An empty table is returned when the column is constant.

    Raises:
        ValueError: If ``column`` is missing or ``threshold`` is not positive.
    """
    if column not in frame.columns:
        raise ValueError(f"missing column: {column}")
    if threshold <= 0:
        raise ValueError("threshold must be positive")

    values = pd.to_numeric(frame[column], errors="coerce")
    standard_deviation = float(values.std(ddof=1))
    if not np.isfinite(standard_deviation) or standard_deviation == 0.0:
        return pd.DataFrame(columns=["file", "label", column, "z"])

    z_values = (values - float(values.mean())) / standard_deviation
    flagged = z_values.abs() > threshold
    output = frame.loc[flagged, ["file", "label", column]].copy()
    output["z"] = z_values.loc[flagged].astype(float)
    return output.reindex(output["z"].abs().sort_values(ascending=False).index).reset_index(
        drop=True
    )


def _finding(
    identifier: str,
    severity: str,
    observation: str,
    evidence: str,
    action: str,
) -> dict[str, str]:
    """Build one finding dictionary."""
    return {
        "id": identifier,
        "severity": severity,
        "observation": observation,
        "evidence": evidence,
        "action": action,
    }


def rule_based_findings(
    frame: pd.DataFrame,
    thresholds: dict[str, float] | None = None,
) -> list[dict[str, str]]:
    """Write plain-English findings from simple, explainable rules.

    Every finding has one observation, the evidence behind it and one
    recommended action. Thresholds are examples, not laws: edit the dictionary
    and rerun the report.

    Args:
        frame: Feature table with at least ``label``, ``brightness``,
            ``sharpness``, ``width`` and ``height``.
        thresholds: Optional overrides for :data:`DEFAULT_THRESHOLDS`.

    Returns:
        Ordered list of finding dictionaries with ``id``, ``severity``,
        ``observation``, ``evidence`` and ``action``.

    Raises:
        ValueError: If the frame is empty or lacks required columns.
    """
    if frame.empty:
        raise ValueError("cannot describe an empty feature table")
    missing = {"label", "brightness", "sharpness", "width", "height"} - set(frame.columns)
    if missing:
        raise ValueError(f"feature table is missing columns: {sorted(missing)}")

    limits = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    findings: list[dict[str, str]] = []
    counts = frame["label"].value_counts()
    smallest = int(counts.min()) if not counts.empty else 0
    largest = int(counts.max()) if not counts.empty else 0
    ratio = largest / smallest if smallest else float("inf")
    balanced = ratio <= float(limits["imbalance_ratio"])
    findings.append(
        _finding(
            "class_balance",
            "info" if balanced else "warning",
            "Classes are balanced enough for accuracy to be readable"
            if balanced
            else "One class has many more images than another",
            f"Largest class has {largest} images, smallest has {smallest}; "
            f"ratio {ratio:.2f} to 1 (limit {limits['imbalance_ratio']:.1f} to 1).",
            "Keep the current split and report per-class scores."
            if balanced
            else "Add images to the smallest class or weight the loss, and report macro-F1 "
            "so rare classes count equally.",
        )
    )

    brightness_means = frame.groupby("label", observed=True)["brightness"].mean()
    spread = float(brightness_means.max() - brightness_means.min())
    pooled_std = float(frame["brightness"].std(ddof=1))
    brightness_limit = float(limits["brightness_shift_std"]) * (pooled_std or 1.0)
    shifted = spread > brightness_limit
    low_class = brightness_means.idxmin()
    high_class = brightness_means.idxmax()
    findings.append(
        _finding(
            "brightness_shift",
            "warning" if shifted else "info",
            "Class brightness differs by more than one standard deviation"
            if shifted
            else "Class brightness levels are similar",
            f"Mean brightness runs from {brightness_means.min():.1f} ({low_class}) to "
            f"{brightness_means.max():.1f} ({high_class}), a spread of {spread:.1f}; "
            f"pooled standard deviation is {pooled_std:.1f}.",
            "Check whether cameras or lighting differ by class, add brightness augmentation, "
            "and report per-class metrics."
            if shifted
            else "Keep monitoring new image sources for gradual brightness drift.",
        )
    )

    sharpness_medians = frame.groupby("label", observed=True)["sharpness"].median()
    blurriest = sharpness_medians.idxmin()
    blurriest_value = float(sharpness_medians.min())
    blurry = blurriest_value < float(limits["sharpness"])
    findings.append(
        _finding(
            "sharpness",
            "warning" if blurry else "info",
            "The blurriest class has a low median sharpness score"
            if blurry
            else "Median sharpness is above the review threshold in every class",
            f"Lowest class median is {blurriest_value:.1f} for {blurriest} "
            f"(threshold {limits['sharpness']:.1f}).",
            "Review the blurriest images, add mild blur augmentation, or replace them if the "
            "real camera will not produce that blur."
            if blurry
            else "Keep the threshold under review as new cameras are added.",
        )
    )

    short_side = frame[["width", "height"]].min(axis=1)
    too_small = short_side < float(limits["min_side"])
    small_share = float(too_small.mean()) * 100.0
    findings.append(
        _finding(
            "image_size",
            "warning" if small_share > 0 else "info",
            "Some images are smaller than the review threshold"
            if small_share > 0
            else "All images are at least the minimum working size",
            f"{small_share:.1f}% of images have a short side under "
            f"{limits['min_side']:.0f} pixels; the smallest is {int(short_side.min())} pixels.",
            "Upscale or exclude the smallest images before training and keep the original sizes "
            "in this report as evidence."
            if small_share > 0
            else "Record the resize used for training so this check can be repeated.",
        )
    )

    extreme = (frame["brightness"] < limits["dark"]) | (frame["brightness"] > limits["bright"])
    extreme_share = float(extreme.mean()) * 100.0
    findings.append(
        _finding(
            "extreme_brightness",
            "warning" if extreme_share / 100.0 > limits["extreme_share"] else "info",
            "A noticeable share of images is very dark or very bright"
            if extreme_share / 100.0 > limits["extreme_share"]
            else "Very dark and very bright images are rare",
            f"{extreme_share:.1f}% of images fall outside the brightness range "
            f"{limits['dark']:.0f} to {limits['bright']:.0f}.",
            "Inspect the flagged images and decide to keep, relabel or exclude them; brighten "
            "or darken augmentation only if the real feed contains such conditions."
            if extreme_share / 100.0 > limits["extreme_share"]
            else "Spot-check a few dark and bright images before the next training run.",
        )
    )

    outliers = zscore_outliers(frame, "brightness", threshold=float(limits["outlier_z"]))
    outlier_share = len(outliers) / len(frame) * 100.0
    findings.append(
        _finding(
            "brightness_outliers",
            "info",
            "A few brightness values are far from the average"
            if not outliers.empty
            else ("No brightness value is more than three standard deviations from the mean"),
            f"{len(outliers)} of {len(frame)} images ({outlier_share:.1f}%) have "
            f"|z| > {limits['outlier_z']:.1f}.",
            "Open the most extreme files and decide whether they are rare real cases or errors; "
            "do not delete them automatically."
            if not outliers.empty
            else "Repeat this check after adding images from a new camera.",
        )
    )

    missing_values = int(frame[FEATURE_COLUMNS].isna().sum().sum())
    findings.append(
        _finding(
            "missing_values",
            "warning" if missing_values else "info",
            "Some feature values are missing"
            if missing_values
            else "No feature values are missing",
            f"{missing_values} missing cells across the seven feature columns.",
            "Find the unreadable files, repair or exclude them, then rerun the extraction."
            if missing_values
            else "Keep validating files before extraction so this stays at zero.",
        )
    )

    logger.info("Produced %d rule-based findings", len(findings))
    return findings


def prioritised_findings(
    findings: Sequence[dict[str, str]],
    count: int = 3,
) -> list[dict[str, str]]:
    """Put warnings first, then return the requested number of findings.

    Args:
        findings: Output of :func:`rule_based_findings`.
        count: How many findings to return.

    Returns:
        Up to ``count`` findings with warnings before informational notes.
    """
    order = {"warning": 0, "info": 1}
    ordered = sorted(findings, key=lambda item: order.get(item["severity"], 2))
    return ordered[:count]
