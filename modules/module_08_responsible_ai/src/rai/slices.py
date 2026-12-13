"""Slice-based evaluation: do not trust one overall accuracy number.

A slice is a subgroup of the test set such as ``camera=webcam`` or
``lighting=dim``. The helpers compute accuracy and a Wilson confidence
interval per slice, flag large gaps, and draw an error-bar chart. Every table
shows the slice count, because a perfect score on three images is not evidence.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

CAMERAS = ("phone", "dslr", "webcam")
LIGHTING = ("bright", "dim", "backlit")


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Return the Wilson score interval for a binomial proportion.

    Args:
        successes: Number of correct predictions.
        total: Number of samples.
        z: Normal quantile (1.96 gives a 95% interval).

    Returns:
        ``(low, high)`` clamped to ``[0, 1]``. Returns ``(0.0, 1.0)`` when
        ``total`` is zero.
    """
    if total < 0 or successes < 0 or successes > total:
        raise ValueError("require 0 <= successes <= total")
    if total == 0:
        return 0.0, 1.0
    proportion = successes / total
    denominator = 1.0 + z * z / total
    centre = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total))
        / denominator
    )
    return max(0.0, centre - margin), min(1.0, centre + margin)


def simulate_metadata(
    n: int,
    seed: int = 42,
    image_ids: Sequence[str] | None = None,
) -> Any:
    """Create synthetic camera and lighting metadata.

    Args:
        n: Number of rows.
        seed: Random seed.
        image_ids: Optional image ids; defaults to ``img_0000`` style names.

    Returns:
        A pandas DataFrame with ``image_id``, ``camera`` and ``lighting``.
    """
    import pandas as pd

    if n < 1:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    cameras = rng.choice(CAMERAS, size=n, p=[0.6, 0.25, 0.15])
    lighting = rng.choice(LIGHTING, size=n, p=[0.55, 0.3, 0.15])
    identifiers = list(image_ids) if image_ids is not None else [f"img_{i:04d}" for i in range(n)]
    if len(identifiers) != n:
        raise ValueError("image_ids length must equal n")
    return pd.DataFrame({"image_id": identifiers, "camera": cameras, "lighting": lighting})


def merge_predictions_with_metadata(
    predictions: Any,
    metadata: Any,
    on: str = "image_id",
) -> Any:
    """Join a predictions frame with metadata on an image id column.

    Args:
        predictions: DataFrame or CSV path with at least ``image_id``,
            ``y_true`` and ``y_pred``.
        metadata: DataFrame or CSV path with at least ``image_id``.
        on: Join column.

    Returns:
        The merged DataFrame. Rows without metadata are dropped and logged.
    """
    import pandas as pd

    preds = predictions if isinstance(predictions, pd.DataFrame) else pd.read_csv(predictions)
    meta = metadata if isinstance(metadata, pd.DataFrame) else pd.read_csv(metadata)
    for column in (on, "y_true", "y_pred"):
        if column not in preds.columns:
            raise ValueError(f"predictions are missing the {column!r} column")
    if on not in meta.columns:
        raise ValueError(f"metadata is missing the {on!r} column")
    overlap = [column for column in meta.columns if column in preds.columns and column != on]
    if overlap:
        logger.info("Metadata columns duplicated in predictions; keeping metadata: %s", overlap)
        meta = meta.drop(columns=overlap)
    merged = preds.merge(meta, on=on, how="inner")
    if len(merged) < len(preds):
        logger.warning("Metadata matched %d of %d prediction rows", len(merged), len(preds))
    return merged


def compute_slice_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    metadata: Any,
    columns: Sequence[str] | None = None,
    gap_threshold: float = 0.10,
) -> dict[str, Any]:
    """Compute accuracy, count and Wilson interval for each metadata group.

    Args:
        y_true: True labels, one per row.
        y_pred: Predicted labels, one per row.
        metadata: DataFrame with one row per prediction. The index is ignored.
        columns: Slice columns. Defaults to ``camera`` and ``lighting`` when
            present, otherwise every non-id object column.
        gap_threshold: Gap between the best and worst slice that triggers a
            flag. The default 0.10 means ten accuracy points.

    Returns:
        Dictionary with ``overall`` metrics and ``slices`` per column. Each
        slice row has ``slice``, ``count``, ``correct``, ``accuracy``,
        ``ci_low``, ``ci_high`` and ``errors``. ``flagged`` maps a column to a
        boolean.
    """
    import pandas as pd

    truth = np.asarray(list(y_true))
    prediction = np.asarray(list(y_pred))
    frame = metadata if isinstance(metadata, pd.DataFrame) else pd.DataFrame(metadata)
    if not (len(truth) == len(prediction) == len(frame)):
        raise ValueError("y_true, y_pred and metadata must have equal length")
    if len(truth) == 0:
        raise ValueError("cannot compute slice metrics on an empty set")
    if not 0.0 <= gap_threshold <= 1.0:
        raise ValueError("gap_threshold must be between 0 and 1")

    correct = truth == prediction
    overall_successes = int(correct.sum())
    overall_low, overall_high = wilson_interval(overall_successes, len(truth))
    overall = {
        "count": int(len(truth)),
        "correct": overall_successes,
        "accuracy": round(float(correct.mean()), 4),
        "ci_low": round(overall_low, 4),
        "ci_high": round(overall_high, 4),
    }

    if columns is None:
        preferred = [name for name in ("camera", "lighting") if name in frame.columns]
        if preferred:
            columns = preferred
        else:
            columns = [
                name
                for name in frame.columns
                if name not in {"image_id", "id"} and frame[name].dtype == object
            ]
    if not columns:
        raise ValueError("no slice columns were found")

    slices: dict[str, list[dict[str, Any]]] = {}
    gaps: dict[str, float] = {}
    flagged: dict[str, bool] = {}
    for column in columns:
        if column not in frame.columns:
            raise ValueError(f"metadata is missing the {column!r} column")
        rows: list[dict[str, Any]] = []
        for value, _group in frame.groupby(column, dropna=False):
            mask = frame[column].astype(str) == str(value)
            subset_correct = correct[mask.to_numpy()]
            count = int(len(subset_correct))
            successes = int(subset_correct.sum())
            low, high = wilson_interval(successes, count)
            rows.append(
                {
                    "slice": str(value),
                    "count": count,
                    "correct": successes,
                    "errors": count - successes,
                    "accuracy": round(float(subset_correct.mean()), 4),
                    "ci_low": round(low, 4),
                    "ci_high": round(high, 4),
                }
            )
        rows.sort(key=lambda row: row["accuracy"])
        slices[column] = rows
        accuracies = [row["accuracy"] for row in rows]
        gap = round(max(accuracies) - min(accuracies), 4)
        gaps[column] = gap
        flagged[column] = gap > gap_threshold
        if flagged[column]:
            logger.warning("Slice gap of %.2f in column %s", gap, column)

    return {
        "overall": overall,
        "slices": slices,
        "gaps": gaps,
        "flagged": flagged,
        "gap_threshold": gap_threshold,
        "largest_gap": max(gaps.values()) if gaps else 0.0,
    }


def render_slice_table(slice_result: dict[str, Any]) -> str:
    """Render slice metrics as a Markdown table set."""
    lines = [
        "| Column | Slice | Count | Accuracy | 95% CI | Errors |",
        "|---|---|---:|---:|---|---:|",
    ]
    for column, rows in slice_result["slices"].items():
        for row in rows:
            marker = " (flagged)" if slice_result["flagged"].get(column) else ""
            lines.append(
                f"| {column}{marker} | {row['slice']} | {row['count']} | "
                f"{row['accuracy']:.1%} | {row['ci_low']:.1%}-{row['ci_high']:.1%} | "
                f"{row['errors']} |"
            )
    return "\n".join(lines)


def plot_slice_accuracy(
    slice_result: dict[str, Any],
    path: str | Path,
    title: str = "Accuracy by slice",
) -> Path:
    """Draw one error-bar panel per slice column.

    Args:
        slice_result: Output of :func:`compute_slice_metrics`.
        path: Figure destination.
        title: Overall figure title.

    Returns:
        The written path.
    """
    import matplotlib.pyplot as plt
    from labkit.plotting import PALETTE, save_figure, set_style

    columns = list(slice_result["slices"])
    set_style()
    fig, axes = plt.subplots(1, len(columns), figsize=(6 * len(columns), 4.2), squeeze=False)
    for axis, column in zip(axes[0], columns, strict=False):
        rows = slice_result["slices"][column]
        names = [f"{row['slice']}\n(n={row['count']})" for row in rows]
        values = [row["accuracy"] for row in rows]
        lower = [value - row["ci_low"] for value, row in zip(values, rows, strict=False)]
        upper = [row["ci_high"] - value for value, row in zip(values, rows, strict=False)]
        colour = PALETTE[1] if slice_result["flagged"].get(column) else PALETTE[0]
        axis.bar(range(len(rows)), values, color=colour, width=0.6)
        axis.errorbar(
            range(len(rows)),
            values,
            yerr=[lower, upper],
            fmt="none",
            ecolor="0.2",
            capsize=4,
        )
        axis.set_xticks(range(len(rows)))
        axis.set_xticklabels(names, fontsize=8)
        axis.set_ylim(0.0, 1.08)
        axis.set_ylabel("accuracy")
        axis.set_title(
            f"{column} (gap {slice_result['gaps'][column]:.2f})"
            + (" - investigate" if slice_result["flagged"].get(column) else "")
        )
    fig.suptitle(title)
    return save_figure(fig, path)
