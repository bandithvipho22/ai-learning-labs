"""Error inspection, review tag CSV management, and failure pattern extraction."""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evaltk.plots import plot_tag_summary
from evaltk.predictions import PredictionSet

logger = logging.getLogger(__name__)

TAG_OPTIONS = ("label error", "hard image", "class overlap", "other")
TAG_COLUMNS = [
    "rank",
    "file",
    "true",
    "predicted",
    "confidence",
    "suggested_tag",
    "tag",
    "notes",
]


def _mistake_label(count: int) -> str:
    return f"{count} mistake" if count == 1 else f"{count} mistakes"


def confident_mistakes(predictions: PredictionSet, k: int | None = None) -> pd.DataFrame:
    """Return wrong predictions sorted from highest confidence downward."""
    if k is not None and k < 1:
        raise ValueError("k must be positive")
    truth = predictions.y_true
    predicted = predictions.y_pred
    confidence = predictions.confidence()
    true_prob = predictions.true_probability()
    indices = [int(i) for i in np.flatnonzero(truth != predicted)]
    indices.sort(key=lambda i: float(confidence[i]), reverse=True)
    if k is not None:
        indices = indices[:k]
    rows = [
        {
            "rank": rank,
            "index": index,
            "file": predictions.files[index],
            "true": str(truth[index]),
            "predicted": str(predicted[index]),
            "confidence": float(confidence[index]),
            "true_probability": float(true_prob[index]),
        }
        for rank, index in enumerate(indices, start=1)
    ]
    return pd.DataFrame(
        rows,
        columns=["rank", "index", "file", "true", "predicted", "confidence", "true_probability"],
    )


def suggest_tags(mistakes: pd.DataFrame) -> list[str]:
    """Generate rule based initial review tags from confidence and pair repetition."""
    if mistakes.empty:
        return []
    pair_counts = Counter(zip(mistakes["true"], mistakes["predicted"], strict=True))
    suggestions = []
    for _, row in mistakes.iterrows():
        if float(row["confidence"]) < 0.60:
            suggestions.append("hard image")
        elif pair_counts[(row["true"], row["predicted"])] >= 2:
            suggestions.append("class overlap")
        else:
            suggestions.append("other")
    return suggestions


def write_error_tags(
    predictions: PredictionSet,
    path: str | Path,
    *,
    top_k: int | None = None,
    overwrite: bool = False,
) -> Path:
    """Write or validate an existing mistake review CSV sheet."""
    destination = Path(path)
    mistakes = confident_mistakes(predictions, top_k)
    if destination.is_file() and not overwrite:
        existing = pd.read_csv(destination)
        if "file" in existing.columns and set(existing["file"]) == set(mistakes["file"]):
            logger.info("Keeping existing error sheet %s", destination)
            return tag_error_file(destination)
        logger.warning("Existing error sheet %s differs; replacing it.", destination)

    mistakes = mistakes.drop(columns=["index"])
    mistakes["suggested_tag"] = suggest_tags(mistakes)
    mistakes["tag"] = mistakes["suggested_tag"]
    mistakes["notes"] = ""
    destination.parent.mkdir(parents=True, exist_ok=True)
    mistakes[TAG_COLUMNS].to_csv(destination, index=False)
    return destination


def tag_error_file(path: str | Path) -> Path:
    """Validate an error tag CSV and fill missing tags with defaults."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    table = pd.read_csv(source)
    missing = set(TAG_COLUMNS) - set(table.columns)
    if missing:
        raise ValueError(f"tag sheet is missing columns: {sorted(missing)}")
    table["tag"] = table["tag"].fillna(table["suggested_tag"]).fillna("other")
    unknown = set(table["tag"]) - set(TAG_OPTIONS)
    if unknown:
        raise ValueError(f"tags must be one of {TAG_OPTIONS}; found {sorted(unknown)}")
    table["notes"] = table["notes"].fillna("")
    table.to_csv(source, index=False)
    return source


def set_tag(path: str | Path, rank: int, tag: str, notes: str = "") -> Path:
    """Update the tag and notes for one ranked row in an error sheet."""
    if tag not in TAG_OPTIONS:
        raise ValueError(f"tag must be one of {TAG_OPTIONS}")
    source = Path(path)
    table = pd.read_csv(source)
    table["tag"] = table["tag"].astype("object")
    table["notes"] = table["notes"].astype("object").fillna("")
    matches = table.index[table["rank"] == rank]
    if len(matches) == 0:
        raise ValueError(f"rank {rank} is not in {source}")
    table.loc[matches[0], "tag"] = tag
    table.loc[matches[0], "notes"] = notes
    table.to_csv(source, index=False)
    return source


def summarise_tags(source: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Count mistakes across all four canonical error tag categories."""
    table = pd.read_csv(source) if isinstance(source, (str, Path)) else source
    total = int(len(table))
    counts = table["tag"].value_counts() if "tag" in table.columns else pd.Series(dtype=int)
    rows = [
        {
            "tag": tag,
            "count": int(counts.get(tag, 0)),
            "share": int(counts.get(tag, 0)) / total if total else 0.0,
        }
        for tag in TAG_OPTIONS
    ]
    return pd.DataFrame(rows)


def tag_summary_chart(source: str | Path | pd.DataFrame, path: str | Path) -> Path:
    """Plot bar chart of reviewed error tag counts."""
    return plot_tag_summary(summarise_tags(source), path)


def error_patterns(
    predictions: PredictionSet,
    tags: pd.DataFrame | None = None,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Summarize top mistake modes and recommended corrective actions."""
    if limit < 1:
        raise ValueError("limit must be positive")
    mistakes = confident_mistakes(predictions)
    if mistakes.empty:
        return [
            {
                "observation": "No mistakes were found on this test set.",
                "action": "Check for leakage and collect harder validation images.",
            }
        ]

    pair_counts = Counter(zip(mistakes["true"], mistakes["predicted"], strict=True))
    (actual, predicted), count = pair_counts.most_common(1)[0]
    share = count / int((predictions.y_true == actual).sum())
    high_conf = mistakes.loc[mistakes["confidence"] >= 0.85]
    low_conf = mistakes.loc[mistakes["confidence"] < 0.60]

    patterns = [
        {
            "observation": (
                f"The most common confusion is {actual} predicted as {predicted}: "
                f"{count} images, {share:.1%} of all {actual} rows."
            ),
            "action": (
                f"Collect more {actual} examples resembling {predicted} or clarify class boundaries."
            ),
        },
        {
            "observation": (
                f"{_mistake_label(len(high_conf))} had confidence at least 0.85. "
                "These are the first images to check for label errors."
            ),
            "action": "Inspect confident mistakes in the gallery, fix labels, and retrain.",
        },
        {
            "observation": (
                f"{_mistake_label(len(low_conf))} had confidence below 0.60, "
                "where the model was already unsure."
            ),
            "action": "Add targeted augmentations or route low confidence predictions for review.",
        },
    ]

    if tags is not None and not tags.empty:
        top_tag = tags.sort_values("count", ascending=False).iloc[0]
        if int(top_tag["count"]) > 0:
            patterns.append(
                {
                    "observation": (
                        f"Human review assigned '{top_tag['tag']}' to "
                        f"{_mistake_label(int(top_tag['count']))}."
                    ),
                    "action": "Address the dominant tag category before adjusting architecture.",
                }
            )
    return patterns[:limit]
