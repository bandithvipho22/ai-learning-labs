"""Inspect mistakes, write a tagging sheet and summarise the tags.

Numbers tell you how often a model is wrong. Looking at the wrong images tells
you why. This module ranks mistakes by confidence, writes a CSV a human can fill
in, and draws the summary chart.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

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
    """Return '1 mistake' or '2 mistakes'."""
    return f"{count} mistake" if count == 1 else f"{count} mistakes"


def confident_mistakes(predictions: PredictionSet, k: int | None = None) -> pd.DataFrame:
    """List wrong predictions with the highest confidence first.

    Args:
        predictions: Model predictions.
        k: Optional maximum number of rows.

    Returns:
        DataFrame with rank, file, true class, predicted class, confidence and
        the probability given to the true class.

    Raises:
        ValueError: If ``k`` is not positive.
    """
    if k is not None and k < 1:
        raise ValueError("k must be positive")
    truth = predictions.y_true
    predicted = predictions.y_pred
    confidence = predictions.confidence()
    true_probability = predictions.true_probability()
    wrong = truth != predicted
    indices = [int(index) for index in range(len(predictions)) if wrong[index]]
    indices.sort(key=lambda index: float(confidence[index]), reverse=True)
    if k is not None:
        indices = indices[:k]
    rows = []
    for rank, index in enumerate(indices, start=1):
        rows.append(
            {
                "rank": rank,
                "index": index,
                "file": predictions.files[index],
                "true": str(truth[index]),
                "predicted": str(predicted[index]),
                "confidence": float(confidence[index]),
                "true_probability": float(true_probability[index]),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "rank",
            "index",
            "file",
            "true",
            "predicted",
            "confidence",
            "true_probability",
        ],
    )


def suggest_tags(mistakes: pd.DataFrame) -> list[str]:
    """Suggest a first tag for each row using simple rules.

    A low-confidence mistake is suggested as a hard image. A repetition of the
    same true-to-predicted pair is suggested as class overlap. Everything else is
    put in "other". A human should review and may replace every suggestion.

    Args:
        mistakes: Output of :func:`confident_mistakes`.

    Returns:
        One suggested tag per row, using :data:`TAG_OPTIONS`.
    """
    if mistakes.empty:
        return []
    pair_counts = Counter(zip(mistakes["true"], mistakes["predicted"], strict=True))
    suggestions = []
    for _, row in mistakes.iterrows():
        pair = (row["true"], row["predicted"])
        if float(row["confidence"]) < 0.60:
            suggestions.append("hard image")
        elif pair_counts[pair] >= 2:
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
    """Write (or reuse) the CSV used to review and tag mistakes.

    Args:
        predictions: Model predictions.
        path: CSV destination.
        top_k: Keep only the most confident mistakes.
        overwrite: Replace an existing sheet. Without this flag an existing
            sheet is validated and returned unchanged, so human tags are not
            lost when a report is regenerated.

    Returns:
        The written path.
    """
    destination = Path(path)
    mistakes = confident_mistakes(predictions, top_k)
    if destination.is_file() and not overwrite:
        existing = pd.read_csv(destination)
        same_rows = "file" in existing.columns and set(existing["file"]) == set(mistakes["file"])
        if same_rows:
            logger.info("Keeping existing error sheet %s", destination)
            return tag_error_file(destination)
        logger.warning(
            "Existing error sheet %s does not match these predictions; replacing it.",
            destination,
        )
    mistakes = mistakes.drop(columns=["index"])
    mistakes["suggested_tag"] = suggest_tags(mistakes)
    mistakes["tag"] = mistakes["suggested_tag"]
    mistakes["notes"] = ""
    destination.parent.mkdir(parents=True, exist_ok=True)
    mistakes[TAG_COLUMNS].to_csv(destination, index=False)
    return destination


def tag_error_file(path: str | Path) -> Path:
    """Validate a tagging CSV and fill any blank tags with the suggestion.

    Args:
        path: Existing tag sheet.

    Returns:
        The same path, written back.

    Raises:
        FileNotFoundError: If the sheet is missing.
        ValueError: If a tag is outside :data:`TAG_OPTIONS`.
    """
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


def set_tag(
    path: str | Path,
    rank: int,
    tag: str,
    notes: str = "",
) -> Path:
    """Set one row's tag in the review sheet.

    Args:
        path: Tag sheet.
        rank: Row number shown in the sheet, starting at 1.
        tag: One of :data:`TAG_OPTIONS`.
        notes: Optional free-text note.

    Returns:
        The same path, written back.

    Raises:
        ValueError: If the tag is unknown or the rank is not present.
    """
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
    """Count mistakes by tag, keeping all four vocabulary entries visible.

    Args:
        source: Tag sheet path or an already loaded DataFrame.

    Returns:
        DataFrame with tag, count and share, in vocabulary order.
    """
    table = pd.read_csv(source) if isinstance(source, (str, Path)) else source
    total = int(len(table))
    counts = table["tag"].value_counts() if "tag" in table.columns else pd.Series(dtype=int)
    rows = []
    for tag in TAG_OPTIONS:
        count = int(counts.get(tag, 0))
        rows.append({"tag": tag, "count": count, "share": count / total if total else 0.0})
    return pd.DataFrame(rows)


def tag_summary_chart(source: str | Path | pd.DataFrame, path: str | Path) -> Path:
    """Write the tag summary CSV-like table as a bar chart.

    Args:
        source: Tag sheet path or DataFrame.
        path: Output PNG path.

    Returns:
        The written path.
    """
    return plot_tag_summary(summarise_tags(source), path)


def error_patterns(
    predictions: PredictionSet,
    tags: pd.DataFrame | None = None,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Turn the biggest error patterns into observations with actions.

    Args:
        predictions: Model predictions.
        tags: Optional tag summary from :func:`summarise_tags`.
        limit: Number of patterns to return.

    Returns:
        List of dictionaries with ``observation`` and ``action``.

    Raises:
        ValueError: If ``limit`` is not positive.
    """
    if limit < 1:
        raise ValueError("limit must be positive")
    patterns: list[dict[str, Any]] = []
    mistakes = confident_mistakes(predictions)
    if mistakes.empty:
        return [
            {
                "observation": "No mistakes were found on this test set.",
                "action": "Do not trust a perfect score on a small sample; check for leakage and collect harder images.",
            }
        ]

    pair_counts = Counter(zip(mistakes["true"], mistakes["predicted"], strict=True))
    (actual, predicted), count = pair_counts.most_common(1)[0]
    share = count / int((predictions.y_true == actual).sum())
    patterns.append(
        {
            "observation": (
                f"The most common confusion is {actual} predicted as {predicted}: "
                f"{count} images, {share:.1%} of all {actual} rows."
            ),
            "action": (
                f"Collect more {actual} examples that look like {predicted}, or review whether "
                "the two classes are defined clearly enough to separate."
            ),
        }
    )

    high_confidence = mistakes.loc[mistakes["confidence"] >= 0.85]
    patterns.append(
        {
            "observation": (
                f"{_mistake_label(len(high_confidence))} had confidence at least 0.85. "
                "These are the first images to check for label errors."
            ),
            "action": (
                "Review the confident mistakes in the gallery; correct labels, then retrain and "
                "re-evaluate without tuning on the test set."
            ),
        }
    )

    low_confidence = mistakes.loc[mistakes["confidence"] < 0.60]
    patterns.append(
        {
            "observation": (
                f"{_mistake_label(len(low_confidence))} had confidence below 0.60, where the "
                "model was already unsure."
            ),
            "action": (
                "Inspect these hard images, add brightness or blur augmentation if they match real "
                "conditions, and consider a human review threshold for low confidence."
            ),
        }
    )

    if tags is not None and not tags.empty:
        top_tag = tags.sort_values("count", ascending=False).iloc[0]
        if int(top_tag["count"]) > 0:
            patterns.append(
                {
                    "observation": (
                        f"Human review assigned the tag '{top_tag['tag']}' to "
                        f"{_mistake_label(int(top_tag['count']))}."
                    ),
                    "action": (
                        "Fix the dominant tag first: relabel for label errors, add data for hard "
                        "images, or merge and redefine overlapping classes."
                    ),
                }
            )
    return patterns[:limit]
