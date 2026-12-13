"""Split a cleaned dataset into train / validation / test without leakage.

Two strategies are implemented:

* **stratified** keeps the class proportions in every split;
* **group-aware** keeps every image from one camera, customer or scene in a
  single split, which stops near-duplicates from inflating the test score.

The split is written twice: CSV files for analysis and ImageFolder folders for
torchvision. :func:`check_leakage` proves no file or group appears twice.
"""

from __future__ import annotations

import json
import logging
import random
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLITS = ("train", "val", "test")


class LeakageError(ValueError):
    """Raised when a file or group appears in more than one split."""


def _validate_fractions(fractions: dict[str, float] | None) -> dict[str, float]:
    """Return validated split fractions."""
    clean = dict(DEFAULT_FRACTIONS if fractions is None else fractions)
    try:
        values = {name: float(clean[name]) for name in SPLITS}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("fractions needs numeric train, val and test values") from exc
    if any(value <= 0 for value in values.values()):
        raise ValueError("Every split fraction must be positive")
    if abs(sum(values.values()) - 1.0) > 1e-6:
        raise ValueError(f"Split fractions must sum to 1.0, got {sum(values.values()):.3f}")
    return values


def _allocate(count: int, fractions: dict[str, float], minimum: bool = True) -> dict[str, int]:
    """Turn fractions into integer counts, optionally one per split."""
    n_train = int(round(count * fractions["train"]))
    n_val = int(round(count * fractions["val"]))
    if minimum and count >= 3:
        n_train = max(1, n_train)
        n_val = max(1, n_val)
        n_train = min(n_train, count - 2)
        n_val = min(n_val, count - n_train - 1)
    n_test = count - n_train - n_val
    if n_test < 0:
        n_train = max(0, n_train + n_test)
        n_test = 0
    return {"train": n_train, "val": n_val, "test": n_test}


def stratified_split(
    frame: pd.DataFrame,
    fractions: dict[str, float] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign splits inside every class so class shares stay stable.

    Args:
        frame: Metadata with at least ``file`` and ``label`` columns.
        fractions: Train/validation/test shares; default 70/15/15.
        seed: Shuffle seed.

    Returns:
        A copy with a ``split`` column.

    Raises:
        ValueError: If ``file`` or ``label`` is missing, or the frame is empty.
    """
    if frame.empty:
        raise ValueError("Cannot split an empty metadata table")
    for column in ("file", "label"):
        if column not in frame.columns:
            raise ValueError(f"Metadata needs a '{column}' column")
    values = _validate_fractions(fractions)
    rng = random.Random(seed)
    result = frame.copy()
    assignment = pd.Series("train", index=result.index, dtype=object)
    for label in sorted(result["label"].astype(str).unique()):
        indices = result.index[result["label"].astype(str) == label].tolist()
        rng.shuffle(indices)
        counts = _allocate(len(indices), values)
        position = 0
        for split in SPLITS:
            for index in indices[position : position + counts[split]]:
                assignment.loc[index] = split
            position += counts[split]
    result["split"] = assignment
    return result.sort_values(["split", "label", "file"], kind="stable").reset_index(drop=True)


def group_split(
    frame: pd.DataFrame,
    fractions: dict[str, float] | None = None,
    seed: int = 42,
    group_column: str = "camera",
) -> pd.DataFrame:
    """Assign whole groups to splits, never splitting a group.

    Groups are visited in random order and sent to the split with the largest
    remaining share deficit. This approximates the requested fractions while
    honouring the hard rule that a group lives in one split.

    Args:
        frame: Metadata with ``file``, ``label`` and the group column.
        fractions: Train/validation/test shares; default 70/15/15.
        seed: Group shuffle seed.
        group_column: Column that identifies a group.

    Returns:
        A copy with a ``split`` column.

    Raises:
        ValueError: If the group column is missing or the frame is empty.
    """
    if frame.empty:
        raise ValueError("Cannot split an empty metadata table")
    if group_column not in frame.columns:
        raise ValueError(f"Group-aware split needs a '{group_column}' column")
    values = _validate_fractions(fractions)
    rng = random.Random(seed)
    result = frame.copy()
    grouped: list[list[int]] = []
    for _, group in result.groupby(group_column, sort=True, dropna=False):
        grouped.append(group.index.tolist())
    rng.shuffle(grouped)

    total = len(result)
    filled = dict.fromkeys(SPLITS, 0)
    assignment = pd.Series("train", index=result.index, dtype=object)
    for group in grouped:
        deficits = {split: values[split] - filled[split] / total for split in SPLITS}
        chosen = max(SPLITS, key=lambda name: deficits[name])
        for index in group:
            assignment.loc[index] = chosen
        filled[chosen] += len(group)
    result["split"] = assignment
    return result.sort_values(["split", "label", "file"], kind="stable").reset_index(drop=True)


def split_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Return counts and class shares per split.

    Args:
        frame: Metadata with a ``split`` column.

    Returns:
        Dictionary with totals, counts, proportions and per-class counts.
    """
    if "split" not in frame.columns:
        raise ValueError("The frame has no 'split' column")
    total = len(frame)
    counts = frame["split"].astype(str).value_counts().to_dict()
    summary: dict[str, Any] = {
        "total": total,
        "counts": {split: int(counts.get(split, 0)) for split in SPLITS},
        "proportions": {split: round(int(counts.get(split, 0)) / total, 4) for split in SPLITS},
        "classes": {},
    }
    for split in SPLITS:
        subset = frame[frame["split"] == split]
        summary["classes"][split] = {
            str(name): int(value)
            for name, value in subset["label"].astype(str).value_counts().sort_index().items()
        }
    return summary


def check_leakage(
    frame: pd.DataFrame,
    group_column: str = "camera",
    raise_on_error: bool = False,
    check_groups: bool = True,
) -> dict[str, Any]:
    """Check that no file or group appears in two splits.

    Args:
        frame: Metadata with ``file`` and ``split`` columns.
        group_column: Optional group column to check.
        raise_on_error: Raise :class:`LeakageError` when leakage is found.
        check_groups: Set false to audit files only.

    Returns:
        Dictionary with ``ok``, ``overlap_files``, ``overlap_groups`` and
        ``duplicate_files``.
    """
    if "split" not in frame.columns:
        raise ValueError("The frame has no 'split' column")
    report: dict[str, Any] = {
        "ok": True,
        "overlap_files": [],
        "overlap_groups": [],
        "duplicate_files": [],
    }
    duplicated = frame[frame["file"].duplicated(keep=False)]
    if not duplicated.empty:
        report["duplicate_files"] = sorted(duplicated["file"].unique().tolist())
        report["ok"] = False

    per_file = frame.groupby("file")["split"].nunique()
    report["overlap_files"] = sorted(per_file[per_file > 1].index.tolist())
    if report["overlap_files"]:
        report["ok"] = False

    if group_column in frame.columns and not frame[group_column].isna().all():
        per_group = frame.groupby(group_column)["split"].nunique()
        report["overlap_groups"] = sorted(
            str(item) for item in per_group[per_group > 1].index.tolist()
        )
        if report["overlap_groups"] and check_groups:
            report["ok"] = False

    if not report["ok"]:
        if raise_on_error:
            raise LeakageError(
                "Leakage: "
                f"{len(report['overlap_files'])} files and "
                f"{len(report['overlap_groups'])} groups cross splits."
            )
        logger.warning(
            "Leakage: %d files and %d groups cross splits",
            len(report["overlap_files"]),
            len(report["overlap_groups"]),
        )
    return report


def assert_no_leakage(
    frame: pd.DataFrame, group_column: str = "camera", check_groups: bool = True
) -> None:
    """Raise :class:`LeakageError` when a file or group crosses splits.

    Args:
        frame: Metadata with ``file``, ``split`` and optionally the group column.
        group_column: Group column to check.
        check_groups: Set false when the strategy deliberately ignores groups
            (for example a stratified split); file leakage is still checked.

    Raises:
        LeakageError: If the check fails.
    """
    report = check_leakage(
        frame,
        group_column=group_column,
        raise_on_error=False,
        check_groups=check_groups,
    )
    if report["overlap_files"] or report["duplicate_files"]:
        raise LeakageError(f"File leakage: {len(report['overlap_files'])} files cross splits.")
    if check_groups and report["overlap_groups"]:
        raise LeakageError(f"Group leakage: {len(report['overlap_groups'])} groups cross splits.")


def write_split_csvs(frame: pd.DataFrame, out_dir: str | Path) -> dict[str, Path]:
    """Write one CSV per split plus a combined file.

    Args:
        frame: Metadata with a ``split`` column.
        out_dir: Destination folder.

    Returns:
        Mapping of split name (and ``all``) to written path.
    """
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for split in SPLITS:
        subset = frame[frame["split"] == split].copy()
        subset["split"] = split
        path = folder / f"{split}.csv"
        subset.to_csv(path, index=False)
        written[split] = path
    combined = folder / "all_splits.csv"
    frame.to_csv(combined, index=False)
    written["all"] = combined
    logger.info("Wrote split CSVs to %s", folder)
    return written


def materialize_splits(
    frame: pd.DataFrame,
    dest: str | Path,
    *,
    group_column: str = "camera",
    check_groups: bool = True,
) -> dict[str, Any]:
    """Copy files into ``dest/<split>/<class>/`` and write the split CSVs.

    Args:
        frame: Metadata with ``file`` relative to ``dest`` and a ``split``
            column.
        dest: Dataset workspace.
        group_column: Group column used by the leakage check.
        check_groups: Enforce group purity (true for group-aware plans).

    Returns:
        Dictionary with summary, CSV paths and the final labels file.

    Raises:
        FileNotFoundError: If a source file is missing.
        LeakageError: If the plan leaks files (checked before copying).
    """
    destination = Path(dest)
    assert_no_leakage(frame, group_column=group_column, check_groups=check_groups)
    for split in SPLITS:
        target = destination / split
        if target.exists():
            shutil.rmtree(target)

    final_rows: list[dict[str, Any]] = []
    for row in frame.to_dict("records"):
        source = destination / str(row["file"])
        if not source.exists():
            raise FileNotFoundError(f"Split source missing: {source}")
        class_name = str(row["label"])
        target_dir = destination / str(row["split"]) / class_name
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / source.name
        shutil.copy2(source, target)
        final = dict(row)
        final["file"] = target.relative_to(destination).as_posix()
        final_rows.append(final)

    final_frame = pd.DataFrame(final_rows)
    splits_dir = destination / "splits"
    written = write_split_csvs(final_frame, splits_dir)
    labels_path = destination / "labels_final.csv"
    final_frame.to_csv(labels_path, index=False)
    summary = split_summary(final_frame)
    summary_path = destination / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("Materialised splits under %s", destination)
    return {
        "summary": summary,
        "paths": {name: str(path) for name, path in written.items()},
        "labels_path": str(labels_path),
        "summary_path": str(summary_path),
    }


__all__ = [
    "DEFAULT_FRACTIONS",
    "LeakageError",
    "SPLITS",
    "assert_no_leakage",
    "check_leakage",
    "group_split",
    "materialize_splits",
    "split_summary",
    "stratified_split",
    "write_split_csvs",
]
