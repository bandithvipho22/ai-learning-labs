"""Plan train/validation/test splits and check for leakage.

Four strategies cover the handbook's advice:

* ``random``: shuffle every image. Fine for a first look, risky with bursts.
* ``stratified``: keep class proportions in every split.
* ``group``: keep a whole group (same camera, customer, scene) in one split.
* ``time``: train on older images and test on newer ones.

The planner writes one CSV per split and :func:`check_leakage` proves that no
file or group appears twice.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

logger = logging.getLogger(__name__)

STRATEGIES = ("random", "stratified", "group", "time")
CHECKLIST_SECTIONS = ("rights", "representative", "enough", "traceable", "split")


class LeakageError(ValueError):
    """Raised when one file or group appears in more than one split."""


def load_metadata(path: str | Path) -> pd.DataFrame:
    """Load a metadata CSV with at least ``file`` and ``label`` columns.

    Args:
        path: CSV file.

    Returns:
        DataFrame with stripped string columns.

    Raises:
        ValueError: If required columns are missing or duplicate files exist.
    """
    frame = pd.read_csv(path, dtype=str)
    frame.columns = [column.strip() for column in frame.columns]
    missing = {"file", "label"} - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing column(s): {', '.join(sorted(missing))}")
    for column in frame.columns:
        frame[column] = frame[column].astype(str).str.strip()
    if (frame["label"] == "").any():
        raise ValueError("Every row needs a label")
    if frame["file"].duplicated().any():
        raise ValueError("The metadata file contains duplicate 'file' values")
    return frame


def _fractions(fractions: dict[str, float]) -> dict[str, float]:
    """Validate split fractions and return them as floats."""
    clean = {name: float(fractions[name]) for name in ("train", "val", "test")}
    if any(value < 0 for value in clean.values()):
        raise ValueError("Split fractions must not be negative")
    if abs(sum(clean.values()) - 1.0) > 1e-6:
        raise ValueError(f"Split fractions must sum to 1.0, got {sum(clean.values()):.3f}")
    return clean


def _allocate(count: int, fractions: dict[str, float], minimum: bool = False) -> dict[str, int]:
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


def _assign_stratified(
    frame: pd.DataFrame,
    fractions: dict[str, float],
    seed: int,
) -> pd.Series:
    """Assign splits inside every class so proportions stay stable."""
    rng = random.Random(seed)
    assignment = pd.Series("train", index=frame.index, dtype=object)
    for label in sorted(frame["label"].unique()):
        indices = frame.index[frame["label"] == label].tolist()
        rng.shuffle(indices)
        counts = _allocate(len(indices), fractions, minimum=True)
        position = 0
        for split in ("train", "val", "test"):
            for index in indices[position : position + counts[split]]:
                assignment.loc[index] = split
            position += counts[split]
    return assignment


def _assign_head_tail(
    frame: pd.DataFrame,
    grouped: list[list[int]],
    fractions: dict[str, float],
    rng: random.Random,
) -> pd.Series:
    """Assign whole groups to splits, keeping the requested proportions."""
    rng.shuffle(grouped)
    total = sum(len(group) for group in grouped)
    assignment = pd.Series("train", index=frame.index, dtype=object)
    filled = {"train": 0, "val": 0, "test": 0}
    for group in grouped:
        deficits = {
            split: fractions[split] - (filled[split] / total) for split in ("train", "val", "test")
        }
        best_split = max(("train", "val", "test"), key=lambda name: deficits[name])
        for index in group:
            assignment.loc[index] = best_split
        filled[best_split] += len(group)
    return assignment


def plan_split(
    frame: pd.DataFrame,
    strategy: str = "stratified",
    fractions: dict[str, float] | None = None,
    seed: int = 42,
    group_column: str = "group",
    date_column: str = "date",
) -> tuple[pd.DataFrame, str]:
    """Assign a ``split`` column using the chosen strategy.

    Args:
        frame: Metadata table with ``file`` and ``label`` columns.
        strategy: One of ``random``, ``stratified``, ``group`` or ``time``.
        fractions: Train/validation/test fractions; default 70/15/15.
        seed: Shuffle seed for repeatable plans.
        group_column: Column that identifies a group for the group-aware plan.
        date_column: Column used by the time-based plan (ISO dates).

    Returns:
        Tuple of the frame with a new ``split`` column and a written reason.

    Raises:
        ValueError: For an unknown strategy or a missing required column.
    """
    chosen = strategy.lower()
    if chosen not in STRATEGIES:
        raise ValueError(f"strategy must be one of {', '.join(STRATEGIES)}")
    if frame.empty:
        raise ValueError("Cannot split an empty metadata table")
    fractions = _fractions(fractions or {"train": 0.7, "val": 0.15, "test": 0.15})

    result = frame.copy()
    if chosen == "random":
        rng = random.Random(seed)
        indices = result.index.tolist()
        rng.shuffle(indices)
        counts = _allocate(len(indices), fractions, minimum=True)
        assignment = pd.Series("train", index=result.index, dtype=object)
        position = 0
        for split in ("train", "val", "test"):
            for index in indices[position : position + counts[split]]:
                assignment.loc[index] = split
            position += counts[split]
        result["split"] = assignment
        reason = (
            "Random split: every image was shuffled with a fixed seed. "
            "Use it only when images are independent, not burst photos of one scene."
        )
    elif chosen == "stratified":
        result["split"] = _assign_stratified(result, fractions, seed)
        reason = (
            "Stratified split: class proportions are kept in train, validation and test, "
            "so a rare class does not disappear from a split."
        )
    elif chosen == "group":
        if group_column not in result.columns:
            raise ValueError(f"Group strategy needs a '{group_column}' column")
        rng = random.Random(seed)
        grouped: list[list[int]] = []
        for _, group in result.groupby(group_column, sort=True):
            grouped.append(group.index.tolist())
        result["split"] = _assign_head_tail(result, grouped, fractions, rng)
        reason = (
            f"Group-aware split: all images sharing '{group_column}' stay together, "
            "so the model cannot memorise one object and meet it again in the test set."
        )
    else:
        if date_column not in result.columns:
            raise ValueError(f"Time strategy needs a '{date_column}' column")
        ordered = result.sort_values([date_column, "file"]).index.tolist()
        counts = _allocate(len(ordered), fractions, minimum=True)
        assignment = pd.Series("train", index=result.index, dtype=object)
        position = 0
        for split in ("train", "val", "test"):
            for index in ordered[position : position + counts[split]]:
                assignment.loc[index] = split
            position += counts[split]
        result["split"] = assignment
        reason = (
            "Time-based split: the oldest images train and the newest images test. "
            "Use it when deployment always sees future photos."
        )

    result["split"] = pd.Categorical(result["split"], categories=["train", "val", "test"])
    result = result.sort_values(["split", "label", "file"], kind="stable").reset_index(drop=True)
    return result, reason


def apply_split(
    frame: pd.DataFrame,
    strategy: str = "stratified",
    fractions: dict[str, float] | None = None,
    seed: int = 42,
    group_column: str = "group",
    date_column: str = "date",
) -> pd.DataFrame:
    """Convenience wrapper around :func:`plan_split` that returns only the frame.

    Args:
        frame: Metadata table with ``file`` and ``label`` columns.
        strategy: One of ``random``, ``stratified``, ``group`` or ``time``.
        fractions: Train/validation/test fractions; default 70/15/15.
        seed: Shuffle seed for repeatable plans.
        group_column: Column that identifies a group.
        date_column: Column used by the time-based plan.

    Returns:
        The metadata with an added ``split`` column.
    """
    planned, _ = plan_split(
        frame,
        strategy=strategy,
        fractions=fractions,
        seed=seed,
        group_column=group_column,
        date_column=date_column,
    )
    return planned


def split_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarise counts and class balance per split.

    Args:
        frame: Metadata with a ``split`` column.

    Returns:
        Nested dictionary with counts, proportions and per-class shares.
    """
    if "split" not in frame.columns:
        raise ValueError("The frame has no 'split' column; call plan_split first")
    total = len(frame)
    counts_by_split = frame["split"].value_counts().to_dict()
    summary: dict[str, Any] = {
        "total": total,
        "counts": {str(key): int(value) for key, value in counts_by_split.items()},
        "proportions": {
            str(key): round(int(value) / total, 4) for key, value in counts_by_split.items()
        },
        "classes": {},
    }
    for split in ("train", "val", "test"):
        subset = frame[frame["split"] == split]
        counts = subset["label"].value_counts().to_dict()
        summary["classes"][split] = {str(key): int(value) for key, value in sorted(counts.items())}
    return summary


def write_split_csvs(frame: pd.DataFrame, out_dir: str | Path) -> dict[str, Path]:
    """Write ``train.csv``, ``val.csv`` and ``test.csv``.

    Args:
        frame: Metadata with a ``split`` column.
        out_dir: Destination folder.

    Returns:
        Mapping of split name to written path.
    """
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for split in ("train", "val", "test"):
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


def check_leakage(
    frame: pd.DataFrame,
    group_column: str = "group",
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Check that no file or group appears in two splits.

    Args:
        frame: Metadata with ``file``, ``split`` and optionally a group column.
        group_column: Group column to check when it exists.
        raise_on_error: Raise :class:`LeakageError` instead of only reporting.

    Returns:
        Dictionary with ``ok``, ``duplicate_files``, ``duplicate_groups`` and
        ``overlap_files`` / ``overlap_groups`` (the actual shared values).

    Raises:
        LeakageError: When leakage exists and ``raise_on_error`` is true.
    """
    if "split" not in frame.columns:
        raise ValueError("The frame has no 'split' column")
    report: dict[str, Any] = {
        "ok": True,
        "duplicate_files": [],
        "overlap_files": [],
        "duplicate_groups": [],
        "overlap_groups": [],
    }

    duplicated = frame[frame["file"].duplicated(keep=False)]
    if not duplicated.empty:
        report["ok"] = False
        report["duplicate_files"] = sorted(duplicated["file"].unique().tolist())

    per_file = frame.groupby("file")["split"].nunique()
    report["overlap_files"] = sorted(per_file[per_file > 1].index.tolist())

    if group_column in frame.columns and not frame[group_column].isna().all():
        per_group = frame.groupby(group_column)["split"].nunique()
        shared = sorted(str(item) for item in per_group[per_group > 1].index.tolist())
        report["overlap_groups"] = shared
        if shared:
            report["ok"] = False

    if report["overlap_files"] or report["duplicate_files"]:
        report["ok"] = False
    if not report["ok"]:
        if raise_on_error:
            raise LeakageError(
                "Leakage found: "
                f"{len(report['overlap_files'])} overlapping files, "
                f"{len(report['overlap_groups'])} overlapping groups."
            )
        logger.warning(
            "Leakage found: %d files and %d groups appear in more than one split.",
            len(report["overlap_files"]),
            len(report["overlap_groups"]),
        )
    return report


def load_checklist(path: str | Path) -> dict[str, Any]:
    """Load a data-strategy checklist YAML file.

    Args:
        path: YAML file.

    Returns:
        Parsed mapping.

    Raises:
        ValueError: If the top level is not a mapping.
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    return data


def validate_checklist(checklist: dict[str, Any]) -> dict[str, Any]:
    """Check a data-strategy checklist before collection starts.

    Rules:

    * sections ``rights``, ``representative``, ``enough``, ``traceable`` and
      ``split`` must exist;
    * every truthy question in ``rights`` must be true (permission first);
    * ``enough.pilot_per_class`` must be at least 100;
    * ``traceable`` must confirm a metadata CSV and a recorded source;
    * ``split.strategy`` must be a known strategy and the fractions must sum to 1.

    Args:
        checklist: Parsed checklist mapping.

    Returns:
        Dictionary with ``ok``, ``errors`` and ``warnings``.
    """
    errors: list[str] = []
    warnings: list[str] = []
    for section in CHECKLIST_SECTIONS:
        if not isinstance(checklist.get(section), dict) or not checklist.get(section):
            errors.append(f"Missing section '{section}'.")

    rights = checklist.get("rights") if isinstance(checklist.get("rights"), dict) else {}
    for key, value in rights.items():
        if value is not True:
            errors.append(f"Right '{key}' is not confirmed. Get permission before collecting.")

    enough = checklist.get("enough") if isinstance(checklist.get("enough"), dict) else {}
    try:
        pilot = int(enough.get("pilot_per_class", 0))
    except (TypeError, ValueError):
        pilot = 0
    if pilot < 100:
        errors.append("enough.pilot_per_class must be at least 100 for a useful pilot.")

    traceable = checklist.get("traceable") if isinstance(checklist.get("traceable"), dict) else {}
    if traceable.get("metadata_csv") is not True:
        warnings.append("traceable.metadata_csv is not true. You need a labels.csv.")
    if traceable.get("source_recorded") is not True:
        warnings.append("traceable.source_recorded is not true. Record source and date.")

    representative = (
        checklist.get("representative") if isinstance(checklist.get("representative"), dict) else {}
    )
    if representative.get("reviewed_by_two_people") is not True:
        warnings.append("Representativeness has not been reviewed by two people.")

    split = checklist.get("split") if isinstance(checklist.get("split"), dict) else {}
    strategy = str(split.get("strategy", "")).lower()
    if strategy not in STRATEGIES:
        errors.append(f"split.strategy must be one of {', '.join(STRATEGIES)}.")
    fractions = split.get("fractions")
    if not isinstance(fractions, dict):
        errors.append("split.fractions must be a mapping with train, val and test.")
    else:
        try:
            values = {name: float(fractions[name]) for name in ("train", "val", "test")}
        except (KeyError, TypeError, ValueError):
            errors.append("split.fractions needs numeric train, val and test values.")
        else:
            if abs(sum(values.values()) - 1.0) > 1e-6:
                errors.append("split.fractions must sum to 1.0.")
            elif values["train"] <= 0 or values["val"] <= 0 or values["test"] <= 0:
                errors.append("Every split needs a positive fraction.")
    if strategy in {"group", "time"}:
        column_key = "group_column" if strategy == "group" else "date_column"
        if not str(split.get(column_key, "")).strip():
            warnings.append(f"split.{column_key} is empty. Name the column used by the strategy.")

    return {"ok": not errors, "errors": errors, "warnings": warnings}


def checklist_markdown(checklist: dict[str, Any], validation: dict[str, Any]) -> str:
    """Render a checklist and its validation as markdown.

    Args:
        checklist: Parsed checklist.
        validation: Output of :func:`validate_checklist`.

    Returns:
        Markdown text.
    """
    lines = [
        "# Data strategy checklist",
        "",
        f"**Status:** {'PASS' if validation['ok'] else 'FAIL'}",
        "",
    ]
    for section in CHECKLIST_SECTIONS:
        lines += [f"## {section.title()}", ""]
        values = checklist.get(section)
        if not isinstance(values, dict):
            lines += ["- missing", ""]
            continue
        for key, value in values.items():
            lines.append(f"- `{key}`: {value}")
        lines.append("")
    lines += ["## Validation", ""]
    if validation["errors"]:
        lines += [f"- ERROR: {message}" for message in validation["errors"]]
    if validation["warnings"]:
        lines += [f"- WARN: {message}" for message in validation["warnings"]]
    if not validation["errors"] and not validation["warnings"]:
        lines.append("- No problems found.")
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "CHECKLIST_SECTIONS",
    "LeakageError",
    "STRATEGIES",
    "apply_split",
    "check_leakage",
    "checklist_markdown",
    "load_checklist",
    "load_metadata",
    "plan_split",
    "split_summary",
    "validate_checklist",
    "write_split_csvs",
]
