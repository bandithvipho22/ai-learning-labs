"""Model cards, human-review thresholds and responsible-AI checklists.

A model card is one page that says what a model is for, what data it used, how
well it performs, where it fails and who is accountable. The renderer accepts a
YAML mapping with eight required keys and writes Markdown.

The review simulation answers a practical question: if we auto-process
predictions above a confidence threshold and send the rest to a person, how
much work does the reviewer get and how accurate is the automatic part?
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

REQUIRED_SECTIONS = (
    "purpose",
    "out_of_scope",
    "data",
    "metrics",
    "limitations",
    "human_oversight",
    "maintenance",
    "version",
)

SECTION_TITLES = {
    "purpose": "Purpose",
    "out_of_scope": "Out of scope",
    "data": "Data",
    "metrics": "Performance",
    "limitations": "Limitations",
    "human_oversight": "Human oversight",
    "maintenance": "Maintenance",
    "version": "Version",
}

STATUS_MARKS = {
    "pass": "[x] PASS",
    "partial": "[~] PARTIAL",
    "gap": "[ ] GAP",
}


def validate_model_card(data: dict[str, Any]) -> dict[str, Any]:
    """Check that every required model-card section is present and non-empty.

    Args:
        data: Parsed YAML mapping.

    Returns:
        The same mapping, unchanged.

    Raises:
        ValueError: If a section is missing or empty.
    """
    if not isinstance(data, dict):
        raise ValueError("model card must be a mapping")
    problems: list[str] = []
    for key in REQUIRED_SECTIONS:
        if key not in data:
            problems.append(f"missing section: {key}")
            continue
        value = data[key]
        if value is None or value == "" or value == [] or value == {}:
            problems.append(f"empty section: {key}")
    config_version = data.get("version")
    if config_version is not None and not str(config_version).strip():
        problems.append("empty section: version")
    if problems:
        raise ValueError("model card is incomplete: " + "; ".join(problems))
    return data


def _render_value(value: Any, indent: int = 0) -> list[str]:
    """Render nested strings, lists and mappings as Markdown lines."""
    prefix = " " * indent
    if isinstance(value, dict):
        lines: list[str] = []
        for key, item in value.items():
            label = str(key).replace("_", " ").strip().capitalize()
            if isinstance(item, (dict, list)):
                lines.append(f"{prefix}- **{label}:**")
                lines.extend(_render_value(item, indent + 2))
            else:
                lines.append(f"{prefix}- **{label}:** {_format_scalar(item)}")
        return lines
    if isinstance(value, (list, tuple)):
        lines = []
        for item in value:
            if isinstance(item, dict):
                if len(item) == 1:
                    key, nested = next(iter(item.items()))
                    lines.append(f"{prefix}- **{key}:** {_format_scalar(nested)}")
                else:
                    lines.append(f"{prefix}-")
                    lines.extend(_render_value(item, indent + 2))
            elif isinstance(item, (list, tuple)):
                lines.append(f"{prefix}- {', '.join(_format_scalar(part) for part in item)}")
            else:
                lines.append(f"{prefix}- {_format_scalar(item)}")
        return lines
    return [f"{prefix}{_format_scalar(value)}"]


def _format_scalar(value: Any) -> str:
    """Format one scalar for Markdown."""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def render_model_card(
    data: dict[str, Any],
    generated_at: str | None = None,
) -> str:
    """Render a validated model card mapping as Markdown.

    Args:
        data: Mapping with the eight required sections.
        generated_at: Optional timestamp. Defaults to now in UTC.

    Returns:
        Markdown text with a heading per required section.

    Raises:
        ValueError: If the card is incomplete.
    """
    validate_model_card(data)
    timestamp = generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    name = data.get("model_name") or data.get("name") or "Model"
    lines = [
        f"# Model Card: {name}",
        "",
        f"_Generated: {timestamp}_",
        "",
        "This card records intended use, measured performance, known limitations "
        "and the human review rule. Keep it with the model version.",
        "",
    ]
    for key in REQUIRED_SECTIONS:
        lines.append(f"## {SECTION_TITLES[key]}")
        lines.extend(_render_value(data[key]))
        lines.append("")
    if "owner" in data:
        lines.extend(["## Owner", "", _format_scalar(data["owner"]), ""])
    if "ethical_considerations" in data:
        lines.extend(["## Ethical considerations", ""])
        lines.extend(_render_value(data["ethical_considerations"]))
        lines.append("")
    if "contact" in data:
        lines.extend(["## Contact for errors", "", _format_scalar(data["contact"]), ""])
    lines.extend(
        [
            "---",
            "",
            "Report an error or a harmful output to the owner above. Do not use "
            "this model outside the stated purpose.",
            "",
        ]
    )
    return "\n".join(lines)


def write_model_card(config_path: str | Path, out_path: str | Path) -> Path:
    """Load YAML, validate it and write ``MODEL_CARD.md``.

    Args:
        config_path: YAML model-card configuration.
        out_path: Markdown destination.

    Returns:
        The written path.
    """
    from labkit import load_yaml

    data = load_yaml(config_path)
    markdown = render_model_card(data)
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(markdown, encoding="utf-8")
    logger.info("Wrote model card to %s", destination)
    return destination


def simulate_review_policy(
    confidences: Sequence[float],
    correct: Sequence[bool],
    thresholds: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    """Simulate auto-processing above a threshold and review below it.

    Args:
        confidences: Model confidence for each prediction, in ``[0, 1]``.
        correct: Whether each prediction was correct.
        thresholds: Thresholds to test. Defaults to 0.50 through 0.95 in 0.05
            steps.

    Returns:
        One row per threshold with the review share, number of auto-processed
        cases, accuracy of the automatic part, accuracy of the reviewed part
        and overall accuracy after correcting reviewed errors. ``None`` marks
        an undefined accuracy because a group has no rows.
    """
    scores = np.asarray(list(confidences), dtype=float)
    outcomes = np.asarray(list(correct), dtype=bool)
    if scores.size == 0:
        raise ValueError("confidences must not be empty")
    if scores.shape != outcomes.shape:
        raise ValueError("confidences and correct must have the same length")
    if np.any((scores < 0.0) | (scores > 1.0)):
        raise ValueError("confidences must lie between 0 and 1")
    chosen = list(thresholds) if thresholds is not None else [0.5 + 0.05 * i for i in range(10)]
    rows: list[dict[str, Any]] = []
    total = int(scores.size)
    for threshold in chosen:
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError("thresholds must lie between 0 and 1")
        auto_mask = scores >= float(threshold)
        review_mask = ~auto_mask
        auto_count = int(auto_mask.sum())
        review_count = int(review_mask.sum())
        auto_accuracy = float(outcomes[auto_mask].mean()) if auto_count else None
        review_accuracy = float(outcomes[review_mask].mean()) if review_count else None
        # Reviewed rows are corrected by the human; automatic errors remain.
        corrected_total = auto_count * (auto_accuracy or 0.0) + review_count
        rows.append(
            {
                "threshold": round(float(threshold), 2),
                "review_share": round(review_count / total, 4),
                "review_count": review_count,
                "auto_count": auto_count,
                "auto_accuracy": round(auto_accuracy, 4) if auto_accuracy is not None else None,
                "review_accuracy": (
                    round(review_accuracy, 4) if review_accuracy is not None else None
                ),
                "overall_accuracy_after_review": round(corrected_total / total, 4),
            }
        )
    return rows


def plot_review_policy(rows: Sequence[dict[str, Any]], path: str | Path) -> Path:
    """Plot review workload and automatic accuracy against the threshold."""
    import matplotlib.pyplot as plt
    from labkit.plotting import PALETTE, save_figure, set_style

    set_style()
    thresholds = [row["threshold"] for row in rows]
    shares = [100.0 * row["review_share"] for row in rows]
    auto = [row["auto_accuracy"] if row["auto_accuracy"] is not None else np.nan for row in rows]
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(thresholds, shares, marker="o", color=PALETTE[1], label="% sent to reviewer")
    axis.set_xlabel("confidence threshold")
    axis.set_ylabel("share sent to reviewer (%)")
    axis.set_ylim(0, 105)
    second = axis.twinx()
    second.plot(thresholds, auto, marker="s", color=PALETTE[0], label="auto accuracy")
    second.set_ylabel("accuracy of auto-processed predictions")
    second.set_ylim(0.0, 1.05)
    axis.set_title("Human-in-the-loop trade-off")
    lines, labels = axis.get_legend_handles_labels()
    lines_two, labels_two = second.get_legend_handles_labels()
    axis.legend(lines + lines_two, labels + labels_two, loc="center right")
    return save_figure(fig, path)


def checklist_markdown(checklist: dict[str, Any]) -> str:
    """Render a responsible-AI checklist YAML mapping as Markdown.

    The expected shape is ``pillars: {fairness: [{question, status, evidence}]}``.
    Status values are ``pass``, ``partial`` and ``gap``.
    """
    if not isinstance(checklist, dict) or not isinstance(checklist.get("pillars"), dict):
        raise ValueError("checklist needs a 'pillars' mapping")
    project = checklist.get("project", "Project")
    owner = checklist.get("owner", "unassigned")
    lines = [
        f"# Responsible-AI checklist: {project}",
        "",
        f"Owner: **{owner}**  ",
        f"Reviewed: **{checklist.get('reviewed', 'not dated')}**",
        "",
    ]
    for pillar, items in checklist["pillars"].items():
        if not isinstance(items, list):
            raise ValueError(f"pillar {pillar!r} must be a list of items")
        lines.append(f"## {str(pillar).replace('_', ' ').title()}")
        lines.append("")
        for item in items:
            question = item.get("question", "Untitled check")
            status = str(item.get("status", "gap")).lower()
            mark = STATUS_MARKS.get(status, "[?] UNKNOWN")
            evidence = item.get("evidence", "no evidence recorded")
            lines.append(f"- {mark} - {question}")
            lines.append(f"  - Evidence: {evidence}")
        lines.append("")
    lines.extend(
        [
            "Statuses: `PASS` has evidence, `PARTIAL` has work in progress, "
            "`GAP` has no evidence yet.",
            "",
        ]
    )
    return "\n".join(lines)
