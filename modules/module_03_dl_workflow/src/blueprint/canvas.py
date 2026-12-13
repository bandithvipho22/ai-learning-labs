"""Validate and render the five-box problem canvas.

A canvas is a small YAML file with five boxes: the decision, the task type and
output, the data, the success metric, and the constraints. :func:`validate_canvas`
reports every missing or vague field in plain English. :func:`render_markdown`
and :func:`render_png` turn a canvas into a one-page artefact a team can review.
"""

from __future__ import annotations

import logging
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

TASK_TYPES = ("classification", "detection", "segmentation")
TASK_QUESTIONS = {
    "classification": "What is in this image?",
    "detection": "What is in this image, and where?",
    "segmentation": "Which pixels belong to what?",
}
TASK_OUTPUTS = {
    "classification": "One label per image",
    "detection": "Boxes plus labels",
    "segmentation": "A mask for every pixel",
}
MIN_TARGET = 0.0
MAX_TARGET = 1.0


@dataclass
class CanvasValidation:
    """Outcome of checking one canvas.

    Attributes:
        ok: True when there are no errors. Warnings do not block rendering.
        errors: Messages that must be fixed before the canvas is usable.
        warnings: Messages that point at weaker parts of the definition.
    """

    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """Return a short human-readable status line."""
        if self.ok and not self.warnings:
            return "PASS: the canvas is complete."
        if self.ok:
            return f"PASS with {len(self.warnings)} warning(s)."
        return f"FAIL: {len(self.errors)} error(s), {len(self.warnings)} warning(s)."


def load_canvas(path: str | Path) -> dict[str, Any]:
    """Load a canvas YAML file and require a mapping at the top level.

    Args:
        path: YAML file to read.

    Returns:
        The parsed canvas.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a mapping.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Canvas file not found: {source}")
    with source.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{source} must contain a mapping at the top level")
    return data


def _as_text(value: Any) -> str:
    """Return a stripped string for a scalar, or an empty string."""
    if value is None:
        return ""
    return str(value).strip()


def _metric_target(metric: Any) -> float | None:
    """Return a numeric metric target, or ``None`` when it is unusable."""
    if not isinstance(metric, dict):
        return None
    target = metric.get("target")
    try:
        number = float(target)
    except (TypeError, ValueError):
        return None
    if not MIN_TARGET < number <= MAX_TARGET:
        return None
    return number


def validate_canvas(canvas: dict[str, Any]) -> CanvasValidation:
    """Check the five boxes of a problem canvas.

    Rules:

    * ``project``, ``decision`` and ``output`` must be non-empty.
    * ``task_type`` must be classification, detection or segmentation.
    * a classification canvas needs at least two class names.
    * detection and segmentation canvases must describe the annotation
      (``data.annotation``).
    * ``metric.name`` and a numeric ``metric.target`` between 0 and 1 are
      required. Accuracy, recall, F1 and mAP all live on that scale.
    * ``constraints`` must hold at least two non-empty sentences.

    Args:
        canvas: Parsed YAML mapping.

    Returns:
        A :class:`CanvasValidation` with all errors and warnings.
    """
    errors: list[str] = []
    warnings: list[str] = []

    for key in ("project", "decision", "output"):
        if not _as_text(canvas.get(key)):
            errors.append(f"'{key}' is empty. Say in one sentence what it is.")

    task_type = _as_text(canvas.get("task_type")).lower()
    if task_type not in TASK_TYPES:
        errors.append(
            f"'task_type' must be one of {', '.join(TASK_TYPES)}; got {task_type or 'nothing'}."
        )

    if task_type == "classification":
        classes = canvas.get("classes")
        if not isinstance(classes, list) or len(classes) < 2:
            errors.append(
                "A classification canvas needs a 'classes' list with at least two labels."
            )
        elif any(not _as_text(item) for item in classes):
            errors.append("Every entry in 'classes' must be a non-empty name.")

    if task_type in {"detection", "segmentation"}:
        data = canvas.get("data")
        annotation = ""
        if isinstance(data, dict):
            annotation = _as_text(data.get("annotation"))
        if not annotation:
            errors.append(f"A {task_type} canvas needs 'data.annotation' (for example 'boxes').")

    metric = canvas.get("metric")
    target = _metric_target(metric)
    if target is None:
        errors.append(
            "'metric' needs a 'name' and a numeric 'target' greater than 0 and at most 1."
        )
    elif not _as_text(metric.get("name")):
        errors.append("'metric.name' is empty. Name the number you will report (for example F1).")

    constraints = canvas.get("constraints")
    if not isinstance(constraints, list) or not constraints:
        errors.append("'constraints' must be a non-empty list of limits.")
    else:
        cleaned = [item for item in constraints if _as_text(item)]
        if len(cleaned) < 2:
            errors.append("Write at least two constraints (for example speed, privacy, budget).")
        if len(cleaned) != len(constraints):
            warnings.append("One constraint line is empty and will be ignored.")

    data = canvas.get("data")
    if not isinstance(data, dict) or not _as_text(data.get("source")):
        warnings.append("'data.source' is missing. Record where the images come from.")
    elif not data.get("estimated_images"):
        warnings.append("'data.estimated_images' is missing. Estimate how many images you need.")

    if not _as_text(canvas.get("owner")):
        warnings.append("'owner' is missing. Name the person accountable for the project.")
    if not _as_text(canvas.get("timeline")):
        warnings.append("'timeline' is missing. A SMART objective is time-bound.")
    if not canvas.get("stakeholders"):
        warnings.append("'stakeholders' is missing. Say who uses the output.")

    return CanvasValidation(ok=not errors, errors=errors, warnings=warnings)


def smart_checklist(canvas: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the SMART checklist for a canvas.

    Args:
        canvas: Parsed canvas mapping.

    Returns:
        One dictionary per letter with ``letter``, ``name``, ``ok`` and ``hint``.
    """
    metric_target = _metric_target(canvas.get("metric"))
    data = canvas.get("data") if isinstance(canvas.get("data"), dict) else {}
    estimated = 0
    try:
        estimated = int(data.get("estimated_images") or 0)
    except (TypeError, ValueError):
        estimated = 0

    specific = bool(_as_text(canvas.get("project"))) and bool(_as_text(canvas.get("output")))
    measurable = metric_target is not None and bool(
        _as_text((canvas.get("metric") or {}).get("name"))
    )
    achievable = estimated >= 100 and bool(_as_text(data.get("source")))
    relevant = bool(_as_text(canvas.get("decision"))) and bool(canvas.get("stakeholders"))
    time_bound = bool(_as_text(canvas.get("timeline")))

    return [
        {
            "letter": "S",
            "name": "Specific",
            "ok": specific,
            "hint": "Name the task, the images and the label the model returns.",
        },
        {
            "letter": "M",
            "name": "Measurable",
            "ok": measurable,
            "hint": "Add metric.name and a numeric metric.target such as 0.92.",
        },
        {
            "letter": "A",
            "name": "Achievable",
            "ok": achievable,
            "hint": "Show the data source and at least 100 planned images.",
        },
        {
            "letter": "R",
            "name": "Relevant",
            "ok": relevant,
            "hint": "Connect the decision to named stakeholders.",
        },
        {
            "letter": "T",
            "name": "Time-bound",
            "ok": time_bound,
            "hint": "Add a timeline such as 'pilot ready in 8 weeks'.",
        },
    ]


def _box_text(canvas: dict[str, Any], key: str) -> str:
    """Return the text for one canvas box, never empty."""
    task_type = _as_text(canvas.get("task_type")).lower()
    if key == "decision":
        value = _as_text(canvas.get("decision"))
    elif key == "task":
        value = f"{task_type or 'task'} - {_as_text(canvas.get('output'))}"
        if task_type in TASK_QUESTIONS:
            value = f"{TASK_QUESTIONS[task_type]}\n{_as_text(canvas.get('output'))}"
    elif key == "data":
        data = canvas.get("data") if isinstance(canvas.get("data"), dict) else {}
        source = _as_text(data.get("source")) or "not stated"
        count = data.get("estimated_images") or "?"
        value = f"Source: {source}\nPlanned images: {count}"
    elif key == "metric":
        metric = canvas.get("metric") if isinstance(canvas.get("metric"), dict) else {}
        name = _as_text(metric.get("name")) or "not chosen"
        target = metric.get("target")
        target_text = f"{target}" if target is not None else "not set"
        value = f"{name} >= {target_text}"
    elif key == "constraints":
        constraints = canvas.get("constraints")
        if isinstance(constraints, list) and constraints:
            value = "\n".join(f"- {_as_text(item)}" for item in constraints if _as_text(item))
        else:
            value = "not stated"
    else:
        value = ""
    return value or "to fill in"


def render_markdown(
    canvas: dict[str, Any],
    validation: CanvasValidation | None = None,
) -> str:
    """Render a canvas as a clean one-page markdown document.

    Args:
        canvas: Parsed canvas mapping.
        validation: Optional validation result; computed when omitted.

    Returns:
        Markdown text ending with a newline.
    """
    check = validation or validate_canvas(canvas)
    project = _as_text(canvas.get("project")) or "Untitled image project"
    task_type = _as_text(canvas.get("task_type")).lower() or "not chosen"
    metric = canvas.get("metric") if isinstance(canvas.get("metric"), dict) else {}
    data = canvas.get("data") if isinstance(canvas.get("data"), dict) else {}
    classes = canvas.get("classes") or []
    stakeholders = canvas.get("stakeholders") or []
    if not isinstance(stakeholders, list):
        stakeholders = [stakeholders]
    constraints = canvas.get("constraints") or []

    lines = [
        f"# Problem canvas - {project}",
        "",
        f"**Task type:** {task_type}  ",
        f"**Owner:** {_as_text(canvas.get('owner')) or 'to fill in'}  ",
        f"**Timeline:** {_as_text(canvas.get('timeline')) or 'to fill in'}",
        "",
        "## 1. Decision",
        "",
        _as_text(canvas.get("decision")) or "To fill in: which decision does the model support?",
        "",
        "## 2. Task and output",
        "",
        f"- Question: {TASK_QUESTIONS.get(task_type, 'to fill in')}",
        f"- Output: {_as_text(canvas.get('output')) or 'to fill in'}",
        f"- Standard output for this task type: {TASK_OUTPUTS.get(task_type, 'to fill in')}",
    ]
    if classes:
        lines.append(f"- Classes: {', '.join(str(item) for item in classes)}")
    lines += [
        "",
        "## 3. Data",
        "",
        f"- Source: {_as_text(data.get('source')) or 'to fill in'}",
        f"- Estimated images: {data.get('estimated_images') or 'to fill in'}",
        f"- Annotation: {_as_text(data.get('annotation')) or 'class label per image'}",
        "",
        "## 4. Success metric",
        "",
        f"- Metric: {_as_text(metric.get('name')) or 'to fill in'}",
        f"- Target: {metric.get('target') if metric.get('target') is not None else 'to fill in'}",
        f"- Baseline to beat: {_as_text(metric.get('baseline')) or 'to fill in'}",
        "",
        "## 5. Constraints",
        "",
    ]
    if isinstance(constraints, list) and any(_as_text(item) for item in constraints):
        lines.extend(f"- {_as_text(item)}" for item in constraints if _as_text(item))
    else:
        lines.append("- To fill in: speed, privacy, budget, explainability.")

    lines += [
        "",
        "## Stakeholders",
        "",
    ]
    if stakeholders:
        lines.extend(f"- {_as_text(item)}" for item in stakeholders if _as_text(item))
    else:
        lines.append("- To fill in.")

    lines += [
        "",
        "## SMART checklist",
        "",
        "| Letter | Criterion | Status | Hint |",
        "|---|---|---|---|",
    ]
    for item in smart_checklist(canvas):
        status = "yes" if item["ok"] else "no"
        lines.append(f"| {item['letter']} | {item['name']} | {status} | {item['hint']} |")

    lines += [
        "",
        "## Validation",
        "",
        f"**{check.summary()}**",
        "",
    ]
    if check.errors:
        lines.append("Errors:")
        lines.extend(f"- {message}" for message in check.errors)
        lines.append("")
    if check.warnings:
        lines.append("Warnings:")
        lines.extend(f"- {message}" for message in check.warnings)
        lines.append("")
    if not check.errors and not check.warnings:
        lines.append("No problems found. The canvas is ready for peer review.")
        lines.append("")
    return "\n".join(lines)


def render_png(
    canvas: dict[str, Any],
    path: str | Path,
    validation: CanvasValidation | None = None,
) -> Path:
    """Draw the five boxes as a PNG and save it.

    Args:
        canvas: Parsed canvas mapping.
        path: Destination image path.
        validation: Optional validation result; computed when omitted.

    Returns:
        The written path.
    """
    import matplotlib.pyplot as plt
    from labkit.plotting import PALETTE, save_figure, set_style
    from matplotlib.patches import FancyBboxPatch

    check = validation or validate_canvas(canvas)
    set_style()
    figure, axis = plt.subplots(figsize=(11, 7))
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 7)
    axis.axis("off")
    project = _as_text(canvas.get("project")) or "Untitled image project"

    boxes = [
        (0.2, 4.0, 3.7, 2.2, "1. Decision", _box_text(canvas, "decision")),
        (4.15, 4.0, 3.7, 2.2, "2. Task and output", _box_text(canvas, "task")),
        (8.1, 4.0, 3.7, 2.2, "3. Data", _box_text(canvas, "data")),
        (0.2, 1.2, 3.7, 2.2, "4. Metric", _box_text(canvas, "metric")),
        (4.15, 1.2, 3.7, 2.2, "5. Constraints", _box_text(canvas, "constraints")),
        (
            8.1,
            1.2,
            3.7,
            2.2,
            "Status",
            check.summary()
            + "\n\nSMART: "
            + " ".join(
                f"{item['letter']}{'+' if item['ok'] else '-'}" for item in smart_checklist(canvas)
            ),
        ),
    ]
    for x, y, width, height, title, body in boxes:
        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.03,rounding_size=0.12",
            linewidth=1.4,
            edgecolor=PALETTE[0],
            facecolor="#f7f9fc",
        )
        axis.add_patch(patch)
        axis.text(
            x + 0.15,
            y + height - 0.32,
            title,
            fontsize=11,
            fontweight="bold",
            color=PALETTE[0],
            va="top",
        )
        axis.text(
            x + 0.15,
            y + height - 0.72,
            textwrap.fill(body, width=42),
            fontsize=8.5,
            va="top",
            color="#222222",
        )
    axis.text(
        0.2,
        6.65,
        f"Problem canvas - {project}",
        fontsize=15,
        fontweight="bold",
        color=PALETTE[0],
        va="top",
    )
    axis.text(
        0.2,
        0.55,
        "Define the finish line before writing model code.",
        fontsize=9,
        style="italic",
        color="#555555",
    )
    destination = save_figure(figure, path)
    logger.info("Rendered canvas to %s", destination)
    return destination


def describe_canvas(canvas: dict[str, Any]) -> str:
    """Return a one-line description used by logs and the CLI.

    Args:
        canvas: Parsed canvas mapping.

    Returns:
        A short sentence with project, task type and target.
    """
    metric = canvas.get("metric") if isinstance(canvas.get("metric"), dict) else {}
    target = metric.get("target")
    return (
        f"{_as_text(canvas.get('project')) or 'Untitled'} "
        f"({_as_text(canvas.get('task_type')) or 'no task type'}, "
        f"target {target if target is not None else 'not set'})"
    )


__all__ = [
    "CanvasValidation",
    "TASK_QUESTIONS",
    "TASK_TYPES",
    "TASK_OUTPUTS",
    "describe_canvas",
    "load_canvas",
    "render_markdown",
    "render_png",
    "smart_checklist",
    "validate_canvas",
]
