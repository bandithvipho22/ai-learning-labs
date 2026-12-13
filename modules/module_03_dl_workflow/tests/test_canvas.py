"""Canvas validation and rendering tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from blueprint.canvas import (
    load_canvas,
    render_markdown,
    render_png,
    smart_checklist,
    validate_canvas,
)

MODULE_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = MODULE_ROOT / "configs"


def valid_canvas() -> dict:
    """Return a minimal canvas that must pass validation."""
    return {
        "project": "Pilot",
        "owner": "A learner",
        "decision": "Route each image to one of two queues.",
        "task_type": "classification",
        "output": "One of two labels with a confidence.",
        "classes": ["cat", "dog"],
        "metric": {"name": "accuracy", "target": 0.9, "baseline": "0.5"},
        "data": {
            "source": "phone camera",
            "estimated_images": 500,
            "annotation": "one label per image",
        },
        "constraints": ["Latency under one second.", "No data leaves the laptop."],
        "stakeholders": ["the pilot team"],
        "timeline": "pilot in 6 weeks",
    }


def test_filled_examples_pass() -> None:
    """The two worked examples pass and the template fails."""
    invoice = load_canvas(CONFIGS / "canvas_invoice.yaml")
    container = load_canvas(CONFIGS / "canvas_container.yaml")
    template = load_canvas(CONFIGS / "canvas_template.yaml")

    invoice_check = validate_canvas(invoice)
    container_check = validate_canvas(container)
    template_check = validate_canvas(template)

    assert invoice_check.ok, invoice_check.errors
    assert container_check.ok, container_check.errors
    assert not template_check.ok
    assert template_check.errors
    assert any("task_type" in message for message in template_check.errors)
    assert any("metric" in message for message in template_check.errors)


def test_invalid_task_type_is_rejected() -> None:
    """Only the three handbook task types are allowed."""
    canvas = valid_canvas()
    canvas["task_type"] = "ranking"
    check = validate_canvas(canvas)
    assert not check.ok
    assert any("task_type" in message for message in check.errors)


def test_metric_target_must_be_numeric_and_on_unit_scale() -> None:
    """A target of 92 percent must be written as 0.92, not 92."""
    canvas = valid_canvas()
    canvas["metric"] = {"name": "accuracy", "target": 92}
    check = validate_canvas(canvas)
    assert not check.ok
    assert any("metric" in message for message in check.errors)

    canvas["metric"] = {"name": "", "target": None}
    assert not validate_canvas(canvas).ok


def test_classification_needs_two_classes() -> None:
    """A one-class classification canvas is a contradiction."""
    canvas = valid_canvas()
    canvas["classes"] = ["cat"]
    check = validate_canvas(canvas)
    assert not check.ok
    assert any("classes" in message for message in check.errors)


def test_detection_needs_annotation_description() -> None:
    """Detection and segmentation must say what the annotation looks like."""
    canvas = valid_canvas()
    canvas["task_type"] = "detection"
    canvas["data"] = {"source": "cameras", "estimated_images": 1000}
    check = validate_canvas(canvas)
    assert not check.ok
    assert any("annotation" in message for message in check.errors)

    canvas["data"]["annotation"] = "boxes around every object"
    assert validate_canvas(canvas).ok


def test_constraints_must_be_present_and_non_trivial() -> None:
    """One constraint is not a definition of the limits."""
    canvas = valid_canvas()
    canvas["constraints"] = ["Be fast."]
    assert not validate_canvas(canvas).ok
    canvas["constraints"] = []
    assert not validate_canvas(canvas).ok


def test_warnings_for_missing_owner_and_timeline() -> None:
    """Warnings do not block, but they point at weak planning."""
    canvas = valid_canvas()
    canvas.pop("owner")
    canvas.pop("timeline")
    canvas.pop("stakeholders")
    check = validate_canvas(canvas)
    assert check.ok
    assert len(check.warnings) >= 3


def test_smart_checklist_all_true_for_invoice() -> None:
    """The filled invoice canvas is SMART on every letter."""
    checklist = smart_checklist(load_canvas(CONFIGS / "canvas_invoice.yaml"))
    assert [item["letter"] for item in checklist] == ["S", "M", "A", "R", "T"]
    assert all(item["ok"] for item in checklist)


def test_smart_checklist_flags_vague_template() -> None:
    """The empty template fails most SMART letters."""
    checklist = smart_checklist(load_canvas(CONFIGS / "canvas_template.yaml"))
    assert sum(1 for item in checklist if item["ok"]) <= 1


def test_markdown_has_every_section() -> None:
    """The rendered page is a complete one-pager."""
    canvas = load_canvas(CONFIGS / "canvas_invoice.yaml")
    text = render_markdown(canvas)
    for heading in (
        "# Problem canvas",
        "## 1. Decision",
        "## 2. Task and output",
        "## 3. Data",
        "## 4. Success metric",
        "## 5. Constraints",
        "## SMART checklist",
        "## Validation",
    ):
        assert heading in text
    assert "macro_recall" in text
    assert "PASS" in text


def test_markdown_tolerates_empty_template() -> None:
    """Rendering an incomplete canvas must not crash; it shows to-fill-in text."""
    text = render_markdown(load_canvas(CONFIGS / "canvas_template.yaml"))
    assert "to fill in" in text
    assert "FAIL" in text


def test_png_is_written(tmp_path: Path) -> None:
    """The PNG renderer writes a non-trivial image."""
    canvas = load_canvas(CONFIGS / "canvas_container.yaml")
    path = render_png(canvas, tmp_path / "canvas.png")
    assert path.exists()
    assert path.stat().st_size > 10_000
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_load_canvas_rejects_non_mapping(tmp_path: Path) -> None:
    """A YAML list is not a canvas."""
    path = tmp_path / "bad.yaml"
    path.write_text("- one\n- two\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_canvas(path)


def test_missing_canvas_file_raises(tmp_path: Path) -> None:
    """A clear error beats a stack trace for beginners."""
    with pytest.raises(FileNotFoundError):
        load_canvas(tmp_path / "nope.yaml")
