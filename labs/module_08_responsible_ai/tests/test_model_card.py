from pathlib import Path

import pytest
import yaml

from rai.model_card import (
    REQUIRED_SECTIONS,
    checklist_markdown,
    render_model_card,
    simulate_review_policy,
    validate_model_card,
    write_model_card,
)

MODULE_ROOT = Path(__file__).resolve().parents[1]


def _card() -> dict:
    return yaml.safe_load((MODULE_ROOT / "configs" / "model_card.yaml").read_text(encoding="utf-8"))


def test_model_card_has_all_required_sections() -> None:
    markdown = render_model_card(_card(), generated_at="2026-01-01T00:00:00Z")
    assert "# Model Card:" in markdown
    for key in REQUIRED_SECTIONS:
        assert key in _card()
    for heading in (
        "## Purpose",
        "## Out of scope",
        "## Data",
        "## Performance",
        "## Limitations",
        "## Human oversight",
        "## Maintenance",
        "## Version",
    ):
        assert heading in markdown
    assert "0.1.0" in markdown


def test_incomplete_card_is_rejected() -> None:
    card = _card()
    del card["limitations"]
    with pytest.raises(ValueError, match="missing section: limitations"):
        validate_model_card(card)
    card = _card()
    card["purpose"] = ""
    with pytest.raises(ValueError, match="empty section: purpose"):
        validate_model_card(card)


def test_write_model_card(tmp_path: Path) -> None:
    path = write_model_card(MODULE_ROOT / "configs" / "model_card.yaml", tmp_path / "MODEL_CARD.md")
    assert path.exists()
    assert "## Human oversight" in path.read_text(encoding="utf-8")


def test_review_policy_trades_workload_for_accuracy() -> None:
    confidences = [0.95, 0.85, 0.75, 0.55, 0.45, 0.25]
    correct = [True, True, True, True, False, False]
    rows = simulate_review_policy(confidences, correct, [0.5, 0.7, 0.9])
    assert [row["threshold"] for row in rows] == [0.5, 0.7, 0.9]
    assert rows[0]["review_share"] == pytest.approx(2 / 6, abs=1e-3)
    assert rows[0]["auto_accuracy"] == pytest.approx(1.0)
    assert rows[1]["review_share"] == pytest.approx(3 / 6, abs=1e-3)
    assert rows[0]["overall_accuracy_after_review"] == pytest.approx(1.0)
    shares = [row["review_share"] for row in rows]
    assert shares == sorted(shares)


def test_review_policy_validates_inputs() -> None:
    with pytest.raises(ValueError):
        simulate_review_policy([], [])
    with pytest.raises(ValueError):
        simulate_review_policy([1.2], [True])
    with pytest.raises(ValueError):
        simulate_review_policy([0.5], [True, False])


def test_checklist_renders_statuses() -> None:
    checklist = yaml.safe_load(
        (MODULE_ROOT / "configs" / "checklist.yaml").read_text(encoding="utf-8")
    )
    markdown = checklist_markdown(checklist)
    assert "# Responsible-AI checklist" in markdown
    assert "[x] PASS" in markdown
    assert "[~] PARTIAL" in markdown
    assert "[ ] GAP" in markdown
    with pytest.raises(ValueError):
        checklist_markdown({"project": "x"})
