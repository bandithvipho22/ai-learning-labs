"""Agreement tests with hand-checked kappa values."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from blueprint.agreement import (
    agreement_report,
    cohen_kappa,
    compare_annotators,
    compare_files,
    interpret_kappa,
    percent_agreement,
    plot_confusion,
)

DATA = Path(__file__).resolve().parents[1] / "labs" / "lab_3_2_data_strategy" / "data"


def test_percent_agreement_hand_value() -> None:
    """Three matches out of four is 0.75."""
    assert percent_agreement(["a", "a", "a", "b"], ["a", "a", "b", "b"]) == 0.75


def test_kappa_hand_value() -> None:
    """Observed 0.75, expected 0.5, so kappa is 0.5."""
    # A: 3 x a, 1 x b. B: 2 x a, 2 x b.
    # pe = (3/4)(2/4) + (1/4)(2/4) = 0.375 + 0.125 = 0.5
    assert cohen_kappa(["a", "a", "a", "b"], ["a", "a", "b", "b"]) == pytest.approx(0.5)


def test_kappa_perfect_agreement() -> None:
    """Identical lists give kappa 1."""
    assert cohen_kappa(["cat", "dog", "cat"], ["cat", "dog", "cat"]) == pytest.approx(1.0)


def test_kappa_worse_than_chance() -> None:
    """Complete disagreement on a balanced binary task gives kappa -1."""
    assert cohen_kappa(["a", "b"], ["b", "a"]) == pytest.approx(-1.0)


def test_kappa_constant_labels() -> None:
    """One label everywhere is perfect agreement, not a division by zero."""
    assert cohen_kappa(["a", "a", "a"], ["a", "a", "a"]) == pytest.approx(1.0)


def test_kappa_and_percent_agree_on_matches() -> None:
    """Kappa is never above raw agreement for a symmetric matrix."""
    left = ["a", "b", "c", "a", "b", "c"]
    right = ["a", "b", "c", "a", "c", "b"]
    assert percent_agreement(left, right) == pytest.approx(4 / 6)
    assert cohen_kappa(left, right) < percent_agreement(left, right)


def test_length_mismatch_raises() -> None:
    """Silent truncation would hide a data bug."""
    with pytest.raises(ValueError):
        percent_agreement(["a"], [])
    with pytest.raises(ValueError):
        cohen_kappa(["a"], ["a", "b"])


def test_sample_files_give_known_result() -> None:
    """The committed sample is 40 images, 82.5 percent agreement, kappa 0.767."""
    result = compare_files(DATA / "annotator_a.csv", DATA / "annotator_b.csv")
    assert result.n_items == 40
    assert result.percent_agreement == pytest.approx(0.825)
    assert result.kappa == pytest.approx(0.7667, abs=1e-4)
    assert result.interpretation == "substantial"
    assert result.matrix.shape == (4, 4)
    assert int(result.matrix.to_numpy().trace()) == 33


def test_alignment_is_by_image_name_not_row_order() -> None:
    """Annotator files may list images in different orders."""
    first = pd.DataFrame({"image": ["x", "y"], "label": ["cat", "dog"]})
    second = pd.DataFrame({"image": ["y", "x"], "label": ["dog", "cat"]})
    result = compare_annotators(first, second)
    assert result.percent_agreement == 1.0


def test_different_image_sets_raise() -> None:
    """Comparing two different samples is meaningless."""
    first = pd.DataFrame({"image": ["x", "y"], "label": ["cat", "dog"]})
    second = pd.DataFrame({"image": ["x", "z"], "label": ["cat", "dog"]})
    with pytest.raises(ValueError, match="different images"):
        compare_annotators(first, second)


def test_duplicate_image_in_one_file_raises() -> None:
    """One row per image keeps the arithmetic honest."""
    duplicated = pd.DataFrame({"image": ["x", "x"], "label": ["cat", "dog"]})
    other = pd.DataFrame({"image": ["x"], "label": ["cat"]})
    with pytest.raises(ValueError, match="twice"):
        compare_annotators(duplicated, other)


def test_interpretation_bands() -> None:
    """The Landis and Koch bands are boundaries, not vague adjectives."""
    assert interpret_kappa(-0.2)[0] == "worse than chance"
    assert interpret_kappa(0.1)[0] == "slight"
    assert interpret_kappa(0.3)[0] == "fair"
    assert interpret_kappa(0.5)[0] == "moderate"
    assert interpret_kappa(0.7)[0] == "substantial"
    assert interpret_kappa(0.95)[0] == "almost perfect"


def test_report_and_plot(tmp_path: Path) -> None:
    """The CLI artefacts are created and contain the headline number."""
    result = compare_files(DATA / "annotator_a.csv", DATA / "annotator_b.csv")
    report = agreement_report(result)
    assert "0.767" in report
    path = plot_confusion(result, tmp_path / "confusion.png")
    assert path.exists()
    assert path.stat().st_size > 5_000


def test_result_dict_round_trip() -> None:
    """The as_dict payload is JSON-friendly and keeps the matrix."""
    result = compare_files(DATA / "annotator_a.csv", DATA / "annotator_b.csv")
    payload = result.as_dict()
    assert payload["n_items"] == 40
    assert payload["labels"] == sorted(result.matrix.columns)
    assert sum(sum(row) for row in payload["matrix"]) == 40
