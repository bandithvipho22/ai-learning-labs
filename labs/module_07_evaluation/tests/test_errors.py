"""Error gallery, tag sheet and pattern tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from evaltk.errors import (
    TAG_COLUMNS,
    TAG_OPTIONS,
    confident_mistakes,
    error_patterns,
    set_tag,
    summarise_tags,
    tag_summary_chart,
    write_error_tags,
)
from evaltk.plots import plot_error_gallery


def test_confident_mistakes_are_sorted_and_wrong(synthetic_predictions) -> None:
    mistakes = confident_mistakes(synthetic_predictions, k=10)
    assert len(mistakes) == 10
    assert (mistakes["true"] != mistakes["predicted"]).all()
    assert mistakes["confidence"].is_monotonic_decreasing
    assert mistakes["rank"].tolist() == list(range(1, 11))
    assert (mistakes["true_probability"] <= mistakes["confidence"]).all()


def test_write_tags_produces_review_sheet(tmp_path: Path, synthetic_predictions) -> None:
    path = write_error_tags(synthetic_predictions, tmp_path / "tags.csv", top_k=6)
    table = pd.read_csv(path)
    assert list(table.columns) == TAG_COLUMNS
    assert len(table) == 6
    assert set(table["tag"]) <= set(TAG_OPTIONS)
    assert table["notes"].isna().all()


def test_human_tag_is_preserved_on_rerun(tmp_path: Path, synthetic_predictions) -> None:
    path = write_error_tags(synthetic_predictions, tmp_path / "tags.csv", top_k=6)
    set_tag(path, rank=1, tag="label error", notes="looks like a dog")
    write_error_tags(synthetic_predictions, path, top_k=6, overwrite=False)
    table = pd.read_csv(path)
    row = table.loc[table["rank"] == 1].iloc[0]
    assert row["tag"] == "label error"
    assert row["notes"] == "looks like a dog"


def test_changed_predictions_replace_stale_sheet(
    tmp_path: Path, synthetic_predictions, weaker_predictions
) -> None:
    path = write_error_tags(synthetic_predictions, tmp_path / "tags.csv", top_k=10)
    original_files = set(pd.read_csv(path)["file"])
    write_error_tags(weaker_predictions, path, top_k=10, overwrite=False)
    new_files = set(pd.read_csv(path)["file"])
    assert new_files != original_files


def test_summarise_tags_keeps_vocabulary(tmp_path: Path, synthetic_predictions) -> None:
    path = write_error_tags(synthetic_predictions, tmp_path / "tags.csv", top_k=8)
    summary = summarise_tags(path)
    assert list(summary["tag"]) == list(TAG_OPTIONS)
    assert int(summary["count"].sum()) == 8
    assert summary["share"].sum() == pytest.approx(1.0)


def test_tag_summary_chart(tmp_path: Path, synthetic_predictions) -> None:
    path = write_error_tags(synthetic_predictions, tmp_path / "tags.csv", top_k=8)
    figure = tag_summary_chart(path, tmp_path / "figures" / "tags.png")
    assert figure.is_file()
    assert figure.stat().st_size > 1000


def test_error_gallery_handles_missing_images(tmp_path: Path, synthetic_predictions) -> None:
    mistakes = confident_mistakes(synthetic_predictions, k=7)
    figure = plot_error_gallery(mistakes, tmp_path / "gallery.png", columns=3)
    assert figure.is_file()
    assert figure.stat().st_size > 1000


def test_error_patterns_have_actions(synthetic_predictions) -> None:
    patterns = error_patterns(synthetic_predictions, limit=3)
    assert len(patterns) == 3
    for pattern in patterns:
        assert pattern["observation"]
        assert pattern["action"]
        assert "..." not in pattern["observation"]


def test_invalid_tag_rejected(tmp_path: Path, synthetic_predictions) -> None:
    path = write_error_tags(synthetic_predictions, tmp_path / "tags.csv", top_k=3)
    with pytest.raises(ValueError):
        set_tag(path, rank=1, tag="banana")
    with pytest.raises(ValueError):
        set_tag(path, rank=999, tag="other")
