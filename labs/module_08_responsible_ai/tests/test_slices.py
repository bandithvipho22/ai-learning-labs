from pathlib import Path

import pandas as pd
import pytest

from rai.slices import (
    compute_slice_metrics,
    merge_predictions_with_metadata,
    plot_slice_accuracy,
    render_slice_table,
    simulate_metadata,
    wilson_interval,
)


def test_wilson_interval_is_bounded_and_sensible() -> None:
    low, high = wilson_interval(5, 10)
    assert 0.20 < low < 0.30
    assert 0.70 < high < 0.80
    assert wilson_interval(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_slice_metrics_show_counts_and_gap_flag() -> None:
    # Camera A: 9/10 correct. Camera B: 5/10 correct. Gap 0.4 -> flagged.
    y_true = ["cat"] * 20
    y_pred = ["cat"] * 9 + ["dog"] + ["cat"] * 5 + ["dog"] * 5
    metadata = pd.DataFrame(
        {
            "image_id": [f"img_{index}" for index in range(20)],
            "camera": ["phone"] * 10 + ["webcam"] * 10,
            "lighting": ["bright"] * 20,
        }
    )
    result = compute_slice_metrics(y_true, y_pred, metadata, gap_threshold=0.10)
    phone = next(row for row in result["slices"]["camera"] if row["slice"] == "phone")
    webcam = next(row for row in result["slices"]["camera"] if row["slice"] == "webcam")

    assert phone["count"] == 10
    assert phone["accuracy"] == pytest.approx(0.9)
    assert webcam["accuracy"] == pytest.approx(0.5)
    assert result["gaps"]["camera"] == pytest.approx(0.4)
    assert result["flagged"]["camera"] is True
    assert result["overall"]["accuracy"] == pytest.approx(0.7)
    assert result["slices"]["lighting"][0]["count"] == 20
    assert "phone" in render_slice_table(result)


def test_slice_threshold_can_suppress_flag() -> None:
    y_true = [1] * 10
    y_pred = [1] * 9 + [0]
    metadata = pd.DataFrame({"camera": ["a"] * 5 + ["b"] * 5})
    result = compute_slice_metrics(y_true, y_pred, metadata, gap_threshold=0.5)
    assert result["flagged"]["camera"] is False


def test_merge_and_plot(tmp_path: Path) -> None:
    predictions = pd.DataFrame(
        {
            "image_id": ["a", "b", "c"],
            "y_true": ["cat", "cat", "dog"],
            "y_pred": ["cat", "dog", "dog"],
        }
    )
    metadata = pd.DataFrame(
        {
            "image_id": ["a", "b", "c"],
            "camera": ["phone", "phone", "webcam"],
            "lighting": ["dim"] * 3,
        }
    )
    merged = merge_predictions_with_metadata(predictions, metadata)
    assert len(merged) == 3
    result = compute_slice_metrics(merged["y_true"], merged["y_pred"], merged)
    path = plot_slice_accuracy(result, tmp_path / "slices.png")
    assert path.exists()
    assert path.stat().st_size > 0


def test_simulate_metadata_shapes() -> None:
    frame = simulate_metadata(12, seed=1)
    assert len(frame) == 12
    assert set(frame.columns) == {"image_id", "camera", "lighting"}
    assert frame["image_id"].is_unique
    with pytest.raises(ValueError):
        simulate_metadata(0)
    with pytest.raises(ValueError):
        compute_slice_metrics([], [], pd.DataFrame())
