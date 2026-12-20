from pathlib import Path

import numpy as np
import pytest

from rai.regularisation import (
    ensure_synthetic_dataset,
    fit_polynomial,
    make_polynomial_data,
    mean_squared_error,
    polynomial_curve_demo,
    run_ablation,
    run_variant,
)


def test_polynomial_demo_shows_underfit_good_and_overfit(tmp_path: Path) -> None:
    result = polynomial_curve_demo(tmp_path, seed=0)
    fits = {row["fit"]: row for row in result["fits"]}

    assert (tmp_path / "polynomial_curves.png").exists()
    assert (tmp_path / "polynomial_metrics.json").exists()
    assert set(fits) == {"underfit", "good", "overfit"}
    assert fits["underfit"]["train_mse"] > fits["good"]["train_mse"]
    assert fits["underfit"]["val_mse"] > fits["good"]["val_mse"]
    assert fits["overfit"]["train_mse"] <= fits["good"]["train_mse"] * 1.05
    assert fits["overfit"]["val_mse"] > fits["good"]["val_mse"] * 1.5


def test_polynomial_fit_matches_numpy() -> None:
    x, y, _ = make_polynomial_data(n=20, noise=0.0, seed=1)
    grid = [0.0, 0.5, 1.0]
    predictions, coefficients = fit_polynomial(x[:15], y[:15], grid, 3)
    assert len(predictions) == 3
    assert len(coefficients) == 4
    numpy_predictions = np.polyval(coefficients, grid)
    assert np.allclose(predictions, numpy_predictions)
    assert mean_squared_error(np.asarray(grid), np.asarray(grid)) == 0.0


def test_polynomial_requires_enough_points() -> None:
    with pytest.raises(ValueError):
        make_polynomial_data(n=3)


def test_cnn_variant_trains_one_epoch(tmp_path: Path) -> None:
    data_root = ensure_synthetic_dataset(tmp_path / "data", per_class=6, size=32, seed=3)
    result = run_variant(
        data_root,
        "baseline",
        epochs=1,
        image_size=32,
        batch_size=4,
        seed=1,
        device="cpu",
    )
    assert result["variant"] == "baseline"
    assert len(result["history"]) == 1
    assert 0.0 <= result["train_accuracy"] <= 1.0
    assert 0.0 <= result["val_accuracy"] <= 1.0
    assert result["classes"] == ["cat", "dog"]


def test_ablation_writes_gap_table(tmp_path: Path) -> None:
    data_root = ensure_synthetic_dataset(tmp_path / "data", per_class=6, size=32, seed=4)
    result = run_ablation(
        data_root,
        tmp_path / "out",
        variants=("baseline", "weight_decay"),
        epochs=1,
        image_size=32,
        batch_size=4,
        seed=1,
        device="cpu",
    )
    table = Path(result["paths"]["table"])
    assert table.exists()
    assert len(table.read_text(encoding="utf-8").strip().splitlines()) == 3
    assert Path(result["paths"]["curves"]).exists()
    assert Path(result["paths"]["run_summary"]).exists()
    assert {row["variant"] for row in result["results"]} == {"baseline", "weight_decay"}
