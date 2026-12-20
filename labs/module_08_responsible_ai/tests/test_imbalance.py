from itertools import islice
from pathlib import Path

import numpy as np
import pytest

from rai.imbalance import (
    class_balance_ratio,
    class_weights_from_counts,
    make_imbalanced_imagefolder,
    make_weighted_sampler,
    oversample_indices,
    run_imbalance_experiment,
)


def test_weighted_sampler_balances_batches_statistically() -> None:
    targets = [0] * 95 + [1] * 5
    sampler = make_weighted_sampler(targets, seed=7)
    drawn = list(islice(iter(sampler), 4000))
    minority_share = sum(targets[index] == 1 for index in drawn) / len(drawn)
    assert 0.42 <= minority_share <= 0.58


def test_class_weights_are_inverse_frequency() -> None:
    weights = class_weights_from_counts([90, 10])
    values = weights.tolist()
    assert values[1] > values[0]
    assert values[0] == pytest.approx(100 / (2 * 90))
    assert values[1] == pytest.approx(100 / (2 * 10))


def test_oversampling_keeps_originals_and_balances_training_only() -> None:
    targets = [0] * 20 + [1] * 2
    indices = oversample_indices(targets, seed=3)
    assert set(range(len(targets))).issubset(indices)
    counts = np.bincount([targets[index] for index in indices], minlength=2)
    assert counts.tolist() == [20, 20]
    # The function only ever receives training targets; test targets are never touched.
    assert len(indices) == 40


def test_class_balance_ratio() -> None:
    assert class_balance_ratio([50, 50]) == 1.0
    assert class_balance_ratio([95, 5]) == pytest.approx(5 / 95)


def test_imbalanced_dataset_and_one_recipe(tmp_path: Path) -> None:
    created = make_imbalanced_imagefolder(
        tmp_path / "data",
        majority=40,
        minority=6,
        image_size=24,
        seed=5,
    )
    assert Path(created["meta_path"]).exists()
    assert created["counts"]["train"]["normal"] > created["counts"]["train"]["defect"]
    assert created["minority_fraction"] == pytest.approx(6 / 46, rel=0.02)

    experiment = run_imbalance_experiment(
        tmp_path / "data",
        tmp_path / "out",
        variants=("weighted_sampler",),
        epochs=1,
        image_size=24,
        batch_size=8,
        seed=5,
        majority=40,
        minority=6,
    )
    result = experiment["results"][0]
    assert set(result["per_class_recall"]) == {"normal", "defect"}
    assert len(result["confusion_matrix"]) == 2
    assert len(result["test_image_ids"]) == sum(created["counts"]["test"].values())
    assert Path(experiment["paths"]["predictions"]).exists()
    assert Path(experiment["paths"]["figure"]).exists()
    assert experiment["table"][0]["macro_f1"] >= 0.0


def test_unknown_variant_rejected(tmp_path: Path) -> None:
    created = make_imbalanced_imagefolder(tmp_path / "data", majority=10, minority=3, image_size=24)
    with pytest.raises(ValueError):
        run_imbalance_experiment(
            created["root"],
            tmp_path / "out",
            variants=("magic",),
            epochs=1,
            image_size=24,
        )
