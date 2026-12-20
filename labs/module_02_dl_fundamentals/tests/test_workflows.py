"""Tests for Module 2 workflows: baselines, NumPy/PyTorch parity, and architecture comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from dlfund import (
    MODEL_NAMES,
    ArchitectureCompareConfig,
    build_model,
    classical_accuracies,
    colour_histograms,
    compare_numpy_and_torch,
    hog_like,
    nearest_centroid_accuracy,
    per_class_accuracy,
    run_architecture_comparison,
    trace_shapes,
)
from dlfund.viz import plot_activation_functions, plot_per_class_accuracy


def test_baselines_shapes_and_ranges() -> None:
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(20, 32, 32, 3), dtype=np.uint8)
    labels = np.repeat(np.arange(5), 4)

    hist = colour_histograms(images, bins=4)
    assert hist.shape == (20, 12)
    assert np.allclose(hist.sum(axis=1), 1.0)

    acc = nearest_centroid_accuracy(hist, labels, hist, labels)
    assert 0.0 <= acc <= 1.0

    hog = hog_like(images, cells=4, bins=8)
    assert hog.shape == (20, 4 * 4 * 8 + 3)

    classical = classical_accuracies(hog, labels, hog, labels)
    assert set(classical) == {"logistic_regression", "svm"}
    assert all(0.0 <= v <= 1.0 for v in classical.values())


def test_baselines_validate_shapes() -> None:
    bad = np.zeros((4, 32, 32), dtype=np.uint8)
    with pytest.raises(ValueError):
        colour_histograms(bad)
    with pytest.raises(ValueError):
        hog_like(bad)


def test_numpy_and_torch_parity_and_plots(tmp_path: Path) -> None:
    parity = compare_numpy_and_torch()
    assert parity.agrees

    y_true = np.array([0, 0, 1, 1, 2])
    y_pred = np.array([0, 1, 1, 1, 0])
    scores = per_class_accuracy(y_true, y_pred, num_classes=3)
    assert scores == pytest.approx([0.5, 1.0, 0.0])

    fig_pc = plot_per_class_accuracy({"Rule": scores}, ["a", "b", "c"], path=tmp_path / "pc.png")
    assert fig_pc.is_file()

    fig_act = plot_activation_functions(path=tmp_path / "act_deriv.png", derivatives=True)
    assert fig_act.is_file()

    for name in MODEL_NAMES:
        rows = trace_shapes(build_model(name, num_classes=5, image_size=32))
        assert rows[0]["output_shape"] == (1, 3, 32, 32)
        assert rows[-1]["output_shape"] == (1, 5)


def test_architecture_comparison_smoke_writes_artifacts(tmp_path: Path) -> None:
    cfg = ArchitectureCompareConfig(
        smoke=True,
        per_class=10,
        epochs=1,
        models=("mlp", "cnn"),
        device="cpu",
        data_root=str(tmp_path / "data"),
        save_checkpoint=True,
    )
    res = run_architecture_comparison(cfg, out_dir=tmp_path / "arch_cpu", console=False)
    for name in ("comparison.csv", "comparison.json", "when-to-use-what.md", "model.pth"):
        assert (res.run_dir / name).is_file(), name
    assert res.accuracy_chart.is_file()
    assert res.tradeoffs_chart.is_file()
    assert res.best_checkpoint_path is not None and res.best_checkpoint_path.is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_architecture_comparison_runs_on_cuda_with_auto_precision(tmp_path: Path) -> None:
    cfg = ArchitectureCompareConfig(
        smoke=True,
        per_class=12,
        epochs=1,
        models=("mlp", "cnn"),
        device="cuda",
        precision="auto",
        data_root=str(tmp_path / "data"),
        save_checkpoint=True,
    )
    res = run_architecture_comparison(cfg, out_dir=tmp_path / "arch_cuda", console=False)
    expected_prec = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    for arch in ("mlp", "cnn"):
        assert res.train_results[arch].device.startswith("cuda")
        assert res.train_results[arch].precision == expected_prec
    assert res.best_checkpoint_path is not None and res.best_checkpoint_path.is_file()
