"""Tests for refactored Module 2 workflows: baselines, three_ways, components, architectures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from dlfund import (
    ArchitectureCompareConfig,
    NetworkLabConfig,
    ThreeWaysConfig,
    classical_accuracies,
    colour_histograms,
    compare_numpy_and_torch,
    hog_like,
    nearest_centroid_accuracy,
    run_architecture_comparison,
    run_network_demo,
    run_neuron_demo,
    run_three_ways,
)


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


def test_three_ways_smoke_creates_standard_experiment_artifacts(tmp_path: Path) -> None:
    cfg = ThreeWaysConfig(
        smoke=True,
        per_class=10,
        epochs=1,
        device="cpu",
        data_root=str(tmp_path / "data"),
        save_checkpoint=True,
    )
    res = run_three_ways(cfg, out_dir=tmp_path / "run", console=False)
    assert res.run_dir == tmp_path / "run"
    for expected in ("config.json", "metrics.json", "training.log", "findings.md", "model.pth"):
        assert (res.run_dir / expected).is_file(), expected
    for fig in ("comparison.png", "ai_ml_dl.png", "training_loss.png", "sample_images.png"):
        assert (res.run_dir / "figures" / fig).is_file(), fig
    metrics = json.loads((res.run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["precision"] == "fp32"
    assert metrics["device"] == "cpu"


def test_components_demos_run_offline(tmp_path: Path) -> None:
    pos, neg, fig = run_neuron_demo(out_dir=tmp_path / "neuron")
    assert pos.weighted_sum == pytest.approx(1.02)
    assert neg.output == 0.0
    assert fig.is_file()

    parity = compare_numpy_and_torch()
    assert parity.agrees

    net_cfg = NetworkLabConfig(
        smoke=True,
        per_class=10,
        epochs=1,
        device="cpu",
        data_root=str(tmp_path / "data"),
    )
    net_res = run_network_demo(net_cfg, out_dir=tmp_path / "network", console=False)
    assert net_res.total_parameters == 820_229
    assert net_res.checkpoint_path is not None and net_res.checkpoint_path.is_file()
    assert (net_res.run_dir / "metrics.json").is_file()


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


def test_reproducibility_across_runs(tmp_path: Path) -> None:
    cfg = ThreeWaysConfig(
        smoke=True,
        per_class=15,
        epochs=2,
        seed=99,
        device="cpu",
        data_root=str(tmp_path / "data"),
        save_checkpoint=False,
    )
    first = run_three_ways(cfg, out_dir=tmp_path / "r1", console=False)
    second = run_three_ways(cfg, out_dir=tmp_path / "r2", console=False)
    assert first.mlp_result.history == second.mlp_result.history
    assert first.rule_accuracy == second.rule_accuracy
    assert first.classical == second.classical


def test_stage1_diagnostics_and_yaml_loading(tmp_path: Path) -> None:
    from dlfund import (
        MODEL_NAMES,
        build_model,
        load_three_ways_config,
        per_class_accuracy,
        trace_shapes,
    )
    from dlfund.viz import plot_activation_functions, plot_per_class_accuracy

    cfg = load_three_ways_config(epochs=2, smoke=True)
    assert cfg.epochs == 2 and cfg.smoke is True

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
