"""Tests for data loading, one training step and the CUDA memory budget."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from dlfund.data import batch_arrays, make_arrays, make_loaders
from dlfund.models import build_model
from dlfund.train import evaluate, train_model
from labkit import peak_memory_gb
from torch import nn


def test_make_arrays_smoke_is_offline_and_balanced(tmp_path: Path) -> None:
    data = make_arrays(data_root=tmp_path, smoke=True, per_class=6, image_size=32, seed=2)
    assert data.source == "synthetic"
    assert data.num_classes == 5
    assert data.x_train.shape[1:] == (32, 32, 3)
    assert data.x_train.dtype.name == "uint8"
    assert len(data.x_train) == len(data.y_train)
    assert len(data.x_val) == len(data.y_val)
    assert set(data.y_train.tolist()) == set(range(5))


def test_make_arrays_rejects_tiny_per_class(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        make_arrays(data_root=tmp_path, smoke=True, per_class=2)


def test_loaders_scale_pixels_and_yield_nchw(tmp_path: Path) -> None:
    data = make_arrays(data_root=tmp_path, smoke=True, per_class=6, image_size=32)
    train_loader, val_loader = make_loaders(data, batch_size=8, seed=5)
    images, labels = next(iter(train_loader))
    assert images.shape[1:] == (3, 32, 32)
    assert images.dtype == torch.float32
    assert 0.0 <= float(images.min()) <= float(images.max()) <= 1.0
    assert labels.dtype == torch.int64
    assert len(val_loader.dataset) == len(data.y_val)


def test_batch_arrays_shape(tmp_path: Path) -> None:
    data = make_arrays(data_root=tmp_path, smoke=True, per_class=6)
    images, labels = batch_arrays(data, batch_size=5)
    assert images.shape == (5, 3, 32, 32)
    assert labels.shape == (5,)


def test_one_optimiser_step_reduces_or_keeps_loss_finite() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 5))
    images = torch.rand(16, 3, 8, 8)
    labels = torch.randint(0, 5, (16,))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    before = float(criterion(model(images), labels).detach())
    optimizer.zero_grad()
    criterion(model(images), labels).backward()
    optimizer.step()
    after = float(criterion(model(images), labels).detach())
    assert torch.isfinite(torch.tensor(after))
    assert after < before + 1e-3


def test_train_model_reports_finite_history(tmp_path: Path) -> None:
    data = make_arrays(data_root=tmp_path, smoke=True, per_class=6, seed=4)
    train_loader, val_loader = make_loaders(data, batch_size=8, seed=4)
    model = build_model("mlp", num_classes=5, image_size=32)
    result = train_model(model, train_loader, val_loader, epochs=1, learning_rate=1e-3, seed=4)
    assert len(result.history) == 1
    assert 0.0 <= result.val_accuracy <= 1.0
    assert result.seconds > 0
    assert result.device in {"cpu", "cuda", "mps"}
    assert result.peak_memory_gb is None or result.peak_memory_gb >= 0


def test_evaluate_returns_loss_and_accuracy(tmp_path: Path) -> None:
    data = make_arrays(data_root=tmp_path, smoke=True, per_class=6)
    _, val_loader = make_loaders(data, batch_size=8)
    model = build_model("cnn", num_classes=5)
    loss, accuracy = evaluate(model, val_loader, device="cpu")
    assert loss >= 0
    assert 0.0 <= accuracy <= 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_peak_memory_within_budget(tmp_path: Path) -> None:
    data = make_arrays(data_root=tmp_path, smoke=True, per_class=10, seed=9)
    train_loader, val_loader = make_loaders(data, batch_size=16, seed=9)
    model = build_model("cnn", num_classes=5)
    train_model(model, train_loader, val_loader, epochs=1, device="cuda", seed=9)
    peak = peak_memory_gb()
    assert peak is not None
    assert peak <= 6.5
