"""Training-engine tests: loss decrease, checkpointing, OOM back-off, summary."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import torch
from cnnlab import engine
from cnnlab.config import load_config, smoke_override
from cnnlab.models import SmallCNN
from cnnlab.train import run_training
from torch.utils.data import DataLoader, TensorDataset

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _fixed_batch(batch_size: int = 8) -> tuple[TensorDataset, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    images = torch.randn(batch_size, 3, 32, 32, generator=generator)
    labels = torch.arange(batch_size) % 3
    return TensorDataset(images, labels), images, labels


def test_loss_decreases_over_a_few_steps() -> None:
    torch.manual_seed(0)
    dataset, images, labels = _fixed_batch(9)
    loader = DataLoader(dataset, batch_size=9)
    model = SmallCNN(num_classes=3, image_size=32, dropout=0.0, base_channels=4, hidden=16)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    with torch.inference_mode():
        initial = float(criterion(model(images), labels).item())
    last = None
    for _ in range(30):
        last = engine.train_one_epoch(
            model,
            loader,
            criterion,
            optimizer,
            torch.device("cpu"),
            use_amp=False,
            max_steps=1,
        )
    with torch.inference_mode():
        final = float(criterion(model(images), labels).item())
    assert final < initial * 0.5
    assert last is not None and last.steps == 1
    assert 0.0 <= last.accuracy <= 1.0


def test_evaluate_returns_predictions() -> None:
    dataset, _, _ = _fixed_batch(6)
    loader = DataLoader(dataset, batch_size=3)
    model = SmallCNN(num_classes=3, image_size=32, base_channels=4, hidden=16)
    metrics, predictions, targets = engine.evaluate(
        model,
        loader,
        torch.nn.CrossEntropyLoss(),
        torch.device("cpu"),
        use_amp=False,
        return_predictions=True,
    )
    assert metrics.samples == 6
    assert predictions is not None and targets is not None
    assert predictions.shape == targets.shape == (6,)


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(3)
    model = SmallCNN(num_classes=3, image_size=32, base_channels=4, hidden=16)
    model.eval()
    image = torch.randn(1, 3, 32, 32)
    before = model(image).detach()
    path = engine.save_checkpoint(
        tmp_path / "checkpoint.pt",
        model,
        epoch=2,
        val_loss=0.5,
        val_accuracy=0.75,
        class_names=["a", "b", "c"],
        config={"lr": 0.001},
    )
    other = SmallCNN(num_classes=3, image_size=32, base_channels=4, hidden=16)
    payload = engine.load_checkpoint(path, other)
    other.eval()
    after = other(image).detach()
    assert torch.allclose(before, after)
    assert payload["epoch"] == 2
    assert payload["class_names"] == ["a", "b", "c"]
    assert payload["config"]["lr"] == 0.001


def test_fake_oom_backs_off_batch_size() -> None:
    attempts: list[int] = []

    def trial(batch_size: int) -> int:
        attempts.append(batch_size)
        if batch_size > 8:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return batch_size

    batch, result = engine.probe_batch_size(trial, start=32, min_batch=1)
    assert batch == 8
    assert result == 8
    assert attempts == [32, 16, 8]


def test_fake_oom_at_every_size_returns_none() -> None:
    def trial(batch_size: int) -> int:
        raise RuntimeError("CUDA out of memory")

    batch, result = engine.probe_batch_size(trial, start=8, min_batch=1)
    assert batch == 1
    assert result is None


def test_run_summary_has_required_keys(tmp_path: Path, monkeypatch) -> None:
    base = load_config(CONFIGS / "smoke.yaml")
    config = smoke_override(base)
    config = dataclasses.replace(
        config,
        data=dataclasses.replace(config.data, root=str(tmp_path / "images")),
        train=dataclasses.replace(
            config.train,
            epochs=1,
            max_steps=1,
            auto_batch=True,
            output_dir=str(tmp_path / "outputs"),
        ),
    )
    result = run_training(config, device="cpu", write_plots=False)
    summary_path = Path(result["summary_path"])
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for key in (
        "device",
        "gpu_name",
        "peak_memory_gb",
        "batch_size",
        "image_size",
        "epochs",
        "seconds",
        "metrics",
        "git_commit",
        "config",
    ):
        assert key in summary
    assert summary["image_size"] == 32
    assert summary["batch_size"] == 8
    assert "test_accuracy" in summary["metrics"]
    assert 0.0 <= summary["metrics"]["test_accuracy"] <= 1.0


def test_early_stopper_behaviour() -> None:
    stopper = engine.EarlyStopper(patience=2)
    assert stopper.step(1.0) is False
    assert stopper.step(0.9) is False
    assert stopper.step(1.0) is False
    assert stopper.step(1.1) is True


def test_gradient_accumulation_keeps_effective_batch() -> None:
    from labkit import gradient_accumulation_steps

    assert gradient_accumulation_steps(32, 8) == 4
    assert gradient_accumulation_steps(32, 32) == 1


def test_invalid_accumulation_rejected() -> None:
    dataset, _, _ = _fixed_batch(4)
    loader = DataLoader(dataset, batch_size=4)
    model = SmallCNN(num_classes=3, image_size=32, base_channels=4, hidden=16)
    with pytest.raises(ValueError):
        engine.train_one_epoch(
            model,
            loader,
            torch.nn.CrossEntropyLoss(),
            torch.optim.SGD(model.parameters(), lr=0.1),
            torch.device("cpu"),
            accumulation_steps=0,
        )
