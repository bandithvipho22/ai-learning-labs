"""Model tests: shapes, parameter counts, checkpoint round trip, one short epoch."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from src import models, train
from src.utils import count_parameters, load_checkpoint, save_checkpoint
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def _tiny_smallcnn(num_classes: int = 2) -> models.SmallCNN:
    """Build a narrow SmallCNN for fast CPU tests."""
    return models.SmallCNN(num_classes=num_classes, widths=(4, 8, 16), dropout=0.0)


def test_small_cnn_output_shape_and_size() -> None:
    model = _tiny_smallcnn(num_classes=3)
    logits = model(torch.randn(2, 3, 32, 32))
    assert tuple(logits.shape) == (2, 3)
    assert 0 < count_parameters(model, trainable_only=False) < 50_000


def test_small_cnn_has_three_blocks() -> None:
    model = models.SmallCNN(num_classes=2)
    assert len(model.features) == 3
    assert tuple(model(torch.randn(1, 3, 64, 64)).shape) == (1, 2)


def test_build_model_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        models.build_model("not-a-model")


def test_resnet18_head_is_replaced_and_backbone_frozen() -> None:
    model = models.build_model("resnet18", num_classes=3, pretrained=False, freeze_backbone=True)
    assert isinstance(model.fc, nn.Linear)
    assert model.fc.out_features == 3
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert trainable
    assert all(name.startswith("fc.") for name in trainable)


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    original = _tiny_smallcnn(num_classes=2)
    path = save_checkpoint(tmp_path / "tiny.pt", original, classes=["cat", "dog"], image_size=32)
    assert path.exists()

    restored = _tiny_smallcnn(num_classes=2)
    payload = load_checkpoint(path)
    restored.load_state_dict(payload["state_dict"])
    restored.eval()
    original.eval()

    sample = torch.randn(3, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(original(sample), restored(sample), atol=1e-6)
    assert payload["classes"] == ["cat", "dog"]


def test_train_one_epoch_reduces_loss() -> None:
    torch.manual_seed(0)
    images = torch.randn(8, 3, 32, 32)
    labels = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    loader = DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=False)
    model = _tiny_smallcnn(num_classes=2)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    device = torch.device("cpu")

    first = train.train_one_epoch(model, loader, criterion, optimizer, scaler, device)
    for _ in range(10):
        last = train.train_one_epoch(model, loader, criterion, optimizer, scaler, device)
    assert first["loss"] == pytest.approx(first["loss"])
    assert last["loss"] < first["loss"]
    assert 0.0 <= last["accuracy"] <= 1.0


def test_evaluate_loader_reports_accuracy() -> None:
    images = torch.randn(6, 3, 32, 32)
    labels = torch.tensor([0, 1, 0, 1, 0, 1])
    loader = DataLoader(TensorDataset(images, labels), batch_size=3)
    model = _tiny_smallcnn(num_classes=2)
    metrics = train.evaluate_loader(model, loader, nn.CrossEntropyLoss(), torch.device("cpu"))
    assert metrics["samples"] == 6
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["loss"] > 0.0
