"""Model shape, parameter and freezing tests. All weights are random."""

from __future__ import annotations

import pytest
import torch
from cnnlab.config import ModelConfig
from cnnlab.models import (
    SmallCNN,
    build_model,
    count_parameters,
    count_trainable_parameters,
    parameter_table,
)


def test_smallcnn_output_shape_and_parameter_formula() -> None:
    model = SmallCNN(num_classes=5, image_size=32, dropout=0.0, base_channels=8, hidden=32)
    output = model(torch.rand(3, 3, 32, 32))
    assert output.shape == (3, 5)
    # Three conv layers (with bias) plus two linear layers.
    conv1 = 3 * 8 * 3 * 3 + 8
    conv2 = 8 * 16 * 3 * 3 + 16
    conv3 = 16 * 32 * 3 * 3 + 32
    flat = 32 * 4 * 4
    dense1 = flat * 32 + 32
    dense2 = 32 * 5 + 5
    assert count_parameters(model) == conv1 + conv2 + conv3 + dense1 + dense2


def test_smallcnn_handbook_size() -> None:
    model = SmallCNN(num_classes=2, image_size=224)
    assert count_parameters(model) == 6_446_498


def test_smallcnn_handles_160_pixel_inputs() -> None:
    model = SmallCNN(num_classes=3, image_size=160, base_channels=4, hidden=16)
    assert model(torch.rand(2, 3, 160, 160)).shape == (2, 3)


def test_feature_shapes_are_reported() -> None:
    model = SmallCNN(num_classes=2, image_size=32, base_channels=4, hidden=16)
    shapes = model.feature_shapes(torch.rand(1, 3, 32, 32))
    assert shapes["input"] == (1, 3, 32, 32)
    assert shapes["block1"] == (1, 4, 16, 16)
    assert shapes["block2"] == (1, 8, 8, 8)
    assert shapes["block3"] == (1, 16, 4, 4)
    assert shapes["logits"] == (1, 2)


def test_parameter_table_percentages_sum_to_100() -> None:
    model = SmallCNN(num_classes=2, image_size=32, base_channels=4, hidden=16)
    rows = parameter_table(model)
    assert sum(row["parameters"] for row in rows) == count_parameters(model)
    assert abs(sum(row["percent"] for row in rows) - 100.0) < 0.1


def test_resnet18_head_replacement_and_freezing() -> None:
    config = ModelConfig(name="resnet18", pretrained=False, freeze_backbone=True)
    model = build_model(config, num_classes=3, image_size=224)
    assert model(torch.rand(1, 3, 224, 224)).shape == (1, 3)
    trainable = count_trainable_parameters(model)
    assert trainable == 512 * 3 + 3
    assert count_parameters(model) > 11_000_000


def test_resnet18_finetune_unfreezes_layer4() -> None:
    config = ModelConfig(name="resnet18", pretrained=False, unfreeze_layer4=True, dropout=0.1)
    model = build_model(config, num_classes=2)
    layer4 = sum(p.numel() for p in model.layer4.parameters() if p.requires_grad)
    head = sum(p.numel() for p in model.fc.parameters() if p.requires_grad)
    assert layer4 > 0
    assert count_trainable_parameters(model) == layer4 + head


def test_mobilenet_head_replacement() -> None:
    config = ModelConfig(name="mobilenet_v3_small", pretrained=False, freeze_backbone=True)
    model = build_model(config, num_classes=4)
    assert model(torch.rand(1, 3, 224, 224)).shape == (1, 4)
    assert count_trainable_parameters(model) == 1024 * 4 + 4


def test_unknown_model_rejected_by_config() -> None:
    with pytest.raises(ValueError):
        build_model(ModelConfig(name="vgg16"), num_classes=2)  # type: ignore[arg-type]
