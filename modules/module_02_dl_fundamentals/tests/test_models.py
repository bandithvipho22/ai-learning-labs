"""Forward-shape and parameter-budget tests for all four models."""

from __future__ import annotations

import pytest
import torch
from dlfund.count import count_parameters, parameter_table
from dlfund.models import MODEL_NAMES, build_model
from dlfund.models.gru import GRUClassifier
from dlfund.models.vit import TinyViT


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_forward_shape_for_every_architecture(name: str) -> None:
    model = build_model(name, num_classes=5, image_size=32)
    model.eval()
    with torch.inference_mode():
        output = model(torch.randn(2, 3, 32, 32))
    assert output.shape == (2, 5)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_parameter_budget(name: str) -> None:
    model = build_model(name)
    total = count_parameters(model)
    assert 0 < total <= 2_000_000


def test_parameter_table_totals_match_count() -> None:
    model = build_model("mlp")
    rows = parameter_table(model)
    assert rows
    assert sum(int(row["parameters"]) for row in rows) == count_parameters(model)
    assert all("layer" in row and "type" in row for row in rows)


def test_vit_patch_and_depth_configuration() -> None:
    model = TinyViT(image_size=32, patch_size=4, dim=128, depth=4)
    assert model.patch_size == 4
    assert model.num_patches == 64
    with pytest.raises(ValueError):
        TinyViT(image_size=30, patch_size=4)


def test_gru_reads_image_rows() -> None:
    model = GRUClassifier(image_size=16, num_classes=3)
    with torch.inference_mode():
        output = model(torch.randn(4, 3, 16, 16))
    assert output.shape == (4, 3)


def test_unknown_model_name_raises() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        build_model("resnet")
