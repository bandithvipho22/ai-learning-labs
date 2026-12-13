"""Model factories for the Module 2 labs."""

from __future__ import annotations

from collections.abc import Callable

from torch import nn

from dlfund.models.cnn import SmallCNN
from dlfund.models.gru import GRUClassifier
from dlfund.models.mlp import MLP
from dlfund.models.vit import TinyViT

MODEL_NAMES: tuple[str, ...] = ("mlp", "cnn", "gru", "vit")
"""Short names accepted by the CLI."""


def build_model(name: str, num_classes: int = 5, image_size: int = 32) -> nn.Module:
    """Build one of the four lab architectures.

    Args:
        name: One of :data:`MODEL_NAMES`.
        num_classes: Number of output classes.
        image_size: Square input side.

    Returns:
        An untrained model.

    Raises:
        ValueError: If ``name`` is unknown.
    """
    builders: dict[str, Callable[[], nn.Module]] = {
        "mlp": lambda: MLP(image_size=image_size, num_classes=num_classes),
        "cnn": lambda: SmallCNN(num_classes=num_classes),
        "gru": lambda: GRUClassifier(image_size=image_size, num_classes=num_classes),
        "vit": lambda: TinyViT(image_size=image_size, num_classes=num_classes),
    }
    if name not in builders:
        raise ValueError(f"unknown model {name!r}; choose from {', '.join(MODEL_NAMES)}")
    return builders[name]()


__all__ = [
    "GRUClassifier",
    "MLP",
    "MODEL_NAMES",
    "SmallCNN",
    "TinyViT",
    "build_model",
]
