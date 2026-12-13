"""STUDENT TEMPLATE — define and build your models.

Your job:
1. Implement a small CNN baseline (``SmallCNN``).
2. Keep a ``TinyCNN`` for the fast tests: small enough that the whole suite runs
   in under a minute on a CPU.
3. Implement ``build_model`` so a name in a YAML config selects the model.
4. Optional: add a pretrained transfer-learning model. Never download weights in
   a test; pass ``pretrained=False`` there.

Hints:
- A convolutional block is Conv2d → BatchNorm2d → ReLU → MaxPool2d.
- Finish with AdaptiveAvgPool2d(1), Flatten, Dropout and Linear.
- ``forward`` returns raw logits with shape ``(N, num_classes)``; do not apply
  softmax in the model. CrossEntropyLoss expects logits.

The reference solution is in ``../reference_project/src/models.py``.
"""

from __future__ import annotations

import torch
from torch import nn


class SmallCNN(nn.Module):
    """Three convolutional blocks followed by a small classifier.

    Args:
        num_classes: Number of output classes.
        widths: Channel widths for the three blocks.
        dropout: Dropout probability before the final linear layer.
        in_channels: Input channels (3 for RGB).

    TODO: build the layers in ``__init__`` and return logits in ``forward``.
    """

    def __init__(
        self,
        num_classes: int = 2,
        widths: tuple[int, int, int] = (32, 64, 128),
        dropout: float = 0.3,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        raise NotImplementedError("TODO: build SmallCNN in src/models.py")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return raw logits with shape ``(N, num_classes)``."""
        raise NotImplementedError("TODO: implement SmallCNN.forward")


class TinyCNN(SmallCNN):
    """A deliberately tiny CNN used by the fast CPU tests.

    TODO: use narrow channel widths, for example (8, 16, 32), and dropout 0.
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.0) -> None:
        super().__init__(num_classes=num_classes, widths=(8, 16, 32), dropout=dropout)


def build_model(
    name: str = "smallcnn",
    num_classes: int = 2,
    pretrained: bool = False,
    freeze_backbone: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Build a model by name.

    TODO: support ``smallcnn`` and at least one transfer-learning option. Raise
    ``ValueError`` with a helpful message for an unknown name.
    """
    raise NotImplementedError("TODO: implement build_model in src/models.py")
