"""Multi-layer perceptron: the simplest network for a flat image vector."""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Two-hidden-layer fully connected classifier.

    Every pixel connects to every hidden unit, so the model ignores the 2-D
    structure of the image. It is a strong enough baseline for tiny data and a
    useful contrast to the CNN.

    Args:
        image_size: Square input side in pixels.
        in_channels: Colour channels in the input.
        hidden: Width of the first hidden layer.
        num_classes: Number of output logits.
        dropout: Dropout probability between the hidden layers.
    """

    def __init__(
        self,
        image_size: int = 32,
        in_channels: int = 3,
        hidden: int = 256,
        num_classes: int = 5,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        features = in_channels * image_size * image_size
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(features, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits for a batch of images.

        Args:
            x: Tensor with shape ``(batch, channels, height, width)``.

        Returns:
            Logits with shape ``(batch, num_classes)``.
        """
        return self.layers(x)
