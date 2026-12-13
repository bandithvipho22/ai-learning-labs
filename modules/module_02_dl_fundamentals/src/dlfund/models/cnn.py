"""A small convolutional network for 32 x 32 images."""

from __future__ import annotations

import torch
from torch import nn


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Return conv, batch norm and ReLU as one reusable block."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """Three convolution blocks with shared filters and a linear head.

    The same 3 x 3 filter slides across the image, so the model needs far fewer
    weights than an MLP and can recognise a pattern anywhere in the frame.

    Args:
        in_channels: Colour channels in the input.
        num_classes: Number of output logits.
        width: Base number of filters; doubles after each pool.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 5, width: int = 32) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_block(in_channels, width),
            conv_block(width, width),
            nn.MaxPool2d(2),
            conv_block(width, width * 2),
            conv_block(width * 2, width * 2),
            nn.MaxPool2d(2),
            conv_block(width * 2, width * 4),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(width * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits for a batch of images."""
        features = self.features(x).flatten(1)
        return self.classifier(features)
