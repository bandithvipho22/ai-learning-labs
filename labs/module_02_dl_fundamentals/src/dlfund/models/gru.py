"""A GRU that reads an image as a sequence of rows."""

from __future__ import annotations

import torch
from torch import nn


class GRUClassifier(nn.Module):
    """Treat each image row as one time step and remember the sequence.

    An image of shape ``(3, 32, 32)`` becomes a sequence of 32 steps, each with
    ``3 * 32 = 96`` features. A GRU processes the rows in order and its final
    hidden state feeds the classifier. This is a sequence model applied to a
    grid, not the natural first choice for images, which is the lesson.

    Args:
        image_size: Square input side; also the sequence length.
        in_channels: Colour channels.
        hidden: GRU hidden size.
        num_classes: Number of output logits.
    """

    def __init__(
        self,
        image_size: int = 32,
        in_channels: int = 3,
        hidden: int = 64,
        num_classes: int = 5,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.input_projection = nn.Linear(in_channels * image_size, hidden)
        self.gru = nn.GRU(input_size=hidden, hidden_size=hidden, batch_first=True)
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits for a batch of images.

        Args:
            x: Tensor with shape ``(batch, channels, height, width)``.

        Returns:
            Logits with shape ``(batch, num_classes)``.
        """
        batch, channels, height, width = x.shape
        rows = x.permute(0, 2, 1, 3).reshape(batch, height, channels * width)
        projected = torch.relu(self.input_projection(rows))
        output, hidden = self.gru(projected)
        last = output[:, -1, :] if output.numel() else hidden[-1]
        return self.classifier(last)
