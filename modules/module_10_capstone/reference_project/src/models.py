"""Model definitions: a compact CNN and a ResNet-18 transfer-learning model.

SmallCNN is the "build it yourself" baseline. ResNet-18 is the transfer
learning model: it starts from ImageNet weights and only the new classifier (or
the last block plus the classifier) is trained.
"""

from __future__ import annotations

import logging

import torch
from torch import nn
from torchvision import models

LOGGER = logging.getLogger(__name__)


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Return one convolution, batch-norm, ReLU and pooling block."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2),
    )


class SmallCNN(nn.Module):
    """Three convolutional blocks followed by a small classifier.

    The default model has roughly 300 thousand parameters, which is small
    enough to train on a CPU for the smoke run and on a 8 GB GPU for the full
    run.

    Args:
        num_classes: Number of output classes.
        widths: Channel widths for the three convolutional blocks.
        dropout: Dropout probability before the final linear layer.
        in_channels: Input channels (3 for RGB images).
    """

    def __init__(
        self,
        num_classes: int = 2,
        widths: tuple[int, int, int] = (32, 64, 128),
        dropout: float = 0.3,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if len(widths) != 3:
            raise ValueError("widths must contain exactly three values")
        self.num_classes = num_classes
        self.widths = widths
        self.features = nn.Sequential(
            _conv_block(in_channels, widths[0]),
            _conv_block(widths[0], widths[1]),
            _conv_block(widths[1], widths[2]),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(widths[2], num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Run a forward pass and return raw logits with shape ``(N, C)``."""
        features = self.features(images)
        pooled = self.pool(features)
        return self.classifier(pooled)


class TinyCNN(SmallCNN):
    """A deliberately tiny SmallCNN used by the fast CPU tests."""

    def __init__(self, num_classes: int = 2, dropout: float = 0.0) -> None:
        super().__init__(
            num_classes=num_classes,
            widths=(8, 16, 32),
            dropout=dropout,
        )


def build_resnet18(
    num_classes: int = 2,
    pretrained: bool = False,
    freeze_backbone: bool = True,
) -> nn.Module:
    """Build ResNet-18 with a fresh classifier head.

    Args:
        num_classes: Number of output classes.
        pretrained: Load ImageNet weights. Requires a network connection the
            first time. Tests always pass ``False``.
        freeze_backbone: Freeze every parameter except the new classifier. When
            false, the last residual block is also trainable.

    Returns:
        A ResNet-18 module with ``model.fc`` replaced.
    """
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    if not freeze_backbone:
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
    LOGGER.info("Built ResNet-18 (pretrained=%s, freeze_backbone=%s)", pretrained, freeze_backbone)
    return model


def build_model(
    name: str = "smallcnn",
    num_classes: int = 2,
    pretrained: bool = False,
    freeze_backbone: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Build one of the supported models by name.

    Args:
        name: ``smallcnn`` or ``resnet18``.
        num_classes: Number of output classes.
        pretrained: Use ImageNet weights (ResNet-18 only).
        freeze_backbone: Freeze the ResNet-18 backbone.
        dropout: Dropout for SmallCNN.

    Returns:
        The requested model, ready for ``.to(device)``.

    Raises:
        ValueError: If the model name is unknown.
    """
    key = name.lower().strip()
    if key in {"smallcnn", "small_cnn", "cnn"}:
        return SmallCNN(num_classes=num_classes, dropout=dropout)
    if key in {"resnet18", "resnet-18"}:
        return build_resnet18(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )
    raise ValueError(f"Unknown model {name!r}. Choose 'smallcnn' or 'resnet18'.")
