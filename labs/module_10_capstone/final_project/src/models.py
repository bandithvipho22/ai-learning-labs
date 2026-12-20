"""Model definitions for the compact CNN and ResNet-18 transfer learning."""

from __future__ import annotations

import logging

import torch
from torch import nn
from torchvision import models

LOGGER = logging.getLogger(__name__)


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Return one convolution, batch norm, ReLU and pooling block."""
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
    """Three convolutional blocks followed by a small classifier."""

    def __init__(
        self,
        num_classes: int = 2,
        widths: tuple[int, int, int] = (32, 64, 128),
        dropout: float = 0.3,
        in_channels: int = 3,
    ) -> None:
        """Build the convolutional features and classifier layers."""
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
        """Return raw class logits with shape (N, C)."""
        return self.classifier(self.pool(self.features(images)))


def build_resnet18(
    num_classes: int = 2,
    pretrained: bool = False,
    freeze_backbone: bool = True,
) -> nn.Module:
    """Build ResNet-18 with a fresh classifier head."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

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
    """Build one of the supported models by name."""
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
