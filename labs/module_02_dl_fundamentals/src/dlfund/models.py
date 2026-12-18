"""Four compact neural architectures for the Module 2 labs: MLP, SmallCNN, GRU and TinyViT."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

MODEL_NAMES: tuple[str, ...] = ("mlp", "cnn", "gru", "vit")
"""Short names accepted by the CLI."""


class MLP(nn.Module):
    """Two-hidden-layer fully connected classifier.

    Every pixel connects to every hidden unit, so the model ignores the 2-D
    structure of the image. It is a strong enough baseline for tiny data and a
    useful contrast to the CNN.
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
        """Return class logits for a batch of images."""
        return self.layers(x)


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Return conv, batch norm and ReLU as one reusable block."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """Three convolution blocks with shared filters and a linear head."""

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


class GRUClassifier(nn.Module):
    """Treat each image row as one time step and remember the sequence."""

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
        """Return class logits for a batch of images."""
        batch, channels, height, width = x.shape
        rows = x.permute(0, 2, 1, 3).reshape(batch, height, channels * width)
        projected = torch.relu(self.input_projection(rows))
        output, hidden = self.gru(projected)
        last = output[:, -1, :] if output.numel() else hidden[-1]
        return self.classifier(last)


class TinyViT(nn.Module):
    """Patch embedding plus a small stack of Transformer encoder layers."""

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        dim: int = 128,
        depth: int = 4,
        heads: int = 4,
        num_classes: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        tokens_per_side = image_size // patch_size
        self.num_patches = tokens_per_side * tokens_per_side
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, dim))
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits for a batch of images."""
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_embed
        encoded = self.encoder(tokens)
        return self.head(self.norm(encoded[:, 0]))


def build_model(name: str, num_classes: int = 5, image_size: int = 32) -> nn.Module:
    """Build one of the four lab architectures."""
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
    "conv_block",
]
