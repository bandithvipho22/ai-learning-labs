"""A tiny Vision Transformer (ViT) for 32 x 32 images."""

from __future__ import annotations

import torch
from torch import nn


class TinyViT(nn.Module):
    """Patch embedding plus a small stack of Transformer encoder layers.

    With patch size 4 a 32 x 32 image becomes 8 x 8 = 64 tokens. A learnable
    class token is added, and every layer lets all tokens attend to each other.
    The default 4 layers and 128 embedding dimensions keep the model well under
    two million parameters.

    Args:
        image_size: Square input side. Must be divisible by ``patch_size``.
        patch_size: Side of each square patch in pixels.
        in_channels: Colour channels.
        dim: Embedding width.
        depth: Number of Transformer layers.
        heads: Attention heads per layer.
        num_classes: Number of output logits.
        dropout: Dropout probability inside the Transformer.
    """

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
        """Return class logits for a batch of images.

        Args:
            x: Tensor with shape ``(batch, channels, height, width)``.

        Returns:
            Logits with shape ``(batch, num_classes)``.
        """
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_embed
        encoded = self.encoder(tokens)
        return self.head(self.norm(encoded[:, 0]))
