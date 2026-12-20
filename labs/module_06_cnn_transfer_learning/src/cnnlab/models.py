"""CNN model factories, pretrained weights, image transforms, and optimizers."""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn
from torchvision import models
from torchvision.transforms import v2

from cnnlab.config import ModelConfig

logger = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SmallCNN(nn.Module):
    """Three block convolutional classifier with adaptive dense head."""

    def __init__(
        self,
        num_classes: int = 2,
        image_size: int = 224,
        dropout: float = 0.3,
        base_channels: int = 16,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if image_size < 8:
            raise ValueError("image_size must be at least 8")
        self.num_classes = num_classes
        self.image_size = image_size
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        pooled = max(1, image_size // 8)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c3 * pooled * pooled, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw class logits for an RGB image batch."""
        return self.classifier(self.features(x))

    def feature_shapes(self, x: torch.Tensor) -> dict[str, tuple[int, ...]]:
        """Return tensor shapes at input, after each pooling block, and at logits."""
        shapes: dict[str, tuple[int, ...]] = {"input": tuple(x.shape)}
        y = x
        for index, layer in enumerate(self.features.children()):
            y = layer(y)
            if isinstance(layer, nn.MaxPool2d):
                shapes[f"block{index // 3 + 1}"] = tuple(y.shape)
        shapes["logits"] = tuple(self.classifier(y).shape)
        return shapes


def get_weights(name: str, pretrained: bool = True) -> Any:
    """Return torchvision ImageNet weights enum or None."""
    if name == "resnet18":
        return models.ResNet18_Weights.DEFAULT if pretrained else None
    if name == "mobilenet_v3_small":
        return models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    if not pretrained:
        return None
    raise ValueError(f"{name!r} has no supported pretrained weights")


def replace_head(model: nn.Module, name: str, num_classes: int) -> nn.Module:
    """Replace the final classification layer for target class count."""
    if name == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "mobilenet_v3_small":
        clf = model.classifier
        clf[-1] = nn.Linear(clf[-1].in_features, num_classes)
    else:
        raise ValueError(f"no classifier head known for {name!r}")
    return model


def build_model(config: ModelConfig, num_classes: int, image_size: int = 224) -> nn.Module:
    """Build SmallCNN or a torchvision backbone according to ModelConfig."""
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    if config.name == "small_cnn":
        return SmallCNN(
            num_classes=num_classes,
            image_size=image_size,
            dropout=config.dropout,
            base_channels=config.base_channels,
            hidden=config.hidden,
        )

    weights = get_weights(config.name, config.pretrained)
    if config.name == "resnet18":
        model: nn.Module = models.resnet18(weights=weights)
    elif config.name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=weights)
    else:
        raise ValueError(f"unknown model {config.name!r}")
    model = replace_head(model, config.name, num_classes)

    if config.freeze_backbone or config.unfreeze_layer4:
        for param in model.parameters():
            param.requires_grad = False
        if config.unfreeze_layer4:
            block = model.layer4 if config.name == "resnet18" else model.features[-1]
            for param in block.parameters():
                param.requires_grad = True
        head = model.fc if config.name == "resnet18" else model.classifier[-1]
        for param in head.parameters():
            param.requires_grad = True

    if config.freeze_backbone:
        model.eval()
    logger.info("Built %s (%d trainable params)", config.name, count_trainable_parameters(model))
    return model


def count_parameters(model: nn.Module) -> int:
    """Count total parameters in a model."""
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model: nn.Module) -> int:
    """Count parameters with requires_grad enabled."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def parameter_table(model: nn.Module) -> list[dict[str, Any]]:
    """Summarize total and trainable parameters per top level child module."""
    total = max(count_parameters(model), 1)
    rows: list[dict[str, Any]] = []
    for name, child in model.named_children():
        count = count_parameters(child)
        rows.append(
            {
                "module": name,
                "parameters": count,
                "trainable": count_trainable_parameters(child),
                "percent": round(100.0 * count / total, 2),
            }
        )
    return rows


def format_parameter_table(model: nn.Module) -> str:
    """Format the parameter summary table as aligned plain text."""
    lines = [f"{'module':<20}{'parameters':>12}{'trainable':>12}{'percent':>9}"]
    for row in parameter_table(model):
        lines.append(
            f"{row['module']:<20}{row['parameters']:>12,}{row['trainable']:>12,}"
            f"{row['percent']:>8.2f}%"
        )
    lines.append(
        f"{'TOTAL':<20}{count_parameters(model):>12,}"
        f"{count_trainable_parameters(model):>12,}{100.0:>8.2f}%"
    )
    return "\n".join(lines)


def build_transforms(
    model_name: str,
    image_size: int = 224,
    *,
    train: bool = True,
    pretrained: bool = False,
) -> Any:
    """Build train or evaluation torchvision v2 transforms."""
    wants_imagenet = pretrained or model_name in ("resnet18", "mobilenet_v3_small")
    mean, std = (
        (IMAGENET_MEAN, IMAGENET_STD) if wants_imagenet else ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    )

    if pretrained and image_size == 224 and not train:
        weights = get_weights(model_name, True)
        if weights is not None:
            return weights.transforms()

    if train:
        return v2.Compose(
            [
                v2.ToImage(),
                v2.RandomResizedCrop(image_size, scale=(0.7, 1.0), antialias=True),
                v2.RandomHorizontalFlip(),
                v2.RandAugment(num_ops=2, magnitude=7),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=mean, std=std),
                v2.RandomErasing(p=0.1),
            ]
        )

    return v2.Compose(
        [
            v2.ToImage(),
            v2.Resize((image_size, image_size), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=mean, std=std),
        ]
    )


def build_optimizer(
    model: nn.Module,
    name: str,
    lr: float,
    weight_decay: float = 0.0,
    momentum: float = 0.9,
    backbone_lr: float | None = None,
) -> torch.optim.Optimizer:
    """Build SGD, Adam, or AdamW with optional backbone learning rate split."""
    if backbone_lr is None:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
    else:
        head_prefixes = ("fc.", "classifier.")
        head = [
            p
            for n, p in model.named_parameters()
            if p.requires_grad and n.startswith(head_prefixes)
        ]
        backbone = [
            p
            for n, p in model.named_parameters()
            if p.requires_grad and not n.startswith(head_prefixes)
        ]
        groups = [{"params": backbone, "lr": backbone_lr}, {"params": head, "lr": lr}]

    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=momentum, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(groups, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {name!r}")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    name: str,
    epochs: int,
    patience: int = 2,
) -> Any:
    """Build ReduceLROnPlateau, CosineAnnealingLR, or return None."""
    if name == "none":
        return None
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=patience
        )
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    raise ValueError(f"unknown scheduler {name!r}")
