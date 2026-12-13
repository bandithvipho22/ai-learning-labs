"""Model factories, pretrained weights and image transforms.

The module deliberately uses the *current* torchvision weights API::

    weights = torchvision.models.ResNet18_Weights.DEFAULT
    model = torchvision.models.resnet18(weights=weights)
    preprocess = weights.transforms()

Older tutorials use ``pretrained=True``. That argument is deprecated. Passing
``weights=None`` builds the same architecture with random weights, which is what
the smoke runs and the tests use so they never touch the network.
"""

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
    """The handbook's three-block convolutional network.

    Three ``Conv2d -> ReLU -> MaxPool2d`` blocks halve the spatial size three
    times. Dropout then a small dense classifier turns the feature map into
    logits. The first linear layer is sized from ``image_size`` so the same
    class works for 32-pixel smoke images and 224-pixel photos.

    Args:
        num_classes: Number of output logits.
        image_size: Square input side length in pixels.
        dropout: Dropout probability before the first linear layer.
        base_channels: Width of the first block; later blocks double it.
        hidden: Hidden width of the classifier.
    """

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
        channels = (base_channels, base_channels * 2, base_channels * 4)
        self.features = nn.Sequential(
            nn.Conv2d(3, channels[0], 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(channels[0], channels[1], 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(channels[1], channels[2], 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        pooled = max(1, image_size // 8)
        flat = channels[2] * pooled * pooled
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(flat, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class logits for a batch of RGB images."""
        return self.classifier(self.features(x))

    def feature_shapes(self, x: torch.Tensor) -> dict[str, tuple[int, ...]]:
        """Return the tensor shape after each named stage.

        This powers the shape printer in Lab 6.5 and is harmless in normal use.

        Args:
            x: One input batch.

        Returns:
            Mapping ``input -> block1 -> block2 -> block3 -> logits``.
        """
        shapes: dict[str, tuple[int, ...]] = {"input": tuple(x.shape)}
        y = x
        for index, layer in enumerate(self.features.children()):
            y = layer(y)
            if isinstance(layer, nn.MaxPool2d):
                shapes[f"block{index // 3 + 1}"] = tuple(y.shape)
        shapes["logits"] = tuple(self.classifier(y).shape)
        return shapes


def _weights_for(name: str, pretrained: bool) -> Any:
    """Return the torchvision weights enum, or ``None`` for random weights."""
    if not pretrained:
        return None
    if name == "resnet18":
        return models.ResNet18_Weights.DEFAULT
    if name == "mobilenet_v3_small":
        return models.MobileNet_V3_Small_Weights.DEFAULT
    return None


def get_weights(name: str, pretrained: bool = True) -> Any:
    """Return the torchvision weights enum for a supported backbone.

    Args:
        name: Model name.
        pretrained: When false, return ``None``.

    Returns:
        A torchvision weights enum or ``None``.

    Raises:
        ValueError: For an unsupported pretrained model name.
    """
    if not pretrained:
        return None
    if name not in ("resnet18", "mobilenet_v3_small"):
        raise ValueError(f"{name!r} has no supported pretrained weights")
    return _weights_for(name, True)


def replace_head(model: nn.Module, name: str, num_classes: int) -> nn.Module:
    """Replace the ImageNet classifier with a fresh head for ``num_classes``.

    Args:
        model: A torchvision ResNet or MobileNet.
        name: Model family name.
        num_classes: Number of target classes.

    Returns:
        The same model object with a new final layer.

    Raises:
        ValueError: When the architecture does not expose a known head.
    """
    if name == "resnet18":
        in_features = model.fc.in_features  # type: ignore[attr-defined]
        model.fc = nn.Linear(in_features, num_classes)  # type: ignore[attr-defined]
    elif name == "mobilenet_v3_small":
        classifier = model.classifier  # type: ignore[attr-defined]
        in_features = classifier[-1].in_features
        classifier[-1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"no classifier head known for {name!r}")
    return model


def _freeze_all(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False


def build_model(
    config: ModelConfig,
    num_classes: int,
    image_size: int = 224,
) -> nn.Module:
    """Build a model according to a validated :class:`ModelConfig`.

    For pretrained backbones the ImageNet weights are loaded when
    ``config.pretrained`` is true. Freezing happens after the new head is
    installed, so the head is always trainable.

    Args:
        config: Model configuration.
        num_classes: Number of target classes.
        image_size: Input side length, used by ``SmallCNN``.

    Returns:
        A model on the CPU. The caller moves it to the device.

    Raises:
        ValueError: For an unsupported model name.
    """
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")

    if config.name == "small_cnn":
        model: nn.Module = SmallCNN(
            num_classes=num_classes,
            image_size=image_size,
            dropout=config.dropout,
            base_channels=config.base_channels,
            hidden=config.hidden,
        )
        return model

    weights = _weights_for(config.name, config.pretrained)
    if config.name == "resnet18":
        model = models.resnet18(weights=weights)
    elif config.name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=weights)
    else:  # pragma: no cover - guarded by config validation
        raise ValueError(f"unknown model {config.name!r}")
    model = replace_head(model, config.name, num_classes)

    if config.freeze_backbone or config.unfreeze_layer4:
        _freeze_all(model)
        if config.unfreeze_layer4 and config.name == "resnet18":
            for parameter in model.layer4.parameters():  # type: ignore[attr-defined]
                parameter.requires_grad = True
        elif config.unfreeze_layer4 and config.name == "mobilenet_v3_small":
            for parameter in model.features[-1].parameters():  # type: ignore[attr-defined]
                parameter.requires_grad = True
    # The new head is always trainable, even after freezing the backbone.
    head = model.fc if config.name == "resnet18" else model.classifier[-1]
    for parameter in head.parameters():
        parameter.requires_grad = True
    if config.freeze_backbone:
        model.eval()  # keep frozen BatchNorm statistics fixed during extraction
    logger.info(
        "Built %s with %d classes, %d trainable parameters",
        config.name,
        num_classes,
        count_trainable_parameters(model),
    )
    return model


def count_parameters(model: nn.Module) -> int:
    """Return the total number of scalar weights and biases."""
    return sum(parameter.numel() for parameter in model.parameters())


def count_trainable_parameters(model: nn.Module) -> int:
    """Return the number of parameters with ``requires_grad=True``."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def parameter_table(model: nn.Module) -> list[dict[str, Any]]:
    """Summarise parameters per top-level module.

    Args:
        model: Any ``nn.Module``.

    Returns:
        A list of dictionaries with ``module``, ``parameters``, ``trainable``
        and ``percent`` keys, ready for a DataFrame or a printed table.
    """
    total = count_parameters(model)
    rows: list[dict[str, Any]] = []
    for name, child in model.named_children():
        count = count_parameters(child)
        trainable = count_trainable_parameters(child)
        rows.append(
            {
                "module": name,
                "parameters": count,
                "trainable": trainable,
                "percent": round(100.0 * count / max(total, 1), 2),
            }
        )
    return rows


def format_parameter_table(model: nn.Module) -> str:
    """Return the parameter table as plain text for lab output."""
    rows = parameter_table(model)
    lines = [f"{'module':<20}{'parameters':>12}{'trainable':>12}{'percent':>9}"]
    for row in rows:
        lines.append(
            f"{row['module']:<20}{row['parameters']:>12,}{row['trainable']:>12,}"
            f"{row['percent']:>8.2f}%"
        )
    lines.append(
        f"{'TOTAL':<20}{count_parameters(model):>12,}"
        f"{count_trainable_parameters(model):>12,}{100.0:>8.2f}%"
    )
    return "\n".join(lines)


def imagenet_normalize() -> v2.Normalize:
    """Return the standard ImageNet normalisation transform."""
    return v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def build_transforms(
    model_name: str,
    image_size: int = 224,
    *,
    train: bool = True,
    pretrained: bool = False,
) -> Any:
    """Build torchvision.transforms.v2 pipelines for train or evaluation.

    At the canonical 224-pixel size, pretrained models use
    ``weights.transforms()`` exactly, because the network expects that crop and
    normalisation. Other sizes use the same ImageNet statistics with an
    explicit resize so learners can run 160-pixel experiments.

    Args:
        model_name: Model family, used to select ImageNet statistics.
        image_size: Square output size.
        train: Add random augmentation when true.
        pretrained: Use the pretrained model's own preprocessing at 224.

    Returns:
        A ``torchvision.transforms.v2.Compose`` transform.
    """
    wants_imagenet = pretrained or model_name in ("resnet18", "mobilenet_v3_small")
    mean, std = (
        (IMAGENET_MEAN, IMAGENET_STD) if wants_imagenet else ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    )

    if pretrained and image_size == 224 and not train:
        weights = get_weights(model_name, True)
        if weights is not None:
            return weights.transforms()

    if train:
        steps: list[Any] = [
            v2.ToImage(),
            v2.RandomResizedCrop(image_size, scale=(0.7, 1.0), antialias=True),
            v2.RandomHorizontalFlip(),
        ]
        steps.append(v2.RandAugment(num_ops=2, magnitude=7))
        steps.append(v2.ToDtype(torch.float32, scale=True))
        steps.append(v2.Normalize(mean=mean, std=std))
        steps.append(v2.RandomErasing(p=0.1))
        return v2.Compose(steps)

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
    """Create an optimiser, optionally with discriminative learning rates.

    When ``backbone_lr`` is set, parameters of trainable pretrained layers use
    the smaller rate and the classifier head uses ``lr``.

    Args:
        model: The model whose parameters are optimised.
        name: ``sgd``, ``adam`` or ``adamw``.
        lr: Head learning rate.
        weight_decay: Weight decay.
        momentum: SGD momentum.
        backbone_lr: Optional smaller rate for non-head parameters.

    Returns:
        A configured torch optimiser.

    Raises:
        ValueError: For an unknown optimiser name.
    """
    if backbone_lr is None:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
    else:
        head_names = ("fc.", "classifier.")
        head = [
            p for n, p in model.named_parameters() if p.requires_grad and n.startswith(head_names)
        ]
        backbone = [
            p
            for n, p in model.named_parameters()
            if p.requires_grad and not n.startswith(head_names)
        ]
        groups = [
            {"params": backbone, "lr": backbone_lr},
            {"params": head, "lr": lr},
        ]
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
    """Create an optional learning-rate scheduler.

    Args:
        optimizer: The optimiser to schedule.
        name: ``none``, ``plateau`` or ``cosine``.
        epochs: Total epochs, used by the cosine schedule.
        patience: Plateau patience in epochs.

    Returns:
        A scheduler instance or ``None``.
    """
    if name == "none":
        return None
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=patience
        )
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    raise ValueError(f"unknown scheduler {name!r}")
