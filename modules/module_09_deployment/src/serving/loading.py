"""Save and rebuild a PyTorch model from ``state_dict`` plus metadata.

A checkpoint is not enough. The class order, input size and normalisation
values are part of the model contract. This module stores them in
``model_meta.json`` next to ``model.pt`` and refuses to load an incomplete
metadata file.

The loader uses ``torch.load(..., weights_only=True)``. That option refuses
pickled Python objects, which makes loading an untrusted file much safer. Only
load checkpoints from sources you trust anyway.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from labkit import save_json, sha256_file
from labkit.io import git_commit
from torch import nn

logger = logging.getLogger(__name__)

CHECKPOINT_NAME = "model.pt"
META_NAME = "model_meta.json"
SUPPORTED_ARCHITECTURES = ("small_cnn", "resnet18")
REQUIRED_META_KEYS = (
    "classes",
    "image_size",
    "mean",
    "std",
    "architecture",
    "version",
)


class SmallCNN(nn.Module):
    """Three convolution blocks and a linear classifier.

    The model is small enough for a CPU test and still learns the synthetic
    images used in the labs. Input shape is ``(N, 3, H, W)`` with any ``H`` and
    ``W`` of at least 8 pixels; adaptive pooling fixes the classifier input.
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.1) -> None:
        """Build the layers.

        Args:
            num_classes: Number of output logits.
            dropout: Dropout probability before the linear layer.
        """
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be positive")
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(48, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return class logits for a batch of images."""
        return self.classifier(self.features(images))


def build_model(architecture: str, num_classes: int) -> nn.Module:
    """Rebuild the architecture named in the metadata.

    Args:
        architecture: ``small_cnn`` or ``resnet18``.
        num_classes: Number of output classes.

    Returns:
        A randomly initialised model. Load a ``state_dict`` into it next.

    Raises:
        ValueError: If the architecture is not supported.
    """
    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    if architecture == "small_cnn":
        return SmallCNN(num_classes)
    if architecture == "resnet18":
        from torchvision import models

        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(
        f"unknown architecture {architecture!r}; choose from {SUPPORTED_ARCHITECTURES}"
    )


def validate_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Validate the model metadata contract.

    Args:
        meta: Parsed ``model_meta.json``.

    Returns:
        The same dictionary.

    Raises:
        ValueError: If a required key is missing, classes are empty or
            duplicated, the image size is invalid, or mean/std do not have
            three numeric values.
    """
    if not isinstance(meta, dict):
        raise ValueError("model metadata must be a mapping")
    missing = [key for key in REQUIRED_META_KEYS if key not in meta]
    if missing:
        raise ValueError("model metadata is missing: " + ", ".join(missing))
    classes = meta["classes"]
    if not isinstance(classes, list) or not classes:
        raise ValueError("classes must be a non-empty list")
    if any(not isinstance(name, str) or not name for name in classes):
        raise ValueError("every class name must be a non-empty string")
    if len(set(classes)) != len(classes):
        raise ValueError("class names must be unique")
    image_size = meta["image_size"]
    if not isinstance(image_size, int) or image_size < 8:
        raise ValueError("image_size must be an integer of at least 8")
    for key in ("mean", "std"):
        values = meta[key]
        if not isinstance(values, list) or len(values) != 3:
            raise ValueError(f"{key} must be a list of three numbers")
        if any(not isinstance(value, (int, float)) for value in values):
            raise ValueError(f"{key} must contain numbers")
        if key == "std" and any(float(value) <= 0 for value in values):
            raise ValueError("std values must be positive")
    if meta["architecture"] not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"architecture must be one of {SUPPORTED_ARCHITECTURES}, got {meta['architecture']!r}"
        )
    if not str(meta["version"]).strip():
        raise ValueError("version must not be empty")
    return meta


def load_meta(model_dir: str | Path) -> dict[str, Any]:
    """Read and validate ``model_meta.json`` from a model folder."""
    import json

    path = Path(model_dir) / META_NAME
    if not path.exists():
        raise FileNotFoundError(f"model metadata not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)
    return validate_meta(meta)


def save_model(
    model: nn.Module,
    model_dir: str | Path,
    meta: dict[str, Any],
    checkpoint_name: str = CHECKPOINT_NAME,
) -> dict[str, Path]:
    """Write ``state_dict`` and metadata into a model folder.

    Args:
        model: Trained model. Weights are copied to CPU before saving.
        model_dir: Destination folder, created when missing.
        meta: Metadata mapping; validated before writing.
        checkpoint_name: Checkpoint file name.

    Returns:
        Dictionary with ``checkpoint`` and ``meta`` paths.
    """
    validate_meta(meta)
    destination = Path(model_dir)
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint_path = destination / checkpoint_name
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(state, checkpoint_path)
    meta_path = save_json(destination / META_NAME, meta)
    logger.info(
        "Saved %s (%d tensors) and metadata to %s",
        checkpoint_path,
        len(state),
        destination,
    )
    return {"checkpoint": checkpoint_path, "meta": meta_path}


def load_model(
    model_dir: str | Path,
    device: str | torch.device = "cpu",
    checkpoint_name: str = CHECKPOINT_NAME,
) -> tuple[nn.Module, dict[str, Any], Path]:
    """Rebuild a model and load its weights safely.

    Args:
        model_dir: Folder containing the checkpoint and metadata.
        device: Target device string or ``torch.device``.
        checkpoint_name: Checkpoint file name.

    Returns:
        Tuple ``(model, meta, checkpoint_path)``. The model is in evaluation
        mode and ready for inference.

    Raises:
        FileNotFoundError: If either file is missing.
        RuntimeError: If the state dict does not match the architecture.
    """
    folder = Path(model_dir)
    meta = load_meta(folder)
    checkpoint_path = folder / checkpoint_name
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"model checkpoint not found: {checkpoint_path}")

    model = build_model(meta["architecture"], len(meta["classes"]))
    try:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise RuntimeError(
            f"checkpoint does not match architecture {meta['architecture']!r}: {error}"
        ) from error
    model.to(torch.device(device))
    model.eval()
    logger.info(
        "Loaded %s from %s (%s, %d classes)",
        meta["architecture"],
        checkpoint_path,
        device,
        len(meta["classes"]),
    )
    return model, meta, checkpoint_path


def default_meta(
    classes: Sequence[str],
    image_size: int = 64,
    architecture: str = "small_cnn",
    version: str = "1.0.0",
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
    model_name: str = "image-classifier",
    training_date: str | None = None,
) -> dict[str, Any]:
    """Build a complete metadata mapping with sensible defaults.

    Args:
        classes: Ordered class names. The order is the model's output order.
        image_size: Square input side length.
        architecture: ``small_cnn`` or ``resnet18``.
        version: Model version string.
        mean: Per-channel normalisation mean.
        std: Per-channel normalisation standard deviation.
        model_name: Human-readable name.
        training_date: ISO date; defaults to today in UTC.

    Returns:
        Metadata dictionary ready for :func:`validate_meta`.
    """
    from datetime import datetime, timezone

    created = training_date or datetime.now(timezone.utc).date().isoformat()
    return validate_meta(
        {
            "model_name": model_name,
            "classes": list(classes),
            "image_size": int(image_size),
            "mean": [float(value) for value in mean],
            "std": [float(value) for value in std],
            "architecture": architecture,
            "version": version,
            "training_date": created,
            "git_commit": git_commit(),
            "preprocessing": "resize to image_size, RGB, scale to [0,1], normalise",
        }
    )


def checkpoint_sha256(path: str | Path) -> str:
    """Return the SHA-256 digest of a checkpoint or metadata file."""
    return sha256_file(path)
