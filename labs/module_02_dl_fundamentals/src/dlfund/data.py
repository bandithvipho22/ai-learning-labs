"""Data loading for the five-class comparison labs.

Tests and smoke runs use synthetic images from ``labkit``; the full path may
download CIFAR-10 once into ``data/``. Nothing is downloaded by the test suite.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from labkit.seed import seed_worker
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)

MODULE_ROOT: Path = Path(__file__).resolve().parents[2]
"""Root folder of ``module_02_dl_fundamentals``."""

CONFIGS_DIR: Path = MODULE_ROOT / "configs"
"""YAML configuration folder."""

DATA_DIR: Path = MODULE_ROOT / "data"
"""Dataset cache folder (ignored by git)."""

OUTPUTS_DIR: Path = MODULE_ROOT / "outputs"
"""Experiment output root (ignored by git)."""


def resolve_data_root(data_root: str | Path | None = None) -> Path:
    """Resolve ``data_root`` against :data:`MODULE_ROOT` when relative or omitted."""
    if data_root is None:
        return DATA_DIR
    candidate = Path(data_root)
    if not candidate.is_absolute() and candidate == Path("data"):
        return DATA_DIR
    return candidate


SYNTHETIC_CLASSES: tuple[str, ...] = ("circle", "square", "triangle", "cross", "star")
"""Class folder names used by the smoke dataset."""

CIFAR_CLASSES: tuple[str, ...] = ("airplane", "automobile", "bird", "cat", "deer")
"""The first five CIFAR-10 class names."""

DEFAULT_IMAGE_SIZE = 32


@dataclass(frozen=True)
class ArrayData:
    """Images and labels held in memory as ``uint8`` NHWC arrays.

    Attributes:
        x_train: Training images with shape ``(N, H, W, 3)``.
        y_train: Training labels with shape ``(N,)``.
        x_val: Validation images with shape ``(M, H, W, 3)``.
        y_val: Validation labels.
        class_names: Human-readable class names in label order.
        source: ``"synthetic"`` or ``"cifar10"``.
    """

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    class_names: list[str]
    source: str

    @property
    def num_classes(self) -> int:
        """Return the number of classes."""
        return len(self.class_names)

    @property
    def image_size(self) -> int:
        """Return the square image side length."""
        return int(self.x_train.shape[1])


def _dataset_to_arrays(dataset: Any) -> tuple[np.ndarray, np.ndarray]:
    """Convert a torchvision dataset of (image tensor, label) into NumPy arrays."""
    images: list[np.ndarray] = []
    labels: list[int] = []
    for image, label in dataset:
        array = (image.mul(255).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0)).numpy()
        images.append(array)
        labels.append(int(label))
    return np.stack(images), np.asarray(labels, dtype=np.int64)


def make_arrays(
    data_root: str | Path | None = None,
    smoke: bool = False,
    image_size: int = DEFAULT_IMAGE_SIZE,
    per_class: int = 1000,
    seed: int = 42,
    download: bool = True,
) -> ArrayData:
    """Load the five-class task into memory.

    Smoke mode builds a deterministic synthetic ImageFolder under
    ``<data_root>/synthetic`` and never touches the network. Full mode asks
    :func:`labkit.prepare_cifar10` for the first five classes.

    Args:
        data_root: Folder for generated or downloaded data.
        smoke: Use synthetic images and a small subset.
        image_size: Square resize target.
        per_class: Maximum images per class in the training split.
        seed: Sampling seed.
        download: Allow CIFAR-10 download in full mode.

    Returns:
        An :class:`ArrayData` bundle.

    Raises:
        ValueError: If ``per_class`` is smaller than 3.
    """
    if per_class < 3:
        raise ValueError("per_class must be at least 3")

    root = resolve_data_root(data_root)
    if smoke:
        from labkit import make_synthetic_imagefolder

        dataset_root = root / "synthetic"
        make_synthetic_imagefolder(
            dataset_root,
            classes=SYNTHETIC_CLASSES,
            per_class=per_class,
            size=image_size,
            splits=(0.6, 0.2, 0.2),
            seed=seed,
        )
        return _load_imagefolder(dataset_root, image_size, seed)

    from labkit import prepare_cifar10

    train_dataset = prepare_cifar10(
        root=root,
        train=True,
        download=download,
        image_size=image_size,
        classes=range(5),
        per_class=per_class,
        seed=seed,
    )
    val_dataset = prepare_cifar10(
        root=root,
        train=False,
        download=download,
        image_size=image_size,
        classes=range(5),
        per_class=max(50, per_class // 4),
        seed=seed + 1,
    )
    x_train, y_train = _dataset_to_arrays(train_dataset)
    x_val, y_val = _dataset_to_arrays(val_dataset)
    logger.info("Loaded CIFAR-10 subset: %d train, %d val", len(x_train), len(x_val))
    return ArrayData(x_train, y_train, x_val, y_val, list(CIFAR_CLASSES), "cifar10")


def _load_imagefolder(dataset_root: Path, image_size: int, seed: int) -> ArrayData:
    """Load train, val and test splits from a synthetic ImageFolder."""
    from torchvision import datasets, transforms

    del seed  # the generator already wrote a seeded, fixed split
    transform = transforms.Compose(
        [transforms.Resize((image_size, image_size)), transforms.ToTensor()]
    )
    train = datasets.ImageFolder(dataset_root / "train", transform=transform)
    val = datasets.ImageFolder(dataset_root / "val", transform=transform)
    x_train, y_train = _dataset_to_arrays(train)
    x_val, y_val = _dataset_to_arrays(val)
    logger.info("Loaded synthetic subset: %d train, %d val", len(x_train), len(x_val))
    return ArrayData(x_train, y_train, x_val, y_val, list(train.classes), "synthetic")


def make_tensor_datasets(data: ArrayData) -> tuple[TensorDataset, TensorDataset]:
    """Convert an :class:`ArrayData` bundle into float tensor datasets.

    Pixels are scaled to ``[0, 1]`` and channels move to CHW. The model and the
    loss expect float32 input.

    Args:
        data: In-memory arrays.

    Returns:
        ``(train_dataset, val_dataset)``.
    """

    def convert(images: np.ndarray, labels: np.ndarray) -> TensorDataset:
        tensor = torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(255.0)
        return TensorDataset(tensor, torch.from_numpy(labels).long())

    return convert(data.x_train, data.y_train), convert(data.x_val, data.y_val)


def make_loaders(
    data: ArrayData,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: bool | None = None,
    datasets: tuple[TensorDataset, TensorDataset] | None = None,
) -> tuple[DataLoader, DataLoader]:
    """Build training and validation data loaders.

    Args:
        data: In-memory arrays.
        batch_size: Images per batch; keep it at or below 128 for the 8 GB budget.
        num_workers: Worker processes. Keep ``0`` on Windows.
        seed: Seed for the shuffling generator.
        pin_memory: Pin host tensors for faster async CPU-to-GPU transfers.
            Defaults to ``torch.cuda.is_available()``.
        datasets: Optional pre-built ``(train_dataset, val_dataset)`` pair to
            avoid repeated CPU tensor conversion across multiple runs.

    Returns:
        ``(train_loader, val_loader)``.

    Raises:
        ValueError: If ``batch_size`` is not positive.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    use_pin = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
    worker_fn = seed_worker if num_workers > 0 else None
    train_dataset, val_dataset = datasets if datasets is not None else make_tensor_datasets(data)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
        worker_init_fn=worker_fn,
        pin_memory=use_pin,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        worker_init_fn=worker_fn,
        pin_memory=use_pin,
    )
    return train_loader, val_loader


def batch_arrays(data: ArrayData, batch_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one float batch for OOM probing.

    Args:
        data: In-memory arrays.
        batch_size: Maximum number of images.

    Returns:
        ``(images, labels)`` tensors with images in NCHW and range ``[0, 1]``.
    """
    count = min(batch_size, len(data.x_train))
    images = torch.from_numpy(data.x_train[:count]).permute(0, 3, 1, 2).float().div_(255.0)
    labels = torch.from_numpy(data.y_train[:count]).long()
    return images, labels
