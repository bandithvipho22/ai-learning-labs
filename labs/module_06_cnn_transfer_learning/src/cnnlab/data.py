"""Datasets and DataLoader utilities for Module 6 CNN labs."""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from labkit import make_synthetic_imagefolder
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

from cnnlab.config import DataConfig
from cnnlab.models import build_transforms

logger = logging.getLogger(__name__)


@dataclass
class DatasetBundle:
    """Container holding train, validation, and test datasets with class metadata."""

    train: Dataset[Any]
    val: Dataset[Any]
    test: Dataset[Any]
    class_names: list[str]
    source: str
    root: str

    @property
    def num_classes(self) -> int:
        """Number of target classes."""
        return len(self.class_names)


class TransformSubset(Dataset[Any]):
    """Subset wrapper that applies split transforms lazily per sample."""

    def __init__(self, base: Dataset[Any], indices: list[int], transform: Any) -> None:
        self.base = base
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        image, label = self.base[self.indices[index]]
        if self.transform is not None:
            image = self.transform(image)
        return image, int(label)


def resolve_num_workers(config: DataConfig) -> int:
    """Return configured DataLoader worker count with a safe Windows default."""
    if config.num_workers is not None:
        return config.num_workers
    return 0 if sys.platform.startswith("win") else min(4, os.cpu_count() or 1)


def _load_imagefolder_splits(root: Path, source: str, train_tf: Any, eval_tf: Any) -> DatasetBundle:
    for split in ("train", "val", "test"):
        if not (root / split).is_dir():
            raise FileNotFoundError(f"ImageFolder split not found: {root / split}")
    train = datasets.ImageFolder(root / "train", transform=train_tf)
    val = datasets.ImageFolder(root / "val", transform=eval_tf)
    test = datasets.ImageFolder(root / "test", transform=eval_tf)
    return DatasetBundle(
        train=train,
        val=val,
        test=test,
        class_names=list(train.classes),
        source=source,
        root=str(root),
    )


def _synthetic_bundle(config: DataConfig, train_tf: Any, eval_tf: Any) -> DatasetBundle:
    classes = config.classes or ["cat", "dog", "bird"]
    per_class = config.per_class or 12
    if per_class < 3:
        raise ValueError("synthetic data needs per_class >= 3")
    generated = make_synthetic_imagefolder(
        config.root,
        classes=classes,
        per_class=per_class,
        size=max(48, config.image_size),
        splits=(0.7, 0.15, 0.15),
        seed=config.seed,
    )
    return _load_imagefolder_splits(Path(generated["root"]), "synthetic", train_tf, eval_tf)


def _balanced_indices(
    targets: list[int],
    classes: list[int],
    per_class: int | None,
    rng: torch.Generator,
) -> list[int]:
    by_class: dict[int, list[int]] = {cid: [] for cid in classes}
    for index, target in enumerate(targets):
        if target in by_class:
            by_class[target].append(index)
    chosen: list[int] = []
    for cid in classes:
        items = by_class[cid]
        order = torch.randperm(len(items), generator=rng).tolist()
        shuffled = [items[pos] for pos in order]
        chosen.extend(shuffled[:per_class] if per_class else shuffled)
    return chosen


def _cifar_bundle(config: DataConfig, train_tf: Any, eval_tf: Any) -> DatasetBundle:
    root = Path(config.root)
    try:
        train_base = datasets.CIFAR10(
            root=str(root), train=True, download=config.download, transform=None
        )
        test_base = datasets.CIFAR10(
            root=str(root), train=False, download=config.download, transform=None
        )
    except RuntimeError as exc:
        raise RuntimeError(
            f"CIFAR-10 unavailable under {root}; enable download or use smoke data"
        ) from exc

    rng = torch.Generator().manual_seed(config.seed)
    classes = list(range(len(train_base.classes)))
    train_pool = _balanced_indices(list(train_base.targets), classes, config.per_class, rng)
    test_cap = config.per_class if config.per_class is None else max(1, config.per_class // 5)
    test_pool = _balanced_indices(list(test_base.targets), classes, test_cap, rng)

    order = torch.randperm(len(train_pool), generator=rng).tolist()
    shuffled = [train_pool[pos] for pos in order]
    n_val = max(1, int(len(shuffled) * config.val_fraction))

    train = TransformSubset(train_base, shuffled[n_val:], train_tf)
    val = TransformSubset(train_base, shuffled[:n_val], eval_tf)
    test = TransformSubset(test_base, test_pool, eval_tf)
    logger.info("CIFAR-10: %d train, %d val, %d test", len(train), len(val), len(test))
    return DatasetBundle(
        train=train,
        val=val,
        test=test,
        class_names=list(train_base.classes),
        source="cifar10",
        root=str(root),
    )


def build_datasets(config: DataConfig, model_name: str, pretrained: bool) -> DatasetBundle:
    """Build train, validation, and test splits for one DataConfig."""
    train_tf = build_transforms(model_name, config.image_size, train=True, pretrained=pretrained)
    eval_tf = build_transforms(model_name, config.image_size, train=False, pretrained=pretrained)
    if config.source == "synthetic":
        return _synthetic_bundle(config, train_tf, eval_tf)
    if config.source == "cifar10":
        return _cifar_bundle(config, train_tf, eval_tf)
    if config.source == "imagefolder":
        return _load_imagefolder_splits(Path(config.root), "imagefolder", train_tf, eval_tf)
    raise ValueError(f"unknown data source {config.source!r}")


def imagefolder_bundle(
    root: str | Path,
    image_size: int = 32,
    *,
    model_name: str = "small_cnn",
    pretrained: bool = False,
) -> DatasetBundle:
    """Load an existing train, val, test folder tree."""
    train_tf = build_transforms(model_name, image_size, train=True, pretrained=pretrained)
    eval_tf = build_transforms(model_name, image_size, train=False, pretrained=pretrained)
    return _load_imagefolder_splits(Path(root), "imagefolder", train_tf, eval_tf)


def make_loader(
    dataset: Dataset[Any],
    batch_size: int,
    *,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 42,
) -> DataLoader[Any]:
    """Build a seeded DataLoader for one dataset split."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def make_loaders(
    bundle: DatasetBundle,
    batch_size: int,
    *,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 42,
) -> dict[str, DataLoader[Any]]:
    """Build train, validation, and test DataLoaders."""
    return {
        split: make_loader(
            getattr(bundle, split),
            batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            seed=seed,
        )
        for split in ("train", "val", "test")
    }


def first_batch(loader: DataLoader[Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the first batch of images and labels from a loader."""
    images, labels = next(iter(loader))
    return images, labels
