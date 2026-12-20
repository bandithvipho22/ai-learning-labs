"""torchvision v2 transforms, mean/std, augmentation and resize figures.

Rules from the handbook:

* training images may be randomly augmented; validation and test images never;
* normalisation uses the mean and standard deviation of the **training split**;
* a pretrained model needs the exact mean/std it was trained with (ImageNet:
  ``[0.485, 0.456, 0.406]`` / ``[0.229, 0.224, 0.225]``).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from torchvision.transforms import v2

logger = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def train_transforms(image_size: int = 224, augmentation: bool = True) -> Any:
    """Build the random training pipeline.

    Args:
        image_size: Output square side in pixels.
        augmentation: Include random crop, flip and colour jitter.

    Returns:
        A ``torchvision.transforms.v2.Compose`` object.
    """
    steps: list[Any] = [v2.ToImage()]
    if augmentation:
        steps.extend(
            [
                v2.RandomResizedCrop(image_size, scale=(0.7, 1.0), antialias=True),
                v2.RandomHorizontalFlip(p=0.5),
                v2.ColorJitter(brightness=0.2, contrast=0.2),
            ]
        )
    else:
        steps.append(v2.Resize((image_size, image_size), antialias=True))
    steps.extend(
        [
            v2.ToDtype(_v2_float(), scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return v2.Compose(steps)


def _v2_float() -> Any:
    """Return ``torch.float32`` without importing torch at module import time."""
    import torch

    return torch.float32


def eval_transforms(image_size: int = 224) -> Any:
    """Build the deterministic evaluation pipeline.

    Args:
        image_size: Output square side in pixels.

    Returns:
        A ``torchvision.transforms.v2.Compose`` object.
    """
    return v2.Compose(
        [
            v2.ToImage(),
            v2.Resize((image_size, image_size), antialias=True),
            v2.ToDtype(_v2_float(), scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def compute_mean_std(
    paths: Sequence[str | Path],
    image_size: int = 64,
) -> tuple[list[float], list[float]]:
    """Compute per-channel mean and standard deviation from image files.

    Pass **training images only**. Using validation or test images to compute
    normalisation statistics is a subtle form of leakage.

    Args:
        paths: Image files.
        image_size: Images are resized to this square before counting.

    Returns:
        Tuple ``(mean, std)`` with three floats each.

    Raises:
        ValueError: If no paths are given.
    """
    if not paths:
        raise ValueError("At least one image is required to compute mean/std")
    total = np.zeros(3, dtype=np.float64)
    total_squared = np.zeros(3, dtype=np.float64)
    pixels = 0
    for raw_path in paths:
        with Image.open(raw_path) as image:
            resized = image.convert("RGB").resize(
                (image_size, image_size), Image.Resampling.BILINEAR
            )
            array = np.asarray(resized, dtype=np.float64) / 255.0
        total += array.sum(axis=(0, 1))
        total_squared += (array**2).sum(axis=(0, 1))
        pixels += array.shape[0] * array.shape[1]
    mean = total / pixels
    variance = np.maximum(total_squared / pixels - mean**2, 0.0)
    std = np.sqrt(variance)
    return [round(float(value), 4) for value in mean], [round(float(value), 4) for value in std]


def denormalize(tensor: Any, mean: Sequence[float], std: Sequence[float]) -> Any:
    """Undo normalisation for display.

    Args:
        tensor: Tensor with shape ``(3, H, W)`` or ``(N, 3, H, W)``.
        mean: Per-channel mean used during normalisation.
        std: Per-channel standard deviation.

    Returns:
        A tensor clipped to ``0..1``.
    """
    import torch

    values = torch.as_tensor(tensor, dtype=torch.float32).clone()
    shape = (3, 1, 1) if values.dim() == 3 else (1, 3, 1, 1)
    mean_tensor = torch.tensor(list(mean), dtype=torch.float32).view(shape)
    std_tensor = torch.tensor(list(std), dtype=torch.float32).view(shape)
    return (values * std_tensor + mean_tensor).clamp(0.0, 1.0)


def _to_display(tensor: Any) -> np.ndarray:
    """Convert a CHW float tensor to HWC uint8 for matplotlib."""
    array = tensor.detach().cpu().numpy()
    if array.ndim == 4:
        array = array[0]
    array = np.transpose(array[:3], (1, 2, 0))
    return (np.clip(array, 0.0, 1.0) * 255).astype(np.uint8)


def augmentation_gallery(
    image: Image.Image,
    path: str | Path,
    seed: int = 0,
) -> Path:
    """Draw eight label-preserving augmentations of one image.

    Args:
        image: Source PIL image.
        path: Destination PNG.
        seed: Noise seed.

    Returns:
        The written path.
    """
    import matplotlib.pyplot as plt
    from labkit.plotting import save_figure, set_style

    set_style()
    base = v2.functional.to_dtype(v2.functional.to_image(image.convert("RGB")), scale=True)
    height, width = base.shape[-2:]
    generator = np.random.default_rng(seed)
    noise = base + np.asarray(generator.normal(0, 0.04, base.shape), dtype=np.float32)
    variants = [
        ("Original", base),
        ("Horizontal flip", v2.functional.horizontal_flip(base)),
        ("Rotate 15 deg", v2.functional.rotate(base, 15)),
        (
            "Random crop 70%",
            v2.functional.resized_crop(
                base,
                int(height * 0.15),
                int(width * 0.15),
                int(height * 0.7),
                int(width * 0.7),
                size=[height, width],
                antialias=True,
            ),
        ),
        ("Brightness 1.3", v2.functional.adjust_brightness(base, 1.3).clamp(0, 1)),
        ("Contrast 1.3", v2.functional.adjust_contrast(base, 1.3).clamp(0, 1)),
        (
            "Gaussian blur",
            v2.functional.gaussian_blur(base, kernel_size=[5, 5], sigma=[1.0, 1.0]),
        ),
        ("Gaussian noise", noise.clamp(0, 1)),
    ]
    figure, axes = plt.subplots(2, 4, figsize=(12, 6.4))
    for axis, (title, tensor) in zip(axes.flatten(), variants, strict=True):
        axis.imshow(_to_display(tensor))
        axis.set_title(title)
        axis.axis("off")
    figure.suptitle("One image, eight safe augmentations", fontsize=13, fontweight="bold")
    destination = save_figure(figure, path)
    logger.info("Saved augmentation gallery to %s", destination)
    return destination


def resize_strategies(image: Image.Image, size: int, path: str | Path) -> Path:
    """Draw the squash, centre-crop and pad resize strategies.

    Args:
        image: Source PIL image.
        size: Target square side.
        path: Destination PNG.

    Returns:
        The written path.
    """
    import matplotlib.pyplot as plt
    from labkit.plotting import save_figure, set_style

    set_style()
    base = v2.functional.to_image(image.convert("RGB"))

    squash = v2.functional.resize(base, [size, size], antialias=True)
    resized = v2.functional.resize(base, [size], antialias=True)
    cropped = v2.functional.center_crop(resized, [size, size])

    _, orig_h, orig_w = base.shape
    scale = size / max(orig_h, orig_w)
    fit_h, fit_w = max(1, round(orig_h * scale)), max(1, round(orig_w * scale))
    fitted = v2.functional.resize(base, [fit_h, fit_w], antialias=True)
    pad_left = (size - fit_w) // 2
    pad_right = size - fit_w - pad_left
    pad_top = (size - fit_h) // 2
    pad_bottom = size - fit_h - pad_top
    padded = v2.functional.pad(
        fitted,
        [pad_left, pad_top, pad_right, pad_bottom],
        fill=128,
    )

    panels = [
        ("Original", base),
        ("Squash: distorts", squash),
        ("Centre crop: may cut", cropped),
        ("Pad: keeps all", padded),
    ]
    figure, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    for axis, (title, tensor) in zip(axes, panels, strict=True):
        array = tensor.detach().cpu().numpy()
        if array.ndim == 3 and array.shape[0] in (1, 3):
            array = np.transpose(array[:3], (1, 2, 0))
        axis.imshow(array.astype(np.uint8))
        axis.set_title(f"{title}\n{tensor.shape[-2]}x{tensor.shape[-1]}")
        axis.axis("off")
    figure.suptitle("Three ways to reach a square input", fontsize=13, fontweight="bold")
    destination = save_figure(figure, path)
    logger.info("Saved resize comparison to %s", destination)
    return destination


def normalisation_histograms(
    image: Image.Image,
    path: str | Path,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> Path:
    """Draw per-channel histograms before and after normalisation.

    Args:
        image: Source PIL image.
        path: Destination PNG.
        mean: Per-channel mean.
        std: Per-channel standard deviation.

    Returns:
        The written path.
    """
    import matplotlib.pyplot as plt
    from labkit.plotting import PALETTE, save_figure, set_style

    set_style()
    before = v2.functional.to_dtype(v2.functional.to_image(image.convert("RGB")), scale=True)
    after = v2.functional.normalize(before, mean=list(mean), std=list(std))
    figure, axes = plt.subplots(2, 3, figsize=(12, 5.6))
    names = ("Red", "Green", "Blue")
    for channel in range(3):
        before_values = before[channel].flatten().numpy()
        after_values = after[channel].flatten().numpy()
        axes[0, channel].hist(before_values, bins=40, color=PALETTE[channel])
        axes[0, channel].set_title(f"{names[channel]} before")
        axes[0, channel].set_xlim(0, 1)
        axes[1, channel].hist(after_values, bins=40, color=PALETTE[channel])
        axes[1, channel].set_title(f"{names[channel]} after")
    figure.suptitle(
        "Normalisation changes the scale, not the story", fontsize=13, fontweight="bold"
    )
    destination = save_figure(figure, path)
    logger.info("Saved normalisation histograms to %s", destination)
    return destination


def batch_report(loader: Any) -> dict[str, Any]:
    """Summarise the first batch from a DataLoader.

    Args:
        loader: A torch ``DataLoader`` yielding ``(images, labels)``.

    Returns:
        Dictionary with shape, dtype, value range, per-channel mean/std and the
        number of images. This is the handbook's "print one batch" check.
    """
    images, labels = next(iter(loader))
    values = images.detach().float()
    return {
        "shape": list(images.shape),
        "dtype": str(images.dtype),
        "min": round(float(values.min()), 4),
        "max": round(float(values.max()), 4),
        "mean": [round(float(item), 4) for item in values.mean(dim=(0, 2, 3))],
        "std": [round(float(item), 4) for item in values.std(dim=(0, 2, 3))],
        "labels": [int(item) for item in labels[:8]],
        "batch_size": int(images.shape[0]),
    }


__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "augmentation_gallery",
    "batch_report",
    "compute_mean_std",
    "denormalize",
    "eval_transforms",
    "normalisation_histograms",
    "resize_strategies",
    "train_transforms",
]
