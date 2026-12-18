"""Reusable label-type helpers for Lesson 4.2: classification, detection and segmentation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from labkit.data import make_synthetic_image
from labkit.plotting import save_figure, set_style
from PIL import Image, ImageDraw

MASK_COLOURS: dict[int, tuple[int, int, int, int]] = {
    1: (112, 173, 71, 150),  # pet: green
    2: (46, 117, 182, 90),  # background: blue
    3: (255, 192, 0, 170),  # border: amber
}


def bbox_from_mask(mask: Image.Image | np.ndarray) -> tuple[int, int, int, int] | None:
    """Return ``(left, top, right, bottom)`` of pet pixels (value 1), or ``None``."""
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[:, :, 0]
    rows, columns = np.where(array == 1)
    if rows.size == 0:
        return None
    return int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())


def class_from_mask(mask: Image.Image | np.ndarray) -> str:
    """Return ``"pet_present"`` if at least 1% of pixels are pet, else ``"background_only"``."""
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[:, :, 0]
    share = float((array == 1).mean())
    return "pet_present" if share >= 0.01 else "background_only"


def mask_overlay(image: Image.Image, mask: Image.Image | np.ndarray) -> np.ndarray:
    """Blend a coloured trimap over an RGB image."""
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[:, :, 0]
    overlay = base.copy()
    for value, colour in MASK_COLOURS.items():
        selection = array == value
        alpha = colour[3] / 255.0
        for channel in range(3):
            overlay[selection, channel] = (1 - alpha) * overlay[
                selection, channel
            ] + alpha * colour[channel]
    return overlay.clip(0, 255).astype(np.uint8)


def colourised_trimap(mask: Image.Image | np.ndarray) -> np.ndarray:
    """Convert a trimap into an RGB image with the teaching palette."""
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[:, :, 0]
    result = np.zeros((*array.shape, 3), dtype=np.uint8)
    for value, colour in MASK_COLOURS.items():
        result[array == value] = colour[:3]
    return result


def synthetic_pair(size: int = 160) -> tuple[Image.Image, Image.Image]:
    """Return a synthetic image and a trimap with all three values (pet, background, border)."""
    image = make_synthetic_image(size=size, class_index=2, seed=4)
    mask = Image.new("L", (size, size), 2)
    draw = ImageDraw.Draw(mask)
    margin = size // 5
    outer = (margin, margin + 10, size - margin, size - 10)
    inner = (margin + 12, margin + 22, size - margin - 12, size - 22)
    draw.ellipse(outer, fill=3)
    draw.ellipse(inner, fill=1)
    return image, mask


def draw_label_types(image: Image.Image, mask: Image.Image, out_path: str | Path) -> dict:
    """Draw classification, segmentation, detection box and overlay panels to ``out_path``."""
    box = bbox_from_mask(mask)
    label = class_from_mask(mask)
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[:, :, 0]
    share = float((array == 1).mean())

    set_style()
    figure, axes = plt.subplots(1, 4, figsize=(15, 4))
    axes[0].imshow(image)
    axes[0].set_title(f"Photo\nclass label: {label}")
    axes[1].imshow(colourised_trimap(mask))
    axes[1].set_title("Segmentation mask\n1 pet, 2 background, 3 border")
    axes[2].imshow(image)
    if box is not None:
        left, top, right, bottom = box
        axes[2].add_patch(
            plt.Rectangle(
                (left, top),
                right - left,
                bottom - top,
                fill=False,
                edgecolor="#c55a11",
                linewidth=2.5,
            )
        )
    axes[2].set_title(f"Detection box from mask\n{box}")
    axes[3].imshow(mask_overlay(image, mask))
    axes[3].set_title(f"Mask overlay\npet pixels: {share:.1%}")
    for axis in axes:
        axis.axis("off")
    figure.suptitle("One photo, three label types", fontsize=13, fontweight="bold")
    destination = save_figure(figure, out_path)
    return {"label": label, "box": box, "pet_share": share, "figure": str(destination)}
