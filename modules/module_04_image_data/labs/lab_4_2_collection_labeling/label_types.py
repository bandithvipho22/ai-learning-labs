"""Lab 4.2: three label types from one photo.

Classification (one label), detection (a box) and segmentation (a mask) are
three ways to describe the same picture. Oxford-IIIT Pet supplies trimap masks:

* value 1 - the pet;
* value 2 - background;
* value 3 - the boundary around the pet.

Default mode downloads the segmentation data::

    python labs/lab_4_2_collection_labeling/label_types.py

Offline demonstration with a synthetic image and mask::

    python labs/lab_4_2_collection_labeling/label_types.py --smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from labkit.data import make_synthetic_image
from labkit.plotting import save_figure, set_style
from PIL import Image, ImageDraw

MODULE_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = MODULE_ROOT / "outputs" / "lab_4_2"
MASK_COLOURS = {
    1: (112, 173, 71, 150),  # pet: green
    2: (46, 117, 182, 90),  # background: blue
    3: (255, 192, 0, 170),  # border: amber
}


def bbox_from_mask(mask: Image.Image | np.ndarray) -> tuple[int, int, int, int] | None:
    """Return the bounding box of the pet pixels (value 1).

    Args:
        mask: Trimap as a PIL image or 2-D array.

    Returns:
        ``(left, top, right, bottom)`` inclusive, or ``None`` when no pet pixel
        exists.
    """
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[:, :, 0]
    rows, columns = np.where(array == 1)
    if rows.size == 0:
        return None
    return int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())


def class_from_mask(mask: Image.Image | np.ndarray) -> str:
    """Return a simple class label derived from the mask.

    Args:
        mask: Trimap as a PIL image or 2-D array.

    Returns:
        ``"pet_present"`` when at least one per cent of pixels are pet,
        otherwise ``"background_only"``.
    """
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[:, :, 0]
    share = float((array == 1).mean())
    return "pet_present" if share >= 0.01 else "background_only"


def mask_overlay(image: Image.Image, mask: Image.Image | np.ndarray) -> np.ndarray:
    """Blend a coloured trimap over an RGB image.

    Args:
        image: Original RGB image.
        mask: Trimap as a PIL image or 2-D array.

    Returns:
        HWC uint8 overlay image.
    """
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
    """Return a synthetic image and a trimap with all three values."""
    image = make_synthetic_image(size=size, class_index=2, seed=4)
    mask = Image.new("L", (size, size), 2)
    draw = ImageDraw.Draw(mask)
    margin = size // 5
    outer = (margin, margin + 10, size - margin, size - 10)
    inner = (margin + 12, margin + 22, size - margin - 12, size - 22)
    draw.ellipse(outer, fill=3)
    draw.ellipse(inner, fill=1)
    return image, mask


def load_real_sample(download: bool = True) -> tuple[Image.Image, Image.Image]:
    """Load one Oxford-IIIT Pet image and trimap.

    Args:
        download: Download the dataset when missing.

    Returns:
        Tuple of RGB image and trimap.

    Raises:
        RuntimeError: If no sample contains pet pixels.
    """
    from torchvision.datasets import OxfordIIITPet

    dataset = OxfordIIITPet(
        root=str(MODULE_ROOT / "data" / "downloads"),
        split="trainval",
        target_types="segmentation",
        download=download,
    )
    for image, mask in dataset:
        if bbox_from_mask(mask) is not None:
            return image, mask
    raise RuntimeError("No Oxford-IIIT Pet sample with pet pixels was found")


def draw_label_types(image: Image.Image, mask: Image.Image, out_path: Path) -> dict:
    """Draw the three label types and return the derived labels.

    Args:
        image: RGB image.
        mask: Trimap.
        out_path: Destination PNG.

    Returns:
        Dictionary with class label, box and pet pixel share.
    """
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
    print(f"Figure : {destination}")
    print(f"Class  : {label} (pet share {share:.1%})")
    print(f"Box    : {box}")
    return {"label": label, "box": box, "pet_share": share, "figure": str(destination)}


def main() -> int:
    """Run the label-type demonstration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="synthetic image and mask")
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        image, mask = synthetic_pair()
        print("Synthetic trimap (no download).")
    else:
        image, mask = load_real_sample(download=not args.no_download)
        print("Oxford-IIIT Pet trimap sample.")

    print("\nLabel types")
    print("  classification: one label per image (cheapest to annotate)")
    print("  detection     : a box plus a label (10x more effort)")
    print("  segmentation  : a class for every pixel (10-50x more effort)")
    result = draw_label_types(image, mask, OUTPUT / "label_types.png")
    print(
        "\nRule of thumb: start with the cheapest label that answers the decision. "
        "A box or mask is only worth its cost if the decision needs location."
    )
    return 0 if result["box"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
