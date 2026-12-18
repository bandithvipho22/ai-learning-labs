"""Lab 4.2: three label types from one photo (thin CLI over ``imgprep.label_types``)."""

from __future__ import annotations

import argparse
from pathlib import Path

from imgprep.label_types import (
    bbox_from_mask,
    class_from_mask,
    colourised_trimap,
    draw_label_types,
    mask_overlay,
    synthetic_pair,
)
from PIL import Image

__all__ = [
    "bbox_from_mask",
    "class_from_mask",
    "colourised_trimap",
    "draw_label_types",
    "mask_overlay",
    "synthetic_pair",
]

MODULE_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = MODULE_ROOT / "outputs" / "lab_4_2"


def load_real_sample(download: bool = True) -> tuple[Image.Image, Image.Image]:
    """Load one Oxford-IIIT Pet image and trimap."""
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
    print(f"Figure : {result['figure']}")
    print(f"Class  : {result['label']} (pet share {result['pet_share']:.1%})")
    print(f"Box    : {result['box']}")
    return 0 if result["box"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
