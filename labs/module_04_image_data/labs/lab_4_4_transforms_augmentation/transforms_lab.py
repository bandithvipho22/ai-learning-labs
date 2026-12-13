"""Lab 4.4: resize, normalise and augment with torchvision.transforms.v2.

Run from the module folder::

    python labs/lab_4_4_transforms_augmentation/transforms_lab.py

Writes to ``outputs/lab_4_4/``:

* ``augmentation_gallery.png`` - eight label-preserving changes;
* ``resize_strategies.png`` - squash, centre crop and pad;
* ``normalisation_histograms.png`` - before and after;
* ``mean_std.json`` - statistics from the training split only.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import torch
from imgprep.build import build_synthetic
from imgprep.io import load_rgb
from imgprep.split import stratified_split
from imgprep.transforms import (
    augmentation_gallery,
    batch_report,
    compute_mean_std,
    eval_transforms,
    normalisation_histograms,
    resize_strategies,
    train_transforms,
)
from torch.utils.data import DataLoader
from torchvision import datasets

MODULE_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = MODULE_ROOT / "outputs" / "lab_4_4"


def main() -> int:
    """Run the transform demonstrations."""
    dataset = OUTPUT / "dataset"
    if dataset.exists():
        shutil.rmtree(dataset)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    build_synthetic(dataset, per_class=20, size=96, seed=5)

    labels = pd.read_csv(dataset / "labels.csv")
    planned = stratified_split(labels, seed=42)
    train_rows = planned[planned["split"] == "train"]
    train_paths = [dataset / str(item) for item in train_rows["file"]]
    mean, std = compute_mean_std(train_paths, image_size=64)
    print("Training-split statistics (never validation or test)")
    print(f"  mean: {mean}")
    print(f"  std : {std}")
    (OUTPUT / "mean_std.json").write_text(
        json.dumps({"mean": mean, "std": std, "images": len(train_paths)}, indent=2) + "\n",
        encoding="utf-8",
    )

    sample_image = load_rgb(train_paths[0])
    gallery = augmentation_gallery(sample_image, OUTPUT / "augmentation_gallery.png", seed=1)
    resize = resize_strategies(sample_image, 64, OUTPUT / "resize_strategies.png")
    histograms = normalisation_histograms(
        sample_image,
        OUTPUT / "normalisation_histograms.png",
        mean=mean,
        std=std,
    )
    print(f"\nGallery    : {gallery}")
    print(f"Resize     : {resize}")
    print(f"Histograms : {histograms}")

    dataset_object = datasets.ImageFolder(dataset / "raw", transform=eval_transforms(64))
    loader = DataLoader(dataset_object, batch_size=8, shuffle=False, num_workers=0)
    report = batch_report(loader)
    print("\nOne DataLoader batch")
    print(f"  shape     : {report['shape']}")
    print(f"  dtype     : {report['dtype']}")
    print(f"  min / max : {report['min']} / {report['max']}")
    print(f"  mean      : {report['mean']}")
    print(f"  labels    : {report['labels']}")
    torch.manual_seed(0)
    train_pipeline = train_transforms(64)
    augmented = train_pipeline(sample_image)
    print(
        f"\ntrain_transforms output: {tuple(augmented.shape)}, "
        f"{augmented.dtype}, range {augmented.min():.2f}..{augmented.max():.2f}"
    )
    print(
        "\nRemember: random steps belong to training only. Validation and test use "
        "eval_transforms, which is deterministic."
    )

    (OUTPUT / "batch_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
