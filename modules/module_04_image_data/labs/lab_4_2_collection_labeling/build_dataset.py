"""Lab 4.2: collect a mini Oxford-IIIT Pet dataset and show its labels.

Default (downloads about 800 MB once)::

    python labs/lab_4_2_collection_labeling/build_dataset.py --per-class 200

Five breeds instead of cat/dog::

    python labs/lab_4_2_collection_labeling/build_dataset.py --breeds 5 --per-class 60

No network::

    python labs/lab_4_2_collection_labeling/build_dataset.py --smoke
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
from imgprep.build import BREED_CLASSES, build_pets, build_synthetic
from labkit.data import imagefolder_counts
from labkit.plotting import save_figure, set_style
from PIL import Image
from torchvision import datasets

MODULE_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = MODULE_ROOT / "outputs" / "lab_4_2"


def preview(dataset_root: Path, out_path: Path, per_class: int = 4) -> Path:
    """Draw a balanced preview grid from the raw pool.

    Args:
        dataset_root: Workspace containing ``raw/`` and ``labels.csv``.
        out_path: Destination PNG.
        per_class: Images shown per class.

    Returns:
        The written path.
    """
    import pandas as pd

    labels = pd.read_csv(dataset_root / "labels.csv")
    chosen = (
        labels.groupby("label", group_keys=False)
        .head(per_class)
        .sort_values(["label", "file"])
        .reset_index(drop=True)
    )
    set_style()
    figure, axes = plt.subplots(1, len(chosen), figsize=(2.1 * len(chosen), 2.8))
    axes_list = list(axes) if len(chosen) > 1 else [axes]
    for axis, row in zip(axes_list, chosen.to_dict("records"), strict=True):
        with Image.open(dataset_root / str(row["file"])) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(
            f"{row['label']}\n{Path(str(row['file'])).name}\n{row['camera']}",
            fontsize=8,
        )
        axis.axis("off")
    figure.suptitle("One folder per class: the ImageFolder promise", fontsize=12)
    return save_figure(figure, out_path)


def imagefolder_demo(raw_root: Path) -> None:
    """Print the ImageFolder mapping a model would see."""
    dataset = datasets.ImageFolder(raw_root)
    print("\nImageFolder view of raw/")
    print(f"  classes      : {dataset.classes}")
    print(f"  class_to_idx : {dataset.class_to_idx}")
    print(f"  images       : {len(dataset)}")
    for index in range(min(3, len(dataset))):
        _, label = dataset[index]
        print(f"  sample {index}: integer label {label} -> {dataset.classes[label]}")


def main() -> int:
    """Build the dataset and print its labels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=200)
    parser.add_argument("--breeds", type=int, choices=[2, 5], default=2)
    parser.add_argument("--smoke", action="store_true", help="synthetic images, no download")
    parser.add_argument("--dest", default=None)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        dest = Path(args.dest) if args.dest else OUTPUT / "dataset_smoke"
        if dest.exists():
            shutil.rmtree(dest)
        summary = build_synthetic(dest, per_class=min(args.per_class, 24), size=96)
        print("Synthetic smoke dataset (no network).")
    else:
        breeds = args.breeds == 5
        classes = list(BREED_CLASSES) if breeds else ["cat", "dog"]
        dest = (
            Path(args.dest)
            if args.dest
            else (MODULE_ROOT / "data" / ("pets_breeds" if breeds else "pets_binary"))
        )
        summary = build_pets(
            dest,
            download_root=MODULE_ROOT / "data" / "downloads",
            per_class=args.per_class,
            classes=classes,
            breeds=breeds,
            download=not args.no_download,
        )
        print(f"Dataset: {'five breeds' if breeds else 'cat vs dog'}")

    print(f"Destination : {summary['dest'] if 'dest' in summary else summary['root']}")
    print(f"Classes     : {summary['classes']}")
    print(f"Counts      : {summary['counts']}")
    print(f"Labels CSV  : {summary['labels_path']}")

    import pandas as pd

    labels = pd.read_csv(summary["labels_path"])
    print("\nlabels.csv (first 5 rows)")
    print(labels.head(5).to_string(index=False))
    print(f"\nColumns: {list(labels.columns)}")
    print(f"Images per class: {imagefolder_counts(dest / 'raw')}")

    imagefolder_demo(dest / "raw")
    path = preview(dest, OUTPUT / "dataset_preview.png")
    print(f"\nPreview grid: {path}")
    print(
        "\nNote the source, date, camera and annotator columns: this CSV is the "
        "story of every image and makes later audits possible."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
