"""Image dataset preparation tools (handbook Module 4).

The package follows the handbook's order:

* :mod:`imgprep.build` collects images into a flat ``raw/`` pool and writes
  ``labels.csv``.
* :mod:`imgprep.clean` finds corrupt files, exact duplicates, near-duplicates
  and tiny images without ever editing the raw files.
* :mod:`imgprep.split` makes stratified or group-aware 70/15/15 splits and
  checks leakage.
* :mod:`imgprep.transforms` builds torchvision v2 pipelines and augmentation
  figures.
* :mod:`imgprep.quality` computes brightness, sharpness and size flags.
* :mod:`imgprep.report` writes the human-readable data quality report.
"""

from imgprep.build import build_dataset, build_from_folder, build_pets, build_synthetic
from imgprep.clean import (
    CleanReport,
    clean_dataset,
    dhash,
    dhash_distance,
    find_near_duplicates,
    verify_image,
)
from imgprep.io import IMAGE_SUFFIXES, iter_images, load_array, load_rgb, sha256
from imgprep.quality import QualityThresholds, analyse_image, quality_table
from imgprep.split import (
    LeakageError,
    assert_no_leakage,
    check_leakage,
    group_split,
    materialize_splits,
    stratified_split,
)
from imgprep.transforms import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    compute_mean_std,
    eval_transforms,
    train_transforms,
)

__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "IMAGE_SUFFIXES",
    "CleanReport",
    "LeakageError",
    "QualityThresholds",
    "analyse_image",
    "assert_no_leakage",
    "build_dataset",
    "build_from_folder",
    "build_pets",
    "build_synthetic",
    "check_leakage",
    "clean_dataset",
    "compute_mean_std",
    "dhash",
    "dhash_distance",
    "eval_transforms",
    "find_near_duplicates",
    "group_split",
    "iter_images",
    "load_array",
    "load_rgb",
    "materialize_splits",
    "quality_table",
    "sha256",
    "stratified_split",
    "train_transforms",
    "verify_image",
]

__version__ = "1.0.0"
