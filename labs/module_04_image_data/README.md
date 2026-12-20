# Module 4 — Image Data Preparation and Processing

Build a clean, auditable, leakage-free image dataset from raw pixels through
quality checks and transforms (`imgprep` package + five interactive notebooks).

## Learning Objectives

- Inspect pixel arrays, `(H, W, 3)` vs `(N, 3, H, W)` shapes, `uint8`/`float32` scaling, and `RGB` vs `BGR` channel order.
- Build `ImageFolder` pools with `labels.csv` provenance and compare classification, detection box, and trimap segmentation labels.
- Clean corrupt/duplicate/tiny images non-destructively, compare stratified vs group-aware splits, quantify group leakage, build `torchvision.transforms.v2` pipelines, and audit quality flags.

## Labs Included

1. **Lab 4.1 — Image Representation:** [`labs/lab_4_1_image_representation.ipynb`](labs/lab_4_1_image_representation.ipynb) — Pixel grids, RGB/grayscale channels, HWC/CHW/NCHW shapes, BGR pitfall, and shape quiz.
2. **Lab 4.2 — Collection & Labelling:** [`labs/lab_4_2_collection_labeling.ipynb`](labs/lab_4_2_collection_labeling.ipynb) — `ImageFolder` build, `labels.csv`, and classification/detection/segmentation trimaps.
3. **Lab 4.3 — Cleaning & Splitting:** [`labs/lab_4_3_cleaning_splitting.ipynb`](labs/lab_4_3_cleaning_splitting.ipynb) — Corrupt/duplicate/dHash cleaning, stratified vs group splits, and leakage inflation demo.
4. **Lab 4.4 — Transforms & Augmentation:** [`labs/lab_4_4_transforms_augmentation.ipynb`](labs/lab_4_4_transforms_augmentation.ipynb) — Train-only `(mean, std)`, resize strategies, augmentation gallery, and deterministic eval loader.
5. **Lab 4.5 — Quality Checks:** [`labs/lab_4_5_quality_checks.ipynb`](labs/lab_4_5_quality_checks.ipynb) — Brightness, Laplacian sharpness, `quality.csv`, and 24-image review contact sheet.

## Setup & Running 

Dependencies are declared in [`pyproject.toml`](pyproject.toml) and managed from `labs/` with `uv`:

```bash
cd ..
uv sync --all-packages
uv run jupyter lab
```

To run unit tests, notebook validation, and lint checks from `module_04_image_data/`:

```bash
make test
make lint
```

All labs run offline on CPU using synthetic images (see [`docs/DATA.md`](docs/DATA.md) for optional Oxford-IIIT Pet usage).
