# Module 4 — Image Data Preparation and Processing

[![Python](https://img.shields.io/badge/python-3.10%2B-1f4e79)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-c55a11)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-70ad47)](../../docs/LICENSE)

Build a clean, correctly labelled and correctly split image dataset: read the
pixels, find the broken copies, split without leakage, transform for training
and flag suspicious images for a human.

---

## 1. What this module is

A model never sees a photograph, only numbers. This module follows one dataset
from raw pixels to a training-ready ImageFolder tree:

```text
build -> clean -> split -> quality -> report
```

The package is called `imgprep`. The whole smoke path runs on synthetic images
in about 15 seconds on a CPU. The real path downloads Oxford-IIIT Pet once.

## 2. What you will learn

| Handbook lesson | You will be able to |
|---|---|
| 4.1 Digital image representation | Read pixels and channels, distinguish `(H, W, 3)` / `(3, H, W)` / `(N, 3, H, W)`, uint8 vs float, BGR vs RGB, NumPy vs tensor. |
| 4.2 Collection, labeling, organisation | Build an ImageFolder dataset, write labels.csv with source/date/camera/annotator, understand class, box and mask labels from trimaps. |
| 4.3 Cleaning and splitting | Detect corrupt files, exact and near-duplicates, tiny images; split 70/15/15 stratified or group-aware; prove no leakage; see how leakage inflates accuracy. |
| 4.4 Resize, normalise, augment | Build v2 pipelines, compute mean/std from the training split only, compare resize strategies, show an augmentation gallery and a batch report. |
| 4.5 Quality checks | Compute brightness, Laplacian sharpness, size and aspect; flag a shortlist; review a 24-image contact sheet. |

Vocabulary: pixel, channel, shape, dtype, ImageFolder, label, trimap, duplicate,
near-duplicate, leakage, stratified, group-aware, augmentation, normalisation,
brightness, sharpness.

## 3. Prerequisites and hardware

- Python 3.10 or newer (tested on 3.13), `../shared/labkit` installed.
- **Runs on an 8 GB GPU or CPU.** This module is CPU-only: no training, no GPU
  memory. Peak RAM stays below 1 GB for the smoke path.
- Full Oxford-IIIT Pet: about 800 MB of disk and one network connection.
- No GPU is needed and no model is trained here.

## 4. Quick start

```bash
# from the repository root, once
uv sync --all-packages

cd labs/module_04_image_data
uv sync --all-packages

# synthetic end-to-end run: no download, under 3 minutes
uv run python -m imgprep.cli smoke

# first lab: see the numbers behind a pixel
uv run python labs/lab_4_1_image_representation/pixel_lab.py
```

Windows PowerShell, without `make`:

```powershell
uv sync --all-packages
uv run python -m pytest tests -q
uv run python -m ruff check .
uv run python -m ruff format --check .
uv run python -m imgprep.cli smoke
```

The real dataset (downloads once; not run in CI):

```bash
uv run python -m imgprep.cli prepare-data --config configs/pets_binary.yaml
```

`make` targets: `setup`, `setup-ci`, `check-env`, `smoke`, `test`, `lint`,
`run-all`, `clean`.

## 5. Project structure

```text
module_04_image_data/
├── README.md                     # this file
├── Makefile                      # setup, test, lint, smoke, run-all
├── pyproject.toml                # makes `uv run python -m imgprep.cli` work
├── configs/
│   ├── pets_binary.yaml          # 200/class cat vs dog, downloads once
│   ├── pets_breeds.yaml          # five breeds, downloads once
│   └── smoke.yaml                # synthetic, fully local
├── docs/DATA.md                  # Oxford-IIIT Pet licence, URL and citation
├── data/.gitkeep                 # downloads live here (ignored by git)
├── outputs/.gitkeep              # figures and reports
├── src/imgprep/
│   ├── io.py                     # RGB loading, hashing, CSV helpers
│   ├── build.py                  # flat raw pool + labels.csv
│   ├── label_types.py            # classification, detection box & trimap mask helpers
│   ├── clean.py                  # verify, sha256, dHash, tiny images, audit log
│   ├── split.py                  # stratified/group-aware split + leakage check
│   ├── leak_demo.py              # random vs group-aware split leakage experiment
│   ├── transforms.py             # v2 pipelines, mean/std, galleries, batch report
│   ├── quality.py                # brightness, Laplacian variance, flags, contact sheet
│   ├── report.py                 # markdown data quality report + figures
│   └── cli.py                    # prepare-data | build | clean | split | quality | report | smoke
├── labs/
│   ├── lab_4_1_image_representation/   # script + notebooks/ + shape quiz
│   ├── lab_4_2_collection_labeling/    # pets builder, three label types
│   ├── lab_4_3_cleaning_splitting/     # cleaning, splits, leakage, deliberate leak
│   ├── lab_4_4_transforms_augmentation/# galleries, mean/std, DataLoader report
│   └── lab_4_5_quality_checks/         # quality.csv and contact sheet
└── tests/                        # synthetic-only, no network
```

## 6. Lab index

| Lab | Format | Handbook lesson | Command / Notebook | Time CPU | Time GPU | Peak memory |
|---|---|---|---|---|---|---|
| 4.1 Pixels and shapes | `Hybrid` | 4.1 | `uv run python labs/lab_4_1_image_representation/pixel_lab.py` & `labs/lab_4_1_image_representation/notebooks/image_representation.ipynb` | < 10 s | same (CPU) | < 300 MB RAM |
| 4.2 Build the dataset | `.py` | 4.2 | `uv run python labs/lab_4_2_collection_labeling/build_dataset.py --smoke` | < 15 s | same | < 300 MB |
| 4.2 Three label types | `Hybrid` | 4.2 | `uv run python labs/lab_4_2_collection_labeling/label_types.py --smoke` & `labs/lab_4_2_collection_labeling/notebooks/label_types.ipynb` | < 10 s | same | < 300 MB |
| 4.3 Clean | `.py` | 4.3 | `uv run python labs/lab_4_3_cleaning_splitting/clean_demo.py` | < 15 s | same | < 300 MB |
| 4.3 Split | `.py` | 4.3 | `uv run python labs/lab_4_3_cleaning_splitting/split_demo.py` | < 20 s | same | < 300 MB |
| 4.3 Leakage proof | `.py` | 4.3 | `uv run python labs/lab_4_3_cleaning_splitting/check_leakage.py` | < 15 s | same | < 300 MB |
| 4.3 Deliberate leak | `Hybrid` | 4.3 | `uv run python labs/lab_4_3_cleaning_splitting/deliberate_leak.py` & `labs/lab_4_3_cleaning_splitting/notebooks/deliberate_leak.ipynb` | < 20 s | same | < 500 MB |
| 4.4 Transforms | `Hybrid` | 4.4 | `uv run python labs/lab_4_4_transforms_augmentation/transforms_lab.py` & `labs/lab_4_4_transforms_augmentation/notebooks/transforms_and_augmentation.ipynb` | < 20 s | same | < 500 MB |
| 4.5 Quality | `Hybrid` | 4.5 | `uv run python labs/lab_4_5_quality_checks/quality_demo.py` & `labs/lab_4_5_quality_checks/notebooks/image_quality_audit.ipynb` | < 20 s | same | < 300 MB |
| Full pipeline | `.py` | 4.3-4.5 | `uv run python -m imgprep.cli prepare-data --config configs/pets_binary.yaml` | minutes | same | < 1 GB |

The pipeline never asks for CUDA, so peak GPU memory is 0 GB. The 8 GB contract
is met by not using the GPU at all.

## 7. Step-by-step instructions

### Lab 4.1 — See the numbers

```bash
uv run python labs/lab_4_1_image_representation/pixel_lab.py
```

The script prints an 8x8 red-channel patch with real numbers, then draws
`outputs/lab_4_1/pixel_grid.png`, `rgb_channels.png`, `grayscale.png` and
`bgr_pitfall.png`. It ends with a six-question shape quiz (6/6 expected).

The notebook `notebooks/image_representation.ipynb` repeats the lesson interactively. Its
outputs are cleared in git; run it yourself. It does not require OpenCV: the BGR
trap is shown by reversing an RGB array.

Key shapes: PIL/NumPy `(H, W, 3)` uint8; PyTorch image `(3, H, W)` float32;
batch `(N, 3, H, W)`. `permute(2, 0, 1)` converts HWC to CHW;
`unsqueeze(0)` adds the batch.

### Lab 4.2 — Build and label

Offline first:

```bash
uv run python labs/lab_4_2_collection_labeling/build_dataset.py --smoke
uv run python labs/lab_4_2_collection_labeling/label_types.py --smoke
```

The smoke build writes 24 images per class to
`outputs/lab_4_2/dataset_smoke/`, a preview grid, and prints the ImageFolder
mapping (`{'cat': 0, 'dog': 1}`). The real build downloads Oxford-IIIT Pet:

```bash
uv run python labs/lab_4_2_collection_labeling/build_dataset.py --per-class 200
uv run python labs/lab_4_2_collection_labeling/build_dataset.py --breeds 5 --per-class 60
```

`labels.csv` has six columns: `file,label,source,date,camera,annotator`. The
`--smoke` mode sets `source=synthetic`; real builds set
`source=oxford_iiit_pet`. The `label_types.py` demo derives a class from a
trimap, a box from the pet pixels, and draws a coloured mask overlay.

### Lab 4.3 — Clean, split, check leakage

```bash
uv run python labs/lab_4_3_cleaning_splitting/clean_demo.py
uv run python labs/lab_4_3_cleaning_splitting/split_demo.py
uv run python labs/lab_4_3_cleaning_splitting/check_leakage.py
uv run python labs/lab_4_3_cleaning_splitting/deliberate_leak.py
```

`clean_demo.py` injects one fault of each kind and removes exactly four: corrupt,
exact duplicate, near-duplicate, tiny. The raw folder's file count and total
bytes are identical before and after; only copies are written. The audit is
`cleaning_log.csv` with columns `file,label,action,reason,detail`.

`split_demo.py` splits the same pool two ways. Stratified keeps class balance but
shares 8 cameras across splits; group-aware keeps each camera whole. Both write
`train.csv`, `val.csv`, `test.csv` under `outputs/lab_4_3/splits/<strategy>/`.

`check_leakage.py` asserts the group split is clean, then plants a duplicate
file and a split camera and proves both are caught. `deliberate_leak.py` trains
the same logistic regression twice: a random split scores about 0.80 because
test photos are near-duplicates of training scenes, while a group split on
unseen scenes collapses to near chance. The chart is
`outputs/lab_4_3/deliberate_leak.png`.

### Lab 4.4 — Transform for training

```bash
uv run python labs/lab_4_4_transforms_augmentation/transforms_lab.py
```

The script computes mean/std from the **training rows only** (about
`[0.51, 0.41, 0.36]` on synthetic data), then writes
`augmentation_gallery.png`, `resize_strategies.png`,
`normalisation_histograms.png` and `batch_report.json`. The DataLoader batch is
`[8, 3, 64, 64]`, `torch.float32`, min about -1.8 and max about 2.6.

The three resize strategies are squash (distorts), centre crop (may cut the
subject) and pad (keeps everything, adds borders). Random steps belong to
training only; evaluation uses the deterministic pipeline.

### Lab 4.5 — Quality flags

```bash
uv run python labs/lab_4_5_quality_checks/quality_demo.py
```

Brightness is the mean grayscale value; sharpness is the variance of the
4-neighbour Laplacian. The demo injects corrupt, tiny, dark and blurry files and
writes `outputs/lab_4_5/quality.csv`, histograms and a contact sheet of the 24
most suspicious images. On the demo pool: 46 measured, 4 flagged
(`blurry`, `tiny`, `too_dark`, `unreadable`).

A flag is a request for human review, not a delete command. A blurry photo may
be exactly what the deployed camera produces.

### The full pipeline

```bash
uv run python -m imgprep.cli prepare-data --config configs/pets_binary.yaml
# or, locally:
uv run python -m imgprep.cli prepare-data --config configs/smoke.yaml --inject-problems
```

The five stages print their counts:

```text
build     : {'cat': 40, 'dog': 40} -> data/pets_binary/labels.csv
clean     : kept 82, removed 4 -> cleaning_log.csv
split     : {'train': 57, 'val': 12, 'test': 13}
quality   : 82 images, 2 flagged
report    : outputs/prepare_data/data_quality.md
```

Outputs: `data/<name>/train|val|test/<class>/`, `labels.csv`,
`labels_clean.csv`, `labels_final.csv`, `cleaning_log.csv`, `quality.csv`,
`splits/*.csv`, `split_summary.json`, plus `data_quality.md`, figures and a
contact sheet in the output folder.

## 8. Configuration

`configs/pets_binary.yaml` keys:

| Key | Meaning | Example |
|---|---|---|
| `source` | `pets`, `synthetic`, or a local ImageFolder path | `pets` |
| `dest` | Generated dataset workspace | `data/pets_binary` |
| `download_root` | Where torchvision stores the full download | `data/downloads` |
| `classes` | Class names; breed folder names for a breed task | `[cat, dog]` |
| `per_class` | Maximum images per class | 200 |
| `download` | Allow the one-time download | true |
| `breeds` | Label with breed names | false |
| `image_size` | Recorded target size (resizing happens in Module 6) | 224 |
| `split` | Train / validation / test fractions | 0.70 / 0.15 / 0.15 |
| `strategy` | `stratified` or `group` | stratified |
| `group_column` | Column used by the group plan | camera |
| `quality.*` | `min_side`, `min_brightness`, `max_brightness`, `min_sharpness`, `max_aspect_ratio` | see config |
| `near_duplicate_threshold` | dHash Hamming distance | 6 |
| `seed` | Shuffle and split seed | 42 |
| `overwrite` | Allow replacing a non-empty generated workspace | true |

`imgprep` refuses to wipe a non-empty folder it did not create (marked by
`.imgprep_workspace`) unless `overwrite: true` is set.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `No module named 'imgprep'` | Run `uv sync --all-packages` in this folder. |
| `No module named 'labkit'` | Run `uv sync --all-packages./shared`. |
| Download fails or is slow | Keep the network once, or use `--smoke` / `configs/smoke.yaml`. Everything except the real dataset works offline. |
| `RuntimeError: Found 0 files` | A split folder is empty. Use at least 3 images per class or check the group plan. |
| `Refusing to overwrite` | Choose another `dest`, or set `overwrite: true` in the config. |
| Corrupt image crashes the scan | It should not: `quality_table` records `unreadable`. Run the tests to confirm. |
| Windows DataLoader freeze | Every loader here uses `num_workers=0`; keep the `if __name__ == "__main__":` guard. |
| All images flagged blurry | Your threshold is too high for the camera. Look at the sharpness histogram and choose from the lowest 5%. |
| Jupyter notebook has no outputs | Outputs are deliberately cleared in git; run the cells. |

More: [`../../docs/troubleshooting.md`](../../docs/troubleshooting.md) and
[`../../docs/setup-windows.md`](../../docs/setup-windows.md).

## 10. Exercises

1. **Easy — count the pixels.** Change the 8x8 patch in `pixel_lab.py` to a 4x4
   patch from another colour channel. Predict the shape before running.
2. **Medium — break the duplicate check.** Save the same photo twice with
   different JPEG quality. Which one is exact, which one is near? Tune the dHash
   threshold until only the near copy is caught.
3. **Medium — split by scene.** Add a `scene` column to `labels.csv`, then run
   the group strategy on it. Explain why the validation split can have fewer
   images than 15%.
4. **Hard — audit a threshold.** Compute brightness and sharpness for 100 real
   photos, plot the distributions, and choose thresholds that flag the lowest
   5%. Justify the number in one paragraph.
5. **Hard — defend normalisation.** Compute mean/std from the test split instead
   of train and compare. Is the difference large? Why is the answer still
   "train only"?

Hints: exercise 2 calls `Image.save(path, quality=90)`; exercise 5 changes only
which rows feed `compute_mean_std`.

## 11. Key ideas recap

- An image is a grid of numbers: `(H, W, 3)` uint8 in PIL/NumPy, `(3, H, W)`
  float in PyTorch, `(N, 3, H, W)` in a batch.
- One folder per class plus `labels.csv` with source/date/camera/annotator makes
  a dataset auditable.
- Clean before splitting; log every removal; never edit the raw files.
- Stratified keeps class balance, group-aware prevents near-duplicate leakage.
  The test set is opened once.
- Normalise with training statistics and augment training images only.
- Quality scores flag; people decide.

Next: [Module 5 — Statistical Foundations](../module_05_statistics/) describes
the clean dataset with distributions and confidence intervals.

## Interactive Notebooks & Execution Formats

| Lab | Format | Notebook / Entry Point | Rationale |
|---|---|---|---|
| 4.1 Image representation | **Hybrid** | [`labs/lab_4_1_image_representation/notebooks/image_representation.ipynb`](labs/lab_4_1_image_representation/notebooks/image_representation.ipynb) + `pixel_lab.py` | Pixel arrays, RGB channels and tensor shapes |
| 4.2 Collection & labelling | `build_dataset`: Script · `label_types`: **Hybrid** | [`labs/lab_4_2_collection_labeling/notebooks/label_types.ipynb`](labs/lab_4_2_collection_labeling/notebooks/label_types.ipynb) + `build_dataset.py`, `label_types.py` | Large dataset download vs visual label types |
| 4.3 Cleaning & splitting | `clean`/`split`/`check`: Script · `deliberate_leak`: **Hybrid** | [`labs/lab_4_3_cleaning_splitting/notebooks/deliberate_leak.ipynb`](labs/lab_4_3_cleaning_splitting/notebooks/deliberate_leak.ipynb) + `clean_demo.py`, `split_demo.py`, `deliberate_leak.py` | Batch file-hashing vs interactive leakage experiment |
| 4.4 Transforms & augmentation | **Hybrid** | [`labs/lab_4_4_transforms_augmentation/notebooks/transforms_and_augmentation.ipynb`](labs/lab_4_4_transforms_augmentation/notebooks/transforms_and_augmentation.ipynb) + `transforms_lab.py` | Visual resize, augmentation gallery & train-only normalisation |
| 4.5 Quality checks | **Hybrid** | [`labs/lab_4_5_quality_checks/notebooks/image_quality_audit.ipynb`](labs/lab_4_5_quality_checks/notebooks/image_quality_audit.ipynb) + `quality_demo.py` | Interactive threshold tuning & 24-image review contact sheet |

Launch JupyterLab from `labs/` (`uv run jupyter lab`) with the **`Python 3 (ai-models-labs)`** kernel.

## 12. License and credits

Code is released under the MIT License (see [`../../docs/LICENSE`](../../docs/LICENSE)).
Oxford-IIIT Pet is **CC BY-SA 4.0**; see [`docs/DATA.md`](docs/DATA.md) for the
source URL, licence text and the Parkhi et al. (2012) citation. The course
structure follows the *AI Models with Python Lessons Handbook*, Module 4.
