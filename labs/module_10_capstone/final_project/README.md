# Pet Species Classifier

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-1f4e79)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-c55a11)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-70ad47)](../../../docs/LICENSE)

A complete final capstone project that takes real cat and dog photos through
data preparation, training, held-out evaluation, responsible-AI review, and a
tested FastAPI demo.

## Overview

| Item | Status |
|---|---|
| Dataset | Oxford-IIIT Pet, real photos in `data/pets_mini` |
| Split | 280 train / 60 validation / 60 test (140 / 30 / 30 per class) |
| Current model | ResNet-18, `models/best.pt` + `models/model_meta.json` |
| Validation accuracy | 81.7% |
| Test accuracy | 80.0% on 60 real test photos (95% CI 68.3%–90.0%) |
| Reports | Generated from the real test split |
| Tests | 23 passing on real data and a temporary API checkpoint |

## Layout

`src/` holds the data, model, training, tuning, and evaluation code; `app/`
serves the model; `tests/` checks the real-data path; `reports/` and `docs/`
hold the evidence and notes.

## Problem and users

**Question:** does this image show a cat or a dog?

**Users:** a low-stakes pet-photo organiser and the person who reviews its
labels. The model suggests a label; a human confirms it. An error costs a few
seconds of correction, which is why confidence and review are part of the
design.

**Success** is a complete, honest, reproducible system: clean real data, a
baseline, a fair comparison, uncertainty-aware evaluation, a model card with
specific limits, a tested API, and a clear presentation.

## Data

| Item | Value |
|---|---|
| Source | [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) (Parkhi et al., 2012) |
| Classes | cat, dog |
| Images | 400 total: 200 per class |
| Split | 280 train / 60 validation / 60 test |
| Per-class split | 140 / 30 / 30 |
| Raw cache | `data/oxford-iiit-pet` (about 800 MB, downloaded once) |
| Prepared folder | `data/pets_mini` |
| Licence | CC BY-SA 4.0 |
| Committed images or weights | none |

The split is stratified by class with a fixed seed and drawn across the
Oxford-IIIT Pet cat and dog breeds. The test split is opened once, with the
final model, and is never used for tuning. See [`../docs/DATA.md`](../docs/DATA.md)
for the data note, licence, and citation.

## Method

```text
data → transforms → SmallCNN or ResNet-18 → validation → best checkpoint
     → one test pass → bootstrap + per-class metrics → report + model card
     → FastAPI → pytest
```

- **Preprocessing:** resize and centre crop for evaluation; random resized crop,
  flip, rotation, and mild colour jitter for training. ImageNet mean/std.
- **Baseline:** SmallCNN with three convolutional blocks, batch norm, dropout,
  and adaptive average pooling (287,714 parameters).
- **Transfer learning:** ResNet-18 with a new two-output head. The backbone is
  frozen by default; set `freeze_backbone: false` to fine-tune `layer4`.
- **Memory:** 224 px images, batch 32, AMP on CUDA, and automatic batch
  back-off through `labkit.auto_batch_size`.
- **Reproducibility:** every entry point seeds Python, NumPy, and PyTorch and
  writes `outputs/<run>/run_summary.json` with device, memory, batch, timing,
  and git commit.

## Results

| Metric | ResNet-18 (current) | SmallCNN baseline |
|---|---:|---:|
| Validation accuracy | 81.7% | 83.3% |
| Test accuracy | 80.0% | 43.3% |
| Test accuracy 95% CI | 68.3%–90.0% | not bootstrapped |
| Macro F1 | 80.0% | not bootstrapped |
| Log loss | 0.544 | not reported |
| Mean confidence | 65.7% | not reported |
| Parameters | 11,177,538 | 287,714 |

The current ResNet-18 model classifies 48 of 60 test photos correctly. The
confusion matrix is symmetric: 24 cats and 24 dogs are correct, and 6 of each
are wrong. The SmallCNN baseline reached 83.3% validation accuracy but only
43.3% test accuracy, showing why a held-out test pass matters.

Confident mistakes in `reports/evaluation_report.md` include Bengal and Maine
Coon cats predicted as dogs, and chihuahua, samoyed and Pomeranian dogs
predicted as cats.

## Quick start

From `labs/module_10_capstone/final_project`:

```powershell
uv sync --all-packages
uv run python -m src.data --config configs/resnet18.yaml
uv run python -m src.train --config configs/resnet18.yaml
uv run python -m src.evaluate --config configs/resnet18.yaml
uv run python -m pytest tests -q
uv run python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/demo> and upload a photo, or use one from
`data/pets_mini/test/cat` or `data/pets_mini/test/dog`.

- `src.data` reuses `data/pets_mini` when it exists. Add `--force` to rebuild
  the split from the raw Oxford-IIIT Pet files.
- Use `configs/smallcnn.yaml` in the data, train, and evaluate commands for the
  baseline instead of ResNet-18.
- Optional tuning: `uv run python -m src.tune --config configs/smallcnn.yaml --trials 4`.
- The test suite uses the prepared real dataset and does not download data. Run
  `src.data` first if `data/pets_mini` is missing.
- The demo uses pretrained SSDLite COCO detector weights for the pet box. If
  those weights are unavailable, `/predict` falls back to a Grad-CAM focus box.

## Evaluation and reports

- The test split is evaluated **once**, after the final model is chosen.
- Accuracy and macro F1 use a 95% bootstrap interval (1000 resamples, seed 42).
- Per-class precision, recall, F1, support, confusion matrix, and error analysis
  are always reported.
- `reports/metrics.json` stores the sample size, interval settings, checkpoint
  hash, and package versions.
- Regenerate reports and figures from saved predictions without loading the
  model:

```bash
uv run python -m src.evaluate --report-only
```

Key files:

- `reports/evaluation_report.md` — full test report and error list.
- `reports/model_card.md` — responsible-AI model card.
- `reports/experiment_log.csv` — one row per run.
- `docs/LIMITATIONS.md` — measured limits and failure modes.
- `docs/presentation.md` — 12-slide Marp presentation with speaker notes.

## API

The service loads the checkpoint once at startup and reuses evaluation
preprocessing. Upload limits: JPEG, PNG or WebP, 5 MB, non-empty, decodable.
The demo UI is served from `app/templates/index.html`, with separate CSS and
JavaScript assets in `app/static/`.

`/predict` returns a normalized `bbox`, `localization_method`, and, when
available, `detected_label` and `detection_confidence`. The box comes from a
pretrained SSDLite COCO pet detector; if no cat or dog is detected, it falls
back to a Grad-CAM attention box. The detector is independent of the capstone
classifier.

```bash
curl -X POST http://127.0.0.1:8000/predict -F "file=@cat.jpg"
```

| Endpoint | Purpose |
|---|---|
| `GET /` | Service links including `/demo` and `/docs` |
| `GET /demo` | Minimal upload page with prediction and pet object box |
| `GET /health` | Model status and class list |
| `POST /predict` | Label, confidence, probabilities, and object box |
| `GET /model-info` | Architecture, classes, image size, version |
| `GET /docs` | Interactive OpenAPI documentation |

Status codes: 415 wrong content type, 413 over 5 MB, 400 corrupt or empty
image, 422 missing file, 503 model not loaded.

## Reproducibility

- `seed: 42` in every config; `src.train` calls `labkit.set_seed` before
  building loaders or the model.
- `pyproject.toml` records tested lower bounds; use `python -m pip freeze` if
  you need exact environment versions.
- `outputs/<run>/run_summary.json` records hardware, timings, batch size, peak
  memory, metrics, and git commit.
- `models/model_meta.json` records classes, image size, normalisation, dataset,
  seed, parameter count, validation metrics, and the checkpoint SHA-256.
- `reports/experiment_log.csv` replaces a run's row when it is rerun.
- Rebuilding reports from `reports/predictions.csv` proves the numbers were not
  typed by hand.

## Limitations

Read [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) and
[`reports/model_card.md`](reports/model_card.md). In short:

- Accuracy is measured on 60 real test photos, so the interval is still wide.
- There is no reject class; non-pet images are forced into cat or dog.
- Night, blur, occlusion, multiple animals, and breed differences are
  under-tested.
- No fairness slices are collected, so no fairness claim is possible.
- Not for lost-pet identification, veterinary advice, wildlife, or legal use.

## License and credits

Code: MIT. Oxford-IIIT Pet: CC BY-SA 4.0 (Parkhi, Vedaldi, Zisserman, 2012).
Course structure: *AI Models with Python Lessons Handbook*, Module 10. See
[`../../../docs/LICENSE`](../../../docs/LICENSE) for the code licence.
