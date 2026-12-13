# Pet Species Classifier — capstone reference project

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-1f4e79)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-c55a11)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-70ad47)](../../../docs/LICENSE)

A complete, standalone worked example for the final project: take a folder of cat
and dog photos, train a baseline CNN and a transfer-learning model, evaluate once
on a held-out test split, write a model card, and serve predictions with a tested
FastAPI API.

> **Read this first.** The reports committed in this folder come from the CPU
> **smoke run** on 12 synthetic test images. They contain real numbers from a real
> run — 100.0% accuracy, 95% CI 100.0%–100.0%, log loss 0.330 — but those numbers
> describe a separable synthetic fixture, not photographs. The full Oxford-IIIT
> Pet path is implemented and can be run with `make all`; it is marked as not run
> in this environment because it downloads data and weights.

## Results at a glance

| Metric | Smoke run (committed) | How to read it |
|---|---|---|
| Test images | 12 (6 cat, 6 dog) | tiny fixture; interval is correspondingly weak |
| Accuracy | 100.0% (95% bootstrap CI 100.0%–100.0%) | pipeline check, not field performance |
| Macro F1 | 100.0% | both classes scored perfectly |
| Log loss | 0.330 | the model is correct but under-confident |
| Mean confidence | 74.0% | a perfect label with a modest score |
| Model | SmallCNN, 287,714 parameters | 64 × 64 input in smoke mode |
| Training time | 3.3 s on CPU | three epochs, 56 training images |
| Tests | 22 passing | data, model and API, no network |

The full run is the one to quote for a real project. Replace these numbers after
running `make all`; never mix smoke and full-run results in one table.

## Problem and users

**Question:** does this image show a cat or a dog?

**Users:** a low-stakes pet-photo organiser and the person who reviews its labels.
The model suggests a label; a human confirms it. An error costs a few seconds of
correction, which is why a threshold and a review step are part of the design.

**Success** is not the highest possible accuracy. It is a complete, honest,
reproducible system: clean data, a baseline, a fair comparison, an evaluation with
uncertainty, a model card with specific limits, an API, tests and a presentation.

## Data

| Item | Smoke (default for tests) | Full project |
|---|---|---|
| Source | `labkit.make_synthetic_imagefolder` | Oxford-IIIT Pet |
| Classes | cat, dog | cat, dog |
| Total images | 80 (40 per class) | 400 (200 per class) |
| Split | 56 / 12 / 12 | 70% / 15% / 15% |
| Download | none | ~800 MB, once |
| Licence | repository code | CC BY-SA 4.0 |
| Committed | no images | no images |

The full dataset is the [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)
(Parkhi et al., 2012), downloaded by `torchvision` into `data/`. The dataset keeps
its own CC BY-SA 4.0 licence; the code in this folder is MIT. No image, weight or
checkpoint is committed. `data/`, `outputs/` and `models/*.pt` are ignored.

The split is stratified by class with a fixed seed. The test split is opened once,
with the final model, and is not used for tuning.

The longer data note, including the licence and citation, is
[`../docs/DATA.md`](../docs/DATA.md).

## Method

```text
data → transforms → SmallCNN or ResNet-18 → validation → best checkpoint
     → one test pass → bootstrap + per-class metrics → report + model card
     → FastAPI → pytest
```

- **Preprocessing:** resize and centre crop for evaluation; random resized crop,
  flip, rotation and mild colour jitter for training. ImageNet mean/std because
  both models use ImageNet-style features.
- **Baseline:** SmallCNN with three convolutional blocks, batch norm, dropout and
  an adaptive average pool. About 288k parameters.
- **Transfer learning:** ResNet-18 with a new two-output head. The backbone is
  frozen by default; set `freeze_backbone: false` to fine-tune `layer4`.
- **Memory:** image size 224, batch 32, AMP with `GradScaler` on CUDA, and a
  first-batch probe that halves the batch on out-of-memory via
  `labkit.auto_batch_size`. CPU always works.
- **Reproducibility:** every entry point seeds Python, NumPy and PyTorch and writes
  `outputs/<run>/run_summary.json` with device, GPU name, peak memory, batch size,
  image size, epochs, seconds and git commit.

## Quick start

From this folder (`labs/module_10_capstone/reference_project`):

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux:       source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.train --smoke
python -m src.evaluate --smoke
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/docs> and upload an image. The whole smoke path is
also one command:

```bash
make all-smoke
```

Windows without `make`:

```powershell
python -m src.data  --config configs/smoke.yaml --smoke
python -m src.train --config configs/smoke.yaml --smoke
python -m src.tune  --config configs/smoke.yaml --smoke --trials 4
python -m src.evaluate --config configs/smoke.yaml --smoke
python -m src.evaluate --config configs/smoke.yaml --smoke --report-only
python -m pytest tests -q
```

`requirements.txt` installs the shared labkit package from `../../shared`. If
you copy this folder elsewhere, install `labs/shared/` first and remove that line.

## Project structure

```text
reference_project/
├── README.md                 # this file
├── requirements.txt          # pinned lower bounds + shared labkit
├── Makefile                  # data, train, evaluate, serve, test, report, all*
├── configs/
│   ├── smoke.yaml            # synthetic, CPU, minutes
│   ├── smallcnn.yaml         # full baseline
│   └── resnet18.yaml         # full transfer learning
├── data/                     # downloads / synthetic images (ignored)
├── notebooks/
│   ├── 01_eda.ipynb          # class balance, splits, samples, brightness
│   └── 02_experiments.ipynb  # experiment log, run summary, predictions
├── src/
│   ├── data.py               # dataset build, transforms, loaders
│   ├── models.py             # SmallCNN, TinyCNN, ResNet-18
│   ├── train.py              # AMP, OOM back-off, checkpoint, run summary
│   ├── evaluate.py           # predictions, bootstrap, figures, reports
│   ├── tune.py               # seeded random search
│   └── utils.py              # seeds, config, metrics, CSV helpers
├── models/
│   ├── .gitkeep
│   └── model_meta.json       # classes, size, normalisation, hash (no weights)
├── app/main.py               # FastAPI /health, /predict, /model-info
├── tests/                    # data, model and API tests on synthetic fixtures
├── reports/
│   ├── evaluation_report.md  # generated, real smoke numbers
│   ├── model_card.md         # responsible-AI model card
│   ├── experiment_log.csv    # five runs with settings and scores
│   ├── predictions.csv       # test rows used to regenerate the report
│   ├── metrics.json          # machine-readable metrics and intervals
│   ├── evaluation_config.json # config saved by the last evaluation
│   └── figures/              # confusion, per-class, confidence, samples
├── docs/
│   ├── LIMITATIONS.md        # specific, measured limits
│   └── RUBRIC.md             # 100-point assessment
└── slides/presentation.md    # Marp deck, 12 slides
```

## Commands

| Make target | Plain Python equivalent | What it does |
|---|---|---|
| `make setup` | `python -m pip install -r requirements.txt` | install dependencies |
| `make data` | `python -m src.data --config configs/smallcnn.yaml` | download/build the full dataset |
| `make data-smoke` | `python -m src.data --config configs/smoke.yaml --smoke` | generate 80 synthetic images |
| `make train` | `python -m src.train --config configs/smallcnn.yaml` | full training run |
| `make train-smoke` | `python -m src.train --config configs/smoke.yaml --smoke` | 3-epoch CPU run |
| `make tune` | `python -m src.tune --config configs/smallcnn.yaml --trials 4` | seeded random search |
| `make evaluate` | `python -m src.evaluate --config configs/smallcnn.yaml` | one test pass |
| `make serve` | `python -m uvicorn app.main:app --port 8000` | start the API |
| `make test` | `python -m pytest tests -q` | fast CPU tests |
| `make report` | `python -m src.evaluate --report-only` | rebuild report and figures from the last evaluation |
| `make all` | the five full commands in order | full project path |
| `make all-smoke` | the five smoke commands in order | end-to-end CPU proof |

## Evaluation protocol

- The test split is evaluated **once**, after the final model is chosen.
- Accuracy and macro F1 get a 95% bootstrap interval (1000 resamples, seed 42).
- Per-class precision, recall, F1 and support are always reported.
- The confusion matrix is saved as a figure and as a Markdown table.
- Error analysis lists confident mistakes with a proposed fix. The smoke run has
  none; the report explains why that is a property of the fixture.
- `metrics.json` stores the sample size, interval settings, checkpoint hash and
  package versions needed to reproduce the number.

Regenerate everything from saved predictions, without touching the model:

```bash
python -m src.evaluate --report-only
```

`--report-only` reuses `reports/evaluation_config.json`, the configuration saved
by the last evaluation, so a full run is not relabelled as a smoke run. Pass
`--config <file>` only when you intentionally want a different dataset label.

## API

The service loads the checkpoint once at startup and reuses the evaluation
preprocessing. Upload limits: JPEG, PNG or WebP, 5 MB, non-empty, decodable.

```bash
curl -X POST http://127.0.0.1:8000/predict -F "file=@cat.jpg"
```

```json
{
  "label": "cat",
  "confidence": 0.87,
  "probabilities": {"cat": 0.87, "dog": 0.13},
  "model_version": "2026-01-01T00:00:00Z"
}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | `{"status": "ok", "model_loaded": true, "classes": ["cat", "dog"]}` |
| `POST /predict` | one image, label + confidence + all probabilities |
| `GET /model-info` | architecture, classes, image size, version |
| `GET /docs` | interactive OpenAPI documentation |

Status codes: 415 wrong content type, 413 over 5 MB, 400 corrupt or empty image,
422 missing file, 503 model not loaded.

## Reproducibility

- `seed: 42` in every config; `src.train` calls `labkit.set_seed` before building
  loaders or the model.
- `requirements.txt` records tested lower bounds. Record exact versions in your
  environment with `python -m pip freeze` if you need bit-level comparison.
- `outputs/<run>/run_summary.json` records hardware, timings, batch size, peak
  memory, metrics and git commit.
- `models/model_meta.json` records classes, image size, normalisation, dataset,
  seed, parameter count, validation metrics and the checkpoint SHA-256.
- `reports/experiment_log.csv` has one row per run; rerunning a command replaces
  its row instead of duplicating it.
- Rebuilding reports from `reports/predictions.csv` proves the numbers were not
  typed by hand.

## Results discussion

The smoke model classifies every one of the 12 synthetic test images correctly,
but its log loss (0.330) and mean confidence (74%) show it is not well calibrated.
That is a useful lesson: accuracy answers "how often", not "how sure". The model
also selected the efficient epoch-3 checkpoint only after validation loss was used
as a tie-break — a perfect accuracy at epoch 1 was not the best model.

On real photographs nothing here is measured. Expect breed confusions, lower
accuracy in low light, and confident mistakes on non-pet images. The full-run
commands, slice analysis and report structure are ready; the numbers are not.

## Limitations

Read [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) and
[`reports/model_card.md`](reports/model_card.md). In short:

- The committed metrics come from 12 synthetic images, not real photos.
- There is no reject class; non-pet images are forced into cat or dog.
- Night, blur, occlusion, multiple animals and breed differences are untested.
- No fairness slices are collected, so no fairness claim is possible.
- Not for lost-pet identification, veterinary advice, wildlife or legal use.

## License and credits

Code: MIT. Oxford-IIIT Pet: CC BY-SA 4.0 (Parkhi, Vedaldi, Zisserman, 2012).
Course structure: *AI Models with Python Lessons Handbook*, Module 10. The
synthetic fixture is generated by the shared `labkit` package in this repository.
See [`../../../docs/LICENSE`](../../../docs/LICENSE) for the code licence.
