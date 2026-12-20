# AI Model Learning — Personal AI Lab

This is a personal, step-by-step AI learning lab built for fundamentals and
hands-on learning. Across 10 progressive modules inside `labs/`, each step turns
core machine-learning and deep-learning ideas into runnable Jupyter notebooks,
clean Python modules, and experiments you can inspect and measure yourself.

## Overview

One continuous project runs from start to finish: start with raw photos, build a
clean and auditable dataset, understand how neural networks learn, compare compact
from-scratch **mini CNN models (`SmallCNN`)** against **transfer learning with
`ResNet-18`**, evaluate performance with statistical rigor, audit for leakage and
bias, and ship a tested **FastAPI web application**.

By the time you finish **Module 10**, you will know how to train, evaluate, and
deploy an image classifier for real objects (demonstrated with **cat vs. dog**
classification on Oxford-IIIT Pet photos), understand why architectures like
`ResNet-18` outperform small from-scratch CNNs on limited data, and serve
predictions in a browser UI with confidence scores and bounding-box localization.

All labs run on a single laptop GPU (6–8 GB VRAM) or CPU. Fast smoke modes and
automated tests run offline without downloading large datasets.

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-1f4e79)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-70ad47)](docs/LICENSE)

---

## Repository structure

```text
.
├── README.md          # this file
├── course-materials/  # handbook PDF
├── docs/              # setup guides, 8 GB GPU guide, troubleshooting, lesson map
├── labs/              # all executable code, notebooks, and tests
│   ├── pyproject.toml # uv workspace root (PyTorch CUDA 12.6 + dev/Jupyter deps)
│   ├── uv.lock        # locked workspace dependencies
│   ├── Makefile       # workspace shortcuts (install, jupyter, test, lint)
│   ├── shared/        # labkit: shared device, precision, data, plotting & run helpers
│   ├── module_01_python/
│   ├── module_02_dl_fundamentals/
│   └── ...            # one folder per handbook module (01–10)
└── .github/           # CI workflows and templates
```

Each module contains its own `README.md`, `pyproject.toml`, `Makefile`,
`configs/`, `src/<package>/`, `labs/` notebooks, `tests/`, and `docs/DATA.md`.
See [`docs/handbook-map.md`](docs/handbook-map.md) for the full lesson-to-folder
mapping.

---

## Module Outcomes (What You Produce in Each Module)

Work through Modules 1–10 in order to build each layer of capability step by step:

- **Module 1 — Introduction to Python** ([`labs/module_01_python`](labs/module_01_python), 5 hrs)
  - Verified Python 3.10+ environment, isolated `uv` workspace, and GPU/CPU device checks.
  - Standard ML project scaffold (`pyproject.toml`, `.gitignore`, `README.md`) and Git workflow.
  - Typed Python functions, NumPy vectorisation, pandas metadata audits, `ImagePathDataset`, and debugging practice in [`module_01_python.ipynb`](labs/module_01_python/labs/module_01_python.ipynb).

- **Module 2 — Deep Learning Fundamentals** ([`labs/module_02_dl_fundamentals`](labs/module_02_dl_fundamentals), 2 hrs, `dlfund`)
  - Side-by-side comparison of rule-based heuristics, classical ML (`hog_like`), and a PyTorch MLP on the same image split.
  - Verified single-neuron arithmetic, non-linear activations, NumPy-to-PyTorch parity, and layer parameter counts.
  - Fair benchmark of compact architectures (`MLP`, `SmallCNN`, `GRUClassifier`, `TinyViT`) across accuracy, runtime, and VRAM.

- **Module 3 — DL Development Workflow** ([`labs/module_03_dl_workflow`](labs/module_03_dl_workflow), 2 hrs, `blueprint`)
  - Validated five-box SMART problem canvas for classification and detection tasks.
  - Inter-annotator agreement metrics (percent agreement and Cohen's kappa) plus leakage-safe split plans (`random`, `stratified`, `group`, `time`).
  - Executed 7-stage lifecycle pipeline (`define -> collect -> prepare -> build -> evaluate -> deploy-stub -> monitor-stub`) with SHA-256 artifact manifests.

- **Module 4 — Image Data Preparation & Processing** ([`labs/module_04_image_data`](labs/module_04_image_data), 8 hrs, `imgprep`)
  - Pixel and tensor inspection (`(H, W, 3)` vs. `(N, 3, H, W)`, `uint8`/`float32`, `RGB` vs. `BGR`).
  - Clean `ImageFolder` pools with `labels.csv` provenance covering classification labels, detection bounding boxes, and trimap segmentation masks.
  - Non-destructive duplicate/corrupt/dHash cleaning, leakage-free splits, `torchvision.transforms.v2` augmentation pipelines, and image quality audit reports (`quality.csv`).

- **Module 5 — Statistical Foundations** ([`labs/module_05_statistics`](labs/module_05_statistics), 6 hrs, `imgstats`)
  - Descriptive image EDA tables, distribution plots, and z-score outlier detection.
  - Probability simulations (normal, exponential, binomial), softmax inspection, and Central Limit Theorem / standard-error demonstrations.
  - Inferential model comparisons using Welch's *t*-test, Mann-Whitney *U*, Cohen's *d*, bootstrap confidence intervals, and Bonferroni correction.

- **Module 6 — CNNs & Transfer Learning** ([`labs/module_06_cnn_transfer_learning`](labs/module_06_cnn_transfer_learning), 17 hrs, `cnnlab`)
  - CPU vs. CUDA (`fp32`/`bf16`) benchmarking, explicit 4-step PyTorch training loops, and finite-difference autograd checks.
  - Systematic studies of activations, label smoothing, optimizers (`SGD`, `Momentum`, `Adam`, `AdamW`), and learning-rate sweeps.
  - Trained mini **`SmallCNN`** models from scratch (with visualised filters and feature maps) compared directly against transfer learning with pretrained **`ResNet-18`** (frozen backbone vs. selective `layer4` fine-tuning).

- **Module 7 — Model Evaluation** ([`labs/module_07_evaluation`](labs/module_07_evaluation), 5 hrs, `evaltk`)
  - Per-class precision, recall, F1, ROC-AUC, PR-AUC, threshold sweeps, and calibration diagnostics (`ECE`, `MCE`, Brier score).
  - Raw and row-normalised confusion matrices alongside high-confidence mistake galleries (`error_tags.csv`).
  - Statistical model comparisons (paired bootstrap, McNemar's test) and automated Markdown/HTML evaluation reports guarded by `TestSetGuard`.

- **Module 8 — Responsible AI** ([`labs/module_08_responsible_ai`](labs/module_08_responsible_ai), 3 hrs, `rai`)
  - Overfitting and regularisation ablations plus automated audits for exact/near-duplicate, shared-group, and filename leakage.
  - Imbalanced-data remedies (class weights, weighted sampling, oversampling) evaluated with macro-F1 and Wilson-interval slice fairness tables.
  - Validated model cards, human-in-the-loop confidence review thresholds, and EXIF/GPS privacy-stripping reports.

- **Module 9 — Model Deployment** ([`labs/module_09_deployment`](labs/module_09_deployment), 6 hrs, `serving`)
  - Reproducible checkpoint + `model_meta.json` export contract (`weights_only=True` reload, logit parity, optional ONNX parity).
  - Tested FastAPI prediction services (`/health`, `/model-info`, `/predict`, `/predict-batch`, `/docs`) with upload validation and low-confidence `uncertain` routing.
  - Direct-vs-API prediction agreement checks and concurrent load testing (p50/p95 latency).

- **Module 10 — Capstone Project: Pet Species Classifier** ([`labs/module_10_capstone`](labs/module_10_capstone), 6 hrs, `final_project`)
  - End-to-end **cat vs. dog** classifier trained on real Oxford-IIIT Pet photos (`data/pets_mini`: 280 train / 60 val / 60 test).
  - Real comparison between a mini **`SmallCNN`** baseline (287,714 parameters, 43.3% test accuracy) and transfer-learned **`ResNet-18`** (11,177,538 parameters, 80.0% test accuracy, 95% CI 68.3%–90.0%).
  - Complete evidence package: bootstrap evaluation report, model card, limitations doc, 12-slide presentation, 24 passing automated tests, and a live FastAPI web demo (`/demo`) displaying predicted species, class probabilities, and a visual bounding box around the detected pet (with Grad-CAM fallback).

---

## By the End of the Course

After completing Module 10, you will have the practical understanding and working
code to:
- **Build and train classification models from data to deployment** — preparing clean splits, choosing augmentations, training, tuning, and avoiding data leakage.
- **Understand model trade-offs** — how a lightweight mini **CNN (`SmallCNN`)** learns edges and textures from scratch versus how a deeper pretrained **`ResNet-18`** transfers rich visual features to classify objects (like cats and dogs) reliably on modest datasets.
- **Verify and ship predictions responsibly** — measuring uncertainty with confidence intervals, inspecting errors and bounding-box focus in a live UI, and serving validated FastAPI endpoints.

---

## Getting started

```powershell
git clone https://github.com/bandithvipho22/ai-learning-labs.git
cd ai-learning-labs/labs
uv sync --all-packages
```

`uv sync --all-packages` creates `labs/.venv` and installs `labkit` plus every
module package in editable mode. Check your environment and launch JupyterLab:

```powershell
uv run python -c "from labkit import format_hardware; print(format_hardware())"
uv run jupyter lab
```

See [`docs/UV.md`](docs/UV.md) for the full `uv` workflow, or
[`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md) for a step-by-step walkthrough.

---

## Running the labs & capstone demo

**Notebooks** — open any module's `labs/*.ipynb` inside JupyterLab (`labs/module_01_python/labs/module_01_python.ipynb`, `labs/module_02_dl_fundamentals/labs/`, etc.). Notebooks are committed with cleared outputs so you can run them interactively on your own machine.

**Tests and lint** — run from `labs/` or any module folder:

```powershell
# Shared utilities
uv run python -m pytest shared/tests -q

# Module 10 capstone tests & submission verifier
cd module_10_capstone/final_project
uv run python -m pytest tests -q
cd ..
uv run python scripts/verify_submission.py final_project --run-tests
```

**Module 10 FastAPI demo (Cat vs. Dog + Bounding Box):**

```powershell
cd labs/module_10_capstone/final_project
uv run python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/demo> to upload a cat or dog photo and inspect the
ResNet-18 classification, confidence breakdown, and bounding box overlay.

---

## Technologies

Python 3.10+, PyTorch and torchvision, `uv`, JupyterLab, NumPy, pandas,
matplotlib, scikit-learn, FastAPI, Uvicorn, pytest, and ruff.

---

## Datasets

No dataset, weight, or secret is committed. Data is downloaded by code into
`labs/<module>/data/`, which is git-ignored.

| Dataset | Used by | Licence |
|---|---|---|
| Synthetic images (generated) | all tests and CI | repository code |
| CIFAR-10 | Modules 2, 5, 6 | MIT (Krizhevsky, 2009) |
| Oxford-IIIT Pet | Modules 4, 6–10 | CC BY-SA 4.0 |

Each module's `docs/DATA.md` records the source URL, licence, and citation.

---

## Documentation

| Need | Read |
|---|---|
| Install on your OS | [`docs/setup-windows.md`](docs/setup-windows.md) · [`docs/setup-linux-macos.md`](docs/setup-linux-macos.md) |
| Keep training inside 8 GB | [`docs/gpu-8gb-guide.md`](docs/gpu-8gb-guide.md) |
| Fix an error | [`docs/troubleshooting.md`](docs/troubleshooting.md) |
| Find a lesson's folder | [`docs/handbook-map.md`](docs/handbook-map.md) |
| Follow every command | [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md) |

---

## License and credits

Code is released under the [MIT License](docs/LICENSE). Datasets keep their own
licences. The course structure follows the *AI Models with Python Lessons
Handbook* (trainer and learner edition, 2026). If you use these labs in teaching,
cite the repository using [`docs/CITATION.cff`](docs/CITATION.cff).
