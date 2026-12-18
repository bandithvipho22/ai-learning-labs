# AI Models with Python — Lab Repository

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-1f4e79)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-c55a11)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-70ad47)](docs/LICENSE)

Hands-on labs for the **AI Models with Python Lessons Handbook** (10 modules,
60 hours). Read a handbook lesson, open the matching lab folder under `labs/`,
and run code that turns the idea into something you can see, measure and explain.

> One story from start to finish: take a folder of photos, build a clean dataset,
> train and evaluate an image classifier, audit it for bias and leakage, and ship
> it as a tested prediction API.

**Everything runs on one 8 GB GPU or on a plain CPU laptop.** No GPU is required
to start; every training lab has a smoke mode that finishes in minutes.

---

## What you will learn

By the end of the course you will be able to:

- Set up a reproducible Python + PyTorch environment with `uv`.
- Prepare and validate an image dataset (collection, cleaning, splitting, quality).
- Understand and compare MLPs, CNNs, GRUs and small Vision Transformers.
- Train, tune, evaluate and diagnose image classifiers, including transfer learning.
- Audit a model for overfitting, leakage, class imbalance and bias.
- Save, serve and test a production-style image-prediction API.
- Reproduce every experiment and explain the results.

---

## Quick start (install and set up)

The repository uses one **uv workspace**: one lock file, one environment, all
ten modules.

```bash
git clone https://github.com/your-org/ai-models-with-python-labs.git
cd ai-models-with-python-labs/labs
uv sync --all-packages
uv run python scripts/register_kernel.py   # optional: Jupyter kernel for notebooks
cd module_01_python
uv run python labs/lab_1_1_environment_setup/check_env.py
```

`uv sync` creates `labs/.venv` and installs every module from its
`pyproject.toml`. Use `uv run python ...` from any module; activation is
optional. Read [`docs/UV.md`](docs/UV.md) for the full uv workflow and
troubleshooting, or [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md) for a
command-by-command walkthrough of every lesson.

> **GPU build.** `labs/uv.lock` installs CUDA 12.6 wheels on Windows/Linux and
> the standard PyTorch wheel on macOS. Check the result with
> `uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`.
> If CUDA is `False`, update the NVIDIA driver.
>
> Windows users without `make`: every module README shows the plain `python ...`
> equivalent of each target. See [`docs/setup-windows.md`](docs/setup-windows.md).

---

## Recommended learning sequence

Work through the modules in order if you are new:

1. **Prepare** — Python, deep-learning ideas, project workflow (Modules 1–3)
2. **Data** — image preparation and statistical understanding (Modules 4–5)
3. **Model** — train, transfer-learn, tune and evaluate (Modules 6–7)
4. **Responsibility** — leakage, imbalance, bias and model cards (Module 8)
5. **Delivery** — save, serve, test and present (Modules 9–10)

---

## Course roadmap (60 hours, 37 lessons)

Each module below lists the handbook lessons, the exact lab folders, the
deliverable and the first command.

### Module 1 — Introduction to Python (5 h)

| Handbook lesson | Lab folder | What you do |
|---|---|---|
| 1.1 Environment setup (0.5 h) | `labs/module_01_python/labs/lab_1_1_environment_setup/` | Check Python, packages, virtual environment, CUDA/MPS; get a PASS/WARN/FAIL table with fix hints |
| 1.2 Project management (1 h) | `labs/module_01_python/labs/lab_1_2_project_management/` | Scaffold a standard project; practise the five Git commands; write a usable README |
| 1.3 Coding techniques (3.5 h) | `labs/module_01_python/labs/lab_1_3_coding_techniques/` | Python basics, an `ImagePathDataset` class, NumPy/pandas vectorisation, five debugging exercises |

**Project:** `image-folder-inspector` — scan a folder of images and produce a CSV
plus a summary of classes, formats, sizes and file problems.
**Start:** `cd labs/module_01_python && uv run python -m image_folder_inspector.cli smoke`

### Module 2 — Deep Learning Fundamentals (2 h)

| Handbook lesson | Lab folder | What you do |
|---|---|---|
| 2.1 AI, ML and DL concepts (0.5 h) | `labs/module_02_dl_fundamentals/labs/lab_2_1_ai_ml_dl/` | Solve one 5-class image task with a hand rule, classical ML and a small neural network; compare honestly |
| 2.2 Neural network components (0.5 h) | `labs/module_02_dl_fundamentals/labs/lab_2_2_neural_network_components/` | One neuron in NumPy, activation plots, a NumPy MLP proved equal to PyTorch, parameter count and network diagram |
| 2.3 Architectures and applications (1 h) | `labs/module_02_dl_fundamentals/labs/lab_2_3_architectures_tour/` | Train MLP, CNN, GRU and a tiny ViT under 2 M parameters each; compare accuracy, time and memory |

**Project:** `dl-fundamentals-lab` (`dlfund`) — see and count what a network is
made of, then compare four architectures on the same data.
**Start:** `cd labs/module_02_dl_fundamentals && uv run python -m dlfund.cli smoke`

### Module 3 — Deep Learning Development Workflow (2 h)

| Handbook lesson | Lab folder | What you do |
|---|---|---|
| 3.1 Problem definition (0.5 h) | `labs/module_03_dl_workflow/labs/lab_3_1_problem_definition/` | Validate a YAML problem canvas and render a professional markdown/PNG canvas |
| 3.2 Data strategy (0.5 h) | `labs/module_03_dl_workflow/labs/lab_3_2_data_strategy/` | Labeling guideline, Cohen's kappa, split planner, leakage checks and a data checklist |
| 3.3 End-to-end lifecycle (1 h) | `labs/module_03_dl_workflow/labs/lab_3_3_lifecycle/` | Run seven lifecycle stages, write an artefact manifest and a mermaid lifecycle diagram, and see the loop-back rule |

**Project:** `ml-project-blueprint` (`blueprint`) — templates plus a small
pipeline that makes every stage concrete.
**Start:** `cd labs/module_03_dl_workflow && uv run python -m blueprint.cli smoke`

### Module 4 — Image Data Preparation and Processing (8 h)

| Handbook lesson | Lab folder | What you do |
|---|---|---|
| 4.1 Digital image representation (1 h) | `labs/module_04_image_data/labs/lab_4_1_image_representation/` | Pixels, RGB channels, grayscale, HWC/CHW/NCHW, uint8/float, BGR pitfall, tensor conversion, shape quiz |
| 4.2 Collection, labeling and organization (2 h) | `labs/module_04_image_data/labs/lab_4_2_collection_labeling/` | Build a mini Oxford-IIIT Pet dataset, write `labels.csv`, derive bounding boxes and masks from trimaps |
| 4.3 Cleaning and dataset splitting (2 h) | `labs/module_04_image_data/labs/lab_4_3_cleaning_splitting/` | Detect corrupt, duplicate, near-duplicate and tiny images; stratified and group-aware splits; prove leakage |
| 4.4 Resizing, normalization and augmentation (2 h) | `labs/module_04_image_data/labs/lab_4_4_transforms_augmentation/` | Build `transforms.v2` pipelines, compute train-only mean/std, compare augmentations and resize strategies |
| 4.5 Image data quality checks (1 h) | `labs/module_04_image_data/labs/lab_4_5_quality_checks/` | Measure brightness, sharpness, size and aspect ratio; flag suspicious images and build a contact sheet |

**Project:** `image-data-prep-pipeline` (`imgprep`) — one command runs build →
clean → split → quality → report and writes a complete dataset plus `data_report.md`.
**Start:** `cd labs/module_04_image_data && uv run python -m imgprep.cli smoke`

### Module 5 — Statistical Foundations (6 h)

| Handbook lesson | Lab folder | What you do |
|---|---|---|
| 5.1 Descriptive statistics and EDA (2 h) | `labs/module_05_statistics/labs/lab_5_1_descriptive_eda/` | Extract image features, compute per-class statistics, draw distributions and write rule-based findings |
| 5.2 Probability and distributions (2 h) | `labs/module_05_statistics/labs/lab_5_2_probability_distributions/` | Simulate distributions, check 68-95-99.7, z-scores, the CLT, softmax and standard error |
| 5.3 Inferential statistics (2 h) | `labs/module_05_statistics/labs/lab_5_3_inferential_statistics/` | Welch/Mann-Whitney tests, correlations, effect size, bootstrap confidence intervals and paired model comparison |

**Project:** `image-dataset-statistics` (`imgstats`) — generate an automatic EDA
and statistics report for any ImageFolder dataset.
**Start:** `cd labs/module_05_statistics && uv run python -m imgstats.cli smoke`

### Module 6 — Developing Deep Learning Models Using Python (17 h)

| Handbook lesson | Lab folder | What you do |
|---|---|---|
| 6.1 Environment, libraries and Call API (1 h) | `labs/module_06_cnn_transfer_learning/labs/lab_6_1_environment_api/` | Tensor/device timing, common errors, a resilient API client with an offline fallback and secret handling |
| 6.2 Architecture and learning process (2 h) | `labs/module_06_cnn_transfer_learning/labs/lab_6_2_architecture_learning_process/` | Build the four-step learning loop explicitly, then the reusable engine with checkpoints, AMP and run summaries |
| 6.3 Forward and backpropagation (1 h) | `labs/module_06_cnn_transfer_learning/labs/lab_6_3_forward_backprop/` | Verify a hand-computed forward pass, autograd, a numerical gradient check and the `zero_grad` bug |
| 6.4 Losses, activations and optimizers (4 h) | `labs/module_06_cnn_transfer_learning/labs/lab_6_4_losses_activations_optimizers/` | Compare activations, loss functions, optimizers and learning rates in one dashboard |
| 6.5 Build and train a CNN (4 h) | `labs/module_06_cnn_transfer_learning/labs/lab_6_5_build_train_cnn/` | The handbook SmallCNN, shape checks, augmentation, curves, overfit test, filters and feature maps |
| 6.6 Transfer learning (2 h) | `labs/module_06_cnn_transfer_learning/labs/lab_6_6_transfer_learning/` | ResNet-18 feature extraction then fine-tuning, compared fairly with SmallCNN |
| 6.7 Training and tuning (3 h) | `labs/module_06_cnn_transfer_learning/labs/lab_6_7_training_tuning/` | Schedulers, early stopping, random search, seed variance and learning-curve diagnosis |

**Project:** `cnn-training-framework` (`cnnlab`) — config-driven training for
SmallCNN, ResNet-18 and MobileNetV3-Small.
**Start:** `cd labs/module_06_cnn_transfer_learning && uv run python -m cnnlab.cli smoke`

### Module 7 — Deep Learning Model Evaluation (5 h)

| Handbook lesson | Lab folder | What you do |
|---|---|---|
| 7.1 Evaluation metrics (2 h) | `labs/module_07_evaluation/labs/lab_7_1_metrics/` | Accuracy, precision, recall, F1, ROC/AUC, PR curves, threshold sweeps, calibration and baselines |
| 7.2 Confusion matrix and per-class scores (1 h) | `labs/module_07_evaluation/labs/lab_7_2_confusion_matrix/` | Read a 2×2 matrix, verify a hand-worked example, normalise rows and find the most confused classes |
| 7.3 Error analysis and comparison (2 h) | `labs/module_07_evaluation/labs/lab_7_3_error_analysis_comparison/` | Confident-error gallery, human error tags, bootstrap intervals, McNemar test and a cost table |

**Project:** `model-evaluation-toolkit` (`evaltk`) — markdown and HTML reports
from a `predictions.npz` file.
**Start:** `cd labs/module_07_evaluation && uv run python -m evaltk.cli smoke`

### Module 8 — Responsible AI Practices (3 h)

| Handbook lesson | Lab folder | What you do |
|---|---|---|
| 8.1 Overfitting, underfitting and leakage (1 h) | `labs/module_08_responsible_ai/labs/lab_8_1_overfit_leakage/` | Fit polynomial curves, run a regularisation ablation, and prove how leakage inflates accuracy |
| 8.2 Class imbalance and model bias (1 h) | `labs/module_08_responsible_ai/labs/lab_8_2_imbalance_bias/` | Compare five imbalance remedies, then audit accuracy and error bars by data slice |
| 8.3 Ethics and responsible AI use (1 h) | `labs/module_08_responsible_ai/labs/lab_8_3_ethics_model_card/` | Generate a model card, simulate human review, strip EXIF/GPS and complete a responsibility checklist |

**Project:** `responsible-ai-toolkit` (`rai`) — audit a run and generate a model
card from real metadata.
**Start:** `cd labs/module_08_responsible_ai && uv run python -m rai.cli smoke`

### Module 9 — Deep Learning Model Deployment (6 h)

| Handbook lesson | Lab folder | What you do |
|---|---|---|
| 9.1 Saving and loading models (1 h) | `labs/module_09_deployment/labs/lab_9_1_save_load/` | Save `state_dict` plus metadata, rebuild and verify, prove reload parity, load safely, optional ONNX |
| 9.2 FastAPI basics (1 h) | `labs/module_09_deployment/labs/lab_9_2_fastapi_basics/` | Build `/health`, `/hello`, `/echo`, use `/docs` and call the API from Python and curl |
| 9.3 Image prediction API (2 h) | `labs/module_09_deployment/labs/lab_9_3_image_prediction_api/` | A lifespan-loaded classifier with validation, confidence rejection, batch endpoint and latency logs |
| 9.4 Testing and validation (2 h) | `labs/module_09_deployment/labs/lab_9_4_testing_validation/` | Test every failure mode, check consistency with the notebook, measure p50/p95 latency, fill the pilot checklist |

**Project:** `image-classifier-api` — a production-style service with Docker,
upload page and tests.
**Start:** `cd labs/module_09_deployment && uv run python labs/lab_9_1_save_load/train_for_api.py --smoke && uv run python -m serving.smoke --model-dir outputs/smoke_model`

### Module 10 — Final Deep Learning Project and Presentation (6 h)

| Handbook lesson | Folder | What you do |
|---|---|---|
| 10.1 Practical project implementation (3 h) | `labs/module_10_capstone/reference_project/` | Read the complete pet-species classifier: data, EDA, baseline, SmallCNN, ResNet-18, tuning, API |
| 10.2 Testing and performance documentation (2 h) | `labs/module_10_capstone/reference_project/reports/` | Inspect the evaluation report, model card, limitations and experiment log; score your own project |
| 10.3 Presentation and discussion (1 h) | `labs/module_10_capstone/reference_project/slides/` | Build a 12-slide Marp presentation and rehearse the seven-part storyline |

**Projects:** `reference_project/` (complete worked example) and
`student_template/` (the same layout with guided blanks).
**Start:** `cd labs/module_10_capstone && uv run python scripts/verify_submission.py reference_project`

The compact lab index is in [`labs/README.md`](labs/README.md). The exact
lesson-by-lesson map is in [`docs/handbook-map.md`](docs/handbook-map.md).

---

## Notebook index

All 30 teaching notebooks are committed with cleared outputs; run them yourself
to see the results on your machine. Open any module's `labs/lab_X_Y_.../notebooks/`
folder in JupyterLab, or click a link below (on GitHub):

| Module | Notebooks |
|---|---|
| 1 · Python | [basics](labs/module_01_python/labs/lab_1_3_coding_techniques/notebooks/basics.ipynb) · [numpy_pandas](labs/module_01_python/labs/lab_1_3_coding_techniques/notebooks/numpy_pandas.ipynb) · [oop_dataset](labs/module_01_python/labs/lab_1_3_coding_techniques/notebooks/oop_dataset.ipynb) |
| 2 · DL Fundamentals | [three_ways](labs/module_02_dl_fundamentals/labs/lab_2_1_ai_ml_dl/notebooks/three_ways.ipynb) · [neurons_and_networks](labs/module_02_dl_fundamentals/labs/lab_2_2_neural_network_components/notebooks/neurons_and_networks.ipynb) · [architecture_tour](labs/module_02_dl_fundamentals/labs/lab_2_3_architectures_tour/notebooks/architecture_tour.ipynb) |
| 3 · DL Workflow | [data_strategy_and_splits](labs/module_03_dl_workflow/labs/lab_3_2_data_strategy/notebooks/data_strategy_and_splits.ipynb) |
| 4 · Image Data | [image_representation](labs/module_04_image_data/labs/lab_4_1_image_representation/notebooks/image_representation.ipynb) · [label_types](labs/module_04_image_data/labs/lab_4_2_collection_labeling/notebooks/label_types.ipynb) · [deliberate_leak](labs/module_04_image_data/labs/lab_4_3_cleaning_splitting/notebooks/deliberate_leak.ipynb) · [transforms_and_augmentation](labs/module_04_image_data/labs/lab_4_4_transforms_augmentation/notebooks/transforms_and_augmentation.ipynb) · [image_quality_audit](labs/module_04_image_data/labs/lab_4_5_quality_checks/notebooks/image_quality_audit.ipynb) |
| 5 · Statistics | [descriptive_eda](labs/module_05_statistics/labs/lab_5_1_descriptive_eda/notebooks/descriptive_eda.ipynb) · [distributions_and_clt](labs/module_05_statistics/labs/lab_5_2_probability_distributions/notebooks/distributions_and_clt.ipynb) · [hypothesis_testing_and_bootstrap](labs/module_05_statistics/labs/lab_5_3_inferential_statistics/notebooks/hypothesis_testing_and_bootstrap.ipynb) |
| 6 · CNNs & Transfer | [tensors_and_gpu_benchmark](labs/module_06_cnn_transfer_learning/labs/lab_6_1_environment_api/notebooks/tensors_and_gpu_benchmark.ipynb) · [architecture_and_training_loop](labs/module_06_cnn_transfer_learning/labs/lab_6_2_architecture_learning_process/notebooks/architecture_and_training_loop.ipynb) · [forward_and_backprop](labs/module_06_cnn_transfer_learning/labs/lab_6_3_forward_backprop/notebooks/forward_and_backprop.ipynb) · [activations_losses_optimizers](labs/module_06_cnn_transfer_learning/labs/lab_6_4_losses_activations_optimizers/notebooks/activations_losses_optimizers.ipynb) · [build_and_train_smallcnn](labs/module_06_cnn_transfer_learning/labs/lab_6_5_build_train_cnn/notebooks/build_and_train_smallcnn.ipynb) · [transfer_learning_comparison](labs/module_06_cnn_transfer_learning/labs/lab_6_6_transfer_learning/notebooks/transfer_learning_comparison.ipynb) · [learning_curve_diagnosis](labs/module_06_cnn_transfer_learning/labs/lab_6_7_training_tuning/notebooks/learning_curve_diagnosis.ipynb) |
| 7 · Evaluation | [classification_metrics_and_calibration](labs/module_07_evaluation/labs/lab_7_1_metrics/notebooks/classification_metrics_and_calibration.ipynb) · [confusion_matrix_analysis](labs/module_07_evaluation/labs/lab_7_2_confusion_matrix/notebooks/confusion_matrix_analysis.ipynb) · [error_analysis_and_model_comparison](labs/module_07_evaluation/labs/lab_7_3_error_analysis_comparison/notebooks/error_analysis_and_model_comparison.ipynb) |
| 8 · Responsible AI | [overfitting_regularisation_and_leakage](labs/module_08_responsible_ai/labs/lab_8_1_overfit_leakage/notebooks/overfitting_regularisation_and_leakage.ipynb) · [class_imbalance_and_slice_fairness](labs/module_08_responsible_ai/labs/lab_8_2_imbalance_bias/notebooks/class_imbalance_and_slice_fairness.ipynb) · [human_in_the_loop_thresholds](labs/module_08_responsible_ai/labs/lab_8_3_ethics_model_card/notebooks/human_in_the_loop_thresholds.ipynb) |
| 9 · Deployment | *(no notebooks — Python scripts and FastAPI services)* |
| 10 · Capstone | [01_eda](labs/module_10_capstone/reference_project/notebooks/01_eda.ipynb) · [02_experiments](labs/module_10_capstone/reference_project/notebooks/02_experiments.ipynb) |

---

## Running the labs

### Run a notebook

Launch JupyterLab from `labs/` and open any notebook from the index above:

```bash
cd labs
uv run jupyter lab
```

In JupyterLab, confirm the kernel reads **`Python 3 (ai-models-labs)`** (or
`Python 3` from `.venv`), then run the cells top to bottom. To execute every
notebook headlessly and write populated copies to each module's
`outputs/notebooks/`:

```bash
uv run python scripts/run_notebooks.py                 # all modules
uv run python scripts/run_notebooks.py --module module_02_dl_fundamentals
```

### Run a standalone Python script

Scripts and CLIs run the same `src/<package>` implementation as the notebooks:

```bash
cd labs/module_02_dl_fundamentals
uv run python labs/lab_2_1_ai_ml_dl/three_ways.py --epochs 5 --device cuda
uv run python -m dlfund.cli compare --epochs 3 --precision auto
```

### Run the tests

```bash
cd labs
uv run python -m pytest shared/tests -q                 # shared package
uv run python scripts/run_all.py --target test          # every module
uv run python -m ruff check .                           # lint
```

Every module also exposes the same Make targets (or their `python ...`
equivalents on Windows):

```bash
make setup       # uv sync the whole workspace
make check-env   # Python, PyTorch, device and GPU memory
make smoke       # tiny CPU run, under 3 minutes
make test        # fast pytest suite, no network
make lint        # ruff check and format check
make run-all     # the full lab sequence for that module
```

### See your results

Every lab writes figures and tables into its own `outputs/` folder. Build one
browsable page for all modules:

```bash
uv run python scripts/preview_outputs.py --open
```

The page is written to `labs/outputs.html` and is ignored by git. To reset the
generated outputs between experiments, run
`uv run python scripts/clean_outputs.py`. The full convention is documented in
[`docs/OUTPUTS.md`](docs/OUTPUTS.md).

---

## Project structure

```text
.
├── README.md                  # this file: course overview and roadmap
├── docs/                      # setup, 8 GB guide, troubleshooting, handbook map
├── course-materials/          # your local copy of the handbook (not committed)
├── labs/                      # every executable project lives here
│   ├── README.md              # short index of the ten module folders
│   ├── Makefile               # aggregate install, test, lint, audit targets
│   ├── pyproject.toml         # uv workspace + ruff + pytest configuration
│   ├── shared/                # installable labkit helpers used by every module
│   ├── scripts/               # audit, clean, preview, register_kernel, run_all, run_notebooks
│   ├── module_01_python/
│   ├── module_02_dl_fundamentals/
│   ├── ...
│   └── module_10_capstone/
└── .github/                   # CI and issue templates
```

**Each module is self-contained.** It has its own README, `pyproject.toml`,
`Makefile`, `configs/`, `src/` package, `labs/` lessons, `tests/`, `docs/DATA.md`,
and ignored `data/` and `outputs/` folders. You can start at any module.

| Folder | What it is for |
|---|---|
| [`labs/`](labs) | All ten module workspaces, plus shared code and tooling. Start here. |
| [`labs/shared/`](labs/shared) | `labkit`: device choice, seeds, GPU memory, batch back-off, synthetic data, run summaries, plots. Installed by `uv sync --all-packages`. |
| [`labs/scripts/`](labs/scripts) | `audit_repo.py` checks hygiene; `run_all.py` runs a target across all labs. |
| [`docs/`](docs) | Installation, the 8 GB hardware contract, troubleshooting, contributing, licence and the full lesson-to-folder map. |
| `course-materials/` | Local handbook PDF for authors. Excluded from git. |

---

## Hardware and the 8 GB contract

| Item | Minimum | Recommended |
|---|---|---|
| Python | 3.10 | 3.11 or 3.12 |
| RAM | 8 GB | 16 GB |
| GPU | none (CPU works) | one NVIDIA GPU with 8 GB |
| Disk | 5 GB | 12 GB (datasets and outputs) |
| OS | Windows 10, macOS 12, Ubuntu 22.04 | any current version |

Every training lab is designed to peak at or below **6.5 GB** of GPU memory,
leaving headroom for the operating system and display. The shared helpers use
mixed precision on CUDA, automatic batch-size back-off on out-of-memory errors,
gradient accumulation, and small image sizes where needed. On a larger GPU, pass
`--simulate-8gb` so PyTorch behaves like an 8 GB card.

Read [`docs/gpu-8gb-guide.md`](docs/gpu-8gb-guide.md) before a long run.

---

## Datasets

No dataset, model weight or secret is committed. Data is downloaded by code into
`labs/<module>/data/`, which is ignored by git.

| Dataset | Used by | Size | Licence |
|---|---|---|---|
| Synthetic images (generated) | all tests and CI | none | repository code |
| CIFAR-10 | Modules 2, 5, 6 | ~170 MB | MIT (Krizhevsky, 2009) |
| Oxford-IIIT Pet | Modules 4, 6, 7, 8, 9, 10 | ~800 MB | CC BY-SA 4.0 |

Each module's `docs/DATA.md` records the source URL, licence and citation.
Tests and smoke runs never download data.

---

## Verification status

| Check | Status |
|---|---|
| Shared package tests | PASS (48 test functions) |
| Module tests | PASS (405 test functions across ten modules) |
| Lint and formatting | PASS (root and every module) |
| Smoke runs | PASS (all ten under 3 minutes on CPU) |
| Fresh clone in an isolated environment | PASS |
| Notebook execution | PASS (30 notebooks across modules 1–8 and 10) |
| Repository audit and pre-commit | PASS |
| 8 GB GPU peak measurement | To be repeated on a real 8 GB card |

`uv run python scripts/audit_repo.py` (or `make audit` from `labs/`) checks large
files, notebook outputs, leftover TODOs, module structure and relative links.
[`docs/RELEASE_CHECKLIST.md`](docs/RELEASE_CHECKLIST.md) lists the remaining
release steps and known limitations.

---

## FAQ

**Do I need a GPU?** No. Use `--smoke` on CPU. Full training is slower, not
impossible. Modules 1, 3, 4 and 5 are CPU-only by design.

**My GPU has 4 GB. What do I do?** Use `--image-size 160` and `--batch-size 16`
where the lab offers them. The labs are budgeted for 8 GB but degrade gracefully.

**Why does Windows use `num_workers=0`?** Spawning workers without an
`if __name__ == "__main__":` guard can freeze on Windows. The shared helper
chooses safe defaults and every entry point has the guard.

**Can I use my own images?** Yes. Put them in ImageFolder layout
(`root/class_name/image.jpg`) and pass `--data path/to/folder`. Module 4 explains
the minimum counts and the dataset health checklist.

**The notebook has no outputs.** That is deliberate. Run it yourself so you see
the result on your machine. Notebooks are committed with outputs cleared.

**A lab cannot download data.** Check your proxy, or use the synthetic option.
Tests never need the network.

**Where are the requirements files?** They are gone. Dependencies now live in
each module's `pyproject.toml`, and `labs/uv.lock` pins the whole workspace. See
[`docs/UV.md`](docs/UV.md).

---

## Contributing

Bug reports, clearer explanations and new exercises are welcome. Read
[`CONTRIBUTING.md`](docs/CONTRIBUTING.md), run `make lint` and `make test` in the
module you touched, and say which handbook lesson the change supports.

## License and credits

Code is released under the [MIT License](docs/LICENSE). Datasets keep their own
licences. The course structure follows the *AI Models with Python Lessons
Handbook* (trainer and learner edition, 2026). If you use these labs in teaching,
please cite the repository using [`CITATION.cff`](docs/CITATION.cff).
