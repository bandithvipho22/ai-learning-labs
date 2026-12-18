# Labs — Interactive & Reproducible AI/ML Workspace

Ten self-contained module workspaces, one per handbook module, managed as a unified **`uv` workspace** with shared GPU, reproducibility, plotting, and experiment-tracking utilities in [`shared/`](shared).

The course overview and lesson-by-lesson roadmap are in the [repository README](../README.md). Detailed `uv` notes are in [`docs/UV.md`](../docs/UV.md), the lesson mapping is in [`docs/handbook-map.md`](../docs/handbook-map.md), and the command walkthrough is in [`docs/WALKTHROUGH.md`](../docs/WALKTHROUGH.md).

---

## 1. Module Navigation & Execution Formats

Every lab uses an intentional execution format (**Notebook-first, not notebook-only**):
- **Hybrid (`Notebook + CLI`):** Interactive `.ipynb` for step-by-step explanations, parameter tweaking, inline plots, and local GPU runs, backed by the **exact same** `src/<package>/` implementation used by `.py` CLI scripts.
- **Notebook (`.ipynb`):** Pure interactive coding and data-structure exploration.
- **Python Script (`.py`):** System diagnostics, project scaffolding, FastAPI web servers, HTTP clients, and async load testing that belong in a terminal.

| # | Module Folder | Hours | Package | Execution Format | Hardware |
|---:|---|---:|---|---|---|
| 1 | [module_01_python](module_01_python) | 5 | `image_folder_inspector` | Scripts (1.1–1.2) + Notebooks (1.3) | CPU |
| 2 | [module_02_dl_fundamentals](module_02_dl_fundamentals) | 2 | `dlfund` | **Hybrid** (Labs 2.1, 2.2, 2.3) | Local GPU (RTX Ada / 6–8 GB) or CPU |
| 3 | [module_03_dl_workflow](module_03_dl_workflow) | 2 | `blueprint` | Scripts (3.1, 3.3) + **Hybrid** (3.2) | CPU |
| 4 | [module_04_image_data](module_04_image_data) | 8 | `imgprep` | **Hybrid** (4.1, 4.2, 4.3, 4.4, 4.5) + CLI Scripts | CPU |
| 5 | [module_05_statistics](module_05_statistics) | 6 | `imgstats` | **Hybrid** (Labs 5.1, 5.2, 5.3) | CPU |
| 6 | [module_06_cnn_transfer_learning](module_06_cnn_transfer_learning) | 17 | `cnnlab` | **Hybrid** (6.1–6.7) + CLI/API Scripts | Local GPU (RTX Ada / 6 GB) or CPU |
| 7 | [module_07_evaluation](module_07_evaluation) | 5 | `evaltk` | **Hybrid** (7.1, 7.2, 7.3) + CLI Scripts | GPU or CPU |
| 8 | [module_08_responsible_ai](module_08_responsible_ai) | 3 | `rai` | **Hybrid** (8.1, 8.2, 8.3) + CLI Scripts | Local GPU or CPU |
| 9 | [module_09_deployment](module_09_deployment) | 6 | `serving`, `app` | **Scripts & FastAPI Services** (9.1–9.4) | CPU (GPU optional) |
| 10 | [module_10_capstone](module_10_capstone) | 6 | reference + template | **Hybrid** (Notebooks + CLI + FastAPI) | Local GPU or CPU |

---

## 2. Directory Structure

```text
labs/
├── pyproject.toml              # uv workspace root (CUDA 12.6 PyTorch index + dev/Jupyter deps)
├── uv.lock                     # Locked, reproducible dependency graph
├── Makefile                    # Workspace-wide shortcuts (install, jupyter, test, lint, notebooks)
├── shared/                     # Shared `labkit` package (device, precision, experiment, notebook, plotting)
├── scripts/                    # Workspace utilities: register_kernel.py, run_notebooks.py, audit_repo.py, ...
└── module_NN_<topic>/          # Self-contained module workspace
    ├── README.md               # Module guide, learning objectives, notebook & CLI index
    ├── pyproject.toml          # Installable module package (`src/<pkg>/`)
    ├── configs/                # YAML configurations (full & offline smoke)
    ├── src/<pkg>/              # Reusable models, data loaders, training, evaluation & plots
    ├── labs/lab_N_M_<topic>/   # Thin CLI entry points + `notebooks/*.ipynb` + lab README
    ├── tests/                  # Offline pytest suite
    ├── data/                   # Cached / synthetic datasets (git-ignored)
    └── outputs/                # Timestamped experiment folders & executed notebooks (git-ignored)
```

---

## 3. Environment Setup & Installation (`uv`)

Run once from `labs/`:

```powershell
cd labs
uv sync --all-packages
uv run python scripts/register_kernel.py
```

This installs all 12 workspace packages in editable mode, preserves **CUDA 12.6 PyTorch** on Windows/Linux, installs **JupyterLab**, and registers the **`Python 3 (ai-models-labs)`** kernel inside `.venv`.

---

## 4. Local GPU Configuration (NVIDIA RTX 1000 Ada & CUDA)

Verify your GPU, VRAM, compute capability, and BF16 mixed-precision support:

```powershell
uv run python -c "from labkit import format_hardware; print(format_hardware())"
```

- **Automatic device & precision selection:** `labkit.get_device()` prefers CUDA automatically and falls back cleanly to CPU. `labkit.resolve_precision("auto", device)` inspects hardware capability at runtime—selecting **BF16** (no gradient-scaler underflow) on Ampere/Ada GPUs such as the **NVIDIA RTX 1000 Ada (compute capability 8.9, 6 GB VRAM)**, **FP16 + GradScaler** on older CUDA cards, and **FP32** on CPU.
- **6 GB VRAM notes:** Every model in Modules 2–10 includes OOM batch-size probing (`labkit.auto_batch_size`) and fits comfortably within 6 GB VRAM (`< 0.1–2.5 GB` peak). Note that `--simulate-8gb` caps memory relative to an 8 GB budget and clamps to 100% on a 6 GB card; use `--batch-size 16` if testing larger custom resolutions.

---

## 5. Interactive Learning in JupyterLab

Start JupyterLab from `labs/`:

```powershell
uv run jupyter lab
```

1. Browse to any module's `labs/lab_X_Y_.../notebooks/*.ipynb` (the full notebook index is in the [repository README](../README.md#notebook-index)).
2. Confirm the top-right kernel reads **`Python 3 (ai-models-labs)`** (or `Python 3` from `.venv`).
3. Edit the **`CONFIG`** cell near the top of the notebook to experiment with `epochs`, `per_class`, `learning_rate`, `batch_size`, `precision`, or `device`, then step through cells to inspect intermediate tables and inline figures.

To execute all teaching notebooks headlessly and write populated copies to each module's `outputs/notebooks/`:

```powershell
uv run python scripts/run_notebooks.py
# Or a single module:
uv run python scripts/run_notebooks.py --module module_02_dl_fundamentals
```

---

## 6. CLI Execution & Standardized Experiment Outputs

Every Hybrid and Script lab also runs directly from the terminal:

```powershell
cd module_02_dl_fundamentals
uv run python labs/lab_2_1_ai_ml_dl/three_ways.py --epochs 5 --device cuda
uv run python -m dlfund.cli compare --epochs 3 --precision auto
```

Runs managed by `labkit.ExperimentRun` write to unique, non-overwriting folders:

```text
outputs/lab_2_1/
├── latest.txt
└── experiment_YYYYMMDD_HHMMSS/
    ├── config.json          # Resolved parameters, git commit & GPU hardware facts
    ├── metrics.json         # Scalar & per-epoch evaluation metrics
    ├── training.log         # Timestamped progress log
    ├── model.pth            # Optional best state_dict checkpoint
    └── figures/             # 150-DPI PNG visualizations
```

Compare all previous runs in Python or inside any notebook with:

```python
import pandas as pd
from labkit import runs_table

pd.DataFrame(runs_table("outputs/lab_2_1"))
```

---

## 7. Testing, Linting & Troubleshooting

```powershell
uv run python -m pytest shared/tests -q
uv run python scripts/run_all.py --target test
uv run python -m ruff check .
uv run python -m ruff format --check .
uv run python scripts/clean_outputs.py --dry-run
```

| Symptom | Resolution |
|---|---|
| `ModuleNotFoundError` in Jupyter | Launch via `uv run jupyter lab` from `labs/` and select the **`Python 3 (ai-models-labs)`** kernel (`uv run python scripts/register_kernel.py`). |
| Plots do not appear inline | Call `from labkit.notebook import setup_notebook; setup_notebook()` in the first cell. `labkit.plotting` automatically keeps interactive rendering inside `ipykernel`. |
| `+cpu` in `torch.__version__` | Re-sync from `labs/` with `uv sync --all-packages` so `pyproject.toml`'s `pytorch-cu126` index rule applies. |
| Offline / firewall blocks dataset download | Pass `--smoke` on the CLI or set `smoke=True` in the notebook `CONFIG` cell to use deterministic synthetic images. |
| Windows DataLoader hang | Keep `num_workers=0` (the workspace default on Windows). |
