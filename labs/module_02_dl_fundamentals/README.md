# Module 2 — Deep Learning Fundamentals

[![Python](https://img.shields.io/badge/python-3.10%2B-1f4e79)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-c55a11)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-70ad47)](../../docs/LICENSE)

Build a mental picture you can defend: a neuron is a weighted sum plus a bias and
an activation, a network is layers of them, and the shape of the network should
match the shape of the data — then compare an MLP, a CNN, a GRU and a tiny ViT on
one five-class image task.

---

## What you will learn

- **Lesson 2.1 — AI, ML and DL.** Place the three ideas in one picture, explain
  why deep learning dominates images, and name the three ingredients: data,
  model and learning signal. Solve one task with a hand rule, classical ML and a
  small neural network, then compare the results honestly.
- **Lesson 2.2 — Neurons and layers.** Reproduce the handbook neuron
  (`z = 1.02`, ReLU), plot activation functions, run a two-hidden-layer NumPy
  MLP, prove it matches the equivalent PyTorch module, count parameters layer by
  layer, train briefly and draw the network to scale.
- **Lesson 2.3 — Architectures.** Match MLP, CNN, RNN/GRU and Transformer to the
  data they suit; train four tiny models under two million parameters each on
  the same split; read a table of parameters, seconds, peak GPU memory and
  validation accuracy; generate a "when to use what" guide.

---

## Prerequisites and hardware

- **Python 3.10 or newer**, PyTorch 2.3+, torchvision, NumPy, pandas,
  matplotlib, scikit-learn and Pillow.
- **Runs on an 8 GB / 6 GB GPU (including NVIDIA RTX 1000 Ada) or CPU.** The
  training paths use hardware-checked `labkit.resolve_precision` (`bf16` on
  Ada/Ampere+ GPUs, `fp16` + `GradScaler` on older CUDA cards, `fp32` on CPU),
  pinned non-blocking transfers, a batch-size probe with out-of-memory back-off,
  and `num_workers=0` on Windows. Peak memory for these tiny models is `< 0.1 GB`,
  well under any 6–8 GB budget.
- The uv lock installs CUDA 12.6 PyTorch on Windows/Linux. Check it with
  `uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`.
  A 6 GB card works; use `--batch-size 16` or `--simulate-8gb` where offered.
- No GPU is required; tests never download data.

---

## Quick start in five commands

```bash
git clone https://github.com/your-org/ai-models-with-python-labs.git
cd ai-models-with-python-labs
cd labs/module_02_dl_fundamentals && uv sync --all-packages
```

Then run the first real lab:

```bash
uv run python labs/lab_2_1_ai_ml_dl/three_ways.py --per-class 100 --epochs 1 --device cuda
```

Windows PowerShell without `make`:

```powershell
cd labs\module_02_dl_fundamentals
uv sync --all-packages
uv run python -m pytest tests -q
uv run python -m ruff check .
uv run python -m ruff format --check .
uv run python labs/lab_2_1_ai_ml_dl/three_ways.py --per-class 100 --epochs 1 --device cuda
```

PowerShell activation policy, PyTorch build selection and proxy notes are in
[`docs/setup-windows.md`](../../docs/setup-windows.md).

---

## Project structure

```text
module_02_dl_fundamentals/
├── README.md                  # this file
├── pyproject.toml             # makes `uv run python -m dlfund.cli` work after install
├── Makefile                   # setup, check-env, smoke, test, lint, run-all, clean
├── configs/
│   ├── three_ways.yaml        # Lab 2.1 configuration
│   ├── components.yaml        # Lab 2.2 configuration
│   ├── compare.yaml           # Lab 2.3 full three-epoch comparison
│   └── smoke.yaml             # synthetic one-epoch smoke run
├── docs/
│   └── DATA.md                # CIFAR-10 source, licence, citation; synthetic data
├── data/                      # CIFAR-10 and synthetic images (ignored by git)
├── outputs/                   # tables, charts, guides and run summaries
├── src/dlfund/
│   ├── __init__.py            # public exports
│   ├── data.py                # canonical paths, five-class arrays, pinned loaders, smoke data
│   ├── baselines.py           # colour histograms, nearest centroid, HOG-like + sklearn
│   ├── three_ways.py          # Lab 2.1 config, runner and findings generator
│   ├── components.py          # Lab 2.2 neuron demo, NumPy==PyTorch check and MLP run
│   ├── architectures.py       # Lab 2.3 config, multi-architecture benchmark and guide
│   ├── numpy_nn.py            # neuron, activations, NumPy MLP, torch export
│   ├── models.py              # MLP, SmallCNN, GRUClassifier, TinyViT and build_model factory
│   ├── train.py               # training loop, BF16/FP16 AMP, evaluation, OOM probe
│   ├── count.py               # parameter counts, per-layer table, torchinfo fallback
│   ├── viz.py                 # samples, curves, activations, network diagram, tradeoffs
│   └── cli.py                 # compare / smoke / params verbs
├── labs/
│   ├── run_all.py             # full lab sequence
│   ├── lab_2_1_ai_ml_dl/
│   │   ├── README.md
│   │   ├── three_ways.py
│   │   └── notebooks/three_ways.ipynb
│   ├── lab_2_2_neural_network_components/
│   │   ├── README.md
│   │   ├── neuron.py
│   │   ├── network.py
│   │   └── notebooks/neurons_and_networks.ipynb
│   └── lab_2_3_architectures_tour/
│       ├── README.md
│       ├── compare_architectures.py
│       └── notebooks/architecture_tour.ipynb
└── tests/
    ├── test_models.py         # forward shapes, parameter budgets
    ├── test_numpy_nn.py       # handbook values, NumPy == PyTorch
    ├── test_train.py          # data, one step, finite loss, CUDA memory
    ├── test_cli.py            # smoke end-to-end, artifacts, batch limit
    └── test_workflows.py      # baselines, experiment folders, CUDA BF16, reproducibility
```

---

## Notebooks & Standardized Experiment Runs

All three labs use a **Hybrid (`Notebook + CLI`)** format—every notebook imports the shared `dlfund` implementation directly (zero duplicated logic):

- [`labs/lab_2_1_ai_ml_dl/notebooks/three_ways.ipynb`](labs/lab_2_1_ai_ml_dl/notebooks/three_ways.ipynb)
- [`labs/lab_2_2_neural_network_components/notebooks/neurons_and_networks.ipynb`](labs/lab_2_2_neural_network_components/notebooks/neurons_and_networks.ipynb)
- [`labs/lab_2_3_architectures_tour/notebooks/architecture_tour.ipynb`](labs/lab_2_3_architectures_tour/notebooks/architecture_tour.ipynb)

Launch JupyterLab from `labs/` (`uv run jupyter lab`) and choose the **`Python 3 (ai-models-labs)`** kernel, or execute all three headlessly from `module_02_dl_fundamentals`:

```powershell
uv run python ../scripts/run_notebooks.py --module module_02_dl_fundamentals
```

Executed copies with inline figures are written to `outputs/notebooks/`. Every notebook and CLI run creates a unique, non-overwriting timestamped experiment directory (`outputs/lab_2_x/experiment_YYYYMMDD_HHMMSS/`) containing `config.json`, `metrics.json`, `training.log`, `figures/*.png`, and optional `model.pth` checkpoints (pass `--out DIR` on the CLI if you explicitly want a fixed output folder).

## Lab index

| Lab | Handbook lesson | Command | Time GPU / CPU | Peak memory |
|---|---|---|---|---|
| 2.1 Three ways | 2.1 | `uv run python labs/lab_2_1_ai_ml_dl/three_ways.py --smoke` | < 1 min / < 1 min | < 1 GB / < 1 GB |
| 2.1 full | 2.1 | `uv run python labs/lab_2_1_ai_ml_dl/three_ways.py --epochs 5` | 2–5 min / 10–20 min | < 1 GB / < 2 GB |
| 2.2 Components | 2.2 | `uv run python labs/lab_2_2_neural_network_components/neuron.py` | < 30 s / < 30 s | < 500 MB |
| 2.2 Network | 2.2 | `uv run python labs/lab_2_2_neural_network_components/network.py` | < 30 s / < 30 s | < 1 GB |
| 2.3 Architectures | 2.3 | `uv run python -m dlfund.cli compare --smoke` | < 30 s / < 30 s | < 1.5 GB |
| 2.3 full | 2.3 | `uv run python -m dlfund.cli compare --epochs 3` | 1–3 min / 5–15 min | < 1.5 GB |

The full times are estimates for 5 classes × 1,000 images per class on an 8 GB
GPU. CPU is slower but every command completes; use `--smoke` while learning.

---

## Step-by-step instructions

### Lab 2.1 — One task, three ways

```bash
uv run python labs/lab_2_1_ai_ml_dl/three_ways.py --smoke
```

You get a terminal table (hand colour rule, logistic regression, linear SVM,
small MLP) and three files:

- `outputs/lab_2_1/comparison.png` — three-bar chart.
- `outputs/lab_2_1/ai_ml_dl.png` — AI ⊃ ML ⊃ DL nested circles.
- `outputs/lab_2_1/findings.md` — generated table and interpretation.

The hand rule reads colour histograms; classical ML reads HOG-like gradient
features; the MLP reads raw pixels. On synthetic colour-coded images the rule
wins. On CIFAR-10 the ranking usually reverses as shape and texture start to
matter. Read the generated `findings.md` for the run you actually did.

### Lab 2.2 — Neural network components

```bash
uv run python labs/lab_2_2_neural_network_components/neuron.py
uv run python labs/lab_2_2_neural_network_components/network.py
```

`neuron.py` prints the handbook arithmetic:

```text
z = 0.5*0.4 + 0.8*0.9 + 0.1 = 1.0200
ReLU(z) = 1.0200
```

and saves `outputs/lab_2_2/activations.png`. `network.py` proves the NumPy MLP
matches PyTorch (difference around `1e-8`), prints the 820,229-parameter MLP
layer by layer, trains for two epochs on synthetic data, writes
`outputs/lab_2_2/run_summary.json`, and draws
`outputs/lab_2_2/network.png` to scale.

### Lab 2.3 — Architectures tour

```bash
uv run python -m dlfund.cli compare --smoke
uv run python -m dlfund.cli compare --epochs 3
uv run python -m dlfund.cli compare --epochs 3 --simulate-8gb
```

The CLI trains MLP, CNN, GRU and tiny ViT on the same split and writes:

- `outputs/lab_2_3/comparison.csv` and `.json`
- `outputs/lab_2_3/accuracy.png`
- `outputs/lab_2_3/when-to-use-what.md`
- `outputs/lab_2_3/<model>/run_summary.json` for each model

The table columns are architecture, parameters, seconds, peak GPU memory
(`n/a` on CPU) and validation accuracy. `--simulate-8gb` caps CUDA memory so a
larger card behaves like the target 8 GB card. `--models mlp cnn` runs a subset.

### Extra CLI verb

```bash
uv run python -m dlfund.cli params --model cnn
```

Prints the per-layer parameter table and uses `torchinfo` when it happens to be
installed. `torchinfo` is optional and is not a project dependency; without it
the built-in table is used.

### Make targets

```bash
make setup       # uv sync --all-packages
make check-env   # print hardware and device
make smoke       # uv run python labs/lab_2_1_ai_ml_dl/three_ways.py --per-class 100 --epochs 1 --device cuda
make test        # pytest, no network
make lint        # ruff check and format check
make run-all     # all three labs, full paths
make clean       # remove outputs and caches
```

---

## Configuration

`configs/compare.yaml` is used by `compare`; `configs/smoke.yaml` is used by
`compare --smoke` and the `smoke` verb when no explicit `--config` is given.

| Key | Meaning | Full | Smoke |
|---|---|---|---|
| `data.root` | Data folder | `data` | `data` |
| `data.image_size` | Square input size | `32` | `32` |
| `data.per_class` | Images per class | `1000` | `20` |
| `data.batch_size` | Batch size, capped at 128 | `32` | `16` |
| `data.download` | Allow CIFAR-10 download | `true` | `false` |
| `train.epochs` | Epochs per model | `3` | `1` |
| `train.learning_rate` | Adam learning rate | `0.001` | `0.003` |
| `models` | Architectures to run | all four | all four |
| `output_dir` | Results folder | `outputs/lab_2_3` | `outputs/smoke` |

Command-line flags override the file. Relative output and data paths resolve
against the module folder. Smoke always disables downloads.

---

## Troubleshooting

| Problem | What to do |
|---|---|
| `ModuleNotFoundError: dlfund` | Install from the module folder: `uv sync --all-packages` (declared in `pyproject.toml`). |
| `ModuleNotFoundError: labkit` | `uv sync --all-packages./shared`. |
| CUDA out of memory | Use `--smoke`, `--batch-size 16`, or `--simulate-8gb`. The probe halves the batch on OOM; tiny models normally fit easily. |
| DataLoader freezes on Windows | Keep `num_workers=0` (the default) and every entry point behind `if __name__ == "__main__":`. |
| CIFAR-10 download is slow or blocked | Use `--smoke`; it needs no network. For full mode, retry on a stable connection, or place the extracted CIFAR-10 folder under `data/cifar-10-batches-py/`. `--no-download` fails clearly instead of hanging silently. |
| CUDA not available | Expected on a CPU laptop. The same commands run on CPU; expect longer full runs. See [`docs/troubleshooting.md`](../../docs/troubleshooting.md). |
| Wrong PyTorch build | Reinstall from <https://pytorch.org/get-started/locally/>. `+cpu` in `torch.__version__` means CPU-only. |
| `torchinfo` missing | Optional by design. `uv run python -m dlfund.cli params` falls back to the built-in table. |
| Accuracy looks like chance in smoke | Smoke is one epoch on 60 synthetic images. Run `--epochs 3` in full mode for a meaningful number. |

---

## Exercises

1. **Easy — count by hand.** For an MLP with layers `32×32×3 → 64 → 5`, compute
   weights plus biases. Check with `uv run python -m dlfund.cli params --model mlp`
   after changing the hidden width.
2. **Medium — break the bend.** Replace every ReLU in `NumpyMLP` with identity
   and show the two-layer network collapses to one linear map. What happens to
   accuracy on two intertwined classes?
3. **Medium — batch-size study.** Run the smoke comparison at batch 8, 16 and
   32. Record seconds and validation accuracy. Why is small-batch training
   slower per epoch but sometimes better per step?
4. **Hard — fair architecture comparison.** Hold the train/val split and seed
   fixed, run all four models for three seeds, and report mean ± standard
   deviation. Which differences survive the noise?
5. **Hard — write the guide yourself.** Before opening
   `when-to-use-what.md`, write one sentence for each architecture naming its
   data shape, strength and weakness. Compare with the generated guide and fix
   anything you got wrong.

---

## Key ideas recap

- AI is the broad goal, machine learning learns rules from labelled examples,
  and deep learning learns features through many layers of neurons.
- A neuron is a weighted sum plus a bias, bent by a non-linear activation; a
  network is layers of neurons and learning adjusts the weights.
- Count parameters to know what will fit. These four models stay under two
  million each and well inside the 8 GB / 6.5 GB budget.
- Match architecture to data: CNN for images, GRU/LSTM or Transformer for
  sequences, MLP for tables and classifier heads.
- A strong baseline and good data usually beat a fancy architecture. Measure
  accuracy, time and memory together, and only add complexity when the error
  justifies it.

**Next:** [Module 3 — Deep Learning Development Workflow](../module_03_dl_workflow/)
turns these pieces into a repeatable project lifecycle.

---

## License and credits

Code is released under the [MIT License](../../docs/LICENSE). The course structure
follows the *AI Models with Python Lessons Handbook* (Module 2, Lessons 2.1–2.3).
CIFAR-10 is by Alex Krizhevsky (2009); see [`docs/DATA.md`](docs/DATA.md) for the
source, licence and citation. PyTorch, torchvision, NumPy, pandas, matplotlib and
scikit-learn keep their own licences.
