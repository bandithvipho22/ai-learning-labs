# Module 2 — Deep Learning Fundamentals

Build intuition for neurons, activation functions, multilayer networks, and how
inductive bias shapes model performance across four compact architectures on a
five-class image task (`dlfund` package + three interactive notebooks).

## Learning Objectives

- Compare rule-based heuristics, classical ML (`hog_like`), and a PyTorch MLP on the same image split.
- Verify single-neuron arithmetic, non-linear activations, NumPy-to-PyTorch parity, and layer-by-layer parameter counts.
- Benchmark `MLP`, `SmallCNN`, `GRUClassifier`, and `TinyViT` (all under 2M parameters) on accuracy, speed, and VRAM.

## Labs Included

1. **Lab 2.1 — One Task, Three Ways:** [`labs/lab_2_1_three_ways.ipynb`](labs/lab_2_1_three_ways.ipynb) — Colour histograms vs. HOG-like classical ML vs. PyTorch MLP.
2. **Lab 2.2 — Neural Network Components:** [`labs/lab_2_2_neurons_and_networks.ipynb`](labs/lab_2_2_neurons_and_networks.ipynb) — Single neuron, activations, NumPy == PyTorch check, and MLP training.
3. **Lab 2.3 — Architectures Tour:** [`labs/lab_2_3_architecture_tour.ipynb`](labs/lab_2_3_architecture_tour.ipynb) — Fair comparison of `MLP`, `SmallCNN`, `GRUClassifier`, and `TinyViT`.

## Setup & Running

Dependencies are declared in [`pyproject.toml`](pyproject.toml) and managed from `labs/` with `uv`:

```bash
cd ..
uv sync --all-packages
uv run jupyter lab
```

To run unit tests, notebook validation, and lint checks from `module_02_dl_fundamentals/`:

```bash
make test
make lint
```

Datasets are documented in [`docs/DATA.md`](docs/DATA.md). Smoke mode uses local synthetic images; full mode caches CIFAR-10 in `data/`.
