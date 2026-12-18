# Lab 2.3 — Architectures tour

**Handbook:** Module 2, Lesson 2.3 (Deep learning architecture and
applications). **Time:** 30 minutes on GPU; longer on CPU.

Four tiny architectures see exactly the same five-class split. The comparison
table shows parameters, seconds, peak GPU memory and validation accuracy, and
the generated guide explains when each architecture is the right tool.

## Notebook (recommended for tracing)

Open `notebooks/architecture_tour.ipynb` in VS Code or Jupyter and select
`labs/.venv`. It builds all four models, trains them on the same split, and
shows the comparison table and chart inline.

## Run

Fast synthetic check (seconds, CPU):

```bash
uv run python -m dlfund.cli compare --smoke
```

Full comparison (three epochs each; may download CIFAR-10 once):

```bash
uv run python -m dlfund.cli compare --epochs 3
uv run python -m dlfund.cli compare --epochs 3 --simulate-8gb
```

Or use the lab wrapper, which forwards the same flags:

```bash
uv run python labs/lab_2_3_architectures_tour/compare_architectures.py --smoke
```

Options: `--models mlp cnn` to run a subset, `--batch-size 32`, `--per-class`,
`--precision auto|bf16|fp16|fp32`, `--data-root`, `--out` (omit for unique
`outputs/lab_2_3/experiment_YYYYMMDD_HHMMSS/` folders), `--device cpu`.

## The four models

| Short name | Architecture | How it treats an image |
|---|---|---|
| `mlp` | 2 hidden layers | Flattens all pixels; every pixel connects to every unit. |
| `cnn` | 3 convolution blocks | Shares small 3 × 3 filters across the image, then pools. |
| `gru` | Row sequence → GRU → linear | Reads 32 image rows as 32 time steps. |
| `vit` | Patch 4, dim 128, 4 layers | Splits the image into 64 patches and uses self-attention. |

All are deliberately small: each has fewer than **2,000,000 parameters**. The
CLI refuses to run a model above that budget.

## What you should see

```text
Model  Params   Seconds  Peak GPU GB  Val accuracy
-----  -------  -------  -----------  ------------
MLP    820,229  0.04     n/a          40.0%
CNN    140,389  0.14     n/a          20.0%
GRU    31,493   0.08     n/a          60.0%
VIT    545,541  0.66     n/a          50.0%
```

Smoke numbers are noisy and not a benchmark: one epoch on 60 synthetic images.
The full run trains on far more data for three epochs. What matters is the
pattern you can defend: the CNN has the fewest parameters for its accuracy on
images, the GRU is small but slow per useful feature, and the tiny ViT needs more
data than this to shine.

Generated files:

| File | Contents |
|---|---|
| `outputs/lab_2_3/comparison.csv` | One row per architecture with every metric |
| `outputs/lab_2_3/comparison.json` | The same rows for other tools |
| `outputs/lab_2_3/accuracy.png` | Validation accuracy bar chart |
| `outputs/lab_2_3/when-to-use-what.md` | Measured table plus selection guidance |
| `outputs/lab_2_3/<model>/run_summary.json` | Device, memory, seconds, metrics, config, git commit |

Peak GPU memory is `n/a` on CPU. On an 8 GB card the four models are expected to
stay far below the 6.5 GB budget; `--simulate-8gb` caps the process so the run
behaves like one on the target card.

## Why a CNN for images?

A 32 × 32 colour image has 3,072 numbers. An MLP's first layer alone uses most
of its 820k parameters. A 3 × 3 filter is reused at every position, so the CNN
learns "edge" once and applies it everywhere. Stacking filters turns edges into
textures and parts. The GRU and ViT can also work, but they impose a different
structure: sequence order or all-to-all attention.

## Exercises

1. **Easy — parameter budget.** Change the MLP hidden width until it is just
   under 2,000,000 parameters. What width did you reach, and how did accuracy
   change?
2. **Medium — sequence order.** Shuffle the image rows before the GRU (or reverse
   them). Does accuracy fall? What does that tell you about row order as a
   sequence?
3. **Hard — data size.** Run the same four models with `--per-class 100` and
   `--per-class 1000` in full mode. Plot accuracy against data size and decide
   which architecture benefits most. Put the numbers in a short markdown note.
