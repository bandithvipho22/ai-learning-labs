# Module 7 — Deep Learning Model Evaluation

Measure a classifier honestly, read confusion matrices, inspect confident
mistakes, and compare models with bootstrap confidence intervals and paired
statistical tests (`evaltk` package + three interactive notebooks).

## Learning Objectives

- Compute per-class precision, recall, F1, macro/weighted/micro averages, ROC-AUC, PR-AUC, threshold sweeps, and probability calibration (`ECE`, `MCE`, Brier score).
- Verify binary `TP`, `FP`, `FN`, `TN` derivations and interpret raw count vs. row-normalised multi-class confusion matrices.
- Surface high-confidence mistakes, manage human review tags (`error_tags.csv`), run paired bootstrap and McNemar tests, and generate Markdown/HTML evaluation reports guarded by `TestSetGuard`.

## Labs Included

1. **Lab 7.1 — Metrics & Calibration:** [`labs/lab_7_1_metrics.ipynb`](labs/lab_7_1_metrics.ipynb) — Imbalanced accuracy trap, averaged metrics, ROC/PR curves, threshold sweeps, and calibration reliability diagrams.
2. **Lab 7.2 — Confusion Matrices:** [`labs/lab_7_2_confusion_matrix.ipynb`](labs/lab_7_2_confusion_matrix.ipynb) — Hand-checked binary counts, quadrant diagram, 5-class raw vs. row-normalised heatmaps, and most confused pairs.
3. **Lab 7.3 — Error Analysis & Comparison:** [`labs/lab_7_3_error_analysis_comparison.ipynb`](labs/lab_7_3_error_analysis_comparison.ipynb) — High-confidence mistake gallery, CSV tagging workflow, bootstrap CIs, paired bootstrap, McNemar's test, and full HTML/Markdown report.

## Setup & Running

Dependencies are declared in [`pyproject.toml`](pyproject.toml) and managed from `labs/` with `uv`:

```bash
cd ..
uv sync --all-packages
uv run jupyter lab
```

To run unit tests, notebook validation, and lint checks from `module_07_evaluation/`:

```bash
make test
make lint
```

All labs run offline on CPU using deterministic synthetic prediction archives (`evaltk.predictions.make_synthetic_predictions`). Optional full baseline training on Oxford-IIIT Pet is documented in [`docs/DATA.md`](docs/DATA.md).
