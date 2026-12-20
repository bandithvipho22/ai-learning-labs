# Module 8 — Responsible AI Practices

Detect overfitting and leakage, measure class imbalance and slice-level bias, and document a model honestly with a model card, a review threshold and a privacy check (`rai` package + three interactive notebooks).

## Learning Objectives

- Read train/validation curves, compare five regularisation remedies, split before fitting any statistic, and detect exact-duplicate, near-duplicate, shared-group and filename-label leakage.
- Build a 95/5 dataset, compare class weights, weighted sampling, post-split oversampling and minority augmentation using per-class recall and macro-F1, then audit slice gaps with Wilson confidence intervals.
- Render and validate a model card from YAML, simulate a human-review confidence threshold, strip EXIF/GPS metadata from images, render a responsible-AI checklist, and discuss the invoice-classifier case study.

## Labs Included

1. **Lab 8.1 — Overfitting, Regularisation & Leakage:** [`labs/lab_8_1_overfitting_regularisation_leakage.ipynb`](labs/lab_8_1_overfitting_regularisation_leakage.ipynb) — Polynomial underfit/good/overfit curves, five-recipe CNN ablation, planted leakage audit, Markdown leakage report, and leaky-vs-clean A/B accuracy inflation.
2. **Lab 8.2 — Imbalance & Slice Fairness:** [`labs/lab_8_2_imbalance_and_slice_fairness.ipynb`](labs/lab_8_2_imbalance_and_slice_fairness.ipynb) — Five imbalance remedies, per-class recall and macro-F1, Wilson-interval slice tables and error bars, and proxy-feature checks.
3. **Lab 8.3 — Ethics, Model Cards & Human Oversight:** [`labs/lab_8_3_ethics_model_card_and_hitl.ipynb`](labs/lab_8_3_ethics_model_card_and_hitl.ipynb) — Validated model card rendering, review-threshold sweep, EXIF/GPS stripping with before/after privacy report, responsible-AI checklist, and the invoice-classifier case discussion.

## Setup & Running

Dependencies are declared in [`pyproject.toml`](pyproject.toml) and managed from `labs/` with `uv`:

```bash
cd ..
uv sync --all-packages
uv run jupyter lab
```

A quick CLI smoke check from `module_08_responsible_ai/`:

```bash
uv run python -m rai.cli smoke
```

To run unit tests, notebook validation, and lint checks from `module_08_responsible_ai/`:

```bash
make test
make lint
make notebooks
```

All labs run offline on CPU using deterministic synthetic data. Generated datasets and the metadata schema are documented in [`docs/DATA.md`](docs/DATA.md); model-card, checklist, audit and experiment configuration files live in [`configs/`](configs/). The `rai.cli` entry point also exposes `audit`, `card`, `leak-check` and `checklist` commands.
