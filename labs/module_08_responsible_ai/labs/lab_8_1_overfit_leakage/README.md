# Lab 8.1 - Overfitting, underfitting and data leakage

**Handbook:** Module 8, Lesson 8.1 (1 hour).

## Purpose

See what overfitting looks like, compare five remedies, and prove to yourself
that leakage inflates a score. Then run detectors that find leaked images before
they reach a report.

## Run

From the module root:

```bash
uv run python labs/lab_8_1_overfit_leakage/overfit_demo.py
uv run python labs/lab_8_1_overfit_leakage/regularisation_ablation.py --smoke
uv run python labs/lab_8_1_overfit_leakage/leakage_experiment.py
uv run python labs/lab_8_1_overfit_leakage/leak_checks.py
```

Remove `--smoke` from the ablation for the full run (40 images per class, four
epochs).

## What you should see

- `outputs/lab_8_1/polynomial_curves.png` and `polynomial_metrics.json`:
  the line underfits, the cubic fits, the degree-11 curve chases noise.
- `outputs/lab_8_1_regularisation/regularisation_gap.csv` and
  `regularisation_curves.png`: train and validation accuracy for baseline,
  augmentation, dropout, weight decay and early stopping.
- `outputs/lab_8_1/leakage_ab.png` and `leakage_ab.json`: leaky accuracy near
  1.00, clean accuracy near chance, and the inflation printed by the script.
- `outputs/lab_8_1/leak_report.md`: exact duplicates, near duplicates, shared
  groups and label names in file names, with the fixes listed at the bottom.

The exact accuracies vary with the seed. The ordering should not: leakage wins,
honesty is lower.

## Exercises

1. **Easy.** Change the polynomial degrees to 1, 5 and 15. Which one is the best
   fit on the validation points? Why is the highest degree not automatically
   best?
2. **Medium.** Add an `early_stopping` patience of 2 epochs instead of 1. Does
   it train longer? Does validation accuracy improve?
3. **Hard.** In `data/leaky_demo`, rename every file with opaque ids and move
   the shared groups into a single split. Rerun `leak_checks.py` until the
   finding count is zero without deleting the images.
