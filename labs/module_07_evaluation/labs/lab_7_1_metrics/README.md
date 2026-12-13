# Lab 7.1 — Model performance evaluation metrics

**Handbook:** Module 7, Lesson 7.1 (see
[the handbook map](../../../../docs/handbook-map.md#module-7--deep-learning-model-evaluation-5-h)).

## Purpose

Choose a metric by asking which mistake costs more. Compute accuracy,
precision, recall and F1 with macro, weighted and micro averages, see accuracy
fail on a 98/2 imbalance, read ROC and precision-recall curves, sweep the
decision threshold, draw a reliability diagram, and compare with a
majority-class baseline.

## Run

From the module folder:

```bash
uv run python labs/lab_7_1_metrics/metrics_lab.py
```

The lab writes a synthetic two-class prediction archive in
`outputs/lab_7_1/predictions.npz`, so it needs no download. Use a real model:

```bash
uv run python labs/lab_7_1_metrics/metrics_lab.py --pred outputs/resnet18/predictions.npz
```

## What you should see

- A metric table with macro, weighted and micro averages. Micro F1 equals
  accuracy for single-label problems.
- A per-class table; the weaker class is the one to inspect.
- An imbalance example: `always normal` reaches 0.98 accuracy with fraud recall
  0.00 and macro F1 about 0.50.
- ROC-AUC around 0.82 and average precision around 0.79 for the synthetic model.
- A threshold sweep where precision rises and recall falls as the cut-off grows.
- Calibration numbers with ECE around 0.13 and a reliability diagram.
- Files: `metric_averages.csv`, `per_class.csv`, `threshold_sweep.csv`,
  `calibration_bins.csv`, `imbalanced_example.csv`.
- Figures: `class_metrics.png`, `roc_curve.png`, `pr_curve.png`,
  `threshold_sweep.png`, `reliability.png`.

## Exercises

1. **Easy.** Set the threshold to 0.3 and then 0.7. Which class suffers more
   false negatives at 0.7? Use the TP/FP/FN/TN counts in `threshold_sweep.csv`.
2. **Medium.** Rewrite `_imbalanced_demo` for 99/1 fraud. Show that accuracy
   can exceed 0.99 while the model is useless, then propose two better metrics.
3. **Harder.** Add a cost model: a false negative costs 10, a false positive
   costs 1. Compute total cost for every threshold and report the cheapest row.
