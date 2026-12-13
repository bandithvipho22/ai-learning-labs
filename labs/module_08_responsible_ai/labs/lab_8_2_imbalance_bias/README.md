# Lab 8.2 - Class imbalance and model bias

**Handbook:** Module 8, Lesson 8.2 (1 hour).

## Purpose

Build a 95/5 dataset where a lazy model can score 95% and still miss every
defect. Compare five remedies using per-class recall and macro-F1, then slice the
errors by camera and lighting.

## Run

From the module root:

```bash
uv run python labs/lab_8_2_imbalance_bias/imbalance_experiment.py --smoke
uv run python labs/lab_8_2_imbalance_bias/slice_analysis.py --meta data/smoke/meta.csv
```

For the full experiment, remove `--smoke` and use `--meta data/meta.csv`.

## What you should see

- `outputs/imbalance_demo/results.csv`: accuracy, macro-F1, minority recall and
  majority recall for baseline, class weights, weighted sampler, post-split
  oversampling and minority augmentation.
- `outputs/imbalance_demo/imbalance_results.png`: side-by-side per-class recall
  and macro-F1.
- `outputs/imbalance_demo/confusion_matrices.json`: the raw matrices; a large
  off-diagonal cell in the rare row is the failure.
- `outputs/imbalance_demo/findings.md`: which remedy won and why accuracy alone
  is misleading.
- `outputs/lab_8_2/slice_metrics.md` and `slice_accuracy.png`: accuracy and 95%
  Wilson intervals per camera and lighting slice, with gaps above 0.10 flagged.

The smallest slice has the widest interval. That is the point: show the count.

## Proxy features

Removing a sensitive column does not remove its signal. Camera and lighting can
stand in for a site, a supplier or an operator. Read
[`proxy_features.md`](proxy_features.md) for the mechanism, three checks and the
data-collection fix. Use the slice table as the first test: a large gap on a
proxy is a bias warning even when the protected column is absent.

## Exercises

1. **Easy.** Change the minority count from 20 to 60. Does the baseline minority
   recall improve? Is the improvement from the data or the remedy?
2. **Medium.** Oversample *before* the split and rerun. Explain why the test
   score rises and why that rise is a bug.
3. **Hard.** Add a third class with 2% of the data. Extend
   `class_weights_from_counts` and the per-class report, then check whether the
   weighted sampler still balances all three classes.
