# Lab 5.3 — Inferential statistics and comparing results

**Handbook:** Module 5, Lesson 5.3 (see
[the handbook map](../../../../docs/handbook-map.md#module-5--statistical-foundations-6-h)).

## Purpose

Ask whether a difference could be luck. Run Welch's t-test and the
Mann-Whitney U test on brightness and sharpness, compute Cohen's d, read
Pearson and Spearman correlation heatmaps, put a bootstrap interval around
accuracy, compare two models on the same test images, and see multiple testing
produce a false positive.

## Run

From the module folder:

```bash
uv run python labs/lab_5_3_inferential_statistics/inference_lab.py
```

The lab uses `data/pets_mini` when it exists and otherwise creates a synthetic
two-class dataset. The bootstrap uses `data/sample_predictions.csv` (240
synthetic predictions with 84.6 percent accuracy); if that file is missing, the
lab writes a replacement with the same fixed seed.

## What you should see

- A test table with the mean of each class, the difference, Welch `t`, both
  p-values and Cohen's d.
- Plain-English interpretations such as "brightness is lower for cat than for
  dog" with the p-value and the effect size in the same sentence.
- `outputs/lab_5_3/correlation_heatmaps.png` — Pearson on the left, Spearman on
  the right. Width and height correlate strongly; brightness and sharpness may
  not.
- An accuracy interval, for example `0.846 (95% CI 0.800 to 0.892)`.
- A paired bootstrap comparison where the weaker model loses by about 0.11 with
  an interval that excludes zero.
- One false positive in 20 null tests, which is what `alpha=0.05` predicts.
- `outputs/lab_5_3/lab_5_3_summary.md`.

## Exercises

1. **Easy.** Rerun with `--boot 500` and then `--boot 10000`. How much does the
   interval move? Which interval would you report, and why?
2. **Medium.** Use the same class split but test `width` and `height`. Explain
   why a tiny p-value there may reflect the synthetic generator rather than a
   useful difference.
3. **Harder.** Add a per-class bootstrap interval for recall (one class against
   the rest). Compare the two classes and write one sentence a product manager
   would understand.
