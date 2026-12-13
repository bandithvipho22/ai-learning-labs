# Lab 5.2 — Probability and distributions

**Handbook:** Module 5, Lesson 5.2 (see
[the handbook map](../../../../docs/handbook-map.md#module-5--statistical-foundations-6-h)).

## Purpose

See randomness as a shape. Simulate normal, exponential and binomial data with
a seeded NumPy generator, check the 68-95-99.7 rule, flag outliers with
z-scores, watch sample means become bell-shaped, and separate standard
deviation from standard error.

## Run

From the module folder:

```bash
uv run python labs/lab_5_2_probability_distributions/distributions_lab.py
```

No dataset or network connection is needed. Settings live in
`configs/simulations.yaml`.

## What you should see

- Console table: measured share of values within 1, 2 and 3 standard deviations
  next to the expected 68.27, 95.45 and 99.73 percent.
- A small number of size outliers flagged at `|z| > 3`, for example two or three
  in a thousand normal values.
- CLT summary: the spread of means falls from about 1.0 at `n=1` to about 0.1 at
  `n=100` for the exponential distribution.
- Softmax output summing to 1.000000.
- Standard-error table where the observed spread of means is close to
  `sigma / sqrt(n)`.
- Figures in `outputs/lab_5_2/`: `normal_rule.png`,
  `size_zscore_outliers.png`, `clt_panel.png`, `sd_vs_se.png`.

## Exercises

1. **Easy.** Change `normal.sigma` from 25 to 10 in the config and rerun. What
   happens to the width of the histogram and to the 68-95-99.7 percentages?
2. **Medium.** Switch the CLT distribution to `normal` and compare the panels.
   Which panel changes least, and why? Restore the exponential setting.
3. **Harder.** Add a figure that draws 500 sample means for `n=30` from a
   binomial distribution with 10 trials. Explain why the result is still
   roughly bell-shaped even though the raw values are counts.
