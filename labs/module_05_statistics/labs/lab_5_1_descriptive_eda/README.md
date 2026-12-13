# Lab 5.1 — Descriptive statistics and exploratory data analysis

**Handbook:** Module 5, Lesson 5.1 (see
[the handbook map](../../../../docs/handbook-map.md#module-5--statistical-foundations-6-h)).

## Purpose

Measure every image with seven numbers, then look at the data before training:
centre, spread, shape, class balance and image size. The lab produces a
one-page Markdown report with three observations and one recommended action per
observation.

## Run

From the module folder:

```bash
uv run python labs/lab_5_1_descriptive_eda/eda.py --smoke
```

`--smoke` builds 24 synthetic images, so no download is needed. With the mini
pets dataset prepared:

```bash
uv run python -m imgstats.cli data --per-class 60
uv run python labs/lab_5_1_descriptive_eda/eda.py --data data/pets_mini --out outputs/lab_5_1
```

## What you should see

- `outputs/lab_5_1/features.csv` — one row per image with width, height,
  brightness, sharpness and mean R/G/B.
- `outputs/lab_5_1/class_summary.csv` — mean, median, standard deviation, IQR
  and skewness per class and feature.
- `outputs/lab_5_1/eda_report.md` — the generated report. It opens with the
  dataset shape, then tables, five figures, three observations and a full list
  of rule checks.
- `outputs/lab_5_1/figures/brightness_sharpness_hist.png`,
  `brightness_sharpness_box.png`, `class_balance.png`, `size_scatter.png`,
  `mean_images.png`.

The script prints the top three findings. In smoke mode the synthetic classes
differ in brightness, so expect a brightness-shift warning with an action about
cameras and lighting.

## Exercises

1. **Easy.** Change `--seed` and rerun. Which numbers move? Which findings stay
   the same? Explain the difference between sampling noise and a real pattern.
2. **Medium.** Edit `configs/eda.yaml` so imbalance is flagged at 2:1 instead of
   3:1. Rerun and check the report evidence changes.
3. **Harder.** Add a new rule to `imgstats.describe.rule_based_findings`: flag
   classes whose mean red channel differs by more than 30. Include one
   observation and one action, then rerun the report and the tests.
