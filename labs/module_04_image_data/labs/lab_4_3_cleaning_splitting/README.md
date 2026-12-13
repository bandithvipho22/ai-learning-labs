# Lab 4.3 — Cleaning and dataset splitting

**Handbook lesson:** 4.3 Data cleaning and dataset splitting.

**Purpose:** remove corrupt, duplicate and tiny images with an audit trail, then
split without leakage and measure how much a careless split inflates accuracy.

## Run

```bash
uv run python labs/lab_4_3_cleaning_splitting/clean_demo.py
uv run python labs/lab_4_3_cleaning_splitting/split_demo.py
uv run python labs/lab_4_3_cleaning_splitting/check_leakage.py
uv run python labs/lab_4_3_cleaning_splitting/deliberate_leak.py
```

## What you should see

`clean_demo.py`:

- 54 raw images before and after; identical byte count. Raw is never edited.
- Exactly four removals: `corrupt`, `exact_duplicate`, `near_duplicate`,
  `too_small`, written to `outputs/lab_4_3/dataset/cleaning_log.csv`.
- `cleaning_summary.png` and `cleaning_summary.json`.

`split_demo.py`:

- Stratified: about 70/15/15 by class, but 8 cameras cross splits.
- Group-aware: each camera stays in one split; ratios shift because whole groups
  move together.
- CSV files under `outputs/lab_4_3/splits/stratified/` and
  `outputs/lab_4_3/splits/group/`, plus `split_comparison.png`.

`check_leakage.py`:

- The group split passes with zero file and zero group overlap.
- A planted duplicate file is detected; a planted split camera is detected.
- The script uses `assert` statements, so a silent failure stops it.

`deliberate_leak.py`:

- The same logistic regression scores about 0.80 with a random split and near
  chance with a group split, because random test photos are near-duplicates of
  training scenes. Chart: `outputs/lab_4_3/deliberate_leak.png`.

## Exercises

1. **Easy:** raise the near-duplicate Hamming threshold to 10. Which new images
   disappear from the clean set? Is that a good trade?
2. **Medium:** add a `scene` column and run a group split on it. Compare the
   split proportions with the camera split.
3. **Hard:** modify `deliberate_leak.py` to report 95% confidence intervals for
   both accuracies. Does the gap survive the interval?
