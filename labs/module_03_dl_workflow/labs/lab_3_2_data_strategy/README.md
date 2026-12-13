# Lab 3.2 — Data collection, labelling and split strategy

**Handbook lesson:** 3.2 Data collection, labeling, and preparation strategy.

**Purpose:** turn "we need data" into four checkable artefacts: a labelling
guideline, an agreement score, a written split plan, and a data checklist.

## Run

```bash
uv run python labs/lab_3_2_data_strategy/agreement_report.py
uv run python labs/lab_3_2_data_strategy/split_plan.py
```

## What you should see

Agreement report (`outputs/lab_3_2/`):

- `agreement.md` — 40 images, percent agreement 82.5%, Cohen's kappa about
  0.77 ("substantial"), plus the recommended next action.
- `agreement_confusion.png` — rows are annotator A, columns annotator B. The
  diagonal is agreement; off-diagonal cells are the disagreements to discuss.
- `annotator_confusion.csv` and `kappa_interpretation.csv`.

Why kappa is lower than raw agreement: with four balanced classes, two people
guessing would agree about 25% of the time. Kappa subtracts that.

Split plan (`outputs/lab_3_2/splits/<strategy>/`):

- `train.csv`, `val.csv`, `test.csv`, `all_splits.csv` for random, stratified,
  group and time strategies.
- A printed reason for every strategy and the leakage verdict.
- `data_checklist.md` for `configs/data_checklist.yaml`.

The metadata has a `group` column (camera) and a `date` column. Under a random
or stratified split the same camera appears in several splits; the printed note
shows it. Under the group-aware split each camera is in exactly one split.

## Reading the strategies

| Strategy | Use when | Failure mode |
|---|---|---|
| Random | images are independent and plentiful | burst photos leak near-duplicates |
| Stratified | classes are imbalanced | still ignores groups |
| Group-aware | several images share a scene, camera, customer or document | fewer groups than splits leaves a split empty |
| Time-based | deployment always sees newer images | old and new distributions differ a lot |

## Exercises

1. **Easy:** open `annotator_b.csv`, change one disagreement to match A, and
   rerun. Watch kappa rise more than raw agreement.
2. **Medium:** add a `customer` column to `metadata.csv` with 4 customers per
   class and run the group strategy on that column. Which split gets fewer rows?
3. **Hard:** propose a split for a dataset of 10 video frames from each of 12
   scenes. Write down the strategy, the group column and the leakage check you
   would run before training.
