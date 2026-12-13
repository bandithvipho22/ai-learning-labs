# Lab 6.7 — Training discipline and hyperparameter tuning

**Purpose.** Add `ReduceLROnPlateau`, early stopping and best-epoch
checkpointing, run a seeded random search over learning rate, batch size,
dropout and weight decay, measure seed variance, and diagnose learning curves.

**Handbook.** Module 6, Lesson 6.7 — *Model training and hyperparameter tuning*.

## Run

```bash
uv run python labs/lab_6_7_training_tuning/tune_experiment.py --smoke
uv run python labs/lab_6_7_training_tuning/seed_variance.py --smoke
uv run python labs/lab_6_7_training_tuning/diagnose_curves.py --run outputs/smoke
```

Full search (slower):

```bash
uv run python labs/lab_6_7_training_tuning/tune_experiment.py --trials 8
```

## What you should see

- Eight trials by default, logged to
  `outputs/lab_6_7/tuning/experiments.csv` with the sampled values and
  validation metrics.
- A retraining of the best trial with the plateau scheduler and early stopping,
  saved under `outputs/lab_6_7/best_trial/` with `best.pt`, curves and
  `run_summary.json`.
- `seed_variance.py`: three placebo-controlled runs with mean ± standard
  deviation, `seed_variance.csv`, `.json` and a chart with error bars.
- `diagnose_curves.py`: the three textbook shapes labelled underfitting,
  overfitting and healthy, each with concrete advice, plus a diagnosis of your
  real run if it has two or more epochs.
- `outputs/lab_6_7/diagnosis_demo.png`.

## Things to notice

1. Hyperparameters are chosen on validation data only. The test set is touched
   once, at the end.
2. The learning rate is sampled on a log scale because it spans orders of
   magnitude.
3. A single good run is an anecdote. Report mean and spread over seeds.
4. Early stopping returns the best epoch, not the last one.

## Exercises

1. **Easy:** change the search to three trials and compare the best validation
   accuracy with eight trials. Is more search always better?
2. **Medium:** add image size (32/64) as a search dimension in smoke mode and
   update `experiments.csv`.
3. **Harder:** implement a paired comparison of the best trial across five seeds
   and report whether the improvement is larger than the seed noise.
