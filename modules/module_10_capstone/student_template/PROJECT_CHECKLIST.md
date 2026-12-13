# Project checklist — the handbook's ten steps

Work top to bottom. Tick a box only when the evidence exists in this folder. The
right-hand column says where the worked example does the same thing.

| # | Step | Deliverable | Evidence in your project | Worked example |
|---|---|---|---|---|
| 1 | Problem canvas | Question, task, metric, constraints | `README.md` problem section; one measurable target | `reference_project/README.md` |
| 2 | Dataset | Clean, labelled, split folders + labels | `data/`, `src/data.py`, split counts in the report | `reference_project/src/data.py` |
| 3 | EDA | Class balance, size and quality figures | `notebooks/01_eda.ipynb`, one figure | `reference_project/notebooks/01_eda.ipynb` |
| 4 | Baseline + CNN | Simple baseline and a trained CNN | `outputs/baseline/run_summary.json`, experiment row | `reference_project/src/train.py` |
| 5 | Transfer learning | Fine-tuned pretrained model, compared fairly | second run, same split and metric | `configs/resnet18.yaml` |
| 6 | Tuning | Experiment table with at least 4 runs | `reports/experiment_log.csv` | `reference_project/src/tune.py` |
| 7 | Evaluation | Test metrics, confusion matrix, error analysis | `reports/evaluation_report.md`, `predictions.csv` | `reference_project/src/evaluate.py` |
| 8 | Responsible AI | Leakage check, group results, model card | `reports/model_card.md`, `docs/LIMITATIONS.md` | `reference_project/reports/model_card.md` |
| 9 | API + tests | FastAPI service, pytest suite | `app/main.py`, `tests/`, passing `make test` | `reference_project/app/main.py` |
| 10 | Docs | README, report, slides | `README.md`, `reports/`, `slides/presentation.md` | `reference_project/README.md` |

## Step 1 — Problem canvas

- [ ] One sentence: what decision does this support, for whom?
- [ ] Task type: binary / multi-class image classification.
- [ ] Metric: accuracy **and** macro F1, with a 95% interval.
- [ ] Constraint: runs on one 8 GB GPU or CPU; test set touched once.
- [ ] Non-goal: at least one thing the project will not do.

## Step 2 — Dataset

- [ ] ImageFolder layout: `root/<split>/<class>/<image>`.
- [ ] Source, licence and citation recorded in the README.
- [ ] At least 50 images per class for a course project; more is better.
- [ ] Stratified 70/15/15 split with a fixed seed.
- [ ] Duplicate and tiny-image check (hash or visual review).
- [ ] No data committed to git.

## Step 3 — EDA

- [ ] Class balance chart.
- [ ] Example images from each split.
- [ ] Image size and brightness summary.
- [ ] Three written observations that affect modelling.

## Step 4 — Baseline + CNN

- [ ] Majority-class or simple baseline number.
- [ ] SmallCNN trained; validation curve saved.
- [ ] Best checkpoint chosen by validation accuracy, ties by validation loss.
- [ ] `run_summary.json` has device, batch size, image size, seconds, seed.

## Step 5 — Transfer learning

- [ ] Pretrained model with a new head.
- [ ] Backbone frozen first; `layer4` unfrozen as a second experiment.
- [ ] Same split, same preprocessing, same metric as the baseline.
- [ ] Parameter count and training time recorded for both.

## Step 6 — Tuning

- [ ] At least four runs in `reports/experiment_log.csv`.
- [ ] Search space written down (learning rate, batch, dropout, image size).
- [ ] Test set never used to choose a run.
- [ ] Best settings retrained as the final model.

## Step 7 — Evaluation

- [ ] Test set evaluated **once** with the final model.
- [ ] Accuracy and macro F1 with 95% bootstrap intervals.
- [ ] Per-class precision, recall, F1 and support.
- [ ] Confusion matrix figure and table.
- [ ] At least 10 errors reviewed (or all, if fewer).
- [ ] Report regenerated from `predictions.csv` without the model.

## Step 8 — Responsible AI

- [ ] Leakage checks: duplicates, same subject across splits, filename cues.
- [ ] Slice results (breed, lighting, camera) or a clear statement that they are
      not available.
- [ ] Model card: intended use, out-of-scope, limitations, ethics, oversight,
      maintenance.
- [ ] Three limitations with numbers or named untested slices.
- [ ] Privacy: EXIF/GPS removal plan.

## Step 9 — API + tests

- [ ] Model loaded once at startup.
- [ ] Same preprocessing as evaluation (consistency test).
- [ ] `/health` and `/predict`; `/docs` works.
- [ ] 415 wrong type, 413 too large, 400 corrupt, 422 missing file.
- [ ] Tests use a tiny synthetic checkpoint; no downloads.
- [ ] `make test` passes.

## Step 10 — Docs and slides

- [ ] README: install, data, commands, structure, results, limitations, licence.
- [ ] Evaluation report with intervals and per-class metrics.
- [ ] Model card and `docs/LIMITATIONS.md`.
- [ ] Experiment log with at least four rows.
- [ ] 12 Marp slides, 7–8 minute story, demo fallback.
- [ ] Verification score at least 90:
      `python ../scripts/verify_submission.py . --run-tests`

## Final reproducibility check

- [ ] Fresh virtual environment, `pip install -r requirements.txt`.
- [ ] `make all-smoke` works from the README commands alone.
- [ ] Re-running training with the same seed gives the same split counts.
- [ ] No absolute paths in committed files.
- [ ] No `TODO`, no `TBD`, no empty required file.
