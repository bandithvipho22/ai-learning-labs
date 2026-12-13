# Six-hour capstone walkthrough

The handbook budgets **3 hours to implement, 2 hours to test and document, and
1 hour to present**. This plan uses that split. It assumes the reference project
and templates are already installed and that `pytest` and `ruff` work.

> **Golden rule:** get the smoke path working end to end before you chase
> accuracy. A complete small project scores better than a half-built big one.

## Before the clock starts (15 minutes, outside the six hours)

```bash
cd modules/module_10_capstone
python -m pip install -r requirements.txt
python -c "import torch; from labkit import describe_hardware; print(describe_hardware())"
```

- [ ] Python 3.10+ and `torch` import.
- [ ] `labkit` installs (`pip show labkit`).
- [ ] You have a free 5 GB of disk for data and outputs.
- [ ] You chose a task from `docs/PROJECT_IDEAS.md` or the reference task.
- [ ] You created your working folder from `student_template/`.

---

## Hour 1 — Problem, data, first smoke run (60 min)

| Minutes | Do | Output |
|---|---|---|
| 0–10 | Write the problem canvas: decision, users, metric, constraint, non-goal | README problem section |
| 10–20 | Copy the starter config; set classes and dataset source | `configs/smoke.yaml` |
| 20–35 | Implement `build_transforms` and the synthetic dataset path | `src/data.py` |
| 35–45 | Run the smoke data command; fix paths and counts | `data/synthetic/` |
| 45–55 | Implement `SmallCNN` and `build_model` | `src/models.py` |
| 55–60 | Forward a random batch; check the logits shape | one-line check |

Checkpoint: `python -m src.data --smoke` prints 56 / 12 / 12 and
`python -c "from src.models import SmallCNN; import torch; print(SmallCNN()(torch.randn(2,3,64,64)).shape)"`
prints `torch.Size([2, 2])`.

If you are stuck at 60 minutes, stop coding data augmentation and use resize plus
flip only. Cut scope, not the chain.

## Hour 2 — Training loop and first checkpoint (60 min)

| Minutes | Do | Output |
|---|---|---|
| 0–20 | Implement `train_one_epoch`; run one batch | finite loss |
| 20–35 | Implement validation and the epoch loop; save the best checkpoint | `models/best.pt` |
| 35–45 | Write `run_summary.json` and `model_meta.json` | metadata with classes and size |
| 45–55 | Run `python -m src.train --smoke`; fix shape or device errors | 3 epochs, under 3 min |
| 55–60 | Open `outputs/smoke/run_summary.json`; confirm device, batch, seconds | evidence |

Checkpoint: the smoke run finishes, validation accuracy is printed, and
`models/model_meta.json` lists the real class names.

Do not start the full dataset yet. A broken loop on 80 synthetic images is cheap
to fix; the same bug after a 20-minute download is expensive.

## Hour 3 — Full run, transfer learning, tuning (60 min)

| Minutes | Do | Output |
|---|---|---|
| 0–10 | Start the full baseline in one terminal | `outputs/baseline/` |
| 10–25 | Implement the transfer model and start its run | second experiment |
| 25–40 | While training: implement `sample_config` and the tuning loop | `src/tune.py` |
| 40–50 | Run four short tuning trials (smoke or reduced epochs) | `reports/experiment_log.csv` |
| 50–60 | Compare validation accuracy and loss; choose final settings | decision written down |

Checkpoint: at least four rows in the experiment log, and one final model chosen
using validation only.

**Scope cut ladder** if a full run is too slow:

1. Reduce image size from 224 to 160.
2. Reduce epochs from 12 to 6.
3. Use 100 images per class instead of 200.
4. Freeze the whole backbone and train the head only.
5. Fall back to the smoke fixture for the live demo and say so honestly.

Never cut the test-once rule, the report, or the model card.

### Break (10 minutes)

Stand up, close the terminal you are not using, and write down the one number you
will quote in the presentation.

---

## Hour 4 — Evaluation and error analysis (60 min)

| Minutes | Do | Output |
|---|---|---|
| 0–20 | Implement `predict_split`, `save_predictions`, `metrics_from_rows` | `predictions.csv`, `metrics.json` |
| 20–35 | Add bootstrap intervals and per-class metrics | report table |
| 35–45 | Draw confusion matrix, per-class bars, confidence histogram | `reports/figures/` |
| 45–55 | Review at least 10 errors (or all) and write proposed fixes | error table |
| 55–60 | Run `--report-only`; confirm the numbers rebuild | reproducibility proof |

Checkpoint: `python -m src.evaluate --report-only` produces the same accuracy as
the first evaluation, without loading the model.

## Hour 5 — API, tests, responsible AI, documentation (60 min)

| Minutes | Do | Output |
|---|---|---|
| 0–20 | Implement the lifespan load, `/health`, `/predict`, validation | working API |
| 20–35 | Unskip and finish data, model and API tests | `make test` passes |
| 35–45 | Fill the model card and `docs/LIMITATIONS.md` with numbers | responsible-AI docs |
| 45–55 | Finish the README: data, commands, results, limits | README |
| 55–60 | Run the verifier and fix the lowest-scoring criterion | score ≥ 90 |

Checkpoint:

```bash
python -m pytest tests -q
python -m uvicorn app.main:app --port 8000
python ../scripts/verify_submission.py . --run-tests
```

Three commands, three pieces of evidence: tests pass, `/docs` loads, score ≥ 90.

### Break (10 minutes)

Ask a partner to re-run your README from a fresh terminal. Watch silently. Every
place they hesitate is a documentation bug, not a user error.

---

## Hour 6 — Slides, rehearsal, presentation (60 min)

| Minutes | Do | Output |
|---|---|---|
| 0–20 | Fill the 12-slide template: problem, data, method, results, limits, demo, next | `slides/presentation.md` |
| 20–30 | Put two numbers and one error image on the results slides | honest story |
| 30–40 | Rehearse with a timer; cut words, not content | 7:30–8:00 |
| 40–50 | Demo with the network off; save screenshot and recording | fallback ready |
| 50–60 | Prepare answers to the ten questions; repeat the conclusion | confidence |

Checkpoint: one full run-through under 8:30, one offline demo under 2:00, and a
saved screenshot you can show if everything fails.

## The final 10 minutes before submission

- [ ] `grep -ri "TODO\|TBD" .` returns nothing in your project.
- [ ] `git status` shows no data images or `*.pt` files.
- [ ] `python ../scripts/verify_submission.py . --run-tests` scores ≥ 90.
- [ ] The README's five commands work from a clean terminal.
- [ ] The report says the test set was used once.
- [ ] The model card names at least three specific limits.
- [ ] The slides and the report agree on the headline number.
- [ ] The one-sentence conclusion is written at the end of the slides.

## If you only have three hours

1. Smoke data and smoke train (45 min).
2. Evaluate once and write the report from predictions (45 min).
3. API plus three tests (45 min).
4. Model card, README and six slides (45 min).
5. Say clearly in the presentation that the full run is future work. Honesty
   scores better than a missing artifact.

## What the trainer looks for

| Evidence | Where |
|---|---|
| A clear question and a justified dataset | README, report data section |
| A baseline and a fair transfer comparison | experiment log, run summaries |
| The test set used once | evaluation report, predictions file |
| Intervals and per-class metrics | `metrics.json`, report |
| Specific limits and a model card | model card, `docs/LIMITATIONS.md` |
| A working API with bad-input tests | `app/main.py`, pytest output |
| A reproducible README | fresh-terminal re-run |
| A calm, honest 7–8 minute story | presentation |
