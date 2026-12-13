# Capstone project — TODO: your title

**TODO:** replace this title and the one-sentence description. This folder is
your submission; the same layout is used by the worked example in
`../reference_project/`.

> **Rule:** TODO markers are allowed only in this starter folder. Your finished
> project must contain none. Search for the marker before you hand it in.

## Overview

TODO: one paragraph. What does the system do, for whom, and what decision does it
support? Keep it short enough for a non-technical reader.

**How to use this template**

1. Read `PROJECT_CHECKLIST.md`; tick step 1 before writing code.
2. Fill every section of this README as you go, not at the end.
3. Implement `src/data.py`, `src/models.py`, `src/train.py`, then
   `src/evaluate.py`, then `app/main.py`.
4. Run `python -m src.train --smoke` until it succeeds, then the full config.
5. Finish `reports/model_card.md`, `docs/LIMITATIONS.md` and the slides.
6. Score with `python ../scripts/verify_submission.py . --run-tests`.

## Problem and users

- **Decision:** TODO
- **Users:** TODO
- **Success metric:** TODO (accuracy **and** macro F1, with a 95% interval)
- **Constraints:** one 8 GB GPU or CPU; test set used once; no data in git
- **Non-goal:** TODO (one thing this project will not do)

## Data

| Item | Value |
|---|---|
| Name | TODO |
| Source URL | TODO |
| Licence | TODO |
| Citation | TODO |
| Classes and counts | TODO |
| Split | 70/15/15, stratified, seed TODO |
| Known gaps and risks | TODO |

- [ ] No images or weights are committed.
- [ ] The test split is held out until the final evaluation.
- [ ] Duplicate and tiny-image checks are recorded.

## Method

```text
TODO: draw your pipeline here
data → transforms → model → validation → test once → report → API → tests
```

- TODO: preprocessing used by both training and evaluation.
- TODO: baseline architecture and parameter count.
- TODO: transfer-learning choice and what you freeze.
- TODO: memory plan (image size, batch size, AMP, OOM back-off).

## Results

| Metric | Value | 95% CI |
|---|---|---|
| Accuracy | TODO | TODO |
| Macro F1 | TODO | TODO |
| Log loss | TODO | n/a |
| Test images | TODO | n/a |

- TODO: one sentence on what the result proves.
- TODO: one sentence on what it does **not** prove.
- Link: `reports/evaluation_report.md` and `reports/metrics.json`.

## Quick start

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.data --smoke
python -m src.train --smoke
python -m src.evaluate --smoke
python -m uvicorn app.main:app --port 8000
```

TODO: add the full-run commands and the expected runtime on your hardware.
Every command currently stops at a clear `NotImplementedError` naming the
function to write. That is the scaffold, not a bug.

## Project structure

```text
configs/          smoke and full-run YAML
src/              data, models, train, evaluate, tune, utils
app/main.py       FastAPI /health and /predict
tests/            data, model and API tests (skipped until implemented)
reports/          report, model card, experiment log, predictions, figures
docs/             LIMITATIONS.md and RUBRIC.md
slides/           12-slide Marp deck
notebooks/        EDA and experiment notebooks
```

## Reproducibility

- TODO: seed(s) used.
- TODO: exact package versions or an environment file.
- TODO: where the run summary is written and which fields it records.
- TODO: how to regenerate the report from saved predictions:
  `python -m src.evaluate --report-only`.

## Limitations

TODO: at least three specific limits with a number or a named untested slice.
"May not work in all cases" is not acceptable. See `docs/LIMITATIONS.md` and the
model card for the full list.

## Checklist and help

- Ten steps: `PROJECT_CHECKLIST.md`.
- Worked example: `../reference_project/` (file headers explain each choice).
- Presentation coaching: `../../docs/PRESENTATION_GUIDE.md`.
- Six-hour plan: `../../docs/LAB_WALKTHROUGH.md`.
- Alternative tasks and licences: `../../docs/PROJECT_IDEAS.md`.
- Module guide: `../README.md`.

## Definition of done

- [ ] No TODO left in this folder.
- [ ] `make all-smoke` finishes on CPU in a few minutes.
- [ ] `make test` passes (not skipped) with no network.
- [ ] Intervals, per-class metrics and error analysis are in the report.
- [ ] The model card has specific limits and out-of-scope uses.
- [ ] The API rejects bad input and has a consistency test.
- [ ] The slides tell the seven-part story in 7–8 minutes.
- [ ] `python ../scripts/verify_submission.py . --run-tests` scores at least 90.

## License

TODO: choose MIT or your institution's licence. Datasets keep their own licence;
record it in the Data section.
