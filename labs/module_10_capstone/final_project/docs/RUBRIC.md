# Project rubric (100 points)

Use this rubric for self-assessment, peer review and the trainer's marking. The
weights match `scripts/verify_submission.py`, so the automatic score and the
human score use the same six areas.

| # | Criterion | Weight | Excellent (full marks) | Adequate (half marks) | Missing (zero) |
|---|---|---|---|---|---|
| 1 | Required files and structure | 20 | Every file in the standard layout exists: README, requirements, Makefile, configs, src, app, tests, reports, docs, presentation, notebooks. | Most files exist; one or two are missing or in the wrong folder. | No runnable project layout. |
| 2 | README and reproducibility | 25 | All required sections; a stranger can install, download data, train, evaluate and serve with the listed commands; seeds and versions are stated. | Commands mostly work but one step is undocumented or relies on hidden state. | README missing or commands do not run. |
| 3 | Tests | 20 | Data, model and API tests pass on CPU with no network; bad input and checkpoint reload are tested; tests are fast. | Tests exist but skip important behaviour, need the network, or are slow. | No meaningful tests, or tests fail. |
| 4 | Model metadata and artifacts | 15 | `model_meta.json` records classes, image size, normalisation, dataset, seed, checkpoint hash and validation metrics; the checkpoint reloads. | Metadata exists but misses two or more important fields. | No metadata or unreadable checkpoint. |
| 5 | Evaluation report | 10 | Test metrics with 95% bootstrap intervals, per-class precision/recall/F1, confusion matrix, error analysis, comparison table, reproducible command. | Metrics exist but intervals or per-class results are missing. | Only a single accuracy number, or no report. |
| 6 | Responsible AI and repository hygiene | 10 | Model card covers intended use, out-of-scope use, limitations, ethics, oversight and maintenance; no data, weights or large files committed; limitations are specific and measured. | Model card exists but limitations are vague; one hygiene issue. | No model card or committed dataset/weights. |

## How the automatic score works

From the module folder:

```bash
uv run python scripts/verify_submission.py final_project
uv run python scripts/verify_submission.py final_project --run-tests
```

- Each criterion earns a proportional share of its weight.
- By default the test criterion is checked statically (test files and test
  functions must exist). Add `--run-tests` to actually run pytest.
- The script exits with a non-zero status below `--min-score` (default 70).
- It never needs a GPU, never downloads data, and only reads files.

## Presentation (assessed separately)

The handbook also marks the 7-8 minute presentation. It is not part of the 100
points above because it is an oral assessment. Use
[`PRESENTATION_GUIDE.md`](../../docs/PRESENTATION_GUIDE.md) and ask a peer for one
compliment and one improvement per section:

- Problem and users (1 min)
- Data and split (1 min)
- Method and experiments (1.5 min)
- Results with uncertainty (1.5 min)
- Limits and ethics (1 min)
- Live demo with backup (1.5 min)
- Next steps (0.5 min)

## Self-assessment checklist

- [ ] The five quick-start commands work in a fresh environment.
- [ ] `make test` passes without a network connection.
- [ ] The test set was evaluated once, after the model was chosen.
- [ ] Every number in the report has a sample size or an interval.
- [ ] At least one limitation names a measured failure or an untested slice.
- [ ] The model card says what the model must not be used for.
- [ ] No `data/` images, `*.pt` weights or files over 5 MB are committed.
- [ ] The presentation tells one story and does not read the report aloud.
- [ ] The live demo has a screenshot or recorded fallback.
- [ ] The one-sentence conclusion is repeated at the end.
