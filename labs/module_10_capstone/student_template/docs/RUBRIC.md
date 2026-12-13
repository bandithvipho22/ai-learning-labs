# Project rubric (100 points)

Use this for self-assessment and peer review. The weights match
`../../scripts/verify_submission.py`, so your automatic score and the human score
use the same six areas.

| # | Criterion | Weight | Excellent (full marks) | Adequate (half marks) | Missing (zero) |
|---|---|---|---|---|---|
| 1 | Required files and structure | 20 | Every file in the standard layout exists and is in the right folder. | One or two files missing or misplaced. | No runnable layout. |
| 2 | README and reproducibility | 25 | All sections; a stranger can install, train, evaluate and serve; seeds and versions stated. | Commands mostly work but one step is undocumented. | README missing or commands fail. |
| 3 | Tests | 20 | Data, model and API tests pass on CPU with no network; bad input and reload tested. | Tests exist but skip important behaviour or need the network. | No meaningful tests or tests fail. |
| 4 | Model metadata and artifacts | 15 | `model_meta.json` records classes, size, normalisation, dataset, seed, hash and metrics; checkpoint reloads. | Metadata misses two or more important fields. | No metadata or unreadable checkpoint. |
| 5 | Evaluation report | 10 | Intervals, per-class metrics, confusion matrix, error analysis, comparison, reproduction command. | Metrics exist but intervals or per-class results are missing. | Single accuracy number or no report. |
| 6 | Responsible AI and hygiene | 10 | Model card covers use, out-of-scope, specific limits, ethics, oversight and maintenance; no data/weights committed. | Model card exists but limits are vague; one hygiene issue. | No model card or committed dataset/weights. |

## Automatic check

From the module folder, with your project folder as the argument:

```bash
python scripts/verify_submission.py student_template
python scripts/verify_submission.py student_template --run-tests
```

- Proportional marks per criterion.
- Tests are checked statically by default; `--run-tests` runs pytest.
- Exit code is non-zero below `--min-score` (default 70).
- No GPU, no downloads, read-only.

## Presentation (separate oral mark)

Use `../../docs/PRESENTATION_GUIDE.md`. Seven parts, 7–8 minutes:

| Part | Time | What the listener needs |
|---|---|---|
| Problem and why | 1 min | Decision, users, cost of an error |
| Data | 1 min | Balance, examples, split sizes |
| Method | 1.5 min | Pipeline, baseline versus transfer |
| Results | 1.5 min | Metrics with intervals, confusion matrix |
| Limits and ethics | 1 min | Error examples, slices, model card |
| Live demo | 1.5 min | `/docs`, one good and one hard image |
| Next steps | 0.5 min | What data or work would improve it |

## Self-assessment checklist

- [ ] Five quick-start commands work in a fresh environment.
- [ ] `make test` passes without a network connection.
- [ ] Test set evaluated once, after the model was chosen.
- [ ] Every number has a sample size or an interval.
- [ ] At least three limitations are specific and measured.
- [ ] The model card says what the model must not be used for.
- [ ] No data images, weights or files over 5 MB are committed.
- [ ] The slides tell one story; they are not the report read aloud.
- [ ] The demo has a screenshot or recorded fallback.
- [ ] The one-sentence conclusion is repeated at the end.
