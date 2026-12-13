# Lab 9.4 - Testing and validating predictions

**Handbook:** Module 9, Lesson 9.4 (2 hours).

## Purpose

Test the system, not just the model. Cover good input, bad input, preprocessing
edge cases, notebook-versus-API agreement, latency and a realistic pilot. The
test pyramid: many fast tests at the bottom, a few expensive checks at the top.

## Run

Fast automated suite (no server, no network):

```bash
uv run python -m pytest tests -q
```

Load test (start the service from lab 9.3 first):

```bash
uv run python labs/lab_9_4_testing_validation/load_test.py --requests 40 --concurrency 5 --out outputs/load_test.json
```

Pilot: copy `pilot_validation_template.csv`, fill one row per image with the
reviewer's decision, and complete `validation_checklist.md` with evidence.

## What you should see

- `43 passed` in a few seconds. The fixture uses a temporary synthetic model.
- Coverage of: health, docs, valid JPEG/PNG, 415, 413, 400, grayscale,
  transparent PNG, batch limit, uncertain mode, 20-image agreement and a
  latency budget.
- `load_test.json` with `p50_ms`, `p95_ms`, `throughput_rps`, `errors` and
  `success_rate`. No server means a clear message and exit code 2, not a crash.
- A completed checklist with a pass criterion and evidence for each row.

Pass criteria from the handbook: at least 99% label agreement on 20+ images,
correct 4xx for invalid input, pilot accuracy meeting the target, and response
time within the agreed budget. Report the sample size next to every score.

## Exercises

1. **Easy.** Add a test for an empty file with content type `image/png`. Which
   status code should it return, and why?
2. **Medium.** Run the load test at concurrency 1, 5 and 20. Plot p50 and p95.
   Where does throughput stop improving?
3. **Hard.** Build a 50-image pilot set from a source not used in training, have
   a second person label it, and compute per-slice accuracy with the Module 8
   `rai.slices` helpers. Write the release recommendation.
