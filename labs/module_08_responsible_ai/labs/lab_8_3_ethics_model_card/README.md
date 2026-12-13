# Lab 8.3 - Ethics, model cards and human oversight

**Handbook:** Module 8, Lesson 8.3 (1 hour).

## Purpose

Turn responsible-AI principles into artifacts: a model card with limits, a
review threshold with a measurable workload, a privacy report for EXIF/GPS, and
a checklist you can defend in a review.

## Run

From the module root:

```bash
uv run python labs/lab_8_3_ethics_model_card/make_model_card.py
uv run python labs/lab_8_3_ethics_model_card/human_in_the_loop.py
uv run python labs/lab_8_3_ethics_model_card/strip_exif.py
```

Then read `labs/lab_8_3_ethics_model_card/case_discussion.md` and answer the
seven questions in a group.

## What you should see

- `reports/MODEL_CARD.md`: eight required sections rendered from
  `configs/model_card.yaml`; the renderer refuses a missing or empty section.
- `outputs/lab_8_3/review_policy.csv` and `review_policy.png`: as the threshold
  rises from 0.50 to 0.95, the share sent to a reviewer rises and the automatic
  part becomes more accurate. No threshold makes a bad model safe.
- `outputs/lab_8_3/clean/photo_with_gps.jpg`: the same pixels with no EXIF, no
  author, no timestamp and no GPS.
- `outputs/lab_8_3/privacy_report.md`: tags and coordinates before, zero after,
  and a verification flag. The original photo is untouched.
- `reports/checklist.md` after
  `uv run python -m rai.cli checklist --config configs/checklist.yaml --out reports/checklist.md`.

The case study: an invoice classifier is 97% accurate overall but 70% on
handwritten invoices. Ask who is affected, which metric was missing, and what
the team should do before widening automation.

## Exercises

1. **Easy.** Add one limitation to `configs/model_card.yaml` that your own model
   would need, and rerun the card. Does the audit quote it?
2. **Medium.** Change the synthetic confidence distribution so the model is
   overconfident on errors. At which threshold does auto-processed accuracy drop
   below 0.90? What is the review workload?
3. **Hard.** Add a `school` or `site` column to the slice metadata and make the
   audit flag it. Write the data-collection plan that would close the gap
   without exposing personal data.
