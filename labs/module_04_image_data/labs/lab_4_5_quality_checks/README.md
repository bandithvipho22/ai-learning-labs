# Lab 4.5 — Image data quality checks

**Handbook lesson:** 4.5 Image data quality checks.

**Purpose:** compute cheap scores for every image, flag the suspicious ones and
review them in a contact sheet. The computer flags; a person decides.

## Run

```bash
uv run python labs/lab_4_5_quality_checks/quality_demo.py
```

## What you should see

- `outputs/lab_4_5/quality.csv` with `file,label,width,height,aspect_ratio,
  brightness,sharpness,flags,ok`.
- Printed flags on the demo pool: `blurry`, `tiny`, `too_dark`, `unreadable`
  (46 images measured, 4 flagged).
- `quality_contact_sheet.png`: the 24 most suspicious images, with brightness,
  sharpness and flags in each title.
- `quality_histograms.png`: distributions to help choose thresholds.

Brightness is the mean grayscale value (0-255). Sharpness is the variance of the
4-neighbour Laplacian; blurry images have low variance. A tiny image is below
`min_side`; an extreme aspect ratio is over `max_aspect_ratio`.

The demo does **not** delete anything. A flag is an invitation to look.

## Exercises

1. **Easy:** lower `min_brightness` to 5. Which images leave the review list?
2. **Medium:** compute quality on a dataset you own. Choose thresholds from the
   lowest 5% and explain the choice in one paragraph.
3. **Hard:** add a "colour cast" score (mean R minus mean B). Does it catch
   images your brightness and sharpness checks miss? Plot one example.
