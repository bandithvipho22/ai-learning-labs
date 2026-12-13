# Lab 3.1 — Problem definition and SMART objectives

**Handbook lesson:** 3.1 Problem definition and project objectives.

**Purpose:** fill the five-box canvas (decision, task and output, data, metric,
constraints) and prove it is complete enough to survive peer review.

## Run

```bash
uv run python labs/lab_3_1_problem_definition/render_canvas.py
```

## What you should see

- `outputs/lab_3_1/canvas_invoice.md` and `.png` — a four-class invoice triage
  canvas, all five SMART letters green.
- `outputs/lab_3_1/canvas_container.md` and `.png` — a detection canvas with a
  box annotation requirement.
- `outputs/lab_3_1/canvas_template.md` and `.png` — the empty template. The
  validation prints several errors; that is the design. The template is a
  to-do list, not a ready project.

The PNG is the "one page on the wall" version. The markdown is the version you
paste into a ticket or commit.

## SMART objectives checklist

Review your own canvas against this table. A row is only a "yes" when another
person can check it without asking you a question.

| Letter | Question | Pass example | Fail example |
|---|---|---|---|
| Specific | Does it name the images and exactly one output? | "Classify scanned invoices into four types." | "Use AI to improve finance." |
| Measurable | Is there a number, a metric and a target? | "Macro recall at least 0.92." | "High accuracy." |
| Achievable | Do enough labelled images exist or can they be collected? | "4,200 pages archived; 300 per class planned." | "We hope 500 images are enough." |
| Relevant | Does a named decision change because of the output? | "Routes pages to four approval queues." | "A demo for the leadership day." |
| Time-bound | Is there a date for the pilot? | "Pilot ready in 8 weeks." | "Soon." |

## Exercises

1. **Easy:** copy `configs/canvas_template.yaml` to `my_canvas.yaml`, fill the
   five boxes for a project you know, and validate it. Aim for zero errors and
   zero warnings.
2. **Medium:** change the invoice canvas to detection (find the total amount on
   each page). Notice how the output and the annotation requirement change.
3. **Hard:** write a second canvas with a deliberately bad metric (plain
   accuracy on a 95/5 imbalance). Explain in two sentences why the canvas passes
   validation but is still a weak objective, then fix the metric.
