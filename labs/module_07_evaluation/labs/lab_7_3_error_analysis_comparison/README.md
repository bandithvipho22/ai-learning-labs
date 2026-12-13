# Lab 7.3 — Error analysis and model comparison

**Handbook:** Module 7, Lesson 7.3 (see
[the handbook map](../../../../docs/handbook-map.md#module-7--deep-learning-model-evaluation-5-h)).

## Purpose

Read the mistakes, group them into patterns, and compare two models with
uncertainty. The lab produces the complete evaluation report with the six
handbook sections in Markdown and HTML.

## Run

From the module folder:

```bash
uv run python labs/lab_7_3_error_analysis_comparison/error_analysis.py --boot 1000
```

This creates a five-class synthetic prediction file and a weaker comparison
model, then writes the report. With a real model:

```bash
uv run python labs/lab_7_3_error_analysis_comparison/error_analysis.py \
    --pred outputs/resnet18/predictions.npz
```

Tag mistakes after a human review:

```bash
uv run python labs/lab_7_3_error_analysis_comparison/error_tagger.py \
    --pred outputs/lab_7_3/predictions.npz
uv run python labs/lab_7_3_error_analysis_comparison/error_tagger.py \
    --pred outputs/lab_7_3/predictions.npz --rank 1 --tag "label error" \
    --notes "actually a dog"
```

## What you should see

- The eight most confident mistakes with file names and probabilities, and
  `outputs/lab_7_3/error_gallery.png`. Synthetic runs draw placeholders because
  the image paths do not exist on disk.
- `error_tags.csv` with suggested tags (`label error`, `hard image`,
  `class overlap`, `other`) and `error_tag_summary.png`.
- Accuracy and macro-F1 with bootstrap intervals, for example
  `0.764 (95% CI 0.716 to 0.812)`.
- A paired bootstrap difference around +0.10 with an interval above zero, and a
  McNemar result with b and c discordant counts.
- A cost table with parameters, milliseconds per image and model size for the
  model, the weaker model and the majority baseline.
- `outputs/lab_7_3/reports/evaluation_report.md` and
  `evaluation_report.html`, with sections: goal and data, metrics with
  intervals, confusion matrices, error analysis, model comparison, limitations.
- `outputs/lab_7_3/reports/test_set_guard.json` and `run_summary.json`.

## Exercises

1. **Easy.** Open the HTML report. Find the three most confused pairs and the
   weakest class. Write one action for each.
2. **Medium.** Tag ten mistakes in `error_tags.csv` by hand, rerun the lab with
   the same prediction file, and check the human tags survive in the lab sheet.
   Then regenerate the report and compare the tag chart.
3. **Harder.** Replace the weaker model with your Module 6 SmallCNN
   predictions. Do the accuracy intervals overlap? What does McNemar say, and
   how do latency and model size change the decision?
