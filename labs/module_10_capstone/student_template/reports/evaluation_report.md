# Evaluation report — TODO: your project name

TODO: generate this file from `reports/predictions.csv` with
`python -m src.evaluate --report-only`. Do not type the numbers by hand.

## Summary

TODO: one paragraph. State the test-set size, the accuracy with its 95% bootstrap
interval, and macro F1. Example shape: "On N held-out test images, accuracy was
X% (95% CI A%–B%) and macro F1 was Y%."

| Metric | Value | 95% CI |
|---|---|---|
| Accuracy | TODO | TODO |
| Macro F1 | TODO | TODO |
| Weighted F1 | TODO | not bootstrapped |
| Log loss | TODO | lower is better |

## Data and split

TODO: dataset name, licence, classes, number of images, split sizes, seed, and
one sentence on how you checked for leakage or duplicates.

## Per-class metrics

TODO: fill from your metrics output. Never report only overall accuracy.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| TODO | TODO | TODO | TODO | TODO |

## Confusion matrix

TODO: a Markdown table and `figures/confusion_matrix.png`.

## Error analysis

TODO: review at least 10 errors (or all errors if fewer). For each one record the
image, true label, predicted label, confidence and a proposed fix. If there are
no errors, explain why the fixture is too easy and what you will do next.

## Model comparison

TODO: at least four runs from `reports/experiment_log.csv`, with validation
accuracy. Explain which settings won and why the test set stayed closed.

## Reproduction

```bash
python -m src.data --smoke
python -m src.train --smoke
python -m src.evaluate --smoke
python -m src.evaluate --smoke --report-only
```

## Caveats

TODO: two or three specific limits. Include the sample size and any untested
slice. Link to `../docs/LIMITATIONS.md` and `model_card.md`.
