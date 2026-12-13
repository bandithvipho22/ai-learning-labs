# Evaluation report — Pet Species Classifier

Generated: 2026-12-13T08:17:25Z by `python -m src.evaluate --report-only`.

## Summary

The model was evaluated once on the held-out **12-image test split**.
Overall accuracy is **100.0%** with a 95% bootstrap confidence interval of **100.0% to 100.0%**.
Macro F1 is **100.0%** (95% CI 100.0% to 100.0%); weighted F1 is 100.0% and log loss is 0.330.

| Metric | Value | 95% CI |
|---|---|---|
| Accuracy | 100.0% | 100.0% to 100.0% |
| Macro F1 | 100.0% | 100.0% to 100.0% |
| Weighted F1 | 100.0% | not bootstrapped |
| Log loss | 0.330 | lower is better |

The interval comes from resampling the test rows with replacement (1000 resamples, seed 42). It describes uncertainty caused by this small test set; it does not cover a new camera, city or season.

## Data and split

- Dataset source: `synthetic` at `data/synthetic`.
- Classes: cat, dog.
- Image size: 64 pixels.
- Test images: 12 (the test split was not used for training or tuning).
- Split recipe: 70% train, 15% validation, 15% test, stratified by class.

## Per-class metrics

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| cat | 100.0% | 100.0% | 100.0% | 6 |
| dog | 100.0% | 100.0% | 100.0% | 6 |

Read a row like this: recall for `cat` is the share of cat-labelled test images the model found; precision is the share of cat predictions that were really labelled cat.

## Confusion matrix

| True \ Predicted | cat | dog |
|---|---|---|
| cat | 6 | 0 |
| dog | 0 | 6 |

![Confusion matrix](figures/confusion_matrix.png)

![Per-class metrics](figures/per_class_metrics.png)

## Confidence

Mean confidence on the predicted class is 74.0%. Because every prediction is correct, the probability assigned to the true class is the same number.

![Confidence histogram](figures/confidence_histogram.png)

![Reliability diagram](figures/calibration.png)

## Error analysis

**No test images were misclassified in this run.** That is a property of this small fixture, not proof that the model is perfect. The synthetic classes differ mainly by colour and shape, so a high score mostly proves that the data pipeline, training loop and evaluation code agree. Use the Oxford-IIIT Pet images (`make data` without `--smoke`) for a meaningful error analysis.

## Training curves

![Training curves](figures/training_curves.png)

The validation curve is the one that matters. A rising training curve with a flat or falling validation curve is overfitting.

## Example predictions

![Sample predictions](figures/sample_predictions.png)

## Model comparison

| Run | Model | Image | Batch | Epochs | LR | Val acc | Test acc |
|---|---|---|---|---|---|---|---|
| tune_02 | smallcnn | 48 | 8 | 2 | 0.003 | 100.0% | not evaluated |
| tune_04 | smallcnn | 48 | 8 | 2 | 0.003 | 100.0% | not evaluated |
| tune_01 | smallcnn | 48 | 16 | 2 | 0.003 | 100.0% | not evaluated |
| smoke | smallcnn | 64 | 16 | 3 | 0.001 | 100.0% | 100.0% |
| tune_03 | smallcnn | 64 | 8 | 2 | 0.0005 | 100.0% | not evaluated |

The comparison uses validation accuracy for model selection. The test column is filled only after the final model is chosen, so tuning cannot leak the test labels.

## Reproduce this report

```bash
python -m src.data --smoke
python -m src.train --smoke
python -m src.tune --smoke
python -m src.evaluate --smoke
python -m src.evaluate --report-only
```

For the full Oxford-IIIT Pet run, replace `--smoke` with `--config configs/smallcnn.yaml` or `--config configs/resnet18.yaml`.

## Caveats

- A single test pass is reported; the test set was not reused for tuning.
- The bootstrap interval covers sampling noise only, not dataset shift.
- See `../docs/LIMITATIONS.md` and `model_card.md` for the specific limits.
