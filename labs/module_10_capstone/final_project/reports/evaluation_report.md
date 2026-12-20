# Evaluation report — Pet Species Classifier

Generated: 2026-12-20T16:31:55Z by `python -m src.evaluate --report-only`.

## Summary

The model was evaluated once on the held-out **60-image test split**.
Overall accuracy is **80.0%** with a 95% bootstrap confidence interval of **68.3% to 90.0%**.
Macro F1 is **80.0%** (95% CI 68.1% to 90.0%); weighted F1 is 80.0% and log loss is 0.544.

| Metric | Value | 95% CI |
|---|---|---|
| Accuracy | 80.0% | 68.3% to 90.0% |
| Macro F1 | 80.0% | 68.1% to 90.0% |
| Weighted F1 | 80.0% | not bootstrapped |
| Log loss | 0.544 | lower is better |

The interval comes from resampling the test rows with replacement (1000 resamples, seed 42). It describes uncertainty caused by this small test set; it does not cover a new camera, city or season.

## Data and split

- Dataset source: `pets_mini` at `data/pets_mini`.
- Classes: cat, dog.
- Image size: 224 pixels.
- Test images: 60 (the test split was not used for training or tuning).
- Split recipe: 70% train, 15% validation, 15% test, stratified by class.

## Per-class metrics

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| cat | 80.0% | 80.0% | 80.0% | 30 |
| dog | 80.0% | 80.0% | 80.0% | 30 |

Read a row like this: recall for `cat` is the share of cat-labelled test images the model found; precision is the share of cat predictions that were really labelled cat.

## Confusion matrix

| True \ Predicted | cat | dog |
|---|---|---|
| cat | 24 | 6 |
| dog | 6 | 24 |

![Confusion matrix](figures/confusion_matrix.png)

![Per-class metrics](figures/per_class_metrics.png)

## Confidence

Mean confidence on the predicted class is 65.7%. The mean probability assigned to the true class is 60.3%.

![Confidence histogram](figures/confidence_histogram.png)

![Reliability diagram](figures/calibration.png)

## Error analysis

The model made **12 error(s)** out of 60 test images. Rows are sorted by confidence so the most confident mistakes appear first.

| Image | True | Predicted | Confidence | Proposed fix |
|---|---|---|---|---|
| `test/cat/Bengal_136.jpg` | cat | dog | 83.1% | Add similar lighting/pose to training data; check the crop and label. |
| `test/cat/Maine_Coon_121.jpg` | cat | dog | 72.9% | Add similar lighting/pose to training data; check the crop and label. |
| `test/dog/chihuahua_143.jpg` | dog | cat | 66.7% | Add similar lighting/pose to training data; check the crop and label. |
| `test/dog/samoyed_15.jpg` | dog | cat | 64.5% | Add similar lighting/pose to training data; check the crop and label. |
| `test/cat/Abyssinian_161.jpg` | cat | dog | 64.3% | Add similar lighting/pose to training data; check the crop and label. |
| `test/cat/Abyssinian_175.jpg` | cat | dog | 64.2% | Add similar lighting/pose to training data; check the crop and label. |
| `test/dog/samoyed_146.jpg` | dog | cat | 61.0% | Add similar lighting/pose to training data; check the crop and label. |
| `test/dog/yorkshire_terrier_144.jpg` | dog | cat | 60.6% | Add similar lighting/pose to training data; check the crop and label. |
| `test/dog/pomeranian_148.jpg` | dog | cat | 59.7% | Add similar lighting/pose to training data; check the crop and label. |
| `test/dog/pomeranian_100.jpg` | dog | cat | 56.5% | Add similar lighting/pose to training data; check the crop and label. |

Review each row by opening the image and asking: is the label right, is the crop sensible, and would a person make the same mistake? Record the answer in the experiment log before changing the model.

## Training curves

![Training curves](figures/training_curves.png)

The validation curve is the one that matters. A rising training curve with a flat or falling validation curve is overfitting.

## Example predictions

![Sample predictions](figures/sample_predictions.png)

## Model comparison

| Run | Model | Image | Batch | Epochs | LR | Val acc | Test acc |
|---|---|---|---|---|---|---|---|
| smallcnn_full | smallcnn | 224 | 32 | 12 | 0.001 | 83.3% | 43.3% |
| resnet18_transfer | resnet18 | 224 | 32 | 8 | 0.0003 | 81.7% | 80.0% |
| tune_03 | smallcnn | 160 | 16 | 12 | 0.0001 | 65.0% | not evaluated |
| tune_02 | smallcnn | 160 | 16 | 12 | 0.001 | 63.3% | not evaluated |
| tune_04 | smallcnn | 160 | 16 | 12 | 0.001 | 63.3% | not evaluated |
| tune_01 | smallcnn | 160 | 32 | 12 | 0.001 | 56.7% | not evaluated |

The comparison uses validation accuracy for model selection. The test column is filled only after the final model is chosen, so tuning cannot leak the test labels.

## Reproduce this report

```bash
python -m src.data --config configs/smallcnn.yaml
python -m src.train --config configs/smallcnn.yaml
python -m src.tune --config configs/smallcnn.yaml
python -m src.evaluate --config configs/smallcnn.yaml
python -m src.evaluate --report-only
```

For the transfer-learning run, use `configs/resnet18.yaml` in the data, train, tune and evaluate commands.

## Caveats

- A single test pass is reported; the test set was not reused for tuning.
- The bootstrap interval covers sampling noise only, not dataset shift.
- See `../docs/LIMITATIONS.md` and `model_card.md` for the specific limits.
