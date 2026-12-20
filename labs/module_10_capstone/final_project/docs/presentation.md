---
marp: true
theme: default
paginate: true
title: Pet Species Classifier
author: AI Models with Python — Module 10
---

# Pet Species Classifier

### From real pet photos to a tested prediction API

**AI Models with Python · Final Capstone · 2026**

<!--
Speaker note: 20 seconds.
This project takes real cat and dog photos through data preparation, model
training, held-out evaluation, responsible-AI review, and a small FastAPI demo.
-->

---

## Problem and users

- **Question:** does this photo show a cat or a dog?
- **Users:** a pet-photo organiser and the person reviewing its labels.
- **Goal:** a complete, honest, reproducible system — not the highest score.
- **Cost of an error:** a wrong album label, corrected by a person in seconds.

> A trustworthy pipeline on real photos beats a perfect score on a toy dataset.

<!--
Speaker note: 1 minute.
Name the user and the decision. State clearly that this is a low-stakes demo,
not a veterinary or lost-pet identification tool.
-->

---

## Dataset and split

| Item | Value |
|---|---|
| Source | Oxford-IIIT Pet |
| Classes | cat, dog |
| Images | 400 total: 280 train / 60 validation / 60 test |
| Per class | 140 train / 30 validation / 30 test |
| Licence | CC BY-SA 4.0 |
| Committed images | none |

- Stratified 70 / 15 / 15 split with a fixed seed.
- Real photos drawn across the Oxford-IIIT Pet cat and dog breeds.
- The test split is opened once, after the final model is chosen.

<!--
Speaker note: 1 minute.
Point to the split sizes and explain that the held-out test split stays closed
until the final evaluation.
-->

---

## Approach: one reproducible chain

```text
download → split → transforms → train → validate → test once
        → report + model card → FastAPI → tests
```

- Training, evaluation, and the API share the same preprocessing.
- Every run records seed, device, batch size, memory, time, and git commit.
- One command per step: data, train, tune, evaluate, report, serve, test.

<!--
Speaker note: 1.5 minutes.
Explain that the API reuses the evaluation transform, so serving does not drift
from evaluation.
-->

---

## Models compared fairly

| Model | Parameters | Trained | Why |
|---|---|---|---|
| SmallCNN | 287,714 | full model | honest CPU-friendly baseline |
| ResNet-18 | 11.2 M | new head | transfer learning |

- Same data split, preprocessing, metric, and evaluation protocol.
- AMP on CUDA; batch 32 with automatic back-off on out-of-memory.
- Tuning uses validation data only, never the test set.

<!--
Speaker note: 1.5 minutes.
Explain the difference between the baseline and transfer learning, and why the
test set must remain untouched during model selection.
-->

---

## Experiments

| Run | Image | Batch | LR | Val acc | Val loss | Test acc |
|---|---:|---:|---:|---:|---:|---:|
| tune_01 | 160 | 32 | 0.001 | 56.7% | 0.690 | — |
| tune_02 | 160 | 16 | 0.001 | 63.3% | 0.716 | — |
| tune_03 | 160 | 16 | 0.0001 | 65.0% | 0.677 | — |
| smallcnn_full | 224 | 32 | 0.001 | 83.3% | 0.452 | 43.3% |
| resnet18_transfer | 224 | 32 | 0.0003 | 81.7% | 0.512 | 80.0% |

- Six experiment rows in `reports/experiment_log.csv`.
- The validation-to-test gap shows why a held-out test pass is required.

<!--
Speaker note: 45 seconds.
Be honest about SmallCNN: strong validation accuracy, weak test accuracy.
ResNet-18 generalised much better on the same real test split.
-->

---

## Results: ResNet-18 on the held-out test split

| Metric | Value |
|---|---|
| Accuracy | **80.0%** |
| Accuracy 95% CI | **68.3% to 90.0%** |
| Macro F1 | **80.0%** |
| Log loss | 0.544 |
| Mean confidence | 65.7% |
| Test images | 60 real photos (30 cat, 30 dog) |

> 48 of 60 test photos were classified correctly.

<!--
Speaker note: 1.5 minutes.
Say the headline number with its interval and sample size. The interval is
honest about how much a different 60-photo sample could move the result.
-->

---

## Error analysis

| True \ Predicted | cat | dog |
|---|---:|---:|
| cat | 24 | 6 |
| dog | 6 | 24 |

- 12 errors on 60 test images, balanced across both classes.
- Confident mistakes include Bengal and Maine Coon cats predicted as dogs,
  and chihuahua, samoyed and Pomeranian dogs predicted as cats.
- The report lists each error with confidence and a proposed data or
  augmentation fix.

<!--
Speaker note: 45 seconds.
Explain one cell in plain words, then one concrete error from the report.
-->

---

## Responsible AI and limitations

- **Breed gap:** species is not breed; confident breed-level errors occur.
- **No reject class:** every image is forced into cat or dog.
- **Untested inputs:** night, blur, occlusion, multiple animals, drawings.
- **Fairness:** no breed, camera, or lighting slices, so no fairness claim.
- **Privacy:** pet photos can reveal homes and GPS; strip EXIF metadata.
- **Never for:** lost-pet ID, veterinary advice, wildlife, or legal decisions.

<!--
Speaker note: 1 minute.
Read the strongest limitation, then invite the hardest question. Mention the
human-review and confidence-threshold safeguards.
-->

---

## API and validation

- `GET /health` — model status and class list.
- `POST /predict` — label, confidence, probabilities, and detected pet box.
- `GET /model-info` — architecture, image size, and checkpoint provenance.
- `GET /demo` — minimal upload page with prediction and object box.
- Input checks: 415 wrong type, 413 over 5 MB, 400 corrupt/empty, 422 missing.
- **23 tests pass** using real data and a temporary API checkpoint.

<!--
Speaker note: 1 minute.
Mention one bad-input test, because that is what production breaks on.
-->

---

## Demo and reproducibility

1. Open `/docs` and show the API endpoints.
2. Upload a clear cat or dog photo from `data/pets_mini/test/`.
3. Show label, confidence, probabilities, and the detected pet box.
4. Upload an ambiguous image and explain the 0.60 escalation rule.
5. Rebuild the report from saved predictions:

```bash
uv run python -m src.evaluate --report-only
```

<!--
Speaker note: 1.5 minutes.
Rehearse with the network off. Keep a saved JSON response and screenshot as
fallback; never debug live for more than 20 seconds.
-->

---

## Next steps and conclusion

- Add harder photos: night, blur, occlusion, and multiple animals.
- Add a `none` / reject class and calibrate the confidence threshold.
- Collect breed, lighting, and camera slices; report the worst slice.
- Add drift monitoring, latency load testing, and a model registry entry.
- Try MobileNetV3-Small if the memory budget is tight.

> **One sentence:** this is a complete, tested, documented image-classification
> system that reaches 80.0% accuracy on 60 real held-out pet photos, with a 95%
> confidence interval of 68.3% to 90.0%.

**Questions?**

<!--
Speaker note: 30 seconds.
Repeat the one-sentence conclusion, then stop talking and take questions.
-->
