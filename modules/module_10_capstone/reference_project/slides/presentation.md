---
marp: true
theme: default
paginate: true
title: Pet Species Classifier
author: AI Models with Python — Module 10
---

# Pet Species Classifier

### From a folder of photos to a tested prediction API

**AI Models with Python — Final project**
Your name · 2026

<!--
Speaker note: 20 seconds.
One sentence: this project takes cat and dog photos through data, training,
evaluation, responsible-AI review and a small web service.
-->

---

## Problem and why

- **Decision:** does this photo show a cat or a dog?
- **Users:** a low-stakes pet-photo organiser and the person reviewing its labels.
- **Success:** a complete, honest, reproducible system — not the highest score.
- **Cost of an error:** a wrong album label, corrected by a person in seconds.

> A perfect score on a tiny fixture is not the goal. A trustworthy pipeline is.

<!--
Speaker note: 1 minute.
Name the user and the decision. Say explicitly that this is not a vet tool.
-->

---

## Data

| Item | Committed smoke run | Full project path |
|---|---|---|
| Source | Synthetic images from `labkit` | Oxford-IIIT Pet |
| Classes | cat, dog | cat, dog |
| Images | 56 train / 12 val / 12 test | 200 per class |
| Licence | repository code | CC BY-SA 4.0 |
| Committed? | no data in git | downloaded into `data/` |

- Stratified 70 / 15 / 15 split, fixed seed.
- Test split opened once, with the final model.

<!--
Speaker note: 1 minute.
Point at the split sizes. Explain that no dataset or weight is committed.
-->

---

## Method: one chain, every link testable

```text
download / generate → clean + split → train → validate → test once
      → report + model card → FastAPI → tests
```

- Preprocessing is shared by training, evaluation and the API.
- `make data`, `train`, `evaluate`, `serve`, `test`, `report`.
- Every run writes `run_summary.json`: device, memory, batch, seed, time.

<!--
Speaker note: 1.5 minutes in the method block.
The important idea is reuse: the API calls the same transform as evaluation.
-->

---

## Models compared fairly

| Model | Parameters | What is trained | Why |
|---|---|---|---|
| SmallCNN | 287,714 | everything | honest baseline, CPU friendly |
| ResNet-18 | 11.2 M | new head (or layer4 + head) | transfer learning |
| MobileNetV3-Small | optional | new head | smaller 8 GB option |

- Same splits, same preprocessing, same metric.
- AMP on CUDA; batch 32 halves on out-of-memory.
- Tuning uses validation only, never the test set.

<!--
Speaker note: 1.5 minutes.
Explain baseline versus transfer. Mention that the test set stays closed.
-->

---

## Experiments

| Run | Image | Batch | LR | Val accuracy | Val loss |
|---|---|---|---|---|---|
| smoke | 64 | 16 | 0.001 | 100% | 0.333 |
| tune_01 | 48 | 16 | 0.003 | 100% | 0.002 |
| tune_02 | 48 | 8 | 0.003 | 100% | 0.00002 |
| tune_03 | 64 | 8 | 0.0005 | 100% | 0.427 |

- Five rows in `reports/experiment_log.csv`, one per run.
- Ties are broken by validation loss, not by wishful thinking.
- The synthetic fixture is too easy; the full run is the real comparison.

<!--
Speaker note: part of results, 45 seconds.
Be honest: the fixture saturates. The table proves the logging works.
-->

---

## Results

- **Accuracy 100.0%** — 95% bootstrap CI **100.0% to 100.0%**
- **Macro F1 100.0%** (95% CI 100.0%–100.0%)
- Log loss **0.330**, mean confidence **74.0%**
- n = **12 synthetic test images**

> The interval is honest about the sample. It is not evidence of real-photo
> accuracy, because no real photo was in this evaluation.

<!--
Speaker note: 1.5 minutes.
Say the number, the interval and the sample size in one breath.
-->

---

## Confusion matrix and errors

| True \ Predicted | cat | dog |
|---|---|---|
| cat | 6 | 0 |
| dog | 0 | 6 |

- Zero errors on the smoke fixture.
- Why: colour and shape separate the synthetic classes almost perfectly.
- The report still contains the error-analysis section and tags for the full run.
- A confident mistake is more useful to study than an average score.

<!--
Speaker note: 45 seconds.
Explain one cell in plain words: all six cat images were called cats.
Then explain why that is not impressive.
-->

---

## Limits and ethics

- **Synthetic shortcut:** colour alone can separate the smoke classes.
- **No reject class:** any image is forced into cat or dog.
- **Untested:** night, blur, occlusion, multiple animals, drawings, breeds.
- **Fairness:** no breed/camera/lighting slices, so no fairness claim.
- **Privacy:** pet photos can reveal homes and GPS; strip EXIF.
- **Never for:** lost-pet identification, veterinary advice, wildlife or legal decisions.

<!--
Speaker note: 1 minute.
Read the strongest limitation, not the whole list. Invite the hardest question.
-->

---

## Deployment: a small, tested API

- `GET /health` — model loaded, class list.
- `POST /predict` — label, confidence, both probabilities.
- `GET /model-info` — version, image size, checkpoint provenance.
- Validation: 415 wrong type, 413 too large, 400 corrupt/empty, 422 no file.
- **22 tests** pass on CPU with a tiny synthetic checkpoint, no downloads.
- One lifespan load; same preprocessing as evaluation.

<!--
Speaker note: 1 minute.
Mention one bad-input test, because that is what production breaks on.
-->

---

## Live demo

1. Open `/docs` and show the two endpoints.
2. Upload a clear cat photo → label and probabilities.
3. Upload a dark or ambiguous image → lower confidence.
4. Apply the 0.60 escalation rule out loud.
5. If the network fails: show the recorded screenshot and the saved JSON response.

**Backup:** `python -m src.evaluate --smoke --report-only` rebuilds the evidence offline.

<!--
Speaker note: 1.5 minutes.
Rehearse with the network off. Never debug live for more than 20 seconds.
-->

---

## Next steps and conclusion

- Run the full Oxford-IIIT Pet path and replace the smoke numbers.
- Add a `none` / reject class and calibrate the confidence threshold.
- Collect breed, lighting and camera slices; report the worst slice.
- Add drift monitoring, latency load test and a model registry entry.
- Try MobileNetV3-Small if the 8 GB budget is tight.

> **One sentence:** this is a complete, tested, documented image-classification
> system whose committed accuracy honestly describes a small synthetic fixture.

**Questions?**

<!--
Speaker note: 30 seconds.
Repeat the one-sentence conclusion, then stop talking and take questions.
-->
