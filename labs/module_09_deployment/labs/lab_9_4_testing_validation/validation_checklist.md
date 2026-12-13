# API validation checklist

Use this before a pilot. Keep the evidence beside the release; a checked box
without evidence is not a pass.

## 1. Model contract

- [ ] `model_meta.json` exists and lists `classes`, `image_size`, `mean`, `std`, `architecture`, `version`, `training_date`, `git_commit`.
- [ ] Class order matches training. Compare the list in `/model-info` with the training report.
- [ ] `/health` returns 200 and a model version.
- [ ] `/model-info` returns the same version and checkpoint SHA-256 as the release record.
- [ ] `torch.load(..., weights_only=True)` succeeds; no unpickled custom classes.

Evidence: `inspect_checkpoint.py` output, `/model-info` JSON, checkpoint hash.

## 2. Prediction agreement

- [ ] 20 or more held-out images sent through the notebook and the API.
- [ ] Same label for at least 99% of them (target: 100%).
- [ ] Probabilities differ by less than 1e-4.
- [ ] Preprocessing is the evaluation transform, not the augmentation pipeline.
- [ ] Grayscale and transparent PNG produce sensible predictions.

Evidence: `pytest tests/test_consistency.py`, comparison CSV.

## 3. Invalid input

- [ ] Wrong content type returns 415, not 500.
- [ ] File above 5 MB returns 413 (or 400 if your deployment uses that code consistently; document it).
- [ ] Corrupt or truncated image returns 400.
- [ ] Empty file returns 400.
- [ ] Batch with more than 8 files returns 400.
- [ ] No traceback or file path is returned to the client.

Evidence: pytest report, manual curl output.

## 4. Latency and load

- [ ] Warm-up request ignored in the timing report.
- [ ] p50 and p95 measured with realistic images and the production CPU.
- [ ] p95 within the target agreed with the product owner (suggested: under 1 s for 224 px on CPU).
- [ ] Throughput recorded at the planned concurrency.
- [ ] Error rate zero in the load test.

Evidence: `load_test.py` JSON with requests, concurrency, p50, p95, errors.

## 5. Pilot with real users

- [ ] At least 50 genuinely new images, not from the training set.
- [ ] A domain expert reviewed every prediction.
- [ ] Accuracy and per-slice accuracy meet the target from the problem definition.
- [ ] Low-confidence predictions are routed to a reviewer and the rule is written down.
- [ ] Users know the output is an automated suggestion and how to report an error.
- [ ] Privacy review: consent or legal basis, EXIF stripped, retention period defined.

Evidence: `pilot_validation_template.csv`, expert notes, signed checklist.

## 6. Operations

- [ ] Logs contain timestamp, status, latency and predicted label; not image bytes.
- [ ] Dashboard or alert for error rate, latency and confidence drift.
- [ ] Rollback to the previous model folder tested.
- [ ] Service is not exposed publicly without authentication or a gateway.
- [ ] Container runs as a non-root user and the healthcheck passes.

Evidence: log sample, monitoring screenshot, rollback record, `docker inspect` user.
