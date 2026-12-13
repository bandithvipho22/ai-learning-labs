# Lab 9.3 - Image prediction API

**Handbook:** Module 9, Lesson 9.3 (2 hours).

## Purpose

Connect the checkpoint from lab 9.1 to a real FastAPI service. Load the model
once, reuse the evaluation transform, validate uploads, return label,
confidence and probabilities, and send low-confidence results to a reviewer.

## Run

Terminal 1:

```powershell
$env:MODEL_DIR = "outputs/smoke_model"
uv run python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2:

```bash
uv run python labs/lab_9_3_image_prediction_api/client_predict.py --image path/to/photo.jpg
uv run python labs/lab_9_3_image_prediction_api/client_predict.py --model-dir outputs/smoke_model
```

The second form works offline with `TestClient`.

## What you should see

- <http://127.0.0.1:8000/> - an HTML upload page with a preview and JSON result.
- <http://127.0.0.1:8000/docs> - documented endpoints.
- `GET /health` - status, model version, classes, uptime.
- `GET /model-info` - architecture, image size, mean/std, threshold, device,
  checkpoint SHA-256.
- `POST /predict` - `label`, `top_label`, `confidence`, `probabilities`,
  `uncertain`, `threshold`, `model_version`, `latency_ms`.
- `POST /predict-batch` - up to 8 files, one response with all predictions.
- A low-confidence image returns `label: "uncertain"` while `top_label` still
  shows the model's best guess.

Errors: wrong type **415**, over 5 MB **413**, corrupt bytes **400**, batch over
8 **400**, model missing **503**. The response header `X-Process-Time-Ms` shows
total request time. Logs show method, path, status and latency, not image bytes.

The request path:

```text
upload -> content type -> size limit -> decode -> RGB -> resize -> normalise
       -> model -> softmax -> threshold -> JSON
```

## Exercises

1. **Easy.** Upload a grayscale photo and a transparent PNG. Both should return
   200. Explain what `to_rgb` did to each.
2. **Medium.** Set `CONFIDENCE_THRESHOLD=0.9`, restart, and predict a blurry
   image. Compare the auto-processed share with 0.6.
3. **Hard.** Add `GET /predict-url?url=...` that downloads an image with a
   timeout and size cap. List the security risks (SSRF, redirects, huge files)
   before you write it.
