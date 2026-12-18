# Module 9 - Deep Learning Model Deployment

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-1f4e79)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-c55a11)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-70ad47)](../../docs/LICENSE)

Save a trained model with its metadata, wrap it in a validated FastAPI service,
test the whole path with pytest, and ship a CPU container - on one 8 GB GPU or a
plain CPU.

---

## 1. Overview

A model in a notebook helps nobody else. This module turns a checkpoint into a
service: `state_dict` plus a metadata contract, one model loaded at startup, the
same preprocessing as evaluation, strict upload validation, a reject option for
low confidence, request logging, tests and a CPU Docker image.

```mermaid
flowchart LR
    C[Client] -->|POST /predict<br/>multipart image| A[FastAPI /predict]
    A --> V{Validate<br/>type, 5 MB, decode}
    V -->|bad| E[400 / 413 / 415]
    V -->|good| P[Preprocess<br/>RGB, resize, normalise]
    P --> M[SmallCNN<br/>eval mode]
    M --> S[Softmax]
    S --> D{confidence >= 0.6?}
    D -->|yes| L[class label]
    D -->|no| U[uncertain -> reviewer]
    L --> J[JSON response]
    U --> J
```

> **Security basics.** This is a teaching service with **no authentication**.
> Do not expose it to the public internet as-is. Put it behind a gateway with
> TLS, authentication, rate limits and request logging that does not store image
> bytes. Validate content type and size before decoding, load checkpoints only
> from trusted sources with `weights_only=True`, run the container as a non-root
> user, and never upload private images to a demo deployment.

## 2. What you will learn

- **Lesson 9.1 - Saving and loading trained models.** Export `state_dict` plus
  `model_meta.json` (classes, image size, mean, std, architecture, version,
  training date, git commit); rebuild the architecture; verify identical
  predictions; use safe `torch.load(weights_only=True)`; optional ONNX parity.
- **Lesson 9.2 - Introduction to API development using FastAPI.** Build a
  minimal app with `/health`, `/hello/{name}`, validated `POST /echo` and
  automatic `/docs`; call it from Python, bash curl and PowerShell.
- **Lesson 9.3 - Integrating models into APIs for image prediction.** Load the
  model once in the lifespan, reuse the evaluation transform, validate uploads,
  return label/confidence/probabilities, reject low confidence as `uncertain`,
  log latency, expose `/model-info` and `/predict-batch` (max 8).
- **Lesson 9.4 - Testing and validating model predictions.** Test with
  `TestClient`, cover bad input and edge cases, compare notebook and API
  predictions on 20 images, measure p50/p95 under concurrency, and fill a pilot
  validation checklist.

## 3. Prerequisites and hardware

- Python 3.10 or newer (tested on 3.13); the shared `labkit` package.
- PyTorch 2.3+ and torchvision 0.18+; FastAPI, uvicorn, python-multipart,
  httpx, requests.
- Runs on an **8 GB GPU or CPU**. `DEVICE=auto` uses CUDA when available;
  the Docker image is CPU-only. The smoke model is
  under 1 MB and the full 160 px SmallCNN still uses far less than 1 GB. Docker
  is optional.

## 4. Quick start - five commands

```bash
git clone https://github.com/your-org/ai-models-with-python-labs.git
cd ai-models-with-python-labs/labs/module_09_deployment
uv sync --all-packages
uv run python labs/lab_9_1_save_load/train_for_api.py --smoke
uv run python -m serving.smoke --model-dir outputs/smoke_model
```

PowerShell equivalents:

```powershell
uv sync --all-packages
uv run python labs/lab_9_1_save_load/train_for_api.py --smoke
uv run python -m serving.smoke --model-dir outputs/smoke_model
$env:MODEL_DIR = "outputs/smoke_model"
uv run python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000/docs> or the upload page at
<http://127.0.0.1:8000/>.

## 5. Project structure

```text
module_09_deployment/
├── README.md                     # this file
├── pyproject.toml                # installs the `serving` package
├── Makefile                      # setup, smoke, test, lint, serve, run-all
├── Dockerfile                    # CPU image, non-root, healthcheck
├── docker-compose.yml            # one service, port 8000
├── .env.example                  # MODEL_DIR, threshold, upload limit
├── app/                          # FastAPI application
│   ├── main.py                   # factory, lifespan, logging, upload page
│   ├── config.py                 # environment settings
│   ├── schemas.py                # Pydantic request/response models
│   ├── routers/health.py         # /health, /model-info
│   ├── routers/predict.py        # /predict, /predict-batch validation
│   └── static/index.html         # drag-and-drop upload page
├── src/serving/                  # importable logic, no HTTP required
│   ├── loading.py                # SmallCNN, save/load, metadata validation
│   ├── preprocessing.py          # decode, RGB, resize, normalise
│   ├── predictor.py              # model + threshold + JSON predictions
│   ├── train.py                  # reproducible API checkpoint trainer
│   └── smoke.py                  # fast TestClient smoke check
├── labs/
│   ├── lab_9_1_save_load/        # train_for_api.py, inspect, ONNX
│   ├── lab_9_2_fastapi_basics/   # minimal app and Python client
│   ├── lab_9_3_image_prediction_api/ # full-service client
│   └── lab_9_4_testing_validation/   # load test, checklist, pilot CSV
├── configs/train.yaml            # smoke and full training settings
├── docs/DATA.md                  # synthetic and Oxford-IIIT Pet details
├── data/                         # generated/downloaded data (git-ignored)
├── outputs/                      # checkpoints and runs (git-ignored)
└── tests/                        # 43 fast tests, tiny model, no network
```

## 6. Lab index

| Lab | Format | Handbook lesson | Command | Time (CPU) | Peak memory |
|---|---|---|---|---|---|
| 9.1a | `.py` | 9.1 export | `uv run python labs/lab_9_1_save_load/train_for_api.py --smoke` | ~ 8 s | < 600 MB |
| 9.1b | `.py` | 9.1 reload | `uv run python labs/lab_9_1_save_load/inspect_checkpoint.py --model-dir outputs/smoke_model` | < 5 s | < 400 MB |
| 9.1c | `.py` | 9.1 ONNX (optional) | `uv run python labs/lab_9_1_save_load/onnx_export.py --model-dir outputs/smoke_model` | < 5 s | < 400 MB |
| 9.2 | `.py` | 9.2 FastAPI basics | `uv run python labs/lab_9_2_fastapi_basics/client_examples.py --base-url http://127.0.0.1:8011` | < 3 s offline | < 200 MB |
| 9.3 | `.py` | 9.3 full service | `MODEL_DIR=outputs/smoke_model uv run python -m uvicorn app.main:app --port 8000` then client | ~ 3 s per request | < 600 MB |
| 9.4a | `.py` | 9.4 pytest | `uv run python -m pytest tests -q` | ~ 15 s | < 700 MB |
| 9.4b | `.py` | 9.4 load test | `uv run python labs/lab_9_4_testing_validation/load_test.py --requests 40 --concurrency 5` | server required | n/a |
| smoke | `.py` | all | `uv run python -m serving.smoke --model-dir outputs/smoke_model` | ~ 3 s | < 500 MB |

*(All Module 9 labs intentionally use `.py` scripts and Uvicorn/FastAPI services rather than notebooks because they test HTTP servers, concurrency/load testing, and deployment packaging.)*

Full training (`--download`, 160 px, 3 epochs) is the only longer run. It fits
comfortably within a 6–8 GB CUDA GPU (such as the NVIDIA RTX 1000 Ada) and falls
back cleanly to CPU.

## 7. Step-by-step instructions

### Lab 9.1 - save, reload, verify

```bash
uv run python labs/lab_9_1_save_load/train_for_api.py --smoke
uv run python labs/lab_9_1_save_load/inspect_checkpoint.py --model-dir outputs/smoke_model
```

The training script writes:

- `outputs/smoke_model/model.pt` - a `state_dict`, not a pickled model.
- `outputs/smoke_model/model_meta.json` - classes in output order, image size,
  mean, std, architecture, version, training date, git commit, metrics.
- `outputs/smoke_model/run_summary.json` - device, seconds, batch size, metrics.

The inspector prints the metadata, loads the checkpoint with
`torch.load(..., weights_only=True)`, rebuilds the architecture, compares two
independent loads (max logit difference 0.00000000), times one prediction and
prints the JSON. This is the evidence for the "reloaded equals in-memory" test.

Optional ONNX:

```bash
uv run python labs/lab_9_1_save_load/onnx_export.py --model-dir outputs/smoke_model
```

If `onnx`/`onnxruntime` are not installed, the script prints the install command
and exits successfully. ONNX is not required for the API.

### Lab 9.2 - minimal FastAPI app

Terminal 1:

```bash
uv run python -m uvicorn minimal_app:app --app-dir labs/lab_9_2_fastapi_basics --port 8011 --reload
```

Terminal 2:

```bash
uv run python labs/lab_9_2_fastapi_basics/client_examples.py --base-url http://127.0.0.1:8011
```

Endpoints: `GET /health` (includes a service signature), `GET /hello/{name}`,
`POST /echo` with a Pydantic `EchoRequest`, and automatic `/docs`. Invalid echo
bodies return 422. The client prints bash curl and PowerShell equivalents. If no
server is running it falls back to `TestClient` and says so.

### Lab 9.3 - full prediction service

Terminal 1 (PowerShell shows the environment variable):

```powershell
$env:MODEL_DIR = "outputs/smoke_model"
uv run python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Bash/macOS:

```bash
MODEL_DIR=outputs/smoke_model uv run python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2:

```bash
uv run python labs/lab_9_3_image_prediction_api/client_predict.py --image path/to/photo.jpg
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@photo.jpg;type=image/jpeg"
```

Open `/docs`:

1. Expand `POST /predict` and click **Try it out**.
2. Choose a JPEG or PNG, click **Execute**.
3. Capture the request URL plus the JSON response and save it as
   `docs/screenshots/predict-docs.png` (create the folder; screenshots are not
   committed by default).
4. Repeat for `/model-info` and `/predict-batch` if you need evidence for a
   review.

What the response contains: `label` (or `uncertain`), `top_label`,
`confidence`, `probabilities`, `uncertain`, `threshold`, `model_version` and
`latency_ms`. The `X-Process-Time-Ms` response header carries total time.

The service validates content type (415), size above 5 MB (413), corrupt or
truncated bytes (400), and batch size above 8 (400). A grayscale or transparent
PNG is accepted: grayscale becomes RGB, transparency is composited on white.

### Lab 9.4 - tests, load, pilot

```bash
uv run python -m pytest tests -q
```

The suite uses a tiny synthetic checkpoint in `tmp_path`, never downloads and
covers health, docs, valid images, 415, 413, 400, grayscale, transparent PNG,
batch limits, uncertain mode, notebook-versus-API agreement on 20 images and a
latency budget.

Load test (needs the server from lab 9.3):

```bash
uv run python labs/lab_9_4_testing_validation/load_test.py --requests 40 --concurrency 5 --out outputs/load_test.json
```

It prints requests, concurrency, errors, throughput, mean, p50, p95 and max
latency. Use realistic images and note the CPU model in the report. Then fill
`labs/lab_9_4_testing_validation/validation_checklist.md` and record a pilot in
`pilot_validation_template.csv`.

### Docker

Train a model into the expected folder, then build from the repository root:

```bash
uv run python labs/lab_9_1_save_load/train_for_api.py --smoke --out outputs/model
docker build -f labs/module_09_deployment/Dockerfile -t image-classifier-api .
docker run --rm -p 8000:8000 image-classifier-api
docker compose -f labs/module_09_deployment/docker-compose.yml up --build
```

The image is CPU-only, installs CPU PyTorch, runs as `appuser` (uid 10001), and
has an HTTP healthcheck on `/health`. In this verification environment the image
was built with Docker 29.2.1 (about 372 MB), the container answered `/health`
as uid 10001, and `POST /predict` returned HTTP 200 inside the container.

## 8. Configuration

| Setting | Environment variable | Default | Meaning |
|---|---|---|---|
| Model folder | `MODEL_DIR` or `MODEL_PATH` | `outputs/model` | checkpoint + metadata |
| Review threshold | `CONFIDENCE_THRESHOLD` | `0.6` | below this label is `uncertain` |
| Inference device | `DEVICE` | `auto` | `auto`, `cpu`, `cuda` or `mps` |
| Upload limit | `MAX_UPLOAD_MB` | `5` | enforced before decoding (413) |
| API version | `API_VERSION` | `1.0.0` | shown in `/health` |
| Log level | `LOG_LEVEL` | `INFO` | application logging |

Training settings live in `configs/train.yaml`; the `smoke` and `full` sections
hold data path, epochs, image size, batch size, architecture, learning rate and
seed. Explicit command-line flags win over the YAML.

`.env.example` documents the names. This project reads real environment
variables and does **not** silently load a `.env` file; set them in your shell or
platform. Model metadata is the second configuration layer: image size, mean,
std and class order must match the checkpoint, and the loader validates them.

## 9. Troubleshooting

- **`RuntimeError: Could not load the model`.** The folder has no `model.pt` or
  `model_meta.json`, or the paths disagree. Train first with
  `train_for_api.py --smoke` and point `MODEL_DIR` at the output folder.
- **Port already in use.** Another service may answer on 8000/8001; the client
  scripts detect a foreign `/health` and fall back to `TestClient`. Pick another
  port, for example `--port 8012`.
- **415 on a real image.** Some clients send `application/octet-stream`. Set the
  multipart content type explicitly: `-F "file=@photo.jpg;type=image/jpeg"`.
- **413 despite a small file.** Check `MAX_UPLOAD_MB`; the limit is applied to
  the bytes read, not the file name.
- **Image looks wrong after preprocessing.** Transparent PNGs are composited on
  white, EXIF orientation is applied, and the resize is a direct square resize.
  The same transform must be used for evaluation.
- **CUDA missing.** The service runs on CPU by design. Training uses CUDA when
  available and writes the device to `run_summary.json`.
- **Windows workers.** All loaders use `num_workers=0`; do not raise it inside a
  script without an `if __name__ == "__main__":` guard.
- **Wrong PyTorch wheel.** Follow
  [`../../docs/troubleshooting.md`](../../docs/troubleshooting.md) and install
  the build for your operating system and CUDA version.
- **Docker build fails on the shared path.** Build from the repository root so
  `COPY labs/shared /shared` and the `-e ../shared` requirement resolve.

## 10. Exercises

1. **Easy - change the threshold.** Start the service with
   `CONFIDENCE_THRESHOLD=0.9`, then predict a blurry image. How often is the
   result `uncertain`? Write the rule into the model card.
2. **Easy - add a class.** Train on a third class, update `model_meta.json`
   through the exporter, and confirm `/health` and `/model-info` show the new
   class order. Why must the order never be sorted at serving time?
3. **Medium - add `/predict-topk`.** Return the top three classes and
   probabilities. Add a Pydantic response model, a test, and a `/docs` example.
4. **Medium - measure a batch trade-off.** Compare 8 single requests with one
   `/predict-batch` of 8. Report p50/p95 and total time. When is batching worth
   the extra memory?
5. **Hard - make it production-ready.** Add an API key check, a per-IP rate
   limit, structured JSON logs, a readiness probe that checks the model, and a
   rollback test between two model folders. Document the threat model.

## 11. Key ideas recap

- Save weights **and** the recipe: class order, image size, mean, std,
  architecture and version.
- `state_dict` plus `weights_only=True` is the safe default; a full pickled
  model is a code-execution risk.
- Load the model once at startup, reuse the evaluation transform, and return
  plain JSON numbers.
- Validate every upload before decoding, cap the size, and test the failures,
  not just the happy path.
- A reject option plus latency logging plus a pilot checklist turns a demo into
  something a team can operate. Continue with
  [Module 10 - Final Project](../module_10_capstone/README.md).

## Execution Format Rationale (Python Scripts & FastAPI Services)

All four labs in Module 9 intentionally remain **Python scripts and `uvicorn` FastAPI applications** (`train_for_api.py`, `inspect_checkpoint.py`, `onnx_export.py`, `minimal_app.py`, `app/main.py`, `client_predict.py`, and async `load_test.py`). Long-running HTTP servers, multi-process clients, and concurrent latency benchmarks belong in dedicated terminal processes rather than notebook cells.

## 12. License and credits

Code is released under the [MIT License](../../docs/LICENSE). Synthetic smoke images
are generated by this repository. The optional full dataset is Oxford-IIIT Pet
(CC BY-SA 4.0); source and citation are in [`docs/DATA.md`](docs/DATA.md). The
lesson structure follows the *AI Models with Python Lessons Handbook*, Module 9
(Deep Learning Model Deployment).
