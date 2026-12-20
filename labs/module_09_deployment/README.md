# Module 9 — Deep Learning Model Deployment

Save a trained checkpoint with a metadata contract, wrap it in a validated FastAPI service, test the whole path offline, and ship a CPU container (`serving` package, `app` service, and four interactive notebooks).

## Learning Objectives

- Export `state_dict` plus `model_meta.json` (classes, image size, mean/std, architecture, version, date, git commit), reload safely with `weights_only=True`, prove identical predictions, and optionally check ONNX parity.
- Build a minimal FastAPI app with `/health`, `/hello/{name}`, validated `POST /echo` and automatic `/docs`; call it from Python, bash curl and PowerShell.
- Load one model in the lifespan, reuse the evaluation transform, validate uploads before decoding, return label/confidence/probabilities, route low confidence to `uncertain`, and expose `/model-info` and `/predict-batch`.
- Build a fast validation matrix, compare direct and API predictions on 20 images, measure p50/p95 latency under concurrency, and complete a pilot validation checklist.

## Labs Included

1. **Lab 9.1 — Saving, Loading & Exporting Models:** [`labs/lab_9_1_save_load.ipynb`](labs/lab_9_1_save_load.ipynb) — smoke training export, metadata contract, safe reload and logit parity, JSON prediction timing, and optional ONNX export with parity check.
2. **Lab 9.2 — FastAPI Basics:** [`labs/lab_9_2_fastapi_basics.ipynb`](labs/lab_9_2_fastapi_basics.ipynb) — health, path parameter, validated JSON, automatic `/docs`, status-code contract, and live client commands.
3. **Lab 9.3 — Image Prediction API:** [`labs/lab_9_3_image_prediction_api.ipynb`](labs/lab_9_3_image_prediction_api.ipynb) — model lifespan, `/model-info`, `/predict`, `/predict-batch`, upload edge cases, and the `uncertain` reject option.
4. **Lab 9.4 — Testing, Load Testing & Pilot Validation:** [`labs/lab_9_4_testing_validation.ipynb`](labs/lab_9_4_testing_validation.ipynb) — validation matrix, 20-image direct-vs-API agreement, concurrent in-process load test, pilot template, and release checklist.

## Setup & Running

Dependencies are declared in [`pyproject.toml`](pyproject.toml) and managed from `labs/` with `uv`:

```bash
cd ..
uv sync --all-packages
uv run jupyter lab
```

Train a smoke checkpoint and run the smoke check from `module_09_deployment/`:

```bash
uv run python -m serving.train --smoke
uv run python -m serving.smoke --model-dir outputs/smoke_model
```

Serve the full prediction API and the minimal lab app locally:

```powershell
$env:MODEL_DIR = "outputs/smoke_model"
uv run python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
uv run python -m uvicorn app.minimal:app --host 127.0.0.1 --port 8011
```

Open <http://127.0.0.1:8000/> for the upload page and `/docs` for interactive API documentation.

To run unit tests, notebook validation, and lint checks:

```bash
make test
make lint
make notebooks
```

All labs run offline on CPU using deterministic synthetic data. Training settings live in [`configs/train.yaml`](configs/train.yaml), environment variables in [`.env.example`](.env.example), and dataset details in [`docs/DATA.md`](docs/DATA.md). The `serving.train` CLI also supports `--download`, `--data`, `--out`, `--epochs`, `--image-size`, `--batch-size`, `--device` and `--simulate-8gb`.

## Docker

Train a model into the expected folder, then build from the repository root:

```bash
uv run python -m serving.train --smoke --out outputs/model
docker build -f labs/module_09_deployment/Dockerfile -t image-classifier-api .
docker run --rm -p 8000:8000 image-classifier-api
docker compose -f labs/module_09_deployment/docker-compose.yml up --build
```

The image is CPU-only, installs CPU PyTorch, runs as `appuser` (uid 10001), and has an HTTP healthcheck on `/health`. This teaching service has no authentication; do not expose it publicly without a gateway, TLS and rate limits.
