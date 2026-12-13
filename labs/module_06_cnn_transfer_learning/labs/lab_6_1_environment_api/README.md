# Lab 6.1 — Environment, tensors, devices and a robust API client

**Purpose.** Learn the software stack, move tensors between CPU and GPU, time a
matrix multiplication, meet three common PyTorch errors, and call a JSON API
with a timeout, retries and an offline fallback.

**Handbook.** Module 6, Lesson 6.1 — *Python environment and deep learning
libraries + Call API*.

## Run

```bash
uv run python labs/lab_6_1_environment_api/environment_api.py
uv run python labs/lab_6_1_environment_api/api_client.py --offline
```

Optional live call (needs internet):

```bash
uv run python labs/lab_6_1_environment_api/api_client.py --url https://httpbin.org/get
```

On CPU the GPU timing line is skipped; everything else runs everywhere.

## What you should see

- A version table for Python, PyTorch, torchvision, NumPy, pandas, scikit-learn,
  matplotlib, requests and PyYAML.
- The active device, tensor shape/dtype/device, and a CPU matmul timing. A CUDA
  machine also prints the GPU timing and speed-up.
- Three caught errors: shape mismatch, wrong dtype, and device mismatch (the
  last is described instead of raised when there is no CUDA).
- `outputs/lab_6_1/benchmark.json` with versions, hardware, timings and errors.
- The API client prints `OFFLINE mode` and echoes the recorded query `cat` from
  `configs/sample_api_response.json`. With internet it tries the live URL first
  and falls back automatically.

## Things to notice

1. The timeout is never optional in production code. A request without one can
   freeze a script forever.
2. Retries are only for temporary problems: timeouts, HTTP 408/429 and 5xx.
   A 404 is a wrong URL, so retrying is pointless.
3. `model.to(device)` and `batch.to(device)` are two separate actions.

## Exercises

1. **Easy:** change `--size 512` to `--size 4096` and compare the CPU timing.
   Explain why the work grows with the cube of the side length.
2. **Medium:** set `--retries 0 --timeout 0.001` against the live URL. Read the
   friendly error, then run with `--offline`. Which layer caught the problem?
3. **Harder:** add a `--field` argument that prints any top-level JSON field.
   Make a missing field produce a polite message instead of a traceback.
