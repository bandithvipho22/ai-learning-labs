# labkit

Shared, tested helpers used by every module in the **AI Models with Python** lab
repository. Modules import this package instead of copy-pasting utility code.

```bash
uv sync --all-packages
```

## What is inside

| Module | Purpose |
|---|---|
| `labkit.device` | Pick CUDA, Apple MPS or CPU; report GPU name, VRAM (total/free), compute capability, BF16 and cuDNN |
| `labkit.precision` | Hardware-checked mixed precision (`resolve_precision`: `bf16` on Ada/Ampere+, `fp16` + `GradScaler` on older CUDA, `fp32` on CPU) |
| `labkit.experiment` | Standardized, non-overwriting run folders (`ExperimentRun`, `list_runs`, `latest_run`, `load_run`, `runs_table`) |
| `labkit.notebook` | One-line Jupyter setup (`setup_notebook`): `%matplotlib inline`, shared figure style, seeding and hardware banner |
| `labkit.seed` | Seed Python, NumPy, PyTorch and DataLoader workers for reproducible runs |
| `labkit.gpu_memory` | Log memory, read/reset peak VRAM, simulate an 8 GB card |
| `labkit.batch` | Batch-size back-off on out-of-memory; gradient accumulation |
| `labkit.data` | Synthetic images for offline tests, CIFAR-10 subsets, mini Oxford-IIIT Pet |
| `labkit.io` | JSON/YAML helpers and the standard `run_summary.json` writer |
| `labkit.plotting` | Shared figure style (`PALETTE`, `set_style`, `save_figure`) — headless `Agg` in scripts/CI, interactive inline in Jupyter |

## Design rules

- Importing `labkit` works **without PyTorch installed**; torch is imported
  lazily inside the functions that need it.
- No function downloads data unless its name says so (`prepare_*`).
- Every public function has type hints and a Google-style docstring.
- Tests in `shared/tests/` run offline in seconds.

## Quick check

```python
from labkit import ExperimentRun, format_hardware, resolve_precision, set_seed

set_seed(42)
print(format_hardware())
print(resolve_precision("auto", "cuda"))
```
