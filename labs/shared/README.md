# labkit

Shared, tested helpers used by every module in the **AI Models with Python** lab
repository. Modules import this package instead of copy-pasting utility code.

```bash
pip install -e labs/shared/
```

## What is inside

| Module | Purpose |
|---|---|
| `labkit.device` | Pick CUDA, Apple MPS or CPU; describe the machine |
| `labkit.seed` | Seed Python, NumPy and PyTorch for reproducible runs |
| `labkit.gpu_memory` | Log memory, read peak memory, simulate an 8 GB card |
| `labkit.batch` | Batch-size back-off on out-of-memory; gradient accumulation |
| `labkit.data` | Synthetic images for tests, CIFAR-10 subsets, mini Oxford-IIIT Pet |
| `labkit.io` | JSON/YAML helpers and the standard `run_summary.json` writer |
| `labkit.plotting` | One consistent plot style, `save_figure` at 150 dpi |

## Design rules

- Importing `labkit` must work **without PyTorch installed**; torch is imported
  lazily inside the functions that need it.
- No function downloads data unless its name says so (`prepare_*`).
- Every public function has type hints and a Google-style docstring.
- Tests in `shared/tests/` run on CPU, without network, in under 60 seconds.

## Quick check

```python
from labkit import describe_hardware, get_device, set_seed

set_seed(42)
print(describe_hardware())
print(get_device())
```
