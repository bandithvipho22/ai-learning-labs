# Troubleshooting

Start with the module's `make check-env` (or `python check_env.py`). It prints the
Python version, PyTorch version, device, GPU name and memory. Most problems are
visible there.

## `CUDA not available` or `torch.cuda.is_available()` is False

| Cause | Check | Fix |
|---|---|---|
| CPU-only PyTorch installed | `python -c "import torch; print(torch.version.cuda)"` prints `None` | Reinstall with the CUDA wheel from the official selector |
| NVIDIA driver missing or old | `nvidia-smi` fails | Install the current driver, reboot |
| No NVIDIA GPU | `nvidia-smi` missing | Use CPU or Colab; every lab runs without a GPU |
| Wrong environment | `where python` / `which python` | Activate `.venv`; install PyTorch inside it |
| WSL without GPU passthrough | `nvidia-smi` works on Windows, not in WSL | Use the Windows environment or configure WSL GPU support |

Remember that Apple GPUs use **MPS**, not CUDA. The shared helper selects MPS
automatically.

## CUDA out of memory

Read [`gpu-8gb-guide.md`](gpu-8gb-guide.md). Short version: close other GPU apps,
use `--image-size 160`, halve the batch, use gradient accumulation, restart the
kernel.

## DataLoader freezes on Windows

Spawned workers re-import the main script. Keep `num_workers=0` (the shared
default on Windows) and keep the `if __name__ == "__main__":` guard. If you wrote
your own script without the guard, add it.

## Dataset download fails or is very slow

- Check the proxy and firewall. `pip` and `torchvision` use different download
  hosts.
- Run once with `download=True` and a stable connection; the archive is cached.
- Oxford-IIIT Pet is about 800 MB and CIFAR-10 about 170 MB. Downloading
CIFAR-10 from the original Toronto server can be very slow; `labkit` now uses
the byte-identical Google mirror
`https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz`.
If it still stalls, download that file manually into the module `data/` folder
and verify MD5 `c58f30108f718f92721af3b95e74349a`.
- If a download is corrupt, delete the folder under `data/` and retry.
- All tests and all `--smoke` paths use synthetic data and need no network.

## `ModuleNotFoundError: No module named 'labkit'`

```bash
cd labs
uv sync --all-packages
```

Run it from the `labs/` folder. This installs `labkit` and every module from
their `pyproject.toml` files.

## `ModuleNotFoundError: No module named '<module package>'`

Run commands from the module folder (for example `labs/module_04_image_data`)
and install/sync the workspace:

```bash
uv sync --all-packages
```

## Matplotlib shows no window

The repository forces the `Agg` backend so figures can be written on servers and
in CI. Figures are saved as PNG files; open them from the path printed by the
script. To view interactively, run your own snippet with a GUI backend.

## Loss becomes NaN

1. Lower the learning rate (try 3e-4 or 1e-4).
2. Check that inputs are normalised and labels are in `[0, num_classes)`.
3. Disable mixed precision temporarily to see whether the scaler is the cause.
4. Look for `log(0)` or division by zero in custom losses.
5. Check for corrupt images that decode to extreme values.

## Loss does not decrease

- Verify the labels match the images (print a small batch with names).
- Try to overfit 16 images; if that fails, the bug is in the pipeline, not the
  data quantity.
- Check the optimiser actually steps (learning rate not zero, parameters passed
  to the optimiser, `zero_grad` in the right place).
- A frozen backbone with a randomly initialised head needs a higher head learning
  rate than the backbone.

## Tests pass locally but fail in CI

- Network access: tests must not download. Use the synthetic helpers.
- Case-sensitive paths: Linux cares about `Cat.png` versus `cat.png`.
- Hidden state: tests must not depend on files in `outputs/` or `data/`.
- Random seeds: set them with `labkit.set_seed` and avoid exact float equality.
- Time limits: each test module should finish in a few seconds on CPU.

## `ruff` reports many files after a fresh clone

Run the module's `make lint` from the module folder. The root configuration is
picked up automatically. Fix with `ruff check --fix .` and `ruff format .`.

## Still stuck

Open an issue with:

1. Module and lab folder.
2. Exact command.
3. Full traceback.
4. Output of `make check-env`.
5. Operating system, Python version and whether you used CPU, CUDA or MPS.
