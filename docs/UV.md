# Using uv

The repository is now a **uv workspace**. All dependencies live in
`pyproject.toml` files and a single `labs/uv.lock` pins the whole repository.
There are no `requirements.txt` files.

## Why uv

- one command installs all ten modules
- one lock file guarantees the same versions for everyone
- installs are much faster than pip
- the same `.venv` works for every module and every notebook

## Install uv once

```powershell
# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```powershell
uv --version
```

## Install the whole course

From the repository root:

```powershell
cd labs
uv sync --all-packages
```

This creates `labs\.venv`, installs the shared `labkit` package, the module and
capstone packages, and the development tools. The first sync downloads the CUDA PyTorch
wheel (about 2.4 GB) once, plus pytest, ruff, nbclient and ipykernel.

Then run any lab from its module folder:

```powershell
cd module_01_python
uv run python labs\lab_1_1_environment_setup\check_env.py
```

`uv run` uses `labs\.venv`; activation is not required. If you prefer activation:

```powershell
cd labs
.\.venv\Scripts\Activate.ps1
```

## Install only one module

```powershell
cd labs
uv sync --package dl-fundamentals-lab
```

Package names:

| Module | uv package |
|---|---|
| 1 | — (notebook-first, no package) |
| 2 | `dl-fundamentals-lab` |
| 3 | `blueprint` |
| 4 | `imgprep` |
| 5 | `imgstats` |
| 6 | `cnnlab` |
| 7 | `evaltk` |
| 8 | `rai` |
| 9 | `serving` |
| 10 reference | `pet-species-classifier` |
| 10 template | `pet-species-classifier-template` |
| shared | `labkit` |

## Reproducible installs

`labs/uv.lock` is committed. To refuse any dependency change:

```powershell
cd labs
uv sync --all-packages --locked
```

To refresh the lock intentionally:

```powershell
uv lock
```

## If the cache is on another drive

On Windows the uv cache is usually on `C:` while this repository may be on
`D:`. Hardlinks then fail and uv copies files with a warning. That is safe but
slower. Suppress the warning and make the choice explicit:

```powershell
cd labs
$env:UV_LINK_MODE = "copy"
uv sync --all-packages
```

## PyTorch and GPU

`labs/uv.lock` is configured to install:

- **CUDA 12.6** PyTorch wheels on Windows and Linux (`torch 2.14.1+cu126`)
- the standard PyTorch wheel on macOS (MPS/CPU)

Check the build:

```powershell
cd labs
uv run python -c "import torch; print(torch.__version__); print('CUDA:', torch.version.cuda); print('available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"
```

Expected on the RTX 1000 Ada:

```text
2.14.1+cu126
CUDA: 12.6
available: True
NVIDIA RTX 1000 Ada Generation Laptop GPU
```

If `available` is `False`:

1. update the NVIDIA driver;
2. confirm `nvidia-smi` works;
3. run `uv sync --all-packages --reinstall-package torch --reinstall-package torchvision`.

The 6 GB card is below the 8 GB course target. Use `--batch-size 16` or the
`--simulate-8gb` flag on modules that offer it, and keep an eye on
`run_summary.json`.

## Day-to-day commands

| Task | Command |
|---|---|
| Install / update everything | `cd labs && uv sync --all-packages` |
| Run a script | `uv run python path\to\script.py` |
| Run a module CLI | `uv run python -m cnnlab.cli smoke` |
| Run tests | `uv run python -m pytest tests -q` |
| Lint | `uv run ruff check .` |
| Add a dependency | edit the module's `pyproject.toml`, then `uv lock && uv sync` |
| Refresh lock | `uv lock` |

## CI

GitHub Actions uses `astral-sh/setup-uv`, then `uv sync --all-packages` and
`uv run` for lint, tests and smoke checks. The same commands work locally.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `uv: command not found` | Open a new terminal after installing, or add uv's bin folder to `PATH`. |
| `uv run` uses an unexpected Python | Run `uv python pin 3.13` in `labs/`, or pass `--python 3.13`. |
| Torch install is huge | Use the CPU index in the GPU section while learning. |
| Lock is out of date | Run `uv lock` after editing a `pyproject.toml`. |
| A module is missing | Run `uv sync --all-packages` again from `labs/`. |
