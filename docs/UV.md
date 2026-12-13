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

This creates `labs\.venv`, installs the shared `labkit` package, all ten module
packages and the development tools (pytest, ruff, nbclient, ipykernel).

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
uv sync --package image-folder-inspector
```

Package names:

| Module | uv package |
|---|---|
| 1 | `image-folder-inspector` |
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

## PyTorch and GPU

The lock uses the default PyPI wheels for your platform. On Windows that is the
CPU build. For a specific CUDA build, use the official command from
<https://pytorch.org/get-started/locally/> inside the workspace environment:

```powershell
cd labs
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

That replaces the wheel in `labs\.venv` without changing project metadata.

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
