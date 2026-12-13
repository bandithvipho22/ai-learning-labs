# Using uv (fast package manager)

The repository originally used the standard `venv` + `pip` workflow because it
is the lowest common denominator: it works on every learner machine, in every
CI runner, and matches the commands printed in the handbook. Nothing is wrong
with that setup.

`uv` is a drop-in replacement for the install step. It is much faster, resolves
dependencies in parallel, and manages the same virtual environment. **You can
use it without changing any project code.**

## Install uv once

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Check it:

```powershell
uv --version
```

## Create the course environment with uv

From the repository root:

```powershell
cd D:\GDDE-DDI\Project-Workspaces\up-skill-projects\ai-model-learning
uv venv .venv
uv pip install -e labs\shared
```

`uv venv` creates the same `.venv` folder that `python -m venv` creates, so
`.\.venv\Scripts\Activate.ps1` and every README command still work.

For the CPU PyTorch build:

```powershell
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then each module:

```powershell
cd labs\module_01_python
uv pip install -r requirements.txt
uv run python labs\lab_1_1_environment_setup\check_env.py
```

`uv run python ...` runs the command inside the project environment, so
activation is optional. If you prefer activation, use the normal
`.\.venv\Scripts\Activate.ps1`.

## Why there is no uv.lock at the repository root

The ten modules are independent teaching workspaces, not one installable
application. They also depend on hardware-specific PyTorch wheels (CPU, CUDA,
Apple MPS). A single lock file would pin one platform's wheel and break other
learners.

If you want reproducible locks for your own machine, compile per module:

```powershell
cd labs\module_06_cnn_transfer_learning
uv pip compile requirements.txt --output-file requirements-lock.txt
uv pip install -r requirements-lock.txt
```

Keep `requirements-lock.txt` out of git if it contains a platform-specific
PyTorch wheel; it is a machine record, not course material.

## uv versus pip: which should you use?

| Task | pip / venv | uv |
|---|---|---|
| Create environment | `python -m venv .venv` | `uv venv .venv` |
| Install shared package | `pip install -e labs/shared` | `uv pip install -e labs/shared` |
| Install one module | `pip install -r requirements.txt` | `uv pip install -r requirements.txt` |
| Run a lab | `python labs/...` | `uv run python labs/...` |
| Speed | standard | several times faster |
| Compatibility | universal | works with the same `.venv` |

**Rule of thumb:** use `uv` if it is already installed; use `pip` if you are
following the handbook commands exactly or working on a machine where installing
another tool is not allowed. Both produce the same environment.

## CI note

The GitHub Actions workflow currently uses `pip` because it is available on
every runner without an extra action. If you want faster CI later, add
[`astral-sh/setup-uv`](https://github.com/astral-sh/setup-uv) and replace the
install steps with `uv pip install --system -r requirements.txt`. The test and
lint commands do not change.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `uv: command not found` | Open a new terminal after installing, or add uv's bin folder to `PATH`. |
| `uv run` uses the wrong Python | Pass `--python .venv\Scripts\python.exe`, or activate `.venv` first. |
| Torch install is huge | Use the CPU index URL shown above while learning. |
| `uv pip` says no environment | Run `uv venv .venv` first, or add `--system` if you deliberately use the system Python. |
