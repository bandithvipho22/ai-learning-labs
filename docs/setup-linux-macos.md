# Setup on Linux and macOS

The repository uses **uv** for package management. Commands use `bash` or `zsh`.

## 1. Install Python and uv

Python 3.10 or newer is required.

```bash
# macOS with Homebrew
brew install python@3.13

# Ubuntu / Debian
sudo apt update && sudo apt install python3.11 python3-venv git
```

Install uv:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version
```

Open a new terminal if `uv` is not found.

## 2. Clone and install the workspace

```bash
git clone https://github.com/your-org/ai-models-with-python-labs.git
cd ai-models-with-python-labs/labs
uv sync --all-packages
```

This creates `labs/.venv` and installs every module from its `pyproject.toml`.
There are no requirements files.

## 3. PyTorch for your hardware (optional override)

`uv sync` installs the default PyTorch wheel for your platform. For a specific
CUDA build on Linux, use the official selector and install into the workspace
environment:

```bash
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Apple silicon wheels already include Metal (MPS), so no override is needed.

Check:

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.backends.mps.is_available())"
```

## 4. Run the first lab

```bash
cd module_01_python
uv run python labs/lab_1_1_environment_setup/check_env.py
```

`uv run` uses `labs/.venv`. Activation is optional:

```bash
cd ..
source .venv/bin/activate
```

## `make`

```bash
sudo apt install make      # Ubuntu / Debian
xcode-select --install     # macOS
```

Every target calls `uv run python`, so activation is not required.

## Notes

- **Apple silicon.** PyTorch uses the `mps` device after CUDA. Some operators
  fall back to CPU; the memory budget still applies.
- **Headless servers.** Matplotlib uses the `Agg` backend and saves figures.
- **Many workers.** Use `--workers 4` or let the helper choose
  `min(4, cpu_count)` on Linux. Windows keeps 0.
- **Docker.** Module 9 includes a CPU Dockerfile.

## Using plain pip instead

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e labs/shared
pip install -e labs/module_01_python
```

This bypasses `labs/uv.lock`; versions may differ.

Full uv reference: [`UV.md`](UV.md).
