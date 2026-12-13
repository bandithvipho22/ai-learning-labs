# Setup on Windows

Tested on Windows 10 and 11 with Python 3.13. Commands are written for
**PowerShell**. The repository uses **uv** for package management.

## 1. Install Python

Download Python 3.10 or newer from
<https://www.python.org/downloads/windows/> and tick **Add python.exe to PATH**.
Check:

```powershell
python --version
```

If `python` opens the Microsoft Store, disable the App Execution Alias for
`python.exe` in **Settings → Apps → Advanced app settings → App execution aliases**.

## 2. Install uv

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
uv --version
```

Open a new terminal if `uv` is not found.

## 3. Clone and install the workspace

```powershell
cd $HOME\Documents
git clone https://github.com/your-org/ai-models-with-python-labs.git
cd ai-models-with-python-labs\labs
uv sync --all-packages
```

This creates `labs\.venv` and installs every module from its `pyproject.toml`.
There are no requirements files to install.

## 4. Install PyTorch for your hardware (optional override)

`uv sync` installs the default PyTorch wheel for Windows (CPU). For a CUDA
build, use the exact command from <https://pytorch.org/get-started/locally/>
inside the workspace environment:

```powershell
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Check:

```powershell
.\.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 5. Run the first lab

```powershell
cd module_01_python
uv run python labs\lab_1_1_environment_setup\check_env.py
```

`uv run` uses `labs\.venv`. Activation is optional:

```powershell
cd ..
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## `make` on Windows

GNU Make is not installed by default. Either:

1. Use the plain commands in each module README, for example
   `uv run python -m pytest tests -q` instead of `make test`.
2. Install Make with `winget install GnuWin32.Make` and run `make` with
   `PY=uv run python`.

Every `make` target now calls `uv run python`, so an activated environment is not
required.

## Windows-specific notes

- **DataLoader workers.** Every training entry point is guarded with
  `if __name__ == "__main__":`; the shared default is `num_workers=0`.
- **Long paths.** Keep the repo near the drive root, or enable
  `git config --system core.longpaths true`.
- **Filename case.** Windows is case-insensitive; Linux CI is not.
- **Antivirus.** Excluding the repo folder speeds up the first epoch.
- **GPU memory.** Close games and heavy browser tabs before a full training run.
  See [`gpu-8gb-guide.md`](gpu-8gb-guide.md).

## Using plain pip instead

uv is the supported workflow. If you must use pip, install each project from its
`pyproject.toml`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e labs\shared
pip install -e labs\module_01_python
```

The uv workspace lock is not used in that mode, so versions may differ.

Full uv reference: [`UV.md`](UV.md).
