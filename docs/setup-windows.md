# Setup on Windows

Tested on Windows 10 and 11 with Python 3.11. Commands are written for
**PowerShell**; Command Prompt equivalents are noted where they differ.

## 1. Install Python

1. Download Python 3.10, 3.11 or 3.12 from <https://www.python.org/downloads/windows/>.
2. In the installer, tick **Add python.exe to PATH**.
3. Open a new PowerShell window and check:

```powershell
python --version
python -m pip --version
```

If `python` opens the Microsoft Store, turn off the App Execution Alias for
`python.exe` in **Settings → Apps → Advanced app settings → App execution aliases**.

> Prefer a faster installer? [`uv`](UV.md) can create the same `.venv`
> and install the same requirements. The commands below remain the
> compatibility baseline.

## 2. Create a virtual environment

```powershell
cd $HOME\Documents
git clone https://github.com/your-org/ai-models-with-python-labs.git
cd ai-models-with-python-labs
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Command Prompt uses `.venv\Scripts\activate.bat`. Git Bash uses
`source .venv/Scripts/activate`.

Your prompt now starts with `(.venv)`. That is how you know the environment is
active. Install nothing outside it.

## 3. Install PyTorch for your machine

Open <https://pytorch.org/get-started/locally/>, choose your OS, package manager
(`pip`), Python version and compute platform, then copy the command. Typical
choices:

```powershell
# CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# NVIDIA GPU (CUDA 12.1 example; use the selector for the current version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Check the result:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`False` for CUDA is fine when you have no NVIDIA GPU. A laptop with an NVIDIA GPU
also needs an up-to-date driver from <https://www.nvidia.com/drivers>.

## 4. Install the shared package

```powershell
pip install -e labs/shared/
python -c "import labkit; print(labkit.describe_hardware()['device'])"
```

## 5. Run the first lab

```powershell
cd labs\module_01_python
pip install -r requirements.txt
python labs\lab_1_1_environment_setup\check_env.py
```

## `make` on Windows

GNU Make is not installed by default. You have two options:

1. **Use the plain commands** listed in each module README. For example
   `python -m pytest tests -q` instead of `make test`.
2. Install Make with `winget install GnuWin32.Make` or
   `choco install make`, then run `make` from a shell where it is on `PATH`.

The labs never depend on bash-only tools.

## Windows-specific notes

- **DataLoader workers.** Spawning worker processes re-imports the script. Every
  training entry point is protected with `if __name__ == "__main__":`, and the
  shared default is `num_workers=0` on Windows. If you raise it manually and the
  script freezes, set it back to 0.
- **Long paths.** Keep the repository near the drive root (`C:\work\...`) or
  enable long paths with
  `git config --system core.longpaths true`.
- **Filename case.** Windows is case-insensitive; Linux CI is not. Write imports
  and file names with exact case.
- **Antivirus.** Scanning thousands of small image reads can slow the first
  epoch. Excluding the repository folder helps.
- **GPU memory.** The desktop and browser also use GPU memory. Close games and
  heavy browser tabs before a full training run. See
  [`gpu-8gb-guide.md`](gpu-8gb-guide.md).
