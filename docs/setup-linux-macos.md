# Setup on Linux and macOS

Commands use `bash` or `zsh`. On Linux, install Python 3.10+ and `python3-venv`
from your distribution first.

## 1. Check Python

```bash
python3 --version
```

If it is older than 3.10, install a newer version:

```bash
# Ubuntu / Debian
sudo apt update && sudo apt install python3.11 python3.11-venv git

# macOS with Homebrew
brew install python@3.11 git
```

> Prefer a faster installer? [`uv`](UV.md) can create the same `.venv`
> and install the same requirements. The commands below remain the
> compatibility baseline.

## 2. Create a virtual environment

```bash
git clone https://github.com/your-org/ai-models-with-python-labs.git
cd ai-models-with-python-labs
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Your prompt starts with `(.venv)`.

## 3. Install PyTorch

Use the official selector at <https://pytorch.org/get-started/locally/>. Examples:

```bash
# CPU only (Linux and macOS)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# NVIDIA GPU on Linux (CUDA 12.1 example)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Apple silicon: ordinary wheels include Metal (MPS)
pip install torch torchvision
```

Check:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.backends.mps.is_available())"
```

## 4. Install the shared package

```bash
pip install -e labs/shared/
python -c "import labkit; print(labkit.describe_hardware()['device'])"
```

## 5. Run the first lab

```bash
cd labs/module_01_python
pip install -r requirements.txt
python labs/lab_1_1_environment_setup/check_env.py
```

## Notes for macOS

- **Apple silicon (M1–M4).** PyTorch uses the `mps` device. The shared helper
  selects it automatically after CUDA. Mixed precision with `torch.autocast`
  uses float16 on MPS; some operators fall back to CPU. The labs stay within the
  same memory budget.
- **Intel Macs.** CPU only. Use `--smoke` and expect the slower timings.
- Install Xcode command line tools if `pip` needs to build a package:
  `xcode-select --install`.

## Notes for Linux

- **NVIDIA driver.** `nvidia-smi` must show your GPU before PyTorch can use it.
  Install the driver from your distribution or NVIDIA, then reboot.
- **Headless servers.** Matplotlib is configured with the `Agg` backend, so
  figures save to files without a display.
- **Many workers.** Set `--workers 4` (or let the helper choose
  `min(4, cpu_count)`) on Linux. On Windows keep the default 0.
- **Docker.** Module 9 includes a CPU Dockerfile. GPU containers need the NVIDIA
  Container Toolkit; that is outside the core course.

## Optional `make`

```bash
# Ubuntu / Debian
sudo apt install make

# macOS
xcode-select --install   # provides make
```

Every `make` target is a thin wrapper around a plain Python command listed in the
module README, so `make` is convenient but not required.
