# Documentation

Start here depending on what you are doing.

| I want to... | Read |
|---|---|
| Follow every lab command from Module 1 to 10 | [WALKTHROUGH.md](WALKTHROUGH.md) |
| Use uv instead of pip (faster) | [UV.md](UV.md) |
| Install on Windows | [setup-windows.md](setup-windows.md) |
| Install on Linux or macOS | [setup-linux-macos.md](setup-linux-macos.md) |
| Keep training inside 8 GB | [gpu-8gb-guide.md](gpu-8gb-guide.md) |
| Fix an error | [troubleshooting.md](troubleshooting.md) |
| Understand output folders and preview figures | [OUTPUTS.md](OUTPUTS.md) |
| Find the folder for a handbook lesson | [handbook-map.md](handbook-map.md) |
| Run every check before a release | [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) |

## The one-paragraph version

Create a virtual environment, install PyTorch from the
[official selector](https://pytorch.org/get-started/locally/), install
`labs/shared/`, then open the module folder for your handbook lesson. Every module
runs `make check-env`, `make smoke`, `make test` and `make lint`. Training labs
work on CPU and are budgeted for one 8 GB GPU: peak memory at or below 6.5 GB,
mixed precision on CUDA, and automatic batch-size back-off.
