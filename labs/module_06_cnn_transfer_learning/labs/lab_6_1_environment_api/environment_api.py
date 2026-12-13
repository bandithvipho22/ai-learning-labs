"""Lab 6.1: tensors, devices, CPU-versus-GPU timing and common errors.

Run from the module root::

    python labs/lab_6_1_environment_api/environment_api.py

The script prints the installed library versions, moves a tensor to the best
available device, times a matrix multiplication and shows three mistakes every
PyTorch beginner meets. It writes ``outputs/lab_6_1/benchmark.json``.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch

MODULE_ROOT = Path(__file__).resolve().parents[2]
if str(MODULE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT / "src"))

from labkit import describe_hardware, get_device, set_seed  # noqa: E402


def library_versions() -> dict[str, str]:
    """Return the versions of the libraries used in this module."""
    import matplotlib
    import numpy
    import pandas
    import requests
    import sklearn
    import torchvision
    import yaml

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scikit-learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "requests": requests.__version__,
        "PyYAML": yaml.__version__,
    }


def tensor_tour(device: torch.device) -> None:
    """Print shape, dtype, device and a tiny calculation."""
    print("\n== Tensors and devices ==")
    x = torch.rand(4, 3, 224, 224)
    print(f"fake image batch : shape={tuple(x.shape)} dtype={x.dtype} device={x.device}")
    x = x.to(device)
    print(f"after .to(device): device={x.device}")
    y = (x * 2).mean()
    print(f"(x * 2).mean()   : {y.item():.4f}")
    print("The model must live on the same device as the batch.")


def benchmark_matmul(
    device: torch.device, size: int = 2048, repeats: int = 5
) -> dict[str, float | str | None]:
    """Time a square matrix multiplication with a warm-up run.

    Args:
        device: CPU or CUDA device.
        size: Matrix side length.
        repeats: Timed runs after one warm-up.

    Returns:
        Dictionary with ``device``, ``size``, ``seconds`` and ``gflops``.
    """
    left = torch.randn(size, size, device=device)
    right = torch.randn(size, size, device=device)

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()

    for _ in range(1):
        torch.mm(left, right)
    synchronize()
    started = time.perf_counter()
    for _ in range(repeats):
        torch.mm(left, right)
    synchronize()
    seconds = (time.perf_counter() - started) / repeats
    flops = 2 * size**3
    return {
        "device": str(device),
        "size": size,
        "seconds": round(seconds, 6),
        "gflops": round(flops / seconds / 1e9, 2),
    }


def demonstrate_common_errors(device: torch.device) -> list[str]:
    """Catch three beginner errors and print the friendly explanation.

    Args:
        device: The active device; device-mismatch needs CUDA to reproduce.

    Returns:
        Human-readable messages, one per error.
    """
    messages: list[str] = []

    try:
        torch.randn(3, 4) @ torch.randn(5, 6)
    except RuntimeError as exc:
        messages.append(f"Shape mismatch (expected): {str(exc).splitlines()[0]}")

    try:
        torch.softmax(torch.randint(0, 5, (4,)), dim=0)
    except RuntimeError as exc:
        messages.append(f"Wrong dtype (expected): {str(exc).splitlines()[0]}")

    if device.type == "cuda":
        try:
            torch.ones(2, 2, device="cpu") + torch.ones(2, 2, device=device)
        except RuntimeError as exc:
            messages.append(f"Device mismatch (expected): {str(exc).splitlines()[0]}")
    else:
        messages.append(
            "Device mismatch: skipped, no CUDA here. The error appears when one "
            "tensor is on cpu and the other on cuda."
        )
    for message in messages:
        print("  -", message)
    return messages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=2048, help="matrix side length")
    parser.add_argument("--repeats", type=int, default=5, help="timed repetitions")
    parser.add_argument(
        "--output",
        default=str(MODULE_ROOT / "outputs" / "lab_6_1" / "benchmark.json"),
        help="JSON output path",
    )
    args = parser.parse_args(argv)

    set_seed(42)
    print("== Library versions ==")
    for name, version in library_versions().items():
        print(f"  {name:<12} {version}")

    hardware = describe_hardware()
    print("\n== Hardware ==")
    for key in ("device", "cuda_available", "gpu_name", "gpu_total_memory_gb", "torch"):
        print(f"  {key:<20} {hardware[key]}")

    device = get_device()
    tensor_tour(device)

    print("\n== CPU versus GPU matrix multiplication ==")
    timings = [benchmark_matmul(torch.device("cpu"), args.size, args.repeats)]
    print(f"  CPU : {timings[0]['seconds']:.4f} s per matmul ({timings[0]['gflops']:.1f} GFLOP/s)")
    if torch.cuda.is_available():
        gpu = benchmark_matmul(device, args.size, args.repeats)
        timings.append(gpu)
        print(f"  GPU : {gpu['seconds']:.4f} s per matmul ({gpu['gflops']:.1f} GFLOP/s)")
        speedup = float(timings[0]["seconds"]) / max(float(gpu["seconds"]), 1e-9)
        print(f"  speed-up: {speedup:.1f}x")
    else:
        print("  GPU : skipped (PyTorch is CPU-only or no CUDA device).")

    print("\n== Common errors (caught on purpose) ==")
    errors = demonstrate_common_errors(device)

    payload: dict[str, Any] = {
        "versions": library_versions(),
        "hardware": hardware,
        "timings": timings,
        "errors": errors,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
