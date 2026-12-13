"""Lab 1.3 - vectorisation and pandas groupby on image metadata.

Run this file to benchmark a Python loop against NumPy and to group synthetic
images by label:

    python labs/lab_1_3_coding_techniques/numpy_pandas.py
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from labkit.plotting import PALETTE, save_figure, set_style
from PIL import Image


def loop_scale(values: list[float], factor: float = 2.0, offset: float = 1.0) -> list[float]:
    """Scale a list with a Python loop.

    Args:
        values: Input numbers.
        factor: Multiplier.
        offset: Value added after multiplying.

    Returns:
        New list with ``value * factor + offset``.
    """
    return [value * factor + offset for value in values]


def vectorised_scale(values: np.ndarray, factor: float = 2.0, offset: float = 1.0) -> np.ndarray:
    """Scale a NumPy array without an explicit loop.

    Args:
        values: Input array.
        factor: Multiplier.
        offset: Value added after multiplying.

    Returns:
        New array with ``value * factor + offset``.
    """
    return values * factor + offset


def benchmark(size: int = 200_000, repeats: int = 3) -> dict[str, float]:
    """Time the loop and NumPy versions and return the speed-up.

    The best of ``repeats`` runs is used so a background process does not
    dominate the result.

    Args:
        size: Number of values to process.
        repeats: Timing repetitions.

    Returns:
        Dictionary with ``loop_seconds``, ``numpy_seconds`` and ``speedup``.
    """
    values = np.arange(size, dtype=np.float64)
    python_values = values.tolist()

    loop_times: list[float] = []
    numpy_times: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        loop_scale(python_values)
        loop_times.append(time.perf_counter() - start)

        start = time.perf_counter()
        vectorised_scale(values)
        numpy_times.append(time.perf_counter() - start)

    loop_seconds = min(loop_times)
    numpy_seconds = min(numpy_times)
    return {
        "loop_seconds": round(loop_seconds, 6),
        "numpy_seconds": round(numpy_seconds, 6),
        "speedup": round(loop_seconds / max(numpy_seconds, 1e-12), 1),
    }


def plot_benchmark(result: dict[str, float], path: str | Path) -> Path:
    """Draw the loop-versus-NumPy timing bar chart.

    Args:
        result: Output of :func:`benchmark`.
        path: Destination PNG path.

    Returns:
        The written path.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    labels = ["Python loop", "NumPy"]
    values = [result["loop_seconds"], result["numpy_seconds"]]
    bars = ax.bar(labels, values, color=[PALETTE[1], PALETTE[0]])
    ax.set_ylabel("Seconds (best of 3)")
    ax.set_title(f"Vectorisation is {result['speedup']:.1f}x faster")
    ax.bar_label(bars, fmt="%.4f", padding=2)
    ax.margins(y=0.2)
    return save_figure(fig, path)


def build_metadata(root: str | Path) -> pd.DataFrame:
    """Read image size and brightness into a pandas table.

    Args:
        root: ImageFolder root containing ``<split>/<class>/*.png``.

    Returns:
        DataFrame with ``file``, ``label``, ``width``, ``height`` and
        ``brightness`` columns.
    """
    rows: list[dict[str, object]] = []
    for path in sorted(Path(root).rglob("*.png")):
        try:
            with Image.open(path) as image:
                array = np.asarray(image.convert("RGB"), dtype=np.float32)
                width, height = image.size
        except OSError:
            continue
        rows.append(
            {
                "file": path.relative_to(root).as_posix(),
                "label": path.parent.name,
                "width": width,
                "height": height,
                "brightness": round(float(array.mean()), 2),
            }
        )
    return pd.DataFrame(rows, columns=["file", "label", "width", "height", "brightness"])


def label_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Group metadata by label and compute means and counts.

    Args:
        frame: Output of :func:`build_metadata`.

    Returns:
        One row per label with count, mean width, height and brightness.
    """
    summary = frame.groupby("label", as_index=False).agg(
        images=("file", "count"),
        mean_width=("width", "mean"),
        mean_height=("height", "mean"),
        mean_brightness=("brightness", "mean"),
    )
    return summary.round(2)


def main() -> None:
    """Generate sample metadata, benchmark both approaches and save outputs."""
    from labkit import make_synthetic_imagefolder

    root = Path("data/sample")
    if not root.exists():
        make_synthetic_imagefolder(root, classes=("cat", "dog", "bird"), per_class=8, size=64)

    out_dir = Path("outputs/lab_1_3")
    frame = build_metadata(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "metadata.csv", index=False)
    print(frame.head())
    print()
    print(label_summary(frame).to_string(index=False))

    result = benchmark()
    print()
    print(
        f"loop {result['loop_seconds']:.4f}s, numpy {result['numpy_seconds']:.4f}s, "
        f"speed-up {result['speedup']:.1f}x"
    )
    print("figure:", plot_benchmark(result, out_dir / "vectorisation_benchmark.png"))
    print("metadata:", out_dir / "metadata.csv")


if __name__ == "__main__":
    main()
