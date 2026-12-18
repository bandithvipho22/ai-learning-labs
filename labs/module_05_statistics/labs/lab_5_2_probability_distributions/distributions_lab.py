"""Lesson 5.2 lab: probability, distributions, z-scores and the CLT.

Run from the module folder::

    python labs/lab_5_2_probability_distributions/distributions_lab.py

Everything is simulated with a fixed seed, so the figures and printout are
repeatable. No dataset or network connection is needed.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from labkit.io import load_yaml
from labkit.plotting import PALETTE, save_figure, set_style
from scipy import stats

from imgstats.distributions import (
    clt_experiment,
    empirical_rule,
    flag_outliers,
    se_demo,
    simulate_binomial,
    simulate_exponential,
    simulate_normal,
    softmax,
    zscore,
)

MODULE_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("lab_5_2")


def _plot_normal(sample: np.ndarray, mu: float, sigma: float, path: Path) -> Path:
    """Histogram with the fitted normal curve and measured rule bands."""
    set_style()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(sample, bins=40, density=True, alpha=0.55, color=PALETTE[0], label="Simulated images")
    grid = np.linspace(sample.min(), sample.max(), 400)
    ax.plot(
        grid, stats.norm.pdf(grid, mu, sigma), color=PALETTE[1], linewidth=2, label="Normal curve"
    )
    rule = empirical_rule(sample)
    for index, (k, colour) in enumerate(zip((1, 2, 3), PALETTE[2:5], strict=True)):
        measured = rule["measured"][f"within_{k}"]
        ax.axvspan(mu - k * sigma, mu + k * sigma, alpha=0.06, color=colour)
        ax.axvline(mu - k * sigma, color=colour, linestyle="--", linewidth=1)
        ax.axvline(mu + k * sigma, color=colour, linestyle="--", linewidth=1)
        ax.text(
            mu - k * sigma,
            ax.get_ylim()[1] * (0.88 - 0.07 * index),
            f"±{k}σ: {measured:.1f}%",
            color=colour,
            fontsize=9,
        )
    ax.set_title("Brightness sample with the 68-95-99.7 bands")
    ax.set_xlabel("Brightness (0-255)")
    ax.set_ylabel("Density")
    ax.legend()
    return save_figure(fig, path)


def _plot_clt(means: dict[int, np.ndarray], path: Path) -> Path:
    """Four panels: the distribution of means as the sample size grows."""
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for axis, size in zip(axes.ravel(), sorted(means), strict=True):
        values = means[size]
        axis.hist(values, bins=40, density=True, alpha=0.6, color=PALETTE[0])
        grid = np.linspace(values.min(), values.max(), 300)
        axis.plot(
            grid,
            stats.norm.pdf(grid, values.mean(), values.std(ddof=1)),
            color=PALETTE[1],
            linewidth=2,
        )
        axis.set_title(f"n = {size}, spread = {values.std(ddof=1):.3f}")
        axis.set_xlabel("Sample mean")
        axis.set_ylabel("Density")
    fig.suptitle("Central Limit Theorem: means become bell-shaped and narrow")
    return save_figure(fig, path)


def _plot_size_outliers(sizes: np.ndarray, path: Path) -> Path:
    """Show z-scores for image sizes and mark the flagged rows."""
    set_style()
    scores = zscore(sizes)
    flagged = flag_outliers(sizes, threshold=3.0)
    order = np.argsort(scores)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(np.arange(len(scores)), scores[order], s=10, alpha=0.6, color=PALETTE[0])
    ax.axhline(3.0, color=PALETTE[1], linestyle="--", label="|z| = 3")
    ax.axhline(-3.0, color=PALETTE[1], linestyle="--")
    flagged_scores = scores[order][flagged[order]]
    ax.scatter(
        np.flatnonzero(flagged[order]),
        flagged_scores,
        color=PALETTE[1],
        zorder=3,
        label=f"{int(flagged.sum())} flagged",
    )
    ax.set_title("Image sizes as z-scores")
    ax.set_xlabel("Image rank (sorted by z)")
    ax.set_ylabel("z-score")
    ax.legend()
    return save_figure(fig, path)


def _plot_standard_error(table, path: Path) -> Path:
    """Standard deviation of the data against the standard error of the mean."""
    set_style()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        table["sample_size"],
        table["sd_of_means"],
        marker="o",
        color=PALETTE[0],
        label="Observed spread of means",
    )
    ax.plot(
        table["sample_size"],
        table["standard_error"],
        marker="s",
        linestyle="--",
        color=PALETTE[1],
        label="Formula: sigma / sqrt(n)",
    )
    ax.set_title("More images make the mean more certain, not the data narrower")
    ax.set_xlabel("Images per sample (n)")
    ax.set_ylabel("Spread")
    ax.set_xscale("log")
    ax.legend()
    return save_figure(fig, path)


def main(argv: list[str] | None = None) -> int:
    """Run the Lesson 5.2 simulations and save the figures."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Probability and distribution simulations.")
    parser.add_argument("--out", type=Path, default=MODULE_ROOT / "outputs" / "lab_5_2")
    parser.add_argument("--config", type=Path, default=MODULE_ROOT / "configs" / "simulations.yaml")
    args = parser.parse_args(argv)

    config = load_yaml(args.config) if args.config.is_file() else {}
    seed = int(config.get("seed", 42))
    normal_config = config.get("normal", {})
    mu = float(normal_config.get("mu", 120.0))
    sigma = float(normal_config.get("sigma", 25.0))
    sample_size = int(normal_config.get("n", 1000))
    args.out.mkdir(parents=True, exist_ok=True)

    brightness = simulate_normal(mu, sigma, sample_size, seed=seed)
    exponential = simulate_exponential(
        scale=float(config.get("exponential", {}).get("scale", 1.0)),
        n=int(config.get("exponential", {}).get("n", 1000)),
        seed=seed + 1,
    )
    binomial = simulate_binomial(
        trials=int(config.get("binomial", {}).get("trials", 10)),
        probability=float(config.get("binomial", {}).get("probability", 0.5)),
        n=int(config.get("binomial", {}).get("n", 1000)),
        seed=seed + 2,
    )

    rule = empirical_rule(brightness)
    print(f"Normal simulation: mean={brightness.mean():.2f}, std={brightness.std(ddof=1):.2f}")
    for k in (1, 2, 3):
        print(
            f"  within {k} sigma: measured {rule['measured'][f'within_{k}']:.2f}% "
            f"(expected {rule['expected'][f'within_{k}']:.2f}%)"
        )
    print(f"Exponential: mean={exponential.mean():.2f} (skewed right)")
    print(
        f"Binomial(10, 0.5): mean={binomial.mean():.2f}, values {binomial.min()} to {binomial.max()}"
    )

    normal_figure = _plot_normal(brightness, mu, sigma, args.out / "normal_rule.png")

    sizes = np.random.default_rng(seed + 3).normal(loc=256.0, scale=40.0, size=1000)
    print(f"Size z-scores: {int(flag_outliers(sizes, 3.0).sum())} images flagged at |z| > 3")
    print(
        f"Brightness z-scores: {int(flag_outliers(brightness, 3.0).sum())} values flagged at |z| > 3"
    )
    outlier_figure = _plot_size_outliers(sizes, args.out / "size_zscore_outliers.png")

    clt_config = config.get("clt", {})
    means = clt_experiment(
        distribution=str(clt_config.get("distribution", "exponential")),
        sample_sizes=clt_config.get("sample_sizes", (1, 5, 30, 100)),
        n_samples=int(clt_config.get("n_samples", 2000)),
        seed=seed + 4,
    )
    for size in sorted(means):
        print(f"  n={size:3d}: spread of means = {means[size].std(ddof=1):.3f}")
    clt_figure = _plot_clt(means, args.out / "clt_panel.png")

    probabilities = softmax([2.0, 1.0, 0.1])
    print(f"Softmax example: {probabilities.round(4)} sum={probabilities.sum():.6f}")

    se_config = config.get("standard_error", {})
    table = se_demo(
        sample_sizes=se_config.get("sample_sizes", (5, 20, 100)),
        repetitions=int(se_config.get("repetitions", 500)),
        seed=seed + 5,
    )
    print("\nStandard deviation of means against the standard error formula:")
    print(table.round(4).to_string(index=False))
    se_figure = _plot_standard_error(table, args.out / "sd_vs_se.png")

    print("\nFigures:")
    for path in (normal_figure, outlier_figure, clt_figure, se_figure):
        print(f"  {path}")
    print(
        "\nExercises: change sigma and rerun; explain why the CLT panel narrows; "
        "compare the measured percentages with 68, 95 and 99.7."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
