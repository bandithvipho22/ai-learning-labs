"""Lab 2.1 - one five-class task solved three ways.

1. A hand-written rule on colour histograms.
2. Classical machine learning on HOG-like gradient features.
3. A small PyTorch MLP on raw pixels.

The script writes a comparison chart, a generated ``findings.md`` and an
AI ⊃ ML ⊃ DL diagram. ``--smoke`` uses synthetic images and finishes in seconds;
the full path may download CIFAR-10 on first use.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

MODULE_ROOT = Path(__file__).resolve().parents[2]
SRC = MODULE_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dlfund.count import count_parameters  # noqa: E402
from dlfund.data import make_arrays, make_loaders  # noqa: E402
from dlfund.models import build_model  # noqa: E402
from dlfund.train import train_model  # noqa: E402
from dlfund.viz import plot_ai_ml_dl, plot_comparison  # noqa: E402


def colour_histograms(images: np.ndarray, bins: int = 4) -> np.ndarray:
    """Describe every image by a per-channel colour histogram.

    Args:
        images: ``uint8`` images with shape ``(N, H, W, 3)``.
        bins: Histogram bins per channel.

    Returns:
        Feature matrix with shape ``(N, 3 * bins)``; each row sums to 1.
    """
    features = []
    for image in images:
        parts = [
            np.histogram(image[:, :, channel], bins=bins, range=(0, 256))[0] for channel in range(3)
        ]
        row = np.concatenate(parts).astype(np.float64)
        row /= max(row.sum(), 1.0)
        features.append(row)
    return np.stack(features)


def nearest_centroid_accuracy(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
) -> float:
    """Classify by the nearest class mean and return validation accuracy.

    Args:
        train_features: Training features.
        train_labels: Training labels.
        val_features: Validation features.
        val_labels: Validation labels.

    Returns:
        Accuracy in ``[0, 1]``.
    """
    classes = np.unique(train_labels)
    centroids = np.stack([train_features[train_labels == label].mean(axis=0) for label in classes])
    distances = ((val_features[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    predicted = classes[distances.argmin(axis=1)]
    return float((predicted == val_labels).mean())


def hog_like(images: np.ndarray, cells: int = 4, bins: int = 8) -> np.ndarray:
    """Build a small HOG-like feature: gradient direction per grid cell.

    Args:
        images: ``uint8`` images with shape ``(N, H, W, 3)``.
        cells: Grid cells per side.
        bins: Orientation bins.

    Returns:
        Feature matrix with shape ``(N, cells * cells * bins + 3)``.
    """
    features = []
    for image in images:
        gray = image.astype(np.float64).mean(axis=2) / 255.0
        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)
        gx[:, :-1] = np.diff(gray, axis=1)
        gy[:-1, :] = np.diff(gray, axis=0)
        magnitude = np.hypot(gx, gy)
        angle = np.mod(np.arctan2(gy, gx), np.pi)
        height, width = gray.shape
        cell_h, cell_w = height // cells, width // cells
        descriptor = []
        for row in range(cells):
            for col in range(cells):
                patch_angle = angle[
                    row * cell_h : (row + 1) * cell_h, col * cell_w : (col + 1) * cell_w
                ]
                patch_magnitude = magnitude[
                    row * cell_h : (row + 1) * cell_h, col * cell_w : (col + 1) * cell_w
                ]
                histogram, _ = np.histogram(
                    patch_angle, bins=bins, range=(0, np.pi), weights=patch_magnitude
                )
                descriptor.extend(histogram)
        vector = np.asarray(descriptor + list(image.reshape(-1, 3).mean(axis=0) / 255.0))
        norm = np.linalg.norm(vector)
        features.append(vector / norm if norm else vector)
    return np.stack(features)


def classical_accuracies(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
) -> dict[str, float]:
    """Train logistic regression and a linear SVM on the same features.

    Args:
        train_features: Training features.
        train_labels: Training labels.
        val_features: Validation features.
        val_labels: Validation labels.

    Returns:
        Mapping with ``logistic_regression`` and ``svm`` validation accuracy.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    logistic = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=0),
    )
    logistic.fit(train_features, train_labels)
    logits = logistic.predict(val_features)

    svm = make_pipeline(StandardScaler(), LinearSVC(max_iter=5000, random_state=0))
    svm.fit(train_features, train_labels)
    svm_predictions = svm.predict(val_features)

    return {
        "logistic_regression": round(float((logits == val_labels).mean()), 4),
        "svm": round(float((svm_predictions == val_labels).mean()), 4),
    }


def write_findings(
    path: Path,
    data_source: str,
    results: dict[str, float],
    classical: dict[str, float],
    mlp_accuracy: float,
    mlp_parameters: int,
    epochs: int,
) -> Path:
    """Write the generated findings markdown.

    Args:
        path: Destination markdown path.
        data_source: ``"synthetic"`` or ``"cifar10"``.
        results: Rule and best-classical accuracies keyed by label.
        classical: Individual classical model accuracies.
        mlp_accuracy: Validation accuracy of the trained MLP.
        mlp_parameters: Number of MLP parameters.
        epochs: Number of training epochs.

    Returns:
        The written path.
    """
    ordered = dict(results)
    ordered["Small PyTorch MLP"] = mlp_accuracy
    winner = max(ordered, key=ordered.get)
    lines = [
        "# Findings: three ways to solve the same five-class task",
        "",
        f"Data source: **{data_source}**. MLP trained for **{epochs} epoch(s)**.",
        "",
        "| Approach | Validation accuracy |",
        "|---|---:|",
    ]
    lines.extend(f"| {name} | {value:.1%} |" for name, value in ordered.items())
    lines.extend(
        [
            "",
            f"Classical details: logistic regression {classical['logistic_regression']:.1%}, "
            f"linear SVM {classical['svm']:.1%}.",
            f"The MLP has {mlp_parameters:,} parameters and learns its own features from pixels.",
            "",
            "## What the numbers say",
            "",
            f"- **Best approach here: {winner}.** Accuracy on this small validation split "
            "is noisy; treat differences of a few points as a tie.",
            "- The hand rule is a strong reminder that a simple baseline can work when "
            "colour alone separates the classes. It cannot see shape, texture or background.",
            "- Classical ML with gradient features usually beats the colour rule when shape "
            "matters, and it trains in seconds without a GPU.",
            "- The MLP sees raw pixels but ignores which pixels are neighbours. A CNN adds "
            "that structure back (Lab 2.3).",
            "",
            "## Reproduce",
            "",
            "```bash",
            "python labs/lab_2_1_ai_ml_dl/three_ways.py --smoke",
            "python labs/lab_2_1_ai_ml_dl/three_ways.py --epochs 5",
            "```",
            "",
            "The full run may download CIFAR-10 into `data/` on first use. Tests never do.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    """Run the three-way comparison.

    Args:
        argv: Optional argument list, mainly for tests.

    Returns:
        ``0`` on success.
    """
    parser = argparse.ArgumentParser(description="Compare a rule, classical ML and a small MLP.")
    parser.add_argument("--smoke", action="store_true", help="Synthetic data, one epoch.")
    parser.add_argument("--data-root", default=str(MODULE_ROOT / "data"))
    parser.add_argument("--out", default=str(MODULE_ROOT / "outputs" / "lab_2_1"))
    parser.add_argument("--epochs", type=int, default=None, help="MLP epochs (default 5, smoke 1).")
    parser.add_argument("--per-class", type=int, default=None, help="Images per class.")
    parser.add_argument("--no-download", action="store_true", help="Never download CIFAR-10.")
    parser.add_argument("--device", default=None, help="Force cpu, cuda or mps (default: auto).")
    args = parser.parse_args(argv)

    epochs = args.epochs if args.epochs is not None else (1 if args.smoke else 5)
    per_class = args.per_class if args.per_class is not None else (30 if args.smoke else 500)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = make_arrays(
        data_root=args.data_root,
        smoke=args.smoke,
        image_size=32,
        per_class=per_class,
        seed=42,
        download=not args.no_download,
    )
    print(f"Loaded {data.source}: {len(data.x_train)} train, {len(data.x_val)} val")
    print(f"Classes: {data.class_names}")

    rule_accuracy = nearest_centroid_accuracy(
        colour_histograms(data.x_train),
        data.y_train,
        colour_histograms(data.x_val),
        data.y_val,
    )
    features_train = hog_like(data.x_train)
    features_val = hog_like(data.x_val)
    classical = classical_accuracies(features_train, data.y_train, features_val, data.y_val)

    batch_size = 8 if args.smoke else 32
    train_loader, val_loader = make_loaders(data, batch_size=batch_size, seed=42)
    model = build_model("mlp", num_classes=data.num_classes, image_size=data.image_size)
    result = train_model(
        model,
        train_loader,
        val_loader,
        epochs=epochs,
        learning_rate=1e-2,
        seed=42,
        max_batches=None,
        device=args.device,
    )
    mlp_accuracy = result.val_accuracy

    best_classical = max(classical.values())
    chart_labels = ["Hand colour rule", "Best classical ML", "Small PyTorch MLP"]
    chart_values = [rule_accuracy, best_classical, mlp_accuracy]
    chart_path = plot_comparison(
        chart_labels,
        chart_values,
        out_dir / "comparison.png",
        title=f"Three approaches, five classes ({data.source})",
    )
    diagram_path = plot_ai_ml_dl(out_dir / "ai_ml_dl.png")
    findings_path = write_findings(
        out_dir / "findings.md",
        data.source,
        {"Hand colour rule": rule_accuracy, "Best classical ML": best_classical},
        classical,
        mlp_accuracy,
        count_parameters(model),
        epochs,
    )

    print()
    print(f"Hand colour rule : {rule_accuracy:.1%}")
    print(f"Logistic regress.: {classical['logistic_regression']:.1%}")
    print(f"Linear SVM       : {classical['svm']:.1%}")
    print(f"Small MLP        : {mlp_accuracy:.1%} ({result.seconds:.1f} s)")
    print(f"Device           : {result.device}")
    print(f"Chart    : {chart_path}")
    print(f"Diagram  : {diagram_path}")
    print(f"Findings : {findings_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
