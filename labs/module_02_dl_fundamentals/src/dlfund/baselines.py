"""Rule-based and classical machine-learning baselines for Lab 2.1.

Placing these feature extractors and classifiers in ``dlfund.baselines`` lets
both the Lab 2.1 notebook and the command-line runner import the exact same
implementation without ``sys.path`` hacks.
"""

from __future__ import annotations

import numpy as np


def colour_histograms(images: np.ndarray, bins: int = 4) -> np.ndarray:
    """Describe every image by a normalised per-channel colour histogram.

    Args:
        images: ``uint8`` images with shape ``(N, H, W, 3)``.
        bins: Histogram bins per RGB channel.

    Returns:
        Feature matrix with shape ``(N, 3 * bins)``; each row sums to 1.

    Raises:
        ValueError: If ``images`` does not have shape ``(N, H, W, 3)`` or ``bins < 1``.
    """
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"expected images with shape (N, H, W, 3), got {images.shape}")
    if bins < 1:
        raise ValueError("bins must be at least 1")

    features = []
    for image in images:
        parts = [
            np.histogram(image[:, :, channel], bins=bins, range=(0, 256))[0] for channel in range(3)
        ]
        row = np.concatenate(parts).astype(np.float64)
        row /= max(float(row.sum()), 1.0)
        features.append(row)
    return np.stack(features)


def compute_class_centroids(
    train_features: np.ndarray,
    train_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted unique class labels and their mean feature vectors."""
    classes = np.unique(train_labels)
    centroids = np.stack([train_features[train_labels == label].mean(axis=0) for label in classes])
    return classes, centroids


def nearest_centroid_predict(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
) -> np.ndarray:
    """Return the class whose mean feature vector is closest to each validation row."""
    classes, centroids = compute_class_centroids(train_features, train_labels)
    distances = ((val_features[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return classes[distances.argmin(axis=1)]


def nearest_centroid_accuracy(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
) -> float:
    """Classify by the nearest class mean and return validation accuracy in ``[0, 1]``."""
    predicted = nearest_centroid_predict(train_features, train_labels, val_features)
    return float((predicted == val_labels).mean())


def per_class_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> list[float]:
    """Return recall for every class (``nan`` when a class is absent from ``y_true``).

    Args:
        y_true: Ground-truth integer labels.
        y_pred: Predicted integer labels.
        num_classes: Total number of classes, so the result always has this length.

    Returns:
        One accuracy per class, in label order.
    """
    scores: list[float] = []
    for label in range(num_classes):
        mask = y_true == label
        scores.append(float((y_pred[mask] == label).mean()) if mask.any() else float("nan"))
    return scores


def hog_like(images: np.ndarray, cells: int = 4, bins: int = 8) -> np.ndarray:
    """Build a compact HOG-style descriptor: gradient orientation histograms + mean RGB.

    Args:
        images: ``uint8`` images with shape ``(N, H, W, 3)``.
        cells: Grid cells per side.
        bins: Orientation bins in ``[0, pi)``.

    Returns:
        L2-normalised feature matrix with shape ``(N, cells * cells * bins + 3)``.
    """
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"expected images with shape (N, H, W, 3), got {images.shape}")
    if cells < 1 or bins < 1:
        raise ValueError("cells and bins must be positive")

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
        descriptor: list[float] = []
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
                descriptor.extend(histogram.tolist())
        mean_rgb = (image.reshape(-1, 3).mean(axis=0) / 255.0).tolist()
        vector = np.asarray(descriptor + mean_rgb, dtype=np.float64)
        norm = float(np.linalg.norm(vector))
        features.append(vector / norm if norm > 0.0 else vector)
    return np.stack(features)


def classical_predictions(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    *,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Fit standardised logistic regression and a linear SVM; return both prediction arrays."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    logistic = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=seed),
    )
    logistic.fit(train_features, train_labels)

    svm = make_pipeline(StandardScaler(), LinearSVC(max_iter=5000, random_state=seed))
    svm.fit(train_features, train_labels)

    return {
        "logistic_regression": logistic.predict(val_features),
        "svm": svm.predict(val_features),
    }


def classical_accuracies(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    *,
    seed: int = 0,
) -> dict[str, float]:
    """Train standardised logistic regression and linear SVM classifiers on the same features."""
    predictions = classical_predictions(train_features, train_labels, val_features, seed=seed)
    return {
        name: round(float((preds == val_labels).mean()), 4) for name, preds in predictions.items()
    }
