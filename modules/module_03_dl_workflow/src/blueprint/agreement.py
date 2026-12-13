"""Measure inter-annotator agreement.

Two people label the same sample and we compare their answers. Percent
agreement is easy to read but ignores chance. Cohen's kappa subtracts the
agreement you would expect from random guessing:

``kappa = (observed - expected) / (1 - expected)``

The handbook uses agreement to decide whether the labelling guideline is clear
enough. Low agreement means fix the guideline, not the model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

KAPPA_TABLE: tuple[tuple[float, float, str, str], ...] = (
    (-1.0, 0.0, "worse than chance", "Rewrite the guideline and retrain annotators."),
    (0.0, 0.20, "slight", "The class definitions are ambiguous. Rewrite with examples."),
    (0.20, 0.40, "fair", "Improve edge-case rules, then re-label a small sample."),
    (0.40, 0.60, "moderate", "Usable for a pilot, but tighten the guideline."),
    (0.60, 0.80, "substantial", "Good enough to start; review the remaining disagreements."),
    (0.80, 1.01, "almost perfect", "Strong agreement. Keep the guideline with the data."),
)


@dataclass
class AgreementResult:
    """Agreement between two annotators on the same items.

    Attributes:
        n_items: Number of images labelled by both people.
        percent_agreement: Share of images with the same label, 0 to 1.
        kappa: Cohen's kappa, roughly -1 to 1.
        interpretation: Plain-English band from :data:`KAPPA_TABLE`.
        action: Suggested next step for the project team.
        matrix: Counts with annotator A as rows and annotator B as columns.
    """

    n_items: int
    percent_agreement: float
    kappa: float
    interpretation: str
    action: str
    matrix: pd.DataFrame

    def as_dict(self) -> dict[str, Any]:
        """Return the numeric part as a JSON-friendly dictionary."""
        return {
            "n_items": self.n_items,
            "percent_agreement": round(self.percent_agreement, 4),
            "kappa": round(self.kappa, 4),
            "interpretation": self.interpretation,
            "action": self.action,
            "labels": [str(item) for item in self.matrix.columns],
            "matrix": self.matrix.to_numpy().tolist(),
        }


def load_annotations(path: str | Path) -> pd.DataFrame:
    """Load one annotator CSV with ``image`` and ``label`` columns.

    Args:
        path: CSV file path.

    Returns:
        DataFrame with two string columns.

    Raises:
        ValueError: If a required column is missing or a label is empty.
    """
    frame = pd.read_csv(path, dtype=str)
    frame.columns = [column.strip() for column in frame.columns]
    missing = {"image", "label"} - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing column(s): {', '.join(sorted(missing))}")
    frame = frame[["image", "label"]].copy()
    frame["image"] = frame["image"].str.strip()
    frame["label"] = frame["label"].str.strip()
    if frame["image"].duplicated().any():
        duplicates = frame.loc[frame["image"].duplicated(), "image"].tolist()
        raise ValueError(f"{path} labels the same image twice: {duplicates[:3]}")
    if (frame["label"] == "").any():
        raise ValueError(f"{path} contains an empty label")
    return frame


def align_annotations(
    annotator_a: pd.DataFrame,
    annotator_b: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """Align two annotation tables on the image name.

    Args:
        annotator_a: First annotator's labels.
        annotator_b: Second annotator's labels.

    Returns:
        Two label lists in the same image order.

    Raises:
        ValueError: If the image sets differ.
    """
    left = annotator_a.set_index("image")["label"]
    right = annotator_b.set_index("image")["label"]
    only_left = sorted(set(left.index) - set(right.index))
    only_right = sorted(set(right.index) - set(left.index))
    if only_left or only_right:
        raise ValueError(
            "The two annotators labelled different images. "
            f"Only in A: {only_left[:3]}; only in B: {only_right[:3]}."
        )
    shared = left.index.tolist()
    return left.loc[shared].tolist(), right.loc[shared].tolist()


def percent_agreement(labels_a: list[str], labels_b: list[str]) -> float:
    """Return the share of items where both annotators chose the same label.

    Args:
        labels_a: First annotator's labels.
        labels_b: Second annotator's labels, same order.

    Returns:
        Agreement between 0 and 1.

    Raises:
        ValueError: If the lists are empty or of different length.
    """
    if len(labels_a) != len(labels_b):
        raise ValueError("Both label lists must have the same length")
    if not labels_a:
        raise ValueError("At least one labelled item is required")
    matches = sum(1 for left, right in zip(labels_a, labels_b, strict=True) if left == right)
    return matches / len(labels_a)


def cohen_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Compute Cohen's kappa for two label lists.

    Args:
        labels_a: First annotator's labels.
        labels_b: Second annotator's labels, same order.

    Returns:
        Kappa. ``1.0`` means perfect agreement, ``0.0`` chance-level agreement.
        When both annotators used one identical label everywhere, kappa is
        defined as ``1.0``.

    Raises:
        ValueError: If the lists are empty or of different length.
    """
    if len(labels_a) != len(labels_b):
        raise ValueError("Both label lists must have the same length")
    if not labels_a:
        raise ValueError("At least one labelled item is required")

    observed = percent_agreement(labels_a, labels_b)
    labels = sorted(set(labels_a) | set(labels_b))
    total = len(labels_a)
    expected = 0.0
    for label in labels:
        share_a = labels_a.count(label) / total
        share_b = labels_b.count(label) / total
        expected += share_a * share_b
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def interpret_kappa(kappa: float) -> tuple[str, str]:
    """Map a kappa value to a band and a suggested action.

    Args:
        kappa: Cohen's kappa.

    Returns:
        Tuple ``(interpretation, action)``.
    """
    for lower, upper, band, action in KAPPA_TABLE:
        if lower <= kappa < upper:
            return band, action
    return "almost perfect", KAPPA_TABLE[-1][3]


def confusion_frame(labels_a: list[str], labels_b: list[str]) -> pd.DataFrame:
    """Build the inter-annotator confusion matrix.

    Args:
        labels_a: First annotator's labels.
        labels_b: Second annotator's labels, same order.

    Returns:
        Counts indexed by annotator A labels with annotator B labels as columns.
    """
    labels = sorted(set(labels_a) | set(labels_b))
    matrix = pd.DataFrame(0, index=labels, columns=labels, dtype=int)
    for left, right in zip(labels_a, labels_b, strict=True):
        matrix.loc[left, right] += 1
    matrix.index.name = "annotator_a"
    matrix.columns.name = "annotator_b"
    return matrix


def compare_annotators(
    annotator_a: pd.DataFrame,
    annotator_b: pd.DataFrame,
) -> AgreementResult:
    """Compare two annotation tables and return the full result.

    Args:
        annotator_a: DataFrame with ``image`` and ``label``.
        annotator_b: DataFrame with ``image`` and ``label``.

    Returns:
        An :class:`AgreementResult`.

    Raises:
        ValueError: If a table has duplicate images, empty labels or missing
            columns.
    """
    for name, frame in (("A", annotator_a), ("B", annotator_b)):
        missing = {"image", "label"} - set(frame.columns)
        if missing:
            raise ValueError(f"Annotator {name} is missing column(s): {sorted(missing)}")
        if frame["image"].duplicated().any():
            raise ValueError(f"Annotator {name} labels the same image twice")
        if (frame["label"].astype(str).str.strip() == "").any():
            raise ValueError(f"Annotator {name} contains an empty label")
    labels_a, labels_b = align_annotations(annotator_a, annotator_b)
    kappa = cohen_kappa(labels_a, labels_b)
    band, action = interpret_kappa(kappa)
    logger.info(
        "Compared %d items: agreement %.2f, kappa %.3f (%s)",
        len(labels_a),
        percent_agreement(labels_a, labels_b),
        kappa,
        band,
    )
    return AgreementResult(
        n_items=len(labels_a),
        percent_agreement=percent_agreement(labels_a, labels_b),
        kappa=kappa,
        interpretation=band,
        action=action,
        matrix=confusion_frame(labels_a, labels_b),
    )


def compare_files(path_a: str | Path, path_b: str | Path) -> AgreementResult:
    """Load two annotation CSVs and compare them.

    Args:
        path_a: First annotator CSV.
        path_b: Second annotator CSV.

    Returns:
        An :class:`AgreementResult`.
    """
    return compare_annotators(load_annotations(path_a), load_annotations(path_b))


def plot_confusion(result: AgreementResult, path: str | Path) -> Path:
    """Draw the inter-annotator confusion matrix and save it.

    Args:
        result: Output of :func:`compare_annotators`.
        path: Destination PNG path.

    Returns:
        The written path.
    """
    import matplotlib.pyplot as plt
    from labkit.plotting import PALETTE, save_figure, set_style
    from matplotlib.colors import LinearSegmentedColormap

    set_style()
    matrix = result.matrix
    figure, axis = plt.subplots(figsize=(5.6, 4.6))
    cmap = LinearSegmentedColormap.from_list("paper_blue", ["#ffffff", PALETTE[0]])
    image = axis.imshow(matrix.to_numpy(), cmap=cmap)
    axis.set_xticks(range(len(matrix.columns)), [str(item) for item in matrix.columns])
    axis.set_yticks(range(len(matrix.index)), [str(item) for item in matrix.index])
    axis.set_xlabel("Annotator B label")
    axis.set_ylabel("Annotator A label")
    axis.set_title(
        f"Agreement {result.percent_agreement:.0%}, kappa {result.kappa:.2f} "
        f"({result.interpretation})"
    )
    threshold = matrix.to_numpy().max() / 2 if matrix.to_numpy().max() else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = int(matrix.iloc[row, column])
            axis.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "#222222",
                fontweight="bold" if row == column else "normal",
            )
    axis.grid(False)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Images")
    destination = save_figure(figure, path)
    logger.info("Saved agreement plot to %s", destination)
    return destination


def agreement_report(result: AgreementResult) -> str:
    """Render the agreement result as a short markdown note.

    Args:
        result: Output of :func:`compare_annotators`.

    Returns:
        Markdown text.
    """
    lines = [
        "# Inter-annotator agreement",
        "",
        f"- Images compared: **{result.n_items}**",
        f"- Percent agreement: **{result.percent_agreement:.1%}**",
        f"- Cohen's kappa: **{result.kappa:.3f}**",
        f"- Interpretation: **{result.interpretation}**",
        f"- Next action: {result.action}",
        "",
        "| kappa | Meaning |",
        "|---|---|",
        "| below 0.00 | worse than chance |",
        "| 0.00 - 0.20 | slight |",
        "| 0.21 - 0.40 | fair |",
        "| 0.41 - 0.60 | moderate |",
        "| 0.61 - 0.80 | substantial |",
        "| 0.81 - 1.00 | almost perfect |",
        "",
    ]
    return "\n".join(lines)


__all__ = [
    "KAPPA_TABLE",
    "AgreementResult",
    "agreement_report",
    "align_annotations",
    "cohen_kappa",
    "compare_annotators",
    "compare_files",
    "confusion_frame",
    "interpret_kappa",
    "load_annotations",
    "percent_agreement",
    "plot_confusion",
]
