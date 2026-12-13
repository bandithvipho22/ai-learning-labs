"""Lab 1.3 - a tiny dataset class with the same shape as a PyTorch Dataset.

``__len__`` tells PyTorch how many samples exist. ``__getitem__`` returns one
sample by index. That is the whole contract behind ``torch.utils.data.Dataset``.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class ImagePathDataset:
    """Wrap a list of image paths as an indexable dataset.

    Args:
        paths: Image file paths, in a stable order.
        labels: Optional integer label per path.
        transform: Optional callable applied by ``__getitem__``. When omitted,
            the method returns the ``Path`` itself, which keeps examples short.

    Raises:
        ValueError: If ``paths`` and ``labels`` have different lengths.
    """

    def __init__(
        self,
        paths: Sequence[str | Path],
        labels: Sequence[int] | None = None,
        transform: Callable[[Path], Any] | None = None,
    ) -> None:
        self.paths = [Path(path) for path in paths]
        if labels is not None and len(labels) != len(self.paths):
            raise ValueError("labels must have the same length as paths")
        self.labels = list(labels) if labels is not None else None
        self.transform = transform

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.paths)

    def __getitem__(self, index: int) -> Any:
        """Return the image path at ``index``, after an optional transform.

        Args:
            index: Position in the dataset. Negative indexes work like lists.

        Returns:
            A ``Path``, or whatever ``transform`` returns.

        Raises:
            TypeError: If ``index`` is not an integer.
            IndexError: If ``index`` is outside the dataset.
        """
        if not isinstance(index, int):
            raise TypeError(f"index must be an int, got {type(index).__name__}")
        path = self.paths[index]
        logger.debug("Loaded index %d: %s", index, path)
        if self.transform is not None:
            return self.transform(path)
        return path

    def class_counts(self) -> dict[str, int]:
        """Count files by parent folder name.

        Returns:
            Mapping of class name to count.
        """
        return dict(Counter(path.parent.name for path in self.paths))


def main() -> None:
    """Build a tiny dataset and read a few samples."""
    from labkit import make_synthetic_imagefolder

    root = Path("data/sample")
    if not root.exists():
        make_synthetic_imagefolder(root, classes=("cat", "dog"), per_class=6, size=64)
    paths = sorted(root.rglob("*.png"))
    dataset = ImagePathDataset(paths)
    print(f"dataset length: {len(dataset)}")
    print(f"first item    : {dataset[0]}")
    print(f"last item     : {dataset[-1]}")
    print(f"class counts  : {dataset.class_counts()}")


if __name__ == "__main__":
    main()
