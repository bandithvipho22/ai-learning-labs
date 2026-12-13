"""Lab 4.3: measure how much a random split inflates accuracy.

Run from the module folder::

    python labs/lab_4_3_cleaning_splitting/deliberate_leak.py

Ten scenes are photographed ten times each with small brightness and noise
changes. The label is a property of the scene, not of a shared visual class.
With a random split, near-duplicates of the same scene appear in train and test,
so a simple classifier memorises colours and scores far too well. A group-aware
split tests unseen scenes and reports the honest, near-chance score.
"""

from __future__ import annotations

import colorsys
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from labkit.plotting import PALETTE, save_figure, set_style
from PIL import Image, ImageDraw, ImageEnhance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

MODULE_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = MODULE_ROOT / "outputs" / "lab_4_3"
SIZE = 32
FEATURE = 16


def make_scenes(
    scenes: int = 10,
    variants: int = 10,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create near-duplicate variants of a set of random scenes.

    Args:
        scenes: Number of distinct scenes.
        variants: Photos per scene.
        seed: Random seed.

    Returns:
        Tuple ``(features, labels, groups)``. Features are flattened 16x16
        grayscale arrays scaled to 0..1;``groups`` is the scene id.
    """
    rng = np.random.default_rng(seed)
    features: list[np.ndarray] = []
    labels: list[int] = []
    groups: list[int] = []
    label_plan = [0] * (scenes // 2) + [1] * (scenes - scenes // 2)
    rng.shuffle(label_plan)
    for scene in range(scenes):
        hue = scene / max(scenes, 1)
        background = tuple(int(value * 255) for value in colorsys.hsv_to_rgb(hue, 0.65, 0.82))
        foreground = tuple(
            int(value * 255) for value in colorsys.hsv_to_rgb((hue + 0.5) % 1.0, 0.7, 0.92)
        )
        shape = int(rng.integers(0, 3))
        left = int(rng.integers(2, SIZE // 3))
        top = int(rng.integers(2, SIZE // 3))
        right = SIZE - int(rng.integers(2, SIZE // 3))
        bottom = SIZE - int(rng.integers(2, SIZE // 3))
        label = label_plan[scene]
        for _ in range(variants):
            image = Image.new("RGB", (SIZE, SIZE), background)
            draw = ImageDraw.Draw(image)
            if shape == 0:
                draw.ellipse((left, top, right, bottom), fill=foreground)
            elif shape == 1:
                draw.rectangle((left, top, right, bottom), fill=foreground)
            else:
                draw.polygon(
                    [(left, bottom), ((left + right) // 2, top), (right, bottom)],
                    fill=foreground,
                )
            image = ImageEnhance.Brightness(image).enhance(float(rng.uniform(0.92, 1.08)))
            shifted = Image.new("RGB", (SIZE, SIZE), background)
            shifted.paste(image, (int(rng.integers(-1, 2)), int(rng.integers(-1, 2))))
            array = np.asarray(shifted, dtype=np.float32)
            array += rng.normal(0, 3.0, array.shape)
            gray = np.asarray(
                Image.fromarray(array.clip(0, 255).astype(np.uint8))
                .convert("L")
                .resize((FEATURE, FEATURE), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            features.append((gray.reshape(-1) / 255.0).astype(np.float32))
            labels.append(label)
            groups.append(scene)
    return np.stack(features), np.asarray(labels), np.asarray(groups)


def evaluate_models(features: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> dict:
    """Train the same classifier under a random and a group-aware split.

    Args:
        features: Flattened thumbnail features.
        labels: Binary scene labels.
        groups: Scene id per image.

    Returns:
        Dictionary with both accuracies and the train/test sizes.
    """
    random_train, random_test = train_test_split(
        np.arange(len(labels)), test_size=0.30, random_state=42, stratify=labels
    )
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    group_train, group_test = next(splitter.split(features, labels, groups))
    # A fair demo needs both classes on the unseen side. Retry the shuffle until
    # the held-out scenes are not all one label (otherwise chance scores 1.0).
    for attempt in range(20):
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=attempt)
        candidate_train, candidate_test = next(splitter.split(features, labels, groups))
        if len(set(labels[candidate_test].tolist())) > 1:
            group_train, group_test = candidate_train, candidate_test
            break

    def fit(train_index: np.ndarray, test_index: np.ndarray) -> float:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            model = LogisticRegression(max_iter=1000, C=1.0)
            model.fit(features[train_index], labels[train_index])
        predictions = model.predict(features[test_index])
        return float(accuracy_score(labels[test_index], predictions))

    return {
        "random_accuracy": fit(random_train, random_test),
        "group_accuracy": fit(group_train, group_test),
        "random_test_size": int(len(random_test)),
        "group_test_size": int(len(group_test)),
        "random_test_scenes": sorted(set(groups[random_test].tolist())),
        "group_test_scenes": sorted(set(groups[group_test].tolist())),
    }


def main() -> int:
    """Run the leak demonstration and save a chart."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    features, labels, groups = make_scenes()
    print(f"Images: {len(labels)} from {len(set(groups.tolist()))} scenes")
    print("Each scene has 10 near-duplicate photos; the label belongs to the scene.")
    result = evaluate_models(features, labels, groups)
    print(f"\nRandom split  test scenes {result['random_test_scenes']}")
    print(f"  accuracy: {result['random_accuracy']:.3f}")
    print(f"Group split   test scenes {result['group_test_scenes']}")
    print(f"  accuracy: {result['group_accuracy']:.3f}")
    inflation = result["random_accuracy"] - result["group_accuracy"]
    print(f"\nInflation from leakage: {inflation:+.3f}")

    if result["random_accuracy"] >= 0.75 and result["group_accuracy"] <= 0.70:
        print(
            "Classic symptom: the random score is high and the group score collapses, "
            "sometimes even below chance because unseen scenes are genuinely new."
        )
    else:
        print(
            "The gap varies between runs, but the mechanism is the same: the random "
            "split puts near-duplicates on both sides."
        )

    set_style()
    figure, axis = plt.subplots(figsize=(6, 3.8))
    names = ["random split\n(leaky)", "group split\n(honest)"]
    values = [result["random_accuracy"], result["group_accuracy"]]
    bars = axis.bar(names, values, color=[PALETTE[1], PALETTE[0]])
    axis.bar_label(bars, padding=3, fmt="%.2f")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Test accuracy")
    axis.set_title("Same data, same model: split decides the score")
    path = save_figure(figure, OUTPUT / "deliberate_leak.png")
    print(f"Chart: {path}")

    (OUTPUT / "deliberate_leak.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
