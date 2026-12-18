"""Reusable leakage-inflation demo for Lesson 4.3 (random split vs group split)."""

from __future__ import annotations

import colorsys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from labkit.plotting import PALETTE, save_figure, set_style
from PIL import Image, ImageDraw, ImageEnhance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def make_scenes(
    scenes: int = 10,
    variants: int = 10,
    seed: int = 0,
    size: int = 32,
    feature_size: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create near-duplicate variants of random scenes returning ``(features, labels, groups)``."""
    rng = np.random.default_rng(seed)
    features: list[np.ndarray] = []
    labels: list[int] = []
    groups: list[int] = []
    label_plan = [0] * (scenes // 2) + [1] * (scenes - scenes // 2)
    rng.shuffle(label_plan)
    for scene in range(scenes):
        hue = scene / max(scenes, 1)
        background = tuple(int(v * 255) for v in colorsys.hsv_to_rgb(hue, 0.65, 0.82))
        foreground = tuple(int(v * 255) for v in colorsys.hsv_to_rgb((hue + 0.5) % 1.0, 0.7, 0.92))
        shape = int(rng.integers(0, 3))
        left = int(rng.integers(2, size // 3))
        top = int(rng.integers(2, size // 3))
        right = size - int(rng.integers(2, size // 3))
        bottom = size - int(rng.integers(2, size // 3))
        label = label_plan[scene]
        for _ in range(variants):
            image = Image.new("RGB", (size, size), background)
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
            shifted = Image.new("RGB", (size, size), background)
            shifted.paste(image, (int(rng.integers(-1, 2)), int(rng.integers(-1, 2))))
            array = np.asarray(shifted, dtype=np.float32)
            array += rng.normal(0, 3.0, array.shape)
            gray = np.asarray(
                Image.fromarray(array.clip(0, 255).astype(np.uint8))
                .convert("L")
                .resize((feature_size, feature_size), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            features.append((gray.reshape(-1) / 255.0).astype(np.float32))
            labels.append(label)
            groups.append(scene)
    return np.stack(features), np.asarray(labels), np.asarray(groups)


def evaluate_models(features: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> dict:
    """Train LogisticRegression under a random split vs a group-aware split."""
    random_train, random_test = train_test_split(
        np.arange(len(labels)), test_size=0.30, random_state=42, stratify=labels
    )
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    group_train, group_test = next(splitter.split(features, labels, groups))
    for attempt in range(20):
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=attempt)
        cand_train, cand_test = next(splitter.split(features, labels, groups))
        if len(set(labels[cand_test].tolist())) > 1:
            group_train, group_test = cand_train, cand_test
            break

    def fit(train_idx: np.ndarray, test_idx: np.ndarray) -> float:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            model = LogisticRegression(max_iter=1000, C=1.0)
            model.fit(features[train_idx], labels[train_idx])
        return float(accuracy_score(labels[test_idx], model.predict(features[test_idx])))

    return {
        "random_accuracy": fit(random_train, random_test),
        "group_accuracy": fit(group_train, group_test),
        "random_test_size": int(len(random_test)),
        "group_test_size": int(len(group_test)),
        "random_test_scenes": sorted(set(groups[random_test].tolist())),
        "group_test_scenes": sorted(set(groups[group_test].tolist())),
    }


def plot_leak_comparison(result: dict, path: str | Path) -> Path:
    """Save a bar chart comparing leaky random split vs honest group split."""
    set_style()
    figure, axis = plt.subplots(figsize=(6, 3.8))
    names = ["random split\n(leaky)", "group split\n(honest)"]
    values = [result["random_accuracy"], result["group_accuracy"]]
    bars = axis.bar(names, values, color=[PALETTE[1], PALETTE[0]])
    axis.bar_label(bars, padding=3, fmt="%.2f")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Test accuracy")
    axis.set_title("Same data, same model: split decides the score")
    return save_figure(figure, path)
