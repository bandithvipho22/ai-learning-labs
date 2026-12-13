"""Lab 4.1: see an image as numbers, channels, arrays and tensors.

Run from the module folder::

    python labs/lab_4_1_image_representation/pixel_lab.py

The script writes four figures to ``outputs/lab_4_1/`` and ends with an
auto-checked "shape detective" quiz.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from labkit.data import make_synthetic_image
from labkit.plotting import PALETTE, save_figure, set_style
from PIL import Image

MODULE_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = MODULE_ROOT / "outputs" / "lab_4_1"

# ---------------------------------------------------------------------------
# Shape detective quiz. Change an answer, rerun, and read the correction.
# ---------------------------------------------------------------------------
QUIZ: list[dict[str, Any]] = [
    {
        "id": 1,
        "question": "A PIL RGB image is 224x224. What is its NumPy shape?",
        "answer": (224, 224, 3),
    },
    {
        "id": 2,
        "question": "The same image after torch.from_numpy(...).permute(2, 0, 1)?",
        "answer": (3, 224, 224),
    },
    {
        "id": 3,
        "question": "A PyTorch batch of 32 such images?",
        "answer": (32, 3, 224, 224),
    },
    {
        "id": 4,
        "question": "A grayscale PIL image that is 64x64?",
        "answer": (64, 64),
    },
    {
        "id": 5,
        "question": "That grayscale array converted to a tensor with unsqueeze(0)?",
        "answer": (1, 64, 64),
    },
    {
        "id": 6,
        "question": "OpenCV loads an RGB picture as (H, W, 3). What is wrong for matplotlib?",
        "answer": "bgr",
    },
]
ANSWERS: dict[int, Any] = {
    1: (224, 224, 3),
    2: (3, 224, 224),
    3: (32, 3, 224, 224),
    4: (64, 64),
    5: (1, 64, 64),
    6: "channel order is BGR, not RGB",
}


def check_quiz(answers: dict[int, Any]) -> int:
    """Check the quiz answers and print corrections.

    Args:
        answers: Mapping of question id to a shape tuple or keyword answer.

    Returns:
        Number of correct answers.
    """
    score = 0
    print("\nShape detective quiz")
    print("--------------------")
    for item in QUIZ:
        expected = item["answer"]
        given = answers.get(item["id"])
        if isinstance(expected, tuple) and expected and isinstance(expected[0], int):
            correct = given == expected
        else:
            keywords = expected if isinstance(expected, tuple) else (expected,)
            text = str(given).lower()
            correct = all(str(keyword).lower() in text for keyword in keywords)
        score += int(correct)
        mark = "PASS" if correct else "FAIL"
        print(f"{mark} Q{item['id']}: {item['question']}")
        print(f"      your answer: {given}")
        if not correct:
            print(f"      expected   : {expected}")
    print(f"\nScore: {score}/{len(QUIZ)}")
    return score


def load_sample() -> Image.Image:
    """Create a deterministic 64x64 RGB sample with a bright shape."""
    return make_synthetic_image(size=64, class_index=0, seed=1)


def show_pixel_grid(image: Image.Image, path: Path) -> None:
    """Print and draw an 8x8 patch with the actual numbers."""
    import matplotlib.pyplot as plt

    array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    patch = array[20:28, 20:28, 0]
    print("\n8x8 red-channel patch (row = down, column = across):")
    for row in patch:
        print(" ".join(f"{int(value):3d}" for value in row))
    print(f"dtype={array.dtype}, min={array.min()}, max={array.max()}")

    set_style()
    figure, axis = plt.subplots(figsize=(7.5, 6))
    axis.imshow(patch, cmap="gray", vmin=0, vmax=255)
    for row in range(patch.shape[0]):
        for column in range(patch.shape[1]):
            value = int(patch[row, column])
            colour = "white" if value < 128 else "black"
            axis.text(column, row, str(value), ha="center", va="center", color=colour, fontsize=8)
    axis.set_title("The computer sees a table of numbers\n8x8 red-channel patch")
    axis.set_xlabel("column")
    axis.set_ylabel("row")
    save_figure(figure, path)


def show_channels(image: Image.Image, path: Path) -> None:
    """Show the red, green and blue channel side by side."""
    import matplotlib.pyplot as plt

    array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    set_style()
    figure, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    axes[0].imshow(array)
    axes[0].set_title("RGB image")
    for channel, (name, colour) in enumerate(
        (("Red", PALETTE[1]), ("Green", PALETTE[3]), ("Blue", PALETTE[2]))
    ):
        axes[channel + 1].imshow(array[:, :, channel], cmap="gray", vmin=0, vmax=255)
        axes[channel + 1].set_title(f"{name} channel ({array[:, :, channel].mean():.0f} mean)")
        axes[channel + 1].set_xlabel(colour)
    for axis in axes:
        axis.axis("off")
    figure.suptitle("Colour = three number tables stacked together", fontsize=13)
    save_figure(figure, path)


def show_grayscale(image: Image.Image, path: Path) -> None:
    """Convert to grayscale and compare the shape."""
    import matplotlib.pyplot as plt

    grey = image.convert("L")
    grey_array = np.asarray(grey)
    colour_array = np.asarray(image.convert("RGB"))
    print(f"\nColour: {colour_array.shape}, grayscale: {grey_array.shape}")
    print("Grayscale weights: 0.299 R + 0.587 G + 0.114 B")
    set_style()
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    axes[0].imshow(colour_array)
    axes[0].set_title(f"Colour {colour_array.shape}")
    axes[1].imshow(grey_array, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(f"Grayscale {grey_array.shape}")
    for axis in axes:
        axis.axis("off")
    save_figure(figure, path)


def shape_table(image: Image.Image) -> dict[str, Any]:
    """Print and return the three shapes every learner must memorise."""
    array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    batch = tensor.unsqueeze(0)
    rows = [
        ("PIL / NumPy", tuple(array.shape), str(array.dtype), "0-255"),
        ("PyTorch image", tuple(tensor.shape), str(tensor.dtype), "0-255 before scaling"),
        ("PyTorch batch", tuple(batch.shape), str(batch.dtype), "N = number of images"),
    ]
    print("\nShapes you must recognise")
    print(f"{'Form':<16}{'Shape':<22}{'dtype':<14}Range")
    for form, shape, dtype, value_range in rows:
        print(f"{form:<16}{str(shape):<22}{dtype:<14}{value_range}")
    print("Memory trick: PIL reads down, across, colour (H, W, C).")
    print("PyTorch puts colour first (C, H, W), and a batch adds N: (N, C, H, W).")
    return {"hwc": tuple(array.shape), "chw": tuple(tensor.shape), "nchw": tuple(batch.shape)}


def dtype_demo(image: Image.Image) -> None:
    """Show uint8 0-255 versus float32 0-1."""
    array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    floating = array.astype(np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).float() / 255.0
    print("\nSame pixels, two scales")
    print(f"uint8 : shape={array.shape}, dtype={array.dtype}, min={array.min()}, max={array.max()}")
    print(
        f"float : shape={floating.shape}, dtype={floating.dtype}, "
        f"min={floating.min():.2f}, max={floating.max():.2f}"
    )
    print(f"tensor: shape={tuple(tensor.shape)}, dtype={tensor.dtype}, bytes={tensor.numel() * 4}")
    print(f"uint8 array used {array.nbytes} bytes; float32 tensor uses {tensor.numel() * 4}.")
    print("Models need float32; memory grows four times when you cast.")


def bgr_pitfall(image: Image.Image, path: Path) -> None:
    """Swap channels to show the OpenCV BGR trap, without needing cv2."""
    import matplotlib.pyplot as plt

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    bgr_like = rgb[:, :, ::-1].copy()
    print("\nBGR pitfall")
    print("OpenCV returns channels in B, G, R order. Matplotlib expects R, G, B.")
    print("If colours look wrong, swap with array[:, :, ::-1] before display.")
    print("(This demo swaps an RGB array; OpenCV is optional and not imported.)")
    set_style()
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    axes[0].imshow(rgb)
    axes[0].set_title("Correct RGB order")
    axes[1].imshow(bgr_like)
    axes[1].set_title("Same bytes read as BGR (red and blue swapped)")
    for axis in axes:
        axis.axis("off")
    save_figure(figure, path)


def numpy_tensor_demo(image: Image.Image) -> None:
    """Convert NumPy HWC to a PyTorch CHW tensor and a one-image batch."""
    array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    tensor = torch.from_numpy(array).permute(2, 0, 1).float() / 255.0
    batch = tensor.unsqueeze(0)
    print("\nNumPy to tensor")
    print(f"array {array.shape} -> permute(2, 0, 1) -> tensor {tuple(tensor.shape)}")
    print(f"-> float() / 255 -> range {tensor.min():.2f}..{tensor.max():.2f}")
    print(f"-> unsqueeze(0) -> batch {tuple(batch.shape)}")
    back = batch.squeeze(0).permute(1, 2, 0).numpy()
    print(
        f"round trip back to numpy: {back.shape}, max difference {np.abs(back - array / 255).max():.2e}"
    )


def main() -> int:
    """Run every demonstration and the quiz."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    image = load_sample()
    show_pixel_grid(image, OUTPUT / "pixel_grid.png")
    show_channels(image, OUTPUT / "rgb_channels.png")
    show_grayscale(image, OUTPUT / "grayscale.png")
    shape_table(image)
    dtype_demo(image)
    bgr_pitfall(image, OUTPUT / "bgr_pitfall.png")
    numpy_tensor_demo(image)
    score = check_quiz(ANSWERS)
    print(f"\nFigures written to {OUTPUT}")
    return 0 if score == len(QUIZ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
