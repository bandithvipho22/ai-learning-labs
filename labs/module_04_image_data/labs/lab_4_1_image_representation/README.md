# Lab 4.1 — Digital image representation

**Handbook lesson:** 4.1 Digital image representation: pixels, channels, arrays
and tensors.

**Purpose:** stop guessing shapes. Read an image as numbers, see the three
colour channels, convert to grayscale, move between HWC / CHW / NCHW, compare
uint8 with float, meet the BGR trap, and pass the shape quiz.

## Run

```bash
uv run python labs/lab_4_1_image_representation/pixel_lab.py
```

Interactive version: open `notebooks/image_representation.ipynb` and run the cells. Git
keeps it without outputs on purpose.

## What you should see

- An 8x8 red-channel patch printed with real numbers (0-255) and drawn as
  `outputs/lab_4_1/pixel_grid.png`.
- `rgb_channels.png`: red, green and blue shown separately.
- `grayscale.png`: the same scene with shape `(64, 64)` instead of `(64, 64, 3)`.
- `bgr_pitfall.png`: the same bytes displayed with red and blue swapped, using
  no OpenCV.
- A printed table: PIL/NumPy `(64, 64, 3)` uint8 → PyTorch `(3, 64, 64)` float →
  batch `(1, 3, 64, 64)`.
- Quiz score 6/6. Change an answer and rerun to see the correction.

## Exercises

1. **Easy:** crop a 4x4 patch from the green channel. Write the expected shape
   before running.
2. **Medium:** multiply the float image by 255 and cast back to uint8. Is it
   identical to the original? Explain rounding.
3. **Hard:** add a batch dimension to a grayscale tensor. What are the shapes
   after `unsqueeze(0)` and `unsqueeze(1)`? Which one would a 1-channel model
   expect?
