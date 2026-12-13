# Lab 4.4 — Resizing, normalisation and augmentation

**Handbook lesson:** 4.4 Image resizing, normalization, and augmentation.

**Purpose:** build the two torchvision v2 pipelines every image project needs,
compute mean/std from the training split only, compare resize strategies, see
eight augmentations, and print one real DataLoader batch.

## Run

```bash
uv run python labs/lab_4_4_transforms_augmentation/transforms_lab.py
```

## What you should see

- Printed training-split mean/std (about `[0.51, 0.41, 0.36]` and
  `[0.33, 0.18, 0.27]` on the synthetic pool), also saved in `mean_std.json`.
- `outputs/lab_4_4/augmentation_gallery.png`: original, flip, rotate, crop,
  brightness, contrast, blur and noise.
- `resize_strategies.png`: squash (distorts), centre crop (may cut), pad (keeps
  everything).
- `normalisation_histograms.png`: same histogram shape, different x-axis scale.
- A DataLoader batch report: shape `[8, 3, 64, 64]`, dtype `torch.float32`,
  min about -1.8, max about 2.6, plus per-channel mean/std.

Why no random steps for validation/test? You want to measure the model, not the
dice. Why train-only statistics? Using validation or test pixels leaks
information about the evaluation set into training.

## Exercises

1. **Easy:** set `image_size=160` and rerun. Which shapes in the batch report
   change?
2. **Medium:** add `v2.RandomRotation(15)` to `train_transforms` and regenerate
   the gallery. Which class would this hurt (digits, documents, animals)?
3. **Hard:** compute mean/std from the test split and compare with train. Quantify
   the difference and explain why "close enough" is not a defence.
