# Lab 6.5 — Build and train the handbook SmallCNN

**Purpose.** Build the three-block convolutional network from the handbook,
print every shape, train with augmentation, run the 16-image sanity check,
visualise filters and feature maps, and keep the best checkpoint and summary.

**Handbook.** Module 6, Lesson 6.5 — *Building and training CNN models*.

## Run

```bash
uv run python labs/lab_6_5_build_train_cnn/train_smallcnn.py --smoke
```

Full CIFAR-10 run (downloads once, slower on CPU):

```bash
uv run python labs/lab_6_5_build_train_cnn/train_smallcnn.py --epochs 15
```

## What you should see

- A shape table: `(N,3,32,32) -> block1 (N,4,16,16) -> block2 (N,8,8,8) ->
  block3 (N,16,4,4) -> logits (N,3)` in smoke mode. Full images use 160 pixels
  and wider channels.
- Parameter counts per top-level module.
- Training curves and the best epoch from validation loss.
- A 16-image overfit check. Its loss should fall sharply; if it does not, the
  pipeline has a bug, not a data shortage.
- `outputs/lab_6_5/<run>/best.pt`, `final.pt`, `run_summary.json`,
  `learning_curves.png`, `confusion_matrix.png`, plus
  `outputs/lab_6_5/first_layer_filters.png`, `feature_maps.png` and
  `overfit_16_images.png`.

## Things to notice

1. Each `MaxPool2d(2)` halves width and height, so the flatten size is
   `channels * (H/8) * (W/8)`.
2. Dropout is active in training and off in `model.eval()`.
3. First-layer filters look like edges and colour opponents; deeper maps respond
   to larger patterns.

## Exercises

1. **Easy:** add a fourth conv block and print the new shapes before training.
2. **Medium:** remove dropout and compare the validation curve with the baseline.
3. **Harder:** replace the random 16 images with the 16 hardest validation
   images from the confusion matrix and explain the difference.
