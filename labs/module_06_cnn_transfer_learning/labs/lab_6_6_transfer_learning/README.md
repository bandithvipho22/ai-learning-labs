# Lab 6.6 — Transfer learning with ResNet-18 and MobileNetV3-Small

**Purpose.** Use the current torchvision weights API, replace the classifier
head, train a frozen backbone, then unfreeze `layer4` with a smaller learning
rate. Compare accuracy, trainable parameters, training time and peak memory
against SmallCNN.

**Handbook.** Module 6, Lesson 6.6 — *Transfer learning using pretrained models*.

## Run

```bash
# no downloads, random weights, synthetic images
uv run python labs/lab_6_6_transfer_learning/compare_models.py --smoke

# full path: downloads ImageNet weights and CIFAR-10 once
uv run python labs/lab_6_6_transfer_learning/compare_models.py --include-mobilenet
```

## What you should see

- Three rows minimum: SmallCNN from scratch, ResNet-18 feature extraction, and
  ResNet-18 fine-tuned. `--include-mobilenet` adds MobileNetV3-Small.
- A printed table and `outputs/lab_6_6/comparison.csv` with validation accuracy,
  test accuracy, trainable parameters, seconds and peak memory.
- A three-panel bar chart at `outputs/lab_6_6/comparison.png`.
- A combined summary at `outputs/lab_6_6/comparison_summary/run_summary.json`.

Smoke mode uses `weights=None`, so no network is touched. It is a code-path test,
not a demonstration of ImageNet quality.

## Things to notice

1. The weights enum supplies both the model and its preprocessing:
   `weights.transforms()` is used at 224 pixels.
2. Freezing sets `requires_grad=False`; frozen BatchNorm layers stay in eval mode
   while training so their running statistics do not change.
3. Fine-tuning uses two parameter groups: `layer4` at `1e-4`, the new `fc` at
   `1e-3`. A large rate on pretrained weights destroys what they learned.
4. Trainable parameters do not equal total parameters; a frozen ResNet-18 trains
   only 1,539 numbers for three classes.

## Exercises

1. **Easy:** count total and trainable parameters for ResNet-18 feature
   extraction and confirm the 11.7M/1.5k split.
2. **Medium:** compare MobileNetV3-Small with ResNet-18 at the same image size.
   Which one wins on time per epoch, and which on accuracy?
3. **Harder:** freeze only `layer3` and `layer4`, train the rest with a small
   learning rate, and report whether the extra parameters pay for themselves.
