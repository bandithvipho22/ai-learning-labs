# Lab 6.4 — Losses, activations and optimisers

**Purpose.** Compare four activation functions (including per-layer gradient
norms), cross-entropy with and without label smoothing, four optimisers, and a
learning-rate sweep from `1e-5` to `1e-1`.

**Handbook.** Module 6, Lesson 6.4 — *Loss functions, activation functions and
optimizers*.

## Run

```bash
uv run python labs/lab_6_4_losses_activations_optimizers/experiments.py --smoke
```

The default run downloads a CIFAR-10 subset and trains longer:

```bash
uv run python labs/lab_6_4_losses_activations_optimizers/experiments.py
```

## What you should see

- Final validation loss, accuracy and mean gradient size for ReLU, LeakyReLU,
  tanh and sigmoid.
- Cross-entropy versus label smoothing `0.1`.
- SGD, SGD+momentum, Adam and AdamW validation curves.
- The best learning rate in the sweep, marked on the dashboard.
- `outputs/lab_6_4/dashboard.png` (four panels), `activations.png` and
  `results.csv` with every epoch of every curve.

On the tiny smoke set the numbers are noisy by design. The shape of the curves
and the relative behaviour are the lesson; absolute accuracy is not.

## Things to notice

1. Sigmoid saturates, so gradients shrink in deep stacks.
2. Label smoothing changes the target from a hard 1.0 to `1 - smoothing`, which
   can reduce overconfidence.
3. The best learning rate is usually one or two orders of magnitude around
   `1e-3` for Adam and around `1e-2` for SGD with momentum.
4. A log-scale sweep is the only practical way to cover `1e-5` to `1e-1`.

## Exercises

1. **Easy:** add `GELU` to `ActivationMLP` and to the activation experiment.
2. **Medium:** run only the optimiser section with `lr=1e-2` for Adam. Compare
   with the default `1e-3`; does Adam still look safe?
3. **Harder:** add a `--seeds 3` option and report mean ± standard deviation per
   activation instead of one run.
