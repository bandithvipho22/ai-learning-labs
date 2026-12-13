# Lab 6.3 — Forward propagation and backpropagation

**Purpose.** Verify a forward pass by hand, see `dloss/dw = -24` from autograd,
check manual chain-rule gradients against autograd and a numerical estimate,
plot gradient descent for three learning rates, and reproduce the `zero_grad`
bug.

**Handbook.** Module 6, Lesson 6.3 — *Forward propagation and backpropagation*.

## Run

```bash
uv run python labs/lab_6_3_forward_backprop/forward_backprop.py
```

No download and no GPU. The whole script takes a few seconds.

## What you should see

- Hand-written forward values `pre = [0.0, 1.75]`, output `-0.875`, all matched
  by PyTorch.
- The handbook example: prediction 6.0, loss 16.0, gradient **-24.0**, and one
  step to `w = 2.24`.
- A two-layer manual gradient with maximum difference below `1e-6` from
  autograd and below `1e-5` from a central-difference estimate.
- Three loss curves: `lr=0.01` converges, `lr=0.1` converges faster, `lr=0.5`
  diverges. Saved to `outputs/lab_6_3/gradient_descent.png`.
- Gradient values `-24, -48, -72` when `zero_grad` is missing, versus `-24`
  every time with it.
- `outputs/lab_6_3/forward_check.txt`.

## Things to notice

1. A negative gradient means loss increases when the weight increases, so we
   subtract the gradient.
2. Backpropagation is the chain rule applied from the loss backwards.
3. Too large a learning rate turns a smooth valley into an explosion.

## Exercises

1. **Easy:** change the starting weight from 2.0 to -2.0. Predict the first
   gradient before running.
2. **Medium:** add `lr=0.111` and `lr=0.112` to the plot. The quadratic has
   curvature 18, so the stability boundary is `2/18`. Explain the difference.
3. **Harder:** implement the same two-layer gradient with NumPy only, including
   the ReLU mask, and assert equality with PyTorch.
