"""Lab 6.3: forward values, backpropagation and the zero_grad bug.

Everything in this lab is small enough to check with a pocket calculator. The
script verifies hand-computed forward values, checks manual gradients against
PyTorch and a numerical estimate, plots gradient descent for three learning
rates, and shows what happens when ``zero_grad`` is forgotten.

Run::

    python labs/lab_6_3_forward_backprop/forward_backprop.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

MODULE_ROOT = Path(__file__).resolve().parents[2]
if str(MODULE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT / "src"))

from cnnlab import viz  # noqa: E402


def hand_forward_check() -> dict[str, float]:
    """Verify a hand-computed two-input network forward pass.

    The hidden pre-activations are ``0.0`` and ``1.75``. ReLU leaves them
    unchanged, and the output is ``1.0*0.0 + (-0.5)*1.75 = -0.875``.

    Returns:
        Dictionary of hand-computed and PyTorch values.
    """
    x = torch.tensor([1.0, 2.0])
    w1 = torch.tensor([[0.5, -0.25], [0.75, 0.5]])
    w2 = torch.tensor([1.0, -0.5])
    pre = w1 @ x
    hidden = torch.relu(pre)
    output = float((w2 @ hidden).item())
    hand = [-0.875, 0.0, 1.75]
    assert np.allclose([output, float(pre[0]), float(pre[1])], hand)
    print("\n== Hand-computed forward pass ==")
    print(f"  pre-activations : {pre.tolist()}  (hand: [0.0, 1.75])")
    print(f"  after ReLU      : {hidden.tolist()} (hand: [0.0, 1.75])")
    print(f"  output          : {output:.3f} (hand: -0.875)  VERIFIED")
    return {"output": output, "pre_1": float(pre[0]), "pre_2": float(pre[1])}


def autograd_example() -> float:
    """Run the handbook example and assert dloss/dw = -24."""
    print("\n== Autograd: w=2, x=3, y=10 ==")
    w = torch.tensor(2.0, requires_grad=True)
    x = torch.tensor(3.0)
    y = torch.tensor(10.0)
    prediction = w * x
    loss = (prediction - y) ** 2
    loss.backward()
    gradient = float(w.grad.item())
    manual = 2 * (2.0 * 3.0 - 10.0) * 3.0
    print(f"  prediction {prediction.item():.1f}, loss {loss.item():.1f}")
    print(f"  autograd dloss/dw = {gradient:.1f}; hand 2*(wx-y)*x = {manual:.1f}")
    assert gradient == -24.0
    with torch.no_grad():
        w -= 0.01 * w.grad
    print(f"  after one step w = {w.item():.2f}; prediction gets closer to 10")
    return gradient


def manual_two_layer_gradient() -> float:
    """Compare a manual chain-rule gradient with autograd and finite differences.

    Returns:
        Maximum absolute difference between the manual and autograd gradients.
    """
    x = torch.tensor([1.0, 2.0])
    y = torch.tensor(1.0)
    w1_values = torch.tensor([[0.5, -0.2], [0.75, 0.5]], requires_grad=True)
    w2_values = torch.tensor([1.0, -0.5], requires_grad=True)
    pre = w1_values @ x
    hidden = torch.relu(pre)
    output = w2_values @ hidden
    loss = (output - y) ** 2
    loss.backward()

    with torch.no_grad():
        # Forward values and local slopes.
        pre_np = np.array([0.1, 1.75])
        hidden_np = np.maximum(pre_np, 0.0)
        output_np = float(np.dot(np.array([1.0, -0.5]), hidden_np))
        d_output = 2 * (output_np - 1.0)
        d_hidden = d_output * np.array([1.0, -0.5])
        d_pre = d_hidden * (pre_np > 0)
        manual_w1 = np.outer(d_pre, np.array([1.0, 2.0]))
        manual_w2 = d_output * hidden_np
        diff_w1 = float(np.max(np.abs(manual_w1 - w1_values.grad.numpy())))
        diff_w2 = float(np.max(np.abs(manual_w2 - w2_values.grad.numpy())))

        # Numerical central difference on each weight.
        def loss_for(w1: np.ndarray, w2: np.ndarray) -> float:
            h = np.maximum(w1 @ np.array([1.0, 2.0]), 0.0)
            return float((np.dot(w2, h) - 1.0) ** 2)

        base_w1 = w1_values.detach().numpy().astype(np.float64)
        base_w2 = w2_values.detach().numpy().astype(np.float64)
        epsilon = 1e-6
        numeric = []
        for row in range(2):
            for column in range(2):
                plus = base_w1.copy()
                minus = base_w1.copy()
                plus[row, column] += epsilon
                minus[row, column] -= epsilon
                numeric.append((loss_for(plus, base_w2) - loss_for(minus, base_w2)) / (2 * epsilon))
        for column in range(2):
            plus = base_w2.copy()
            minus = base_w2.copy()
            plus[column] += epsilon
            minus[column] -= epsilon
            numeric.append((loss_for(base_w1, plus) - loss_for(base_w1, minus)) / (2 * epsilon))
        manual_flat = np.concatenate([manual_w1.ravel(), manual_w2.ravel()])
        numeric_diff = float(np.max(np.abs(manual_flat - np.array(numeric))))

    print("\n== Manual gradients versus autograd ==")
    print(f"  manual dW1 =\n{manual_w1}")
    print(f"  autograd dW1 =\n{w1_values.grad.numpy()}")
    print(f"  manual dW2 = {manual_w2}, autograd = {w2_values.grad.numpy()}")
    print(f"  max |manual - autograd| = {max(diff_w1, diff_w2):.2e}")
    print(f"  max |manual - numerical| = {numeric_diff:.2e}")
    assert max(diff_w1, diff_w2) < 1e-6
    assert numeric_diff < 1e-5
    return max(diff_w1, diff_w2)


def gradient_descent(
    learning_rates: tuple[float, ...] = (0.01, 0.1, 0.5), steps: int = 20
) -> dict[float, list[float]]:
    """Minimise ``(3w - 10)^2`` for three learning rates.

    Args:
        learning_rates: Step sizes to compare.
        steps: Number of updates.

    Returns:
        Mapping learning rate to loss after every step.
    """
    histories: dict[float, list[float]] = {}
    for learning_rate in learning_rates:
        w = 2.0
        losses: list[float] = []
        for _ in range(steps):
            gradient = 2 * (3 * w - 10) * 3
            w = w - learning_rate * gradient
            loss = (3 * w - 10) ** 2
            losses.append(loss)
        histories[learning_rate] = losses
        print(
            f"  lr={learning_rate:<5} final w={w:9.4f} final loss={losses[-1]:.3e}"
            + ("  DIVERGED" if w > 100 or w < -100 else "")
        )
    return histories


def zero_grad_bug() -> None:
    """Show gradient accumulation with and without ``zero_grad``.

    The weight is not updated, so every backward pass adds the same gradient.
    Without ``zero_grad`` the value doubles and triples.
    """
    print("\n== The zero_grad bug ==")
    x, y = torch.tensor(3.0), torch.tensor(10.0)
    w = torch.tensor(2.0, requires_grad=True)
    for step in range(3):
        loss = (w * x - y) ** 2
        loss.backward()
        print(f"  no zero_grad, backward {step + 1}: w.grad = {w.grad.item():.1f}")
    w.grad = None
    for step in range(3):
        loss = (w * x - y) ** 2
        w.grad = None  # the fix, equivalent to optimizer.zero_grad()
        loss.backward()
        print(f"  with zero_grad, backward {step + 1}: w.grad = {w.grad.item():.1f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Forward and backward propagation lab")
    parser.add_argument("--steps", type=int, default=20, help="gradient-descent steps")
    parser.add_argument(
        "--output-dir",
        default=str(MODULE_ROOT / "outputs" / "lab_6_3"),
        help="figure folder",
    )
    args = parser.parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    forward = hand_forward_check()
    autograd_example()
    manual_two_layer_gradient()
    print("\n== Gradient descent with three learning rates ==")
    histories = gradient_descent(steps=args.steps)
    figure = viz.plot_gradient_descent(
        histories, target=10 / 3, path=output_dir / "gradient_descent.png"
    )
    print(f"  figure: {figure}")
    zero_grad_bug()

    check_path = output_dir / "forward_check.txt"
    check_path.write_text(
        "hand_computed_forward\n"
        f"pre_1={forward['pre_1']}\npre_2={forward['pre_2']}\noutput={forward['output']}\n",
        encoding="utf-8",
    )
    print(f"  handwritten check: {check_path}")
    print(
        "\nBackprop assigns blame; the optimiser moves the weights. zero_grad stops blame piling up."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
