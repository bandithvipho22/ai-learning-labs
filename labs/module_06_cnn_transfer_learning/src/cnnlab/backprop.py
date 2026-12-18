"""Reusable forward/backprop calculator checks & gradient-descent tracers for Lab 6.3."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from labkit.plotting import PALETTE, save_figure, set_style


def hand_forward_check() -> dict[str, float]:
    """Verify the handbook 2-input network forward pass against pocket-calculator values."""
    x = torch.tensor([1.0, 2.0])
    w1 = torch.tensor([[0.5, -0.25], [0.75, 0.5]])
    w2 = torch.tensor([1.0, -0.5])
    pre = w1 @ x
    hidden = torch.relu(pre)
    output = float((w2 @ hidden).item())
    assert np.allclose([output, float(pre[0]), float(pre[1])], [-0.875, 0.0, 1.75])
    return {"output": output, "pre_1": float(pre[0]), "pre_2": float(pre[1])}


def autograd_vs_finite_diff(
    w_val: float = 2.0,
    x_val: float = 3.0,
    y_val: float = 10.0,
    eps: float = 1e-4,
) -> dict[str, float]:
    """Compare analytic ``2*(wx-y)*x``, PyTorch autograd and central finite differences."""
    w = torch.tensor(w_val, requires_grad=True)
    x = torch.tensor(x_val)
    y = torch.tensor(y_val)
    loss = (w * x - y) ** 2
    loss.backward()
    assert w.grad is not None
    autograd_grad = float(w.grad.item())
    analytic = 2.0 * (w_val * x_val - y_val) * x_val
    num_grad = (((w_val + eps) * x_val - y_val) ** 2 - ((w_val - eps) * x_val - y_val) ** 2) / (
        2.0 * eps
    )
    return {"analytic": analytic, "autograd": autograd_grad, "finite_diff": float(num_grad)}


def trace_gradient_descent(
    learning_rates: tuple[float, ...] = (0.01, 0.05, 0.115),
    steps: int = 25,
    w_init: float = 0.0,
    x_val: float = 3.0,
    y_val: float = 10.0,
) -> dict[float, list[float]]:
    """Run scalar gradient descent for each learning rate and return per-step loss trajectories."""
    x_s, y_s = torch.tensor(x_val), torch.tensor(y_val)
    histories: dict[float, list[float]] = {}
    for lr in learning_rates:
        w_cur = torch.tensor(float(w_init), requires_grad=True)
        losses: list[float] = []
        for _ in range(steps):
            loss_step = (w_cur * x_s - y_s) ** 2
            losses.append(float(loss_step.detach().item()))
            loss_step.backward()
            assert w_cur.grad is not None
            with torch.no_grad():
                w_cur -= lr * w_cur.grad
            w_cur.grad.zero_()
        losses.append(float(((w_cur * x_s - y_s) ** 2).detach().item()))
        histories[lr] = losses
    return histories


def zero_grad_comparison(
    steps: int = 18,
    lr: float = 0.03,
    x_val: float = 3.0,
    y_val: float = 10.0,
) -> tuple[list[float], list[float]]:
    """Return ``(with_zero_grad, without_zero_grad)`` weight trajectories."""
    x_s, y_s = torch.tensor(x_val), torch.tensor(y_val)

    def run(clear_grads: bool) -> list[float]:
        w_t = torch.tensor(0.0, requires_grad=True)
        vals = [0.0]
        for _ in range(steps):
            if clear_grads and w_t.grad is not None:
                w_t.grad.zero_()
            ((w_t * x_s - y_s) ** 2).backward()
            assert w_t.grad is not None
            with torch.no_grad():
                w_t -= lr * w_t.grad
            vals.append(float(w_t.item()))
        return vals

    return run(True), run(False)


def plot_zero_grad_bug(
    clean_trace: list[float],
    buggy_trace: list[float],
    target_w: float,
    path: str | Path,
) -> Path:
    """Save a chart showing convergence vs oscillation when ``zero_grad()`` is forgotten."""
    set_style()
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    ax.plot(clean_trace, marker="o", color=PALETTE[0], label="With zero_grad() (converges)")
    ax.plot(buggy_trace, marker="s", color=PALETTE[1], label="Missing zero_grad() (oscillates!)")
    ax.axhline(target_w, linestyle="--", color="0.4", label=f"True optimum w*={target_w:.2f}")
    ax.set_xlabel("Step")
    ax.set_ylabel("Weight w")
    ax.set_title("Effect of forgetting optimizer.zero_grad()")
    ax.legend()
    return save_figure(fig, path)
