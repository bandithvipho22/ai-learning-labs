"""Count parameters, print per-layer tables, and use torchinfo when available."""

from __future__ import annotations

import logging
from typing import Any

from torch import nn

logger = logging.getLogger(__name__)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Return the number of scalar parameters in a model.

    Args:
        model: Any ``nn.Module``.
        trainable_only: Count only parameters whose ``requires_grad`` is true.

    Returns:
        Total number of parameters.
    """
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad or not trainable_only
    )


def parameter_table(model: nn.Module) -> list[dict[str, Any]]:
    """Build one row per module that owns parameters directly.

    Args:
        model: Model to inspect.

    Returns:
        Rows with ``layer``, ``type``, ``parameters`` and ``trainable`` keys.
    """
    rows: list[dict[str, Any]] = []
    for name, module in model.named_modules():
        if not name:
            continue
        direct = list(module.parameters(recurse=False))
        if not direct:
            continue
        rows.append(
            {
                "layer": name,
                "type": type(module).__name__,
                "parameters": sum(parameter.numel() for parameter in direct),
                "trainable": all(parameter.requires_grad for parameter in direct),
            }
        )

    for name, parameter in model.named_parameters():
        if "." not in name:
            rows.append(
                {
                    "layer": name,
                    "type": "Parameter",
                    "parameters": parameter.numel(),
                    "trainable": parameter.requires_grad,
                }
            )
    return rows


def format_parameter_table(rows: list[dict[str, Any]], title: str = "") -> str:
    """Render parameter rows as a fixed-width text table.

    Args:
        rows: Output of :func:`parameter_table`.
        title: Optional heading printed above the table.

    Returns:
        Multi-line table ending with the total parameter count.
    """
    headers = ("Layer", "Type", "Parameters", "Trainable")
    body = [
        (str(row["layer"]), str(row["type"]), str(row["parameters"]), str(row["trainable"]))
        for row in rows
    ]
    widths = [len(header) for header in headers]
    for line in body:
        widths = [max(width, len(value)) for width, value in zip(widths, line, strict=True)]

    def render(values: tuple[str, ...]) -> str:
        return "  ".join(value.ljust(width) for value, width in zip(values, widths, strict=True))

    lines = []
    if title:
        lines.append(title)
    lines.append(render(headers))
    lines.append("  ".join("-" * width for width in widths))
    lines.extend(render(line) for line in body)
    lines.append(f"Total parameters: {sum(int(row['parameters']) for row in rows):,}")
    return "\n".join(lines)


def model_summary(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (1, 3, 32, 32),
) -> str:
    """Return a torchinfo summary, or a parameter table when it is missing.

    ``torchinfo`` is an optional developer convenience and is deliberately not
    in ``requirements.txt``. The lab always works without it.

    Args:
        model: Model to describe.
        input_size: Example input shape, including the batch dimension.

    Returns:
        Human-readable summary text.
    """
    try:
        from torchinfo import summary
    except ImportError:
        logger.info("torchinfo is not installed; using the built-in parameter table.")
        return format_parameter_table(parameter_table(model), title=type(model).__name__)

    try:
        stats = summary(
            model,
            input_size=input_size,
            col_names=("input_size", "output_size", "num_params", "trainable"),
            verbose=0,
        )
        return str(stats)
    except Exception as exc:  # pragma: no cover - depends on the optional package
        logger.warning("torchinfo failed (%s); using the built-in table.", exc)
        return format_parameter_table(parameter_table(model), title=type(model).__name__)
