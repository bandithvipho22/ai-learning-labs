"""STUDENT TEMPLATE — model tests.

These tests are skipped until you implement src/models.py. Remove the module-level
skip when your implementation is ready.

TODO list:
1. Assert the logits shape from a tiny batch.
2. Assert the parameter count is below your budget.
3. Assert an unknown model name raises ``ValueError``.
4. Save and reload a checkpoint; the outputs must match.
5. Run one short epoch on synthetic tensors and assert the loss falls.
"""

from __future__ import annotations

import pytest

pytest.skip("TODO: implement src/models.py, then remove this skip", allow_module_level=True)


def test_tiny_cnn_output_shape() -> None:
    """TODO: forward a ``(2, 3, 32, 32)`` batch and assert ``(2, C)``."""
    raise NotImplementedError


def test_checkpoint_round_trip() -> None:
    """TODO: save, load and compare outputs."""
    raise NotImplementedError


def test_train_one_epoch_reduces_loss() -> None:
    """TODO: train a few steps on synthetic data and compare losses."""
    raise NotImplementedError
