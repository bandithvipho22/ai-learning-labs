"""STUDENT TEMPLATE — dataset tests.

These tests are skipped until you implement src/data.py. Remove the module-level
skip when your implementation is ready, then make each test real.

TODO list:
1. Build a synthetic ImageFolder in ``tmp_path``.
2. Check that train, val and test exist and have the expected counts.
3. Check that transforms return a float tensor with shape ``(3, H, W)``.
4. Check that loaders are seeded and that a training batch has the right shape.
5. Check that the synthetic path never calls a downloader.
"""

from __future__ import annotations

import pytest

pytest.skip("TODO: implement src/data.py, then remove this skip", allow_module_level=True)


def test_synthetic_dataset_has_three_splits() -> None:
    """TODO: build the fixture and assert the split counts."""
    raise NotImplementedError


def test_transforms_return_chw_float_tensor() -> None:
    """TODO: assert shape, dtype and normalisation range."""
    raise NotImplementedError


def test_loaders_are_seeded() -> None:
    """TODO: two loaders with the same seed must produce the same first batch."""
    raise NotImplementedError
