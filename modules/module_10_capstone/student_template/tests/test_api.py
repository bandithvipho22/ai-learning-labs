"""STUDENT TEMPLATE — API tests.

These tests are skipped until you implement app/main.py. Remove the module-level
skip when your implementation is ready.

TODO list:
1. Build a tiny checkpoint and ``model_meta.json`` in ``tmp_path``.
2. Check ``/health``.
3. Check a valid PNG returns two probabilities that sum to one.
4. Check 415 for text, 400 for a corrupt image, 422 for no file.
5. Check that the model is loaded once, not per request.
"""

from __future__ import annotations

import pytest

pytest.skip("TODO: implement app/main.py, then remove this skip", allow_module_level=True)


def test_health_reports_loaded_model() -> None:
    """TODO: assert status and class list."""
    raise NotImplementedError


def test_predict_valid_image() -> None:
    """TODO: assert label, confidence and probability sum."""
    raise NotImplementedError


def test_predict_rejects_bad_input() -> None:
    """TODO: assert 415 for text and 400 for a corrupt image."""
    raise NotImplementedError
