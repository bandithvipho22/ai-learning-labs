"""Tests for labkit.precision: safe, hardware-checked AMP selection."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from labkit.precision import resolve_precision  # noqa: E402


def test_cpu_always_resolves_to_fp32() -> None:
    for requested in ("auto", "fp32", "fp16", "bf16", None):
        precision = resolve_precision(requested, "cpu")
        assert precision.name == "fp32"
        assert not precision.enabled
        assert not precision.use_scaler


def test_unknown_precision_raises() -> None:
    with pytest.raises(ValueError):
        resolve_precision("fp8", "cpu")


def test_fp32_autocast_is_a_noop() -> None:
    precision = resolve_precision("fp32", "cpu")
    with precision.autocast():
        out = torch.ones(2, 2) @ torch.ones(2, 2)
    assert out.dtype == torch.float32
    assert not precision.grad_scaler().is_enabled()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_auto_matches_hardware_support() -> None:
    precision = resolve_precision("auto", "cuda")
    expected = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    assert precision.name == expected
    assert precision.use_scaler == (expected == "fp16")
    with precision.autocast():
        out = torch.ones(4, 4, device="cuda") @ torch.ones(4, 4, device="cuda")
    assert out.dtype == precision.dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_fp16_uses_scaler() -> None:
    precision = resolve_precision("fp16", "cuda")
    assert precision.use_scaler
    assert precision.grad_scaler().is_enabled()
