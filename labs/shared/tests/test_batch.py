"""Tests for batch-size back-off and accumulation."""

import pytest
from labkit.batch import (
    auto_batch_size,
    gradient_accumulation_steps,
    is_out_of_memory_error,
    scale_loss,
)


def test_is_out_of_memory_error():
    assert is_out_of_memory_error(RuntimeError("CUDA out of memory. Tried to allocate"))
    assert not is_out_of_memory_error(RuntimeError("shape mismatch"))
    assert not is_out_of_memory_error(ValueError("out of memory"))


def test_auto_batch_size_keeps_first_success():
    batch, result = auto_batch_size(lambda size: size * 2, start=32)
    assert batch == 32
    assert result == 64


def test_auto_batch_size_backs_off_on_oom():
    calls = []

    def try_batch(size: int) -> str:
        calls.append(size)
        if size > 8:
            raise RuntimeError("CUDA out of memory")
        return f"ok-{size}"

    batch, result = auto_batch_size(try_batch, start=32, min_batch=1)
    assert batch == 8
    assert result == "ok-8"
    assert calls == [32, 16, 8]


def test_auto_batch_size_does_not_hide_other_errors():
    def broken(size: int) -> None:
        raise RuntimeError("shape mismatch")

    with pytest.raises(RuntimeError, match="shape mismatch"):
        auto_batch_size(broken)


def test_auto_batch_size_returns_none_when_all_fail():
    def always_oom(size: int) -> None:
        raise RuntimeError("CUDA out of memory")

    batch, result = auto_batch_size(always_oom, start=4, min_batch=2)
    assert batch == 2
    assert result is None


def test_accumulation_steps_rounds_up():
    assert gradient_accumulation_steps(32, 32) == 1
    assert gradient_accumulation_steps(32, 16) == 2
    assert gradient_accumulation_steps(32, 10) == 4
    assert gradient_accumulation_steps(8, 64) == 1


def test_accumulation_rejects_zero():
    with pytest.raises(ValueError):
        gradient_accumulation_steps(0, 8)


def test_scale_loss():
    assert scale_loss(4.0, 2) == 2.0
    with pytest.raises(ValueError):
        scale_loss(1.0, 0)
