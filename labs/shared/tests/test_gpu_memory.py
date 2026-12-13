"""Tests for memory helpers (CPU-only environments)."""

import pytest
from labkit import gpu_memory


def test_peak_memory_is_none_without_cuda():
    if gpu_memory._torch().cuda.is_available():
        pytest.skip("CUDA present; this test targets the CPU path")
    assert gpu_memory.peak_memory_gb() is None


def test_log_gpu_memory_is_safe():
    gpu_memory.log_gpu_memory("test")


def test_simulate_limit_rejects_bad_value():
    with pytest.raises(ValueError):
        gpu_memory.simulate_memory_limit(0)


def test_memory_summary_shape():
    summary = gpu_memory.memory_summary()
    assert set(summary) == {"device", "peak_gb", "total_gb", "name"}
