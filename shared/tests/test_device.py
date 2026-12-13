"""Tests for device selection."""

from labkit.device import describe_hardware, format_hardware, get_device


def test_get_device_returns_something_usable():
    device = get_device()
    assert str(device) in {"cpu", "cuda", "cuda:0", "mps"}


def test_get_device_respects_cpu():
    assert str(get_device("cpu")) == "cpu"


def test_describe_hardware_has_required_keys():
    info = describe_hardware()
    for key in ("python", "platform", "torch", "cuda_available", "device"):
        assert key in info
    assert isinstance(info["cuda_available"], bool)


def test_format_hardware_is_readable():
    text = format_hardware(
        {
            "python": "3.11",
            "platform": "test",
            "torch": "2.3",
            "device": "cpu",
            "cuda_available": False,
            "gpu_name": None,
            "gpu_total_memory_gb": None,
            "mps_available": False,
        }
    )
    assert "Device" in text
    assert "PyTorch" in text
