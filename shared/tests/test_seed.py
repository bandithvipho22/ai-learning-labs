"""Tests for reproducible seeding."""

import random

import numpy as np
from labkit.seed import make_generator, seed_worker, set_seed


def test_set_seed_makes_python_repeatable():
    set_seed(7)
    first = [random.random() for _ in range(3)]
    set_seed(7)
    second = [random.random() for _ in range(3)]
    assert first == second


def test_set_seed_makes_numpy_repeatable():
    set_seed(11)
    first = np.random.rand(3)
    set_seed(11)
    second = np.random.rand(3)
    assert np.allclose(first, second)


def test_set_seed_rejects_negative():
    try:
        set_seed(-1)
    except ValueError as exc:
        assert "non-negative" in str(exc)
    else:
        raise AssertionError("negative seeds must be rejected")


def test_generator_is_repeatable():
    a = make_generator(5)
    b = make_generator(5)
    assert a.initial_seed() == b.initial_seed() == 5


def test_seed_worker_runs():
    seed_worker(0)
