"""Tests for the weight initializers (see DOCS.md 9.7)."""

from __future__ import annotations

import numpy as np
import pytest

from plainnn.core.initializers import (
    he_normal,
    init_weights,
    resolve_init,
    xavier_uniform,
    zero_bias,
)

FAN_IN = 64
FAN_OUT = 32


def test_xavier_shape() -> None:
    """Check that xavier shape."""
    w = xavier_uniform(FAN_IN, FAN_OUT, np.random.default_rng(0))
    assert w.shape == (FAN_OUT, FAN_IN)


def test_he_shape() -> None:
    """Check that he shape."""
    w = he_normal(FAN_IN, FAN_OUT, np.random.default_rng(0))
    assert w.shape == (FAN_OUT, FAN_IN)


def test_xavier_values_inside_limits() -> None:
    """Check that xavier values inside limits."""
    fan_in, fan_out = 128, 64
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    w = xavier_uniform(fan_in, fan_out, np.random.default_rng(1))
    assert np.all(w > -limit)
    assert np.all(w < limit)


def test_xavier_is_uniform_like() -> None:
    """Check that xavier is uniform like."""
    fan_in, fan_out = 200, 200
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    w = xavier_uniform(fan_in, fan_out, np.random.default_rng(2))
    assert abs(float(np.mean(w))) < 0.1 * limit
    assert abs(float(np.var(w)) - limit ** 2 / 3.0) < 0.2 * limit ** 2 / 3.0


def test_he_variance() -> None:
    """Check that he variance."""
    fan_in = 400
    w = he_normal(fan_in, fan_in, np.random.default_rng(3))
    assert abs(float(np.var(w)) - 2.0 / fan_in) < 0.2 * (2.0 / fan_in)


def test_he_mean_is_near_zero() -> None:
    """Check that he mean is near zero."""
    w = he_normal(400, 400, np.random.default_rng(4))
    assert abs(float(np.mean(w))) < 0.05


def test_resolve_init_auto() -> None:
    """Check that resolve init auto."""
    assert resolve_init("auto", "relu") == "he"
    assert resolve_init("auto", "tanh") == "xavier"
    assert resolve_init("auto", "sigmoid") == "xavier"


def test_resolve_init_explicit_names() -> None:
    """Check that resolve init explicit names."""
    assert resolve_init("xavier", "relu") == "xavier"
    assert resolve_init("he", "tanh") == "he"


def test_resolve_init_invalid_name() -> None:
    """Check that resolve init invalid name."""
    with pytest.raises(ValueError):
        resolve_init("nonsense", "relu")


def test_init_weights_dispatch() -> None:
    """Check that init weights dispatch."""
    rng = np.random.default_rng(5)
    x = init_weights("xavier", FAN_IN, FAN_OUT, rng)
    rng = np.random.default_rng(5)
    assert np.array_equal(x, xavier_uniform(FAN_IN, FAN_OUT, rng))

    rng = np.random.default_rng(5)
    h = init_weights("he", FAN_IN, FAN_OUT, rng)
    rng = np.random.default_rng(5)
    assert np.array_equal(h, he_normal(FAN_IN, FAN_OUT, rng))


def test_init_weights_invalid_name() -> None:
    """Check that init weights invalid name."""
    with pytest.raises(ValueError):
        init_weights("auto", FAN_IN, FAN_OUT, np.random.default_rng(6))


def test_same_seed_gives_identical_weights() -> None:
    """Check that same seed gives identical weights."""
    a = xavier_uniform(FAN_IN, FAN_OUT, np.random.default_rng(123))
    b = xavier_uniform(FAN_IN, FAN_OUT, np.random.default_rng(123))
    assert np.array_equal(a, b)

    c = he_normal(FAN_IN, FAN_OUT, np.random.default_rng(123))
    d = he_normal(FAN_IN, FAN_OUT, np.random.default_rng(123))
    assert np.array_equal(c, d)


def test_zero_bias() -> None:
    """Check that zero bias."""
    b = zero_bias(7)
    assert b.shape == (7, 1)
    assert np.all(b == 0.0)
