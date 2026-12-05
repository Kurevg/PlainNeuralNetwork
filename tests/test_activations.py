"""Tests for the activation functions and their derivatives."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pytest

from plainnn.core.activations import (
    HIDDEN_ACTIVATIONS,
    OUTPUT_ACTIVATIONS,
    relu,
    relu_prime,
    sigmoid,
    sigmoid_prime,
    softmax,
    tanh,
    tanh_prime,
)


def test_sigmoid_known_values() -> None:
    """The sigmoid matches its values at well known points."""
    a = np.array([0.0, 1.0, -1.0])
    expected = np.array([0.5, 1.0 / (1.0 + np.exp(-1.0)), 1.0 / (1.0 + np.exp(1.0))])
    assert np.allclose(sigmoid(a), expected)


def test_tanh_known_values() -> None:
    """The hyperbolic tangent matches its values at well known points."""
    a = np.array([0.0, 1.0, -2.0])
    expected = np.array([0.0, np.tanh(1.0), np.tanh(-2.0)])
    assert np.allclose(tanh(a), expected)


def test_relu_known_values() -> None:
    """ReLU keeps positive values and clamps negative ones to zero."""
    a = np.array([-2.0, 0.0, 3.5])
    assert np.allclose(relu(a), np.array([0.0, 0.0, 3.5]))


def test_relu_prime_known_values() -> None:
    """The ReLU derivative is one for positive and zero for non-positive inputs."""
    a = np.array([-2.0, 0.0, 3.5])
    assert np.allclose(relu_prime(a), np.array([0.0, 0.0, 1.0]))


def test_shapes_are_preserved() -> None:
    """Every activation keeps the shape of its input."""
    a = np.zeros((3, 5))
    for function in (sigmoid, tanh, relu, softmax):
        assert function(a).shape == a.shape
    for derivative in (sigmoid_prime, tanh_prime, relu_prime):
        assert derivative(a).shape == a.shape


def test_sigmoid_is_stable_for_large_inputs() -> None:
    """The sigmoid does not overflow for large absolute pre-activations."""
    a = np.array([-1000.0, 1000.0, 0.0])
    with np.errstate(all="raise"):
        result = sigmoid(a)
    assert np.isfinite(result).all()
    assert result[0] == pytest.approx(0.0, abs=1e-12)
    assert result[1] == pytest.approx(1.0)
    assert result[2] == pytest.approx(0.5)


def test_sigmoid_prime_is_stable_for_large_inputs() -> None:
    """The sigmoid derivative does not overflow for large absolute pre-activations."""
    a = np.array([-1000.0, 1000.0, 0.0])
    with np.errstate(all="raise"):
        result = sigmoid_prime(a)
    assert np.isfinite(result).all()
    assert result[2] == pytest.approx(0.25)


def test_tanh_is_stable_for_large_inputs() -> None:
    """The hyperbolic tangent does not overflow for large absolute pre-activations."""
    a = np.array([-1000.0, 1000.0])
    with np.errstate(all="raise"):
        result = tanh(a)
    assert np.isfinite(result).all()


def test_softmax_columns_sum_to_one() -> None:
    """Softmax normalizes over axis 0, so every column sums to one."""
    a = np.array([[1.0, -2.0, 0.5], [3.0, 0.0, -1.0], [0.2, 0.7, 2.0]])
    result = softmax(a)
    assert np.allclose(result.sum(axis=0), np.ones(3))
    assert (result > 0).all()


def test_softmax_is_shift_invariant() -> None:
    """Adding the same value to every class of a sample does not change the probabilities."""
    a = np.array([[1.0, -2.0, 0.5], [3.0, 0.0, -1.0]])
    shifted = a + np.array([[10.0, -7.0, 4.0]])
    assert np.allclose(softmax(a), softmax(shifted))


def test_softmax_is_stable_for_large_inputs() -> None:
    """Softmax does not overflow for large absolute pre-activations."""
    a = np.array([[1000.0], [-1000.0]])
    with np.errstate(all="raise"):
        result = softmax(a)
    assert np.isfinite(result).all()
    assert np.allclose(result.sum(axis=0), np.ones(1))


def _finite_difference_derivative(
    function: Callable[[np.ndarray], np.ndarray],
    a: np.ndarray,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """Approximate the derivative of ``function`` at ``a`` with central differences."""
    gradient = np.zeros_like(a, dtype=float)
    for index in np.ndindex(a.shape):
        plus = a.copy()
        minus = a.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        gradient[index] = (function(plus)[index] - function(minus)[index]) / (2.0 * epsilon)
    return gradient


@pytest.mark.parametrize("name", sorted(HIDDEN_ACTIVATIONS))
def test_hidden_activation_derivatives_match_finite_differences(name: str) -> None:
    """The stored derivatives match numerical derivatives of their functions."""
    function, derivative = HIDDEN_ACTIVATIONS[name]
    a = np.array([[-1.3, 0.4], [2.2, -0.7]])
    expected = _finite_difference_derivative(function, a)
    assert np.allclose(derivative(a), expected, atol=1e-6)


def test_registries_contain_the_documented_names() -> None:
    """The registries list the hidden and output activation names of the specification."""
    assert set(HIDDEN_ACTIVATIONS) == {"sigmoid", "tanh", "relu"}
    assert tuple(OUTPUT_ACTIVATIONS) == ("sigmoid", "softmax")
