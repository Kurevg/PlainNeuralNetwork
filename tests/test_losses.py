"""Tests for the losses and the output deltas."""

from __future__ import annotations

import numpy as np
import pytest

from plainnn.core.activations import sigmoid, softmax
from plainnn.core.losses import (
    LOSS_FOR_OUTPUT,
    compute_loss,
    cross_entropy,
    mse,
    output_delta,
)


def test_mse_known_example() -> None:
    """The mean squared error matches a hand computed example."""
    y_hat = np.array([[0.8, 0.4], [0.2, 0.6]])
    y = np.array([[1.0, 0.0], [0.0, 1.0]])
    # column 1: 1/2 * (0.04 + 0.04) = 0.04, column 2: 1/2 * (0.16 + 0.16) = 0.16
    assert mse(y_hat, y) == pytest.approx((0.04 + 0.16) / 2.0)


def test_mse_of_perfect_prediction_is_zero() -> None:
    """A perfect prediction gives a zero loss."""
    y = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert mse(y.copy(), y) == pytest.approx(0.0)


def test_cross_entropy_known_example() -> None:
    """The cross-entropy matches a hand computed example."""
    y_hat = np.array([[0.8, 0.4], [0.2, 0.6]])
    y = np.array([[1.0, 0.0], [0.0, 1.0]])
    expected = (-np.log(0.8) - np.log(0.6)) / 2.0
    assert cross_entropy(y_hat, y) == pytest.approx(expected)


def test_cross_entropy_with_zero_predictions_is_finite() -> None:
    """Zero probabilities are clipped away from zero, so the loss stays finite."""
    y_hat = np.zeros((2, 2))
    y = np.array([[1.0, 1.0], [0.0, 0.0]])
    value = cross_entropy(y_hat, y)
    assert np.isfinite(value)
    assert not np.isnan(value)


def test_compute_loss_selects_the_right_loss() -> None:
    """Each output activation is paired with its loss."""
    y_hat = np.array([[0.8, 0.4], [0.2, 0.6]])
    y = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert compute_loss("sigmoid", y_hat, y) == pytest.approx(mse(y_hat, y))
    assert compute_loss("softmax", y_hat, y) == pytest.approx(cross_entropy(y_hat, y))


def test_compute_loss_rejects_unknown_activation() -> None:
    """An unknown output activation raises a ValueError."""
    y = np.array([[1.0], [0.0]])
    with pytest.raises(ValueError):
        compute_loss("relu", y, y)


def test_output_delta_rejects_unknown_activation() -> None:
    """An unknown output activation raises a ValueError."""
    y = np.array([[1.0], [0.0]])
    with pytest.raises(ValueError):
        output_delta("relu", y, y, y)


def test_loss_for_output_mapping() -> None:
    """The fixed pairs of DOCS.md 1.3 are stored in the mapping."""
    assert LOSS_FOR_OUTPUT == {"sigmoid": "mse", "softmax": "cross_entropy"}


def _finite_difference_loss_gradient(
    output_activation: str,
    a_last: np.ndarray,
    y_hat: np.ndarray,
    y: np.ndarray,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """Approximate dJ/da_last of the loss with central differences."""
    gradient = np.zeros_like(a_last, dtype=float)

    def loss_at(a: np.ndarray) -> float:
        """Check that loss at."""
        if output_activation == "sigmoid":
            return compute_loss(output_activation, sigmoid(a), y)
        return compute_loss(output_activation, softmax(a), y)

    for index in np.ndindex(a_last.shape):
        plus = a_last.copy()
        minus = a_last.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        gradient[index] = (loss_at(plus) - loss_at(minus)) / (2.0 * epsilon)
    return gradient


def test_sigmoid_output_delta_matches_finite_differences() -> None:
    """The sigmoid/MSE delta matches the numerical derivative of the loss.

    The delta of DOCS.md 9.3 is not averaged over the samples; the factor 1/m
    enters the gradients of DOCS.md 9.5. The comparison therefore multiplies
    the numerical gradient by the number of samples.
    """
    a_last = np.array([[0.4, -0.8], [1.1, 0.2]])
    y = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_hat = sigmoid(a_last)
    delta = output_delta("sigmoid", a_last, y_hat, y)
    gradient = _finite_difference_loss_gradient("sigmoid", a_last, y_hat, y)
    assert np.allclose(delta, gradient * y.shape[1], atol=1e-6)


def test_softmax_output_delta_matches_finite_differences() -> None:
    """The softmax/cross-entropy delta matches the numerical derivative of the loss."""
    a_last = np.array([[0.4, -0.8], [1.1, 0.2]])
    y = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_hat = softmax(a_last)
    delta = output_delta("softmax", a_last, y_hat, y)
    gradient = _finite_difference_loss_gradient("softmax", a_last, y_hat, y)
    assert np.allclose(delta, gradient * y.shape[1], atol=1e-6)
    assert np.allclose(delta, y_hat - y)
