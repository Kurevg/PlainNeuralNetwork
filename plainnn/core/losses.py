"""Losses, output deltas and the fixed activation/loss pairs (see DOCS.md 9.1, 9.3).

Target matrices have the shape (classes, m): one column per sample. The loss
is averaged over the ``m`` samples.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from plainnn.core.activations import sigmoid_prime

__all__ = [
    "mse",
    "cross_entropy",
    "output_delta",
    "LOSS_FOR_OUTPUT",
    "compute_loss",
]

# Smallest normal double; used to keep logarithm arguments away from zero.
_LOG_EPS = float(np.finfo(float).tiny)


def _sample_count(y: np.ndarray) -> int:
    """Return the number of samples stored in the columns of ``y``."""
    return y.shape[1] if y.ndim > 1 else 1


def mse(y_hat: np.ndarray, y: np.ndarray) -> float:
    """Return the mean squared error between predictions ``y_hat`` and targets ``y``."""
    y_hat = np.asarray(y_hat, dtype=float)
    y = np.asarray(y, dtype=float)
    if y_hat.shape != y.shape:
        raise ValueError("y_hat and y must have the same shape")
    m = _sample_count(y)
    return float(0.5 * np.sum((y - y_hat) ** 2) / m)


def cross_entropy(y_hat: np.ndarray, y: np.ndarray) -> float:
    """Return the mean cross-entropy between predictions ``y_hat`` and targets ``y``."""
    y_hat = np.asarray(y_hat, dtype=float)
    y = np.asarray(y, dtype=float)
    if y_hat.shape != y.shape:
        raise ValueError("y_hat and y must have the same shape")
    clipped = np.clip(y_hat, _LOG_EPS, 1.0)
    m = _sample_count(y)
    return float(-np.sum(y * np.log(clipped)) / m)


def output_delta(
    output_activation: str,
    a_last: np.ndarray,
    y_hat: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Return the output-layer delta of DOCS.md 9.3 for the fixed activation/loss pairs."""
    y_hat = np.asarray(y_hat, dtype=float)
    y = np.asarray(y, dtype=float)
    if output_activation == "sigmoid":
        return (y_hat - y) * sigmoid_prime(np.asarray(a_last, dtype=float))
    if output_activation == "softmax":
        return y_hat - y
    raise ValueError("unknown output activation: {!r}".format(output_activation))


LOSS_FOR_OUTPUT: Dict[str, str] = {
    "sigmoid": "mse",
    "softmax": "cross_entropy",
}


def compute_loss(output_activation: str, y_hat: np.ndarray, y: np.ndarray) -> float:
    """Return the loss that belongs to ``output_activation``."""
    if output_activation not in LOSS_FOR_OUTPUT:
        raise ValueError("unknown output activation: {!r}".format(output_activation))
    loss_name = LOSS_FOR_OUTPUT[output_activation]
    if loss_name == "mse":
        return mse(y_hat, y)
    return cross_entropy(y_hat, y)
