"""Activation functions and their derivatives (see DOCS.md 9.6).

Every function accepts an array of any shape and returns an array of the same
shape. Samples are stored as columns, so softmax normalizes over axis 0.
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np

__all__ = [
    "sigmoid",
    "sigmoid_prime",
    "tanh",
    "tanh_prime",
    "relu",
    "relu_prime",
    "softmax",
    "HIDDEN_ACTIVATIONS",
    "OUTPUT_ACTIVATIONS",
]

Activation = Callable[[np.ndarray], np.ndarray]


def sigmoid(a: np.ndarray) -> np.ndarray:
    """Compute the sigmoid of ``a`` in a numerically stable way.

    The implementation uses ``0.5 * (1 + tanh(a / 2))``, which neither
    overflows nor underflows for large absolute values of ``a``.
    """
    a = np.asarray(a, dtype=float)
    return 0.5 * (1.0 + np.tanh(0.5 * a))


def sigmoid_prime(a: np.ndarray) -> np.ndarray:
    """Return the derivative of the sigmoid with respect to the pre-activation ``a``."""
    s = sigmoid(a)
    return s * (1.0 - s)


def tanh(a: np.ndarray) -> np.ndarray:
    """Compute the hyperbolic tangent of ``a``."""
    return np.tanh(np.asarray(a, dtype=float))


def tanh_prime(a: np.ndarray) -> np.ndarray:
    """Return the derivative of ``tanh`` with respect to the pre-activation ``a``."""
    t = tanh(a)
    return 1.0 - t * t


def relu(a: np.ndarray) -> np.ndarray:
    """Compute the rectified linear unit of ``a``."""
    a = np.asarray(a, dtype=float)
    return np.maximum(a, 0.0)


def relu_prime(a: np.ndarray) -> np.ndarray:
    """Return the derivative of ``relu``: one where ``a > 0``, zero otherwise."""
    a = np.asarray(a, dtype=float)
    return (a > 0.0).astype(float)


def softmax(a: np.ndarray) -> np.ndarray:
    """Normalize ``a`` into probabilities over axis 0 (the class axis).

    The column maximum is subtracted before exponentiation, which keeps the
    result free of overflow and makes the function shift invariant.
    """
    a = np.asarray(a, dtype=float)
    shifted = a - np.max(a, axis=0, keepdims=True)
    with np.errstate(under="ignore"):
        exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=0, keepdims=True)


HIDDEN_ACTIVATIONS: Dict[str, Tuple[Activation, Activation]] = {
    "sigmoid": (sigmoid, sigmoid_prime),
    "tanh": (tanh, tanh_prime),
    "relu": (relu, relu_prime),
}

OUTPUT_ACTIVATIONS: Tuple[str, ...] = ("sigmoid", "softmax")
