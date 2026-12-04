"""Weight initializers (see DOCS.md 9.7).

Every initializer receives a ``numpy.random.Generator`` created by the caller,
so the global ``numpy.random`` state is never used. Weight matrices have shape
``(fan_out, fan_in)``; biases are always zero and have shape ``(size, 1)``.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "xavier_uniform",
    "he_normal",
    "resolve_init",
    "init_weights",
    "zero_bias",
    "INIT_NAMES",
]

INIT_NAMES = ("xavier", "he", "auto")


def xavier_uniform(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    """Draw weights from the Xavier (Glorot) uniform distribution.

    The weights are drawn from ``U(-L, L)`` with
    ``L = sqrt(6 / (fan_in + fan_out))``.
    """
    if fan_in <= 0 or fan_out <= 0:
        raise ValueError("fan_in and fan_out must be positive")
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_out, fan_in))


def he_normal(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    """Draw weights from the He (Kaiming) normal distribution.

    The weights are drawn from ``N(0, sigma^2)`` with ``sigma^2 = 2 / fan_in``,
    which means ``sigma = sqrt(2 / fan_in)``.
    """
    if fan_in <= 0 or fan_out <= 0:
        raise ValueError("fan_in and fan_out must be positive")
    std = np.sqrt(2.0 / fan_in)
    return rng.normal(0.0, std, size=(fan_out, fan_in))


def resolve_init(name: str, hidden_activation: str) -> str:
    """Resolve an initializer name into ``"xavier"`` or ``"he"``.

    The name ``"auto"`` selects ``"he"`` for the relu hidden activation and
    ``"xavier"`` for any other one. Any other unknown name raises
    ``ValueError``.
    """
    key = str(name).strip().lower()
    if key == "auto":
        return "he" if str(hidden_activation).strip().lower() == "relu" else "xavier"
    if key in ("xavier", "he"):
        return key
    raise ValueError("unknown initializer: {0!r}".format(name))


def init_weights(
    name: str, fan_in: int, fan_out: int, rng: np.random.Generator
) -> np.ndarray:
    """Initialize a weight matrix of shape ``(fan_out, fan_in)``.

    The name must already be resolved to ``"xavier"`` or ``"he"``; use
    :func:`resolve_init` for the user facing names.
    """
    key = str(name).strip().lower()
    if key == "xavier":
        return xavier_uniform(fan_in, fan_out, rng)
    if key == "he":
        return he_normal(fan_in, fan_out, rng)
    raise ValueError("unknown initializer: {0!r}".format(name))


def zero_bias(size: int) -> np.ndarray:
    """Return a bias vector of zeros with shape ``(size, 1)``."""
    if size < 0:
        raise ValueError("size must not be negative")
    return np.zeros((size, 1), dtype=float)
