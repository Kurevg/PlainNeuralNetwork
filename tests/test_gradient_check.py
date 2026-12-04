"""Gradient check for the backward pass of :class:`Network` (DOCS.md 9.4, 12.4).

The analytical gradients of :meth:`Network.backward` are compared with central
finite differences of the loss. Every combination of hidden activation
(``sigmoid``, ``tanh``, ``relu``) and output activation (``sigmoid``,
``softmax``) is checked on a network with two hidden layers.
"""

from __future__ import annotations

import itertools
from typing import List, Tuple

import numpy as np
import pytest

from plainnn.core.network import Network

HIDDEN_ACTIVATIONS = ("sigmoid", "tanh", "relu")
OUTPUT_ACTIVATIONS = ("sigmoid", "softmax")

# Central differences with eps = 1e-5 in float64 reproduce the analytical
# gradients with a relative error of about 1e-9 for every combination, so a
# relative tolerance of 1e-6 leaves a wide margin and still detects a wrong
# derivative factor (which changes the result by percent).
EPSILON = 1e-5
RELATIVE_TOLERANCE = 1e-6
ABSOLUTE_TOLERANCE = 1e-9


def build_network(
    hidden_activation: str,
    output_activation: str,
) -> Tuple[Network, np.ndarray, np.ndarray]:
    """Return a network with fixed positive parameters plus its data.

    All weights, biases and inputs are strictly positive, so every relu
    pre-activation is comfortably away from zero and the kink of the relu
    does not spoil the finite differences.
    """
    layer_sizes = [3, 5, 4, 3]
    rng = np.random.default_rng(20240501)
    weights: List[np.ndarray] = []
    biases: List[np.ndarray] = []
    for index in range(len(layer_sizes) - 1):
        fan_in = layer_sizes[index]
        fan_out = layer_sizes[index + 1]
        weights.append(rng.uniform(0.2, 0.6, size=(fan_out, fan_in)))
        biases.append(rng.uniform(0.3, 0.8, size=(fan_out, 1)))
    network = Network(
        layer_sizes,
        hidden_activation=hidden_activation,
        output_activation=output_activation,
        weights=weights,
        biases=biases,
    )
    samples = 6
    x = rng.uniform(0.3, 1.2, size=(layer_sizes[0], samples))
    classes = layer_sizes[-1]
    y = np.zeros((classes, samples))
    choices = rng.integers(0, classes, size=samples)
    for index, choice in enumerate(choices):
        y[choice, index] = 1.0
    return network, x, y


def numerical_gradients(
    network: Network, x: np.ndarray, y: np.ndarray
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Return the central finite difference gradients of the loss."""
    grad_weights: List[np.ndarray] = []
    grad_biases: List[np.ndarray] = []
    for index in range(len(network.weights)):
        weight = network.weights[index]
        weight_gradient = np.zeros_like(weight)
        for row in range(weight.shape[0]):
            for column in range(weight.shape[1]):
                original = weight[row, column]
                weight[row, column] = original + EPSILON
                plus = network.loss(network.forward(x), y)
                weight[row, column] = original - EPSILON
                minus = network.loss(network.forward(x), y)
                weight[row, column] = original
                weight_gradient[row, column] = (plus - minus) / (2.0 * EPSILON)
        grad_weights.append(weight_gradient)

        bias = network.biases[index]
        bias_gradient = np.zeros_like(bias)
        for row in range(bias.shape[0]):
            original = bias[row, 0]
            bias[row, 0] = original + EPSILON
            plus = network.loss(network.forward(x), y)
            bias[row, 0] = original - EPSILON
            minus = network.loss(network.forward(x), y)
            bias[row, 0] = original
            bias_gradient[row, 0] = (plus - minus) / (2.0 * EPSILON)
        grad_biases.append(bias_gradient)
    return grad_weights, grad_biases


def assert_close(
    analytical: np.ndarray, numerical: np.ndarray, label: str
) -> None:
    """Assert that the analytical and the numerical gradient agree."""
    assert np.allclose(
        analytical,
        numerical,
        rtol=RELATIVE_TOLERANCE,
        atol=ABSOLUTE_TOLERANCE,
    ), "{0}: maximum difference {1}".format(
        label, np.max(np.abs(analytical - numerical))
    )


@pytest.mark.parametrize(
    "hidden_activation, output_activation",
    list(itertools.product(HIDDEN_ACTIVATIONS, OUTPUT_ACTIVATIONS)),
)
def test_backward_matches_numerical_gradients(
    hidden_activation: str, output_activation: str
) -> None:
    """The analytical gradients match the numerical ones for every pair."""
    network, x, y = build_network(hidden_activation, output_activation)
    network.forward(x)
    grad_weights, grad_biases = network.backward(y)
    numerical_weights, numerical_biases = numerical_gradients(network, x, y)

    assert len(grad_weights) == len(network.weights)
    assert len(grad_biases) == len(network.biases)
    for index in range(len(network.weights)):
        assert grad_weights[index].shape == network.weights[index].shape
        assert grad_biases[index].shape == network.biases[index].shape
        assert_close(
            grad_weights[index],
            numerical_weights[index],
            "weights[{0}]".format(index),
        )
        assert_close(
            grad_biases[index],
            numerical_biases[index],
            "biases[{0}]".format(index),
        )


@pytest.mark.parametrize(
    "hidden_activation, output_activation",
    list(itertools.product(HIDDEN_ACTIVATIONS, OUTPUT_ACTIVATIONS)),
)
def test_one_gradient_step_reduces_the_loss(
    hidden_activation: str, output_activation: str
) -> None:
    """A small gradient descent step lowers the loss for every pair."""
    network, x, y = build_network(hidden_activation, output_activation)
    before = network.loss(network.forward(x), y)
    network.forward(x)
    grad_weights, grad_biases = network.backward(y)
    network.apply_gradients(grad_weights, grad_biases, 0.1)
    after = network.loss(network.forward(x), y)
    assert after < before


def test_first_layer_gradient_uses_its_own_derivative() -> None:
    """The first hidden layer applies the derivative of its own activation.

    The gradient of the first layer is compared with the numerical one; it
    would not match if the factor ``f'(a_1)`` were missing.
    """
    network, x, y = build_network("sigmoid", "sigmoid")
    network.forward(x)
    grad_weights, _ = network.backward(y)
    numerical_weights, _ = numerical_gradients(network, x, y)
    assert_close(grad_weights[0], numerical_weights[0], "weights[0]")

    # The same gradient without the derivative of the first activation.
    network.forward(x)
    m = x.shape[1]
    output = network.activations[-1]
    last_derivative = output * (1.0 - output)
    delta_last = (output - y) * last_derivative
    middle_value = 1.0 / (1.0 + np.exp(-network.pre_activations[1]))
    middle_derivative = middle_value * (1.0 - middle_value)
    delta_middle = (network.weights[2].T @ delta_last) * middle_derivative
    propagated = network.weights[1].T @ delta_middle
    first_pre_activation = network.pre_activations[0]
    first_value = 1.0 / (1.0 + np.exp(-first_pre_activation))
    first_derivative = first_value * (1.0 - first_value)
    with_derivative = ((propagated * first_derivative) @ x.T) / m
    without_derivative = (propagated @ x.T) / m
    assert np.allclose(grad_weights[0], with_derivative)
    assert not np.allclose(grad_weights[0], without_derivative)


def test_backward_without_forward_raises() -> None:
    """A backward pass without a preceding forward pass is an error."""
    network, _, y = build_network("sigmoid", "sigmoid")
    with pytest.raises(RuntimeError):
        network.backward(y)


def test_backward_with_wrong_target_shape_raises() -> None:
    """Targets that do not match the output shape are an error."""
    network, x, _ = build_network("sigmoid", "sigmoid")
    network.forward(x)
    with pytest.raises(ValueError):
        network.backward(np.zeros((2, x.shape[1])))
