"""Tests for the Network class: structure, parameters and forward pass."""

from __future__ import annotations

import numpy as np
import pytest

from plainnn.core.network import Network


def test_construction_defaults() -> None:
    """A network exposes the expected attributes and default activations."""
    network = Network([2, 3, 2])
    assert network.layer_sizes == [2, 3, 2]
    assert network.hidden_activation == "sigmoid"
    assert network.output_activation == "sigmoid"
    assert network.loss_name == "mse"
    assert network.init_name == "xavier"
    assert len(network.weights) == 2
    assert len(network.biases) == 2


def test_loss_name_follows_output_activation() -> None:
    """The loss of the fixed pair follows the output activation."""
    assert Network([2, 2], output_activation="softmax").loss_name == "cross_entropy"
    assert Network([2, 2], output_activation="sigmoid").loss_name == "mse"


def test_init_resolution() -> None:
    """The auto initializer follows the hidden activation."""
    assert Network([2, 3], hidden_activation="relu", init="auto").init_name == "he"
    assert Network([2, 3], hidden_activation="tanh", init="auto").init_name == "xavier"
    assert Network([2, 3], init="he").init_name == "he"
    assert Network([2, 3], init="xavier").init_name == "xavier"


def test_validation_errors() -> None:
    """Invalid arguments raise ValueError."""
    with pytest.raises(ValueError):
        Network([3])
    with pytest.raises(ValueError):
        Network([])
    with pytest.raises(ValueError):
        Network([2, 0, 2])
    with pytest.raises(ValueError):
        Network([2, -1, 2])
    with pytest.raises(ValueError):
        Network([2, 2.5, 2])
    with pytest.raises(ValueError):
        Network([2, 2], hidden_activation="unknown")
    with pytest.raises(ValueError):
        Network([2, 2], output_activation="relu")
    with pytest.raises(ValueError):
        Network([2, 2], init="unknown")


def test_weight_and_bias_shapes() -> None:
    """Weights are (out, in) and biases are (out, 1)."""
    network = Network([2, 5, 3])
    assert network.weights[0].shape == (5, 2)
    assert network.weights[1].shape == (3, 5)
    assert network.biases[0].shape == (5, 1)
    assert network.biases[1].shape == (3, 1)
    assert np.all(network.biases[0] == 0.0)
    assert np.all(network.biases[1] == 0.0)


def test_parameter_count() -> None:
    """The parameter count sums weights and biases."""
    network = Network([2, 5, 3])
    expected = 5 * 2 + 5 + 3 * 5 + 3
    assert network.parameter_count() == expected


def test_forward_output_shape_single_sample() -> None:
    """A batch of one sample produces a (classes, 1) output."""
    network = Network([2, 4, 3])
    y_hat = network.forward(np.zeros((2, 1)))
    assert y_hat.shape == (3, 1)


def test_forward_output_shape_many_samples() -> None:
    """A batch of many samples produces a (classes, m) output."""
    network = Network([2, 4, 3])
    y_hat = network.forward(np.zeros((2, 7)))
    assert y_hat.shape == (3, 7)


def test_forward_rejects_wrong_number_of_rows() -> None:
    """An input with the wrong feature count raises ValueError."""
    network = Network([2, 4, 3])
    with pytest.raises(ValueError):
        network.forward(np.zeros((5, 3)))
    with pytest.raises(ValueError):
        network.forward(np.zeros(5))


def test_softmax_columns_sum_to_one() -> None:
    """Softmax outputs are a probability distribution per column."""
    network = Network([2, 4, 3], output_activation="softmax")
    y_hat = network.forward(np.random.default_rng(0).normal(size=(2, 5)))
    assert y_hat.shape == (3, 5)
    assert np.allclose(y_hat.sum(axis=0), 1.0)
    assert np.all(y_hat >= 0.0)


def test_sigmoid_output_in_unit_interval() -> None:
    """Sigmoid outputs stay inside the unit interval."""
    network = Network([2, 4, 1], output_activation="sigmoid")
    y_hat = network.forward(np.random.default_rng(1).normal(size=(2, 4)))
    assert np.all(y_hat >= 0.0)
    assert np.all(y_hat <= 1.0)


def test_column_forward_equals_batch_forward() -> None:
    """A column processed alone gives the same result as inside a batch."""
    rng = np.random.default_rng(2)
    network = Network([2, 4, 3], output_activation="softmax", rng=rng)
    x = rng.normal(size=(2, 6))
    batch = network.forward(x)
    for index in range(x.shape[1]):
        column = network.forward(x[:, index].reshape(-1, 1))
        assert np.allclose(column.reshape(-1), batch[:, index])


def test_forward_stores_caches() -> None:
    """The forward pass stores the pre-activations and activations."""
    network = Network([2, 4, 3])
    network.forward(np.ones((2, 2)))
    assert len(network.pre_activations) == 2
    assert len(network.activations) == 2
    assert network.pre_activations[0].shape == (4, 2)
    assert network.activations[-1].shape == (3, 2)


def test_predict_scores_vector_and_matrix() -> None:
    """predict_scores accepts vectors and matrices and keeps their rank."""
    network = Network([2, 4, 3])
    vector = network.predict_scores(np.ones(2))
    assert vector.shape == (3,)
    matrix = network.predict_scores(np.ones((2, 5)))
    assert matrix.shape == (3, 5)


def test_predict_scores_does_not_keep_caches() -> None:
    """predict_scores leaves the stored caches untouched."""
    network = Network([2, 4, 3])
    network.forward(np.ones((2, 2)))
    before = [array.copy() for array in network.activations]
    network.predict_scores(np.zeros((2, 3)))
    assert all(
        np.array_equal(old, new)
        for old, new in zip(before, network.activations)
    )


def test_describe_sigmoid_pair() -> None:
    """The configuration block matches the format of DOCS.md 4.4."""
    network = Network([2, 20, 20, 2])
    assert network.describe() == (
        "Network:            2 -> 20 -> 20 -> 2\n"
        "Hidden activation:  sigmoid\n"
        "Output:             sigmoid + MSE loss (fixed pair)"
    )


def test_describe_softmax_pair() -> None:
    """The softmax pair is reported with the cross-entropy loss."""
    network = Network([2, 3, 2], hidden_activation="relu", output_activation="softmax")
    assert network.describe() == (
        "Network:            2 -> 3 -> 2\n"
        "Hidden activation:  relu\n"
        "Output:             softmax + cross-entropy loss (fixed pair)"
    )


def test_same_seed_gives_same_weights() -> None:
    """Two networks built with the same seed have identical weights."""
    first = Network([2, 5, 3], rng=np.random.default_rng(123))
    second = Network([2, 5, 3], rng=np.random.default_rng(123))
    for left, right in zip(first.weights, second.weights):
        assert np.array_equal(left, right)


def test_different_seeds_give_different_weights() -> None:
    """Two networks built with different seeds differ."""
    first = Network([2, 5, 3], rng=np.random.default_rng(1))
    second = Network([2, 5, 3], rng=np.random.default_rng(2))
    assert not np.array_equal(first.weights[0], second.weights[0])


def test_explicit_parameters_are_used() -> None:
    """Given weights and biases are stored and used by the forward pass."""
    weights = [np.zeros((3, 2)), np.zeros((2, 3))]
    biases = [np.zeros((3, 1)), np.zeros((2, 1))]
    network = Network([2, 3, 2], weights=weights, biases=biases)
    assert np.array_equal(network.weights[0], weights[0])
    assert np.array_equal(network.biases[1], biases[1])
    y_hat = network.forward(np.ones((2, 1)))
    assert np.allclose(y_hat, np.full((2, 1), 0.5))


def test_explicit_parameters_with_wrong_shape_raise() -> None:
    """Parameters that do not match the layer sizes raise ValueError."""
    with pytest.raises(ValueError):
        Network([2, 3, 2], weights=[np.ones((2, 2))], biases=[np.zeros((2, 1))])
    with pytest.raises(ValueError):
        Network([2, 3, 2], weights=[np.ones((3, 2)), np.ones((2, 3))], biases=[np.zeros((3, 1))])
    with pytest.raises(ValueError):
        Network([2, 3, 2], weights=[np.ones((3, 2)), np.ones((2, 3))], biases=[np.zeros((3, 1)), np.zeros((2, 2))])
