"""Tests for the metrics module."""

from __future__ import annotations

import numpy as np
import pytest

from plainnn.core.activations import sigmoid
from plainnn.core.metrics import (
    accuracy,
    accuracy_fraction,
    confusion_matrix,
    dataset_loss,
    format_accuracy,
    format_confusion,
    predict_classes,
)
from plainnn.core.network import Network


def _tiny_network() -> Network:
    """Return a network with one input, one output and known parameters."""
    return Network(
        layer_sizes=[1, 1],
        hidden_activation="sigmoid",
        output_activation="sigmoid",
        weights=[np.array([[1.0]])],
        biases=[np.array([[0.0]])],
    )


def test_predict_classes_returns_the_argmax() -> None:
    """The predicted class is the one with the largest output value."""
    network = Network(
        layer_sizes=[1, 2, 2],
        hidden_activation="sigmoid",
        output_activation="sigmoid",
        weights=[np.array([[-2.0], [2.0]]), np.array([[1.0, 0.0], [0.0, 1.0]])],
        biases=[np.array([[0.0], [0.0]]), np.array([[0.0], [0.0]])],
    )
    x = np.array([[0.0, 2.0, -2.0]])
    assert list(predict_classes(network, x)) == [0, 1, 0]


def test_predict_classes_matches_predict_scores() -> None:
    """The class indices agree with the argmax of the raw scores."""
    network = _tiny_network()
    x = np.array([[0.0, 2.0]])
    scores = network.predict_scores(x)
    assert list(predict_classes(network, x)) == list(np.argmax(scores, axis=0))


def test_predict_classes_rejects_a_wrong_shape() -> None:
    """A matrix with the wrong number of rows is an error."""
    network = _tiny_network()
    with pytest.raises(ValueError):
        predict_classes(network, np.array([[0.0, 1.0], [1.0, 0.0]]))


def test_predict_classes_accepts_a_single_vector() -> None:
    """A one dimensional input gives one class index."""
    network = _tiny_network()
    assert list(predict_classes(network, np.array([2.0]))) == [0]


def test_dataset_loss_matches_the_hand_computed_value() -> None:
    """The dataset loss equals the mean squared error computed by hand."""
    network = _tiny_network()
    x = np.array([[0.0, 2.0]])
    y = np.array([[1.0, 0.0]])
    predictions = sigmoid(np.array([[0.0, 2.0]]))
    expected = 0.5 * np.sum((y - predictions) ** 2) / 2.0
    assert dataset_loss(network, x, y) == pytest.approx(expected)


def test_dataset_loss_does_not_change_the_weights() -> None:
    """Measuring the loss leaves the parameters untouched."""
    network = _tiny_network()
    weights_before = [w.copy() for w in network.weights]
    biases_before = [b.copy() for b in network.biases]
    dataset_loss(network, np.array([[0.0, 2.0]]), np.array([[1.0, 0.0]]))
    for before, after in zip(weights_before, network.weights):
        assert np.array_equal(before, after)
    for before, after in zip(biases_before, network.biases):
        assert np.array_equal(before, after)


def test_accuracy_on_known_values() -> None:
    """The number of correct answers is counted as expected."""
    correct, total = accuracy([0, 1, 2, 2], [0, 1, 2, 0])
    assert correct == 3
    assert total == 4


def test_accuracy_of_a_perfect_prediction() -> None:
    """A perfect prediction gives every sample as correct."""
    assert accuracy([0, 1, 2], [0, 1, 2]) == (3, 3)


def test_accuracy_of_an_empty_input_raises() -> None:
    """Empty class index sequences are an error."""
    with pytest.raises(ValueError):
        accuracy([], [])


def test_accuracy_with_different_lengths_raises() -> None:
    """The two sequences must have the same length."""
    with pytest.raises(ValueError):
        accuracy([0, 1], [0])


def test_accuracy_fraction() -> None:
    """The fraction of correct answers is between 0 and 1."""
    assert accuracy_fraction(2, 4) == pytest.approx(0.5)
    assert accuracy_fraction(0, 4) == pytest.approx(0.0)
    assert accuracy_fraction(4, 4) == pytest.approx(1.0)


def test_accuracy_fraction_of_an_empty_dataset_raises() -> None:
    """A total of zero samples is an error."""
    with pytest.raises(ValueError):
        accuracy_fraction(0, 0)


def test_format_accuracy() -> None:
    """The accuracy text follows the format of DOCS.md 6.2."""
    assert format_accuracy(2, 4) == "50.0% (2/4)"
    assert format_accuracy(4, 4) == "100.0% (4/4)"
    assert format_accuracy(0, 4) == "0.0% (0/4)"


def test_confusion_matrix_on_a_known_example() -> None:
    """The rows are the true classes and the columns the predicted ones."""
    true_idx = [0, 0, 0, 1, 1, 2]
    pred_idx = [0, 0, 1, 1, 2, 2]
    matrix = confusion_matrix(true_idx, pred_idx, 3)
    expected = np.array([[2, 1, 0], [0, 1, 1], [0, 0, 1]])
    assert np.array_equal(matrix, expected)


def test_confusion_matrix_diagonal_counts_the_correct_answers() -> None:
    """The diagonal of the matrix holds the correct answers."""
    matrix = confusion_matrix([0, 1, 2, 2], [0, 1, 2, 0], 3)
    assert int(np.trace(matrix)) == 3


def test_confusion_matrix_of_an_empty_input_raises() -> None:
    """Empty class index sequences are an error."""
    with pytest.raises(ValueError):
        confusion_matrix([], [], 3)


def test_confusion_matrix_with_an_out_of_range_index_raises() -> None:
    """A class index outside the class range is an error."""
    with pytest.raises(ValueError):
        confusion_matrix([0, 5], [0, 1], 3)


def test_format_confusion_matches_the_example_of_the_specification() -> None:
    """The formatted matrix has the layout of the example in DOCS.md 6.3."""
    matrix = np.array([[9, 1, 0], [2, 7, 1], [0, 0, 10]])
    expected = "\n".join(
        [
            "true\\pred   cat  dog  bird",
            "cat           9    1     0",
            "dog           2    7     1",
            "bird          0    0    10",
        ]
    )
    assert format_confusion(matrix, ["cat", "dog", "bird"]) == expected


def test_format_confusion_fits_the_column_width_to_the_numbers() -> None:
    """A column with wider numbers gets more room."""
    matrix = np.array([[100, 1], [0, 2]])
    text = format_confusion(matrix, ["a", "b"])
    lines = text.splitlines()
    assert len(lines) == 3
    assert lines[1].split() == ["a", "100", "1"]
    assert lines[2].split() == ["b", "0", "2"]


def test_format_confusion_with_wrong_names_raises() -> None:
    """The number of class names must match the matrix."""
    with pytest.raises(ValueError):
        format_confusion(np.array([[1, 0], [0, 1]]), ["a"])
