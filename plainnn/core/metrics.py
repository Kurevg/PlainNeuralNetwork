"""Metrics for measuring the quality of a network (see DOCS.md 6.2 and 6.3).

The metrics of this module are always computed over a whole dataset with
fixed weights: the network is not updated while the metrics are measured.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from plainnn.core.network import Network

__all__ = [
    "predict_classes",
    "dataset_loss",
    "accuracy",
    "accuracy_fraction",
    "format_accuracy",
    "confusion_matrix",
    "format_confusion",
]

# Header of the confusion matrix: the rows are the true classes.
_LABEL = "true\\pred"

# Spaces between the label column and the first data column.
_LABEL_GAP = 3

# Spaces between two data columns.
_COLUMN_GAP = 2


def _index_array(values: Sequence[int]) -> np.ndarray:
    """Return ``values`` as a one dimensional array of integers.

    Args:
        values: Class indices given as any sequence of integers.

    Returns:
        The indices as an integer array.

    Raises:
        ValueError: If the sequence is empty or is not one dimensional.
    """
    array = np.asarray(values)
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim != 1:
        raise ValueError("class indices must be a one dimensional sequence")
    if array.size == 0:
        raise ValueError("class indices must not be empty")
    if not np.issubdtype(array.dtype, np.integer):
        if not np.issubdtype(array.dtype, np.floating):
            raise ValueError("class indices must be integers")
        if not np.all(np.isfinite(array)) or not np.all(array == np.floor(array)):
            raise ValueError("class indices must be integers")
    return array.astype(int)


def predict_classes(network: Network, x: np.ndarray) -> np.ndarray:
    """Return the predicted class index of every sample.

    The class with the largest output value wins (DOCS.md 6.3).

    Args:
        network: The network to evaluate; it is not modified.
        x: Input matrix of shape ``(features, n)``; one column per sample.
            A single vector of shape ``(features,)`` is accepted as well and
            gives one class index.

    Returns:
        The class indices, one per sample.

    Raises:
        ValueError: If the input shape does not fit the network.
    """
    scores = np.asarray(network.predict_scores(x), dtype=float)
    if scores.ndim == 1:
        return np.array([int(np.argmax(scores))], dtype=int)
    return np.argmax(scores, axis=0).astype(int)


def dataset_loss(network: Network, x: np.ndarray, y: np.ndarray) -> float:
    """Return the loss of the network over a whole dataset.

    The loss is the one of the fixed activation/loss pair of the network and
    is averaged over all samples; the weights are not changed.

    Args:
        network: The network to evaluate; it is not modified.
        x: Input matrix of shape ``(features, n)``; one column per sample.
        y: One-hot targets of shape ``(classes, n)``; one column per sample.

    Returns:
        The loss averaged over the samples.

    Raises:
        ValueError: If the shapes do not fit the network or each other.
    """
    y_hat = network.predict_scores(x)
    return float(network.loss(y_hat, y))


def accuracy(true_idx: Sequence[int], pred_idx: Sequence[int]) -> Tuple[int, int]:
    """Return the number of correct answers and the number of samples.

    Args:
        true_idx: The true class index of every sample.
        pred_idx: The predicted class index of every sample.

    Returns:
        A pair ``(correct, total)``.

    Raises:
        ValueError: If the sequences are empty, not one dimensional or of
            different lengths.
    """
    true = _index_array(true_idx)
    pred = _index_array(pred_idx)
    if true.size != pred.size:
        raise ValueError(
            "true_idx and pred_idx must have the same length, got {0} and {1}".format(
                true.size, pred.size
            )
        )
    correct = int(np.sum(true == pred))
    return correct, int(true.size)


def accuracy_fraction(correct: int, total: int) -> float:
    """Return the share of correct answers as a number between 0 and 1.

    Args:
        correct: The number of correct answers.
        total: The number of samples.

    Returns:
        ``correct / total``.

    Raises:
        ValueError: If ``total`` is not positive.
    """
    if total <= 0:
        raise ValueError("total must be positive, got {0}".format(total))
    return float(correct) / float(total)


def format_accuracy(correct: int, total: int) -> str:
    """Return the accuracy as text, for example ``50.0% (2/4)``.

    Args:
        correct: The number of correct answers.
        total: The number of samples.

    Returns:
        The percentage with one decimal and the counts in parentheses.

    Raises:
        ValueError: If ``total`` is not positive.
    """
    percent = 100.0 * accuracy_fraction(correct, total)
    return "{0:.1f}% ({1}/{2})".format(percent, correct, total)


def confusion_matrix(
    true_idx: Sequence[int], pred_idx: Sequence[int], n_classes: int
) -> np.ndarray:
    """Return the confusion matrix of the given predictions.

    Rows are the true classes and columns are the predicted classes, so the
    diagonal holds the correct answers (DOCS.md 6.3).

    Args:
        true_idx: The true class index of every sample.
        pred_idx: The predicted class index of every sample.
        n_classes: The number of classes.

    Returns:
        An integer matrix of shape ``(n_classes, n_classes)``.

    Raises:
        ValueError: If the sequences are empty, of different lengths, or if
            an index is outside ``range(n_classes)``.
    """
    if n_classes <= 0:
        raise ValueError("n_classes must be positive, got {0}".format(n_classes))
    true = _index_array(true_idx)
    pred = _index_array(pred_idx)
    if true.size != pred.size:
        raise ValueError(
            "true_idx and pred_idx must have the same length, got {0} and {1}".format(
                true.size, pred.size
            )
        )
    if np.any(true < 0) or np.any(true >= n_classes):
        raise ValueError("true class indices must be in range(0, {0})".format(n_classes))
    if np.any(pred < 0) or np.any(pred >= n_classes):
        raise ValueError(
            "predicted class indices must be in range(0, {0})".format(n_classes)
        )
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for true_class, predicted_class in zip(true, pred):
        matrix[int(true_class), int(predicted_class)] += 1
    return matrix


def format_confusion(matrix: np.ndarray, class_names: Sequence[str]) -> str:
    """Return the confusion matrix as text.

    The layout follows the example of DOCS.md 6.3: the first line holds the
    header ``true\\pred`` and the class names, every following line holds a
    class name and its row of counts. The counts are right aligned under the
    class names.

    Args:
        matrix: A square matrix of counts.
        class_names: The name of every class; one name per row and column.

    Returns:
        The formatted matrix, one line per row.

    Raises:
        ValueError: If the matrix is not square or the number of names does
            not match the matrix.
    """
    values = np.asarray(matrix)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("matrix must be a square two dimensional array")
    names = [str(name) for name in class_names]
    if len(names) != values.shape[0]:
        raise ValueError(
            "class_names must have one name per matrix row, got {0} names and {1} rows".format(
                len(names), values.shape[0]
            )
        )
    widths: List[int] = []
    for column in range(values.shape[1]):
        digits = max(
            len(str(int(values[row, column]))) for row in range(values.shape[0])
        )
        widths.append(max(len(names[column]), digits))
    label_width = max([len(_LABEL)] + [len(name) for name in names])
    first_column = label_width + _LABEL_GAP
    lines = [_LABEL.ljust(first_column)]
    for column, name in enumerate(names):
        if column:
            lines[0] += " " * _COLUMN_GAP
        lines[0] += name.rjust(widths[column])
    for row in range(values.shape[0]):
        line = names[row].ljust(first_column)
        for column in range(values.shape[1]):
            if column:
                line += " " * _COLUMN_GAP
            line += str(int(values[row, column])).rjust(widths[column])
        lines.append(line)
    return "\n".join(lines)
