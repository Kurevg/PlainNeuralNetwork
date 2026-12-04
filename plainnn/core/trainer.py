"""The training loop: epochs, batches and shuffling (see DOCS.md 6.2, 9.5).

The module knows nothing about datasets, files or the command line: it takes
plain NumPy matrices and a :class:`plainnn.core.network.Network`. Samples are
the columns of the matrices, so one code path serves every batch size.

The random generator is always created by the caller and passed in; the
trainer never touches the global NumPy random state (DOCS.md 10.2).
"""

from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np

from plainnn.core.network import Network

__all__ = ["train"]


def _validate_arguments(
    network: Network,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    shuffle: bool,
    rng: Optional[np.random.Generator],
) -> None:
    """Raise ValueError when the training arguments are inconsistent."""
    if isinstance(epochs, bool) or not isinstance(epochs, (int, np.integer)):
        raise ValueError("epochs must be an integer")
    if int(epochs) < 1:
        raise ValueError("epochs must be at least 1")

    samples = x.shape[1]
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)):
        raise ValueError("batch_size must be an integer")
    if int(batch_size) < 1 or int(batch_size) > samples:
        raise ValueError("batch_size must be between 1 and the number of samples")

    try:
        rate = float(lr)
    except (TypeError, ValueError) as error:
        raise ValueError("lr must be a positive number") from error
    if not np.isfinite(rate) or rate <= 0.0:
        raise ValueError("lr must be a positive number")

    if shuffle and not isinstance(rng, np.random.Generator):
        raise ValueError("shuffling requires a numpy.random.Generator")

    layer_sizes = network.layer_sizes
    if x.shape[0] != layer_sizes[0]:
        raise ValueError(
            "x must have {0} rows, got {1}".format(layer_sizes[0], x.shape[0])
        )
    if y.shape[0] != layer_sizes[-1]:
        raise ValueError(
            "y must have {0} rows, got {1}".format(layer_sizes[-1], y.shape[0])
        )
    if x.shape[1] != y.shape[1]:
        raise ValueError(
            "x and y must have the same number of samples, got {0} and {1}".format(
                x.shape[1], y.shape[1]
            )
        )


def train(
    network: Network,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    shuffle: bool,
    rng: Optional[np.random.Generator],
    on_epoch: Optional[Callable[[int, int, float], None]] = None,
) -> List[float]:
    """Train a network for a number of epochs.

    Every epoch makes one pass over all samples: the sample indices are
    optionally permuted with ``rng``, the samples are split into batches of
    ``batch_size`` (the last batch may be smaller) and each batch is
    processed with a forward pass, a backward pass and a gradient descent
    step. Every sample is used exactly once per epoch.

    The value appended to the history is the running mean loss of the epoch.
    The loss of a batch is computed with the weights that exist *before* the
    update of that batch, and the batch losses are averaged weighted by the
    batch size, so the epoch value follows DOCS.md 6.2 and 9.5.

    Args:
        network: The network to train; its parameters are updated in place.
        x: Input matrix of shape ``(features, n)``; one column per sample.
        y: One-hot target matrix of shape ``(classes, n)``; one column per
            sample.
        epochs: Number of passes over the data; at least 1.
        batch_size: Number of samples per update; between 1 and ``n``.
        lr: Learning rate; must be positive.
        shuffle: Whether the sample order is permuted between epochs.
        rng: Random generator used for the permutations. Required when
            ``shuffle`` is true; the global NumPy random state is never used.
        on_epoch: Optional callback called as
            ``on_epoch(epoch_number, epochs, mean_loss)`` after every epoch.
            ``epoch_number`` starts at 1 and is session-relative. Deciding
            what to log is the caller's job.

    Returns:
        The loss history: one running mean loss value per epoch.

    Raises:
        ValueError: If the arguments are invalid or the shapes are
            inconsistent.
    """
    inputs = np.asarray(x, dtype=float)
    targets = np.asarray(y, dtype=float)
    if inputs.ndim != 2:
        raise ValueError("x must be a matrix of shape (features, n)")
    if targets.ndim != 2:
        raise ValueError("y must be a matrix of shape (classes, n)")
    if inputs.shape[1] == 0:
        raise ValueError("x must contain at least one sample")

    _validate_arguments(
        network, inputs, targets, epochs, batch_size, lr, shuffle, rng
    )

    epoch_count = int(epochs)
    size = int(batch_size)
    sample_count = inputs.shape[1]
    history: List[float] = []

    for epoch in range(1, epoch_count + 1):
        if shuffle:
            order = rng.permutation(sample_count)
        else:
            order = np.arange(sample_count)

        loss_sum = 0.0
        for start in range(0, sample_count, size):
            indices = order[start : start + size]
            batch_x = inputs[:, indices]
            batch_y = targets[:, indices]

            y_hat = network.forward(batch_x)
            batch_loss = network.loss(y_hat, batch_y)
            grad_weights, grad_biases = network.backward(batch_y)
            network.apply_gradients(grad_weights, grad_biases, lr)

            loss_sum += batch_loss * len(indices)

        mean_loss = loss_sum / sample_count
        history.append(float(mean_loss))
        if on_epoch is not None:
            on_epoch(epoch, epoch_count, float(mean_loss))

    return history
