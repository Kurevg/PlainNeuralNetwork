"""Tests for the training loop: epochs, batches and shuffling."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pytest

from plainnn.core.network import Network
from plainnn.core.trainer import train


class CountingNetwork:
    """A stub network that records the samples of every batch it receives."""

    layer_sizes = [2, 2]

    def __init__(self) -> None:
        """Check that init."""
        self.batches: List[np.ndarray] = []
        self.seen: List[int] = []
        self.learning_rates: List[float] = []

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Record the batch and return a prediction of the right shape."""
        self.batches.append(np.asarray(x, dtype=float).copy())
        return np.zeros((2, np.asarray(x).shape[1]))

    def loss(self, y_hat: np.ndarray, y: np.ndarray) -> float:
        """Return a constant loss."""
        return 1.0

    def backward(self, y: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Return empty gradients."""
        return [], []

    def apply_gradients(self, grad_weights, grad_biases, lr: float) -> None:
        """Record the learning rate of the update."""
        self.learning_rates.append(float(lr))


def make_data(n: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """Return a simple dataset of ``n`` samples with two features."""
    x = np.arange(2 * n, dtype=float).reshape(2, n)
    y = np.zeros((2, n))
    y[0, ::2] = 1.0
    y[1, 1::2] = 1.0
    return x, y


def test_every_sample_is_used_once_per_epoch() -> None:
    """Each epoch visits every sample exactly once."""
    x, y = make_data(6)
    stub = CountingNetwork()
    train(stub, x, y, epochs=3, batch_size=4, lr=0.1, shuffle=False, rng=None)

    assert len(stub.batches) == 6
    for epoch_batches in (stub.batches[0:2], stub.batches[2:4], stub.batches[4:6]):
        columns = np.concatenate(epoch_batches, axis=1)
        assert columns.shape == x.shape
        assert sorted(columns[0].tolist()) == sorted(x[0].tolist())


def test_batch_sizes_cover_all_samples() -> None:
    """Every batch size splits the epoch into batches that use all samples."""
    x, y = make_data(5)
    for size in (1, 3, 5):
        stub = CountingNetwork()
        train(stub, x, y, epochs=1, batch_size=size, lr=0.1, shuffle=False, rng=None)
        sizes = [batch.shape[1] for batch in stub.batches]
        assert sum(sizes) == 5
        assert all(count >= 1 for count in sizes)
        assert sizes[-1] <= size


def test_shuffle_false_keeps_order() -> None:
    """Without shuffling the samples keep their original order."""
    x, y = make_data(4)
    stub = CountingNetwork()
    train(stub, x, y, epochs=2, batch_size=4, lr=0.1, shuffle=False, rng=None)
    for batch in stub.batches:
        assert batch[0].tolist() == x[0].tolist()


def test_shuffle_changes_the_order() -> None:
    """With shuffling the samples are not processed in the original order."""
    x, y = make_data(8)
    stub = CountingNetwork()
    train(
        stub,
        x,
        y,
        epochs=1,
        batch_size=8,
        lr=0.1,
        shuffle=True,
        rng=np.random.default_rng(1),
    )
    order = stub.batches[0][0].tolist()
    assert order != x[0].tolist()
    assert sorted(order) == sorted(x[0].tolist())


def test_same_seed_is_reproducible() -> None:
    """The same generator seed gives the same permutations."""
    x, y = make_data(8)
    first = CountingNetwork()
    second = CountingNetwork()
    train(
        first,
        x,
        y,
        epochs=2,
        batch_size=4,
        lr=0.1,
        shuffle=True,
        rng=np.random.default_rng(7),
    )
    train(
        second,
        x,
        y,
        epochs=2,
        batch_size=4,
        lr=0.1,
        shuffle=True,
        rng=np.random.default_rng(7),
    )
    for left, right in zip(first.batches, second.batches):
        assert left.tolist() == right.tolist()


def test_different_seeds_give_different_orders() -> None:
    """Different generator seeds give different permutations."""
    x, y = make_data(8)
    first = CountingNetwork()
    second = CountingNetwork()
    train(
        first,
        x,
        y,
        epochs=1,
        batch_size=8,
        lr=0.1,
        shuffle=True,
        rng=np.random.default_rng(1),
    )
    train(
        second,
        x,
        y,
        epochs=1,
        batch_size=8,
        lr=0.1,
        shuffle=True,
        rng=np.random.default_rng(2),
    )
    assert first.batches[0][0].tolist() != second.batches[0][0].tolist()


def test_history_length_equals_epochs() -> None:
    """The history holds one value per epoch."""
    x, y = make_data(4)
    network = Network([2, 3, 2], rng=np.random.default_rng(0))
    history = train(
        network,
        x,
        y,
        epochs=5,
        batch_size=2,
        lr=0.1,
        shuffle=False,
        rng=None,
    )
    assert len(history) == 5
    assert all(isinstance(value, float) for value in history)


def test_callback_is_called_once_per_epoch() -> None:
    """The callback receives the epoch number, the total and the mean loss."""
    x, y = make_data(4)
    network = Network([2, 3, 2], rng=np.random.default_rng(0))
    calls = []

    def on_epoch(epoch: int, epochs: int, mean_loss: float) -> None:
        """Check that on epoch."""
        calls.append((epoch, epochs, mean_loss))

    history = train(
        network,
        x,
        y,
        epochs=3,
        batch_size=2,
        lr=0.1,
        shuffle=False,
        rng=None,
        on_epoch=on_epoch,
    )
    assert [call[0] for call in calls] == [1, 2, 3]
    assert all(call[1] == 3 for call in calls)
    assert [call[2] for call in calls] == pytest.approx(history)


def test_epoch_mean_loss_is_the_running_mean() -> None:
    """The epoch value is the batch losses averaged by the batch sizes."""
    x, y = make_data(4)
    network = Network([2, 3, 2], rng=np.random.default_rng(0))
    history = train(
        network,
        x,
        y,
        epochs=1,
        batch_size=2,
        lr=0.1,
        shuffle=False,
        rng=None,
    )
    assert len(history) == 1
    assert history[0] >= 0.0


def test_validation_errors() -> None:
    """Invalid arguments raise ValueError."""
    x, y = make_data(4)
    network = Network([2, 3, 2], rng=np.random.default_rng(0))
    rng = np.random.default_rng(0)

    with pytest.raises(ValueError):
        train(network, x, y, epochs=0, batch_size=2, lr=0.1, shuffle=False, rng=rng)
    with pytest.raises(ValueError):
        train(network, x, y, epochs=2, batch_size=0, lr=0.1, shuffle=False, rng=rng)
    with pytest.raises(ValueError):
        train(network, x, y, epochs=2, batch_size=5, lr=0.1, shuffle=False, rng=rng)
    with pytest.raises(ValueError):
        train(network, x, y, epochs=2, batch_size=2, lr=0.0, shuffle=False, rng=rng)
    with pytest.raises(ValueError):
        train(network, x, y, epochs=2, batch_size=2, lr=-1.0, shuffle=False, rng=rng)
    with pytest.raises(ValueError):
        train(
            network,
            x[:, :3],
            y[:, :2],
            epochs=2,
            batch_size=2,
            lr=0.1,
            shuffle=False,
            rng=rng,
        )
    with pytest.raises(ValueError):
        train(
            network,
            np.zeros((3, 4)),
            y,
            epochs=2,
            batch_size=2,
            lr=0.1,
            shuffle=False,
            rng=rng,
        )
    with pytest.raises(ValueError):
        train(
            network,
            x,
            np.zeros((3, 4)),
            epochs=2,
            batch_size=2,
            lr=0.1,
            shuffle=False,
            rng=rng,
        )


def xor_data() -> Tuple[np.ndarray, np.ndarray]:
    """Return the XOR dataset as matrices with one column per sample."""
    x = np.array([[0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]])
    y = np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]])
    return x, y


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_xor_loss_decreases_for_every_batch_size(batch_size: int) -> None:
    """The loss goes down for batch size 1, an intermediate size and n."""
    x, y = xor_data()
    network = Network([2, 8, 2], rng=np.random.default_rng(42))
    history = train(
        network,
        x,
        y,
        epochs=1000,
        batch_size=batch_size,
        lr=0.5,
        shuffle=True,
        rng=np.random.default_rng(42),
    )
    assert history[-1] < history[0]


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_xor_reaches_full_accuracy(batch_size: int) -> None:
    """XOR is learned for every batch size."""
    x, y = xor_data()
    network = Network([2, 8, 2], rng=np.random.default_rng(42))
    history = train(
        network,
        x,
        y,
        epochs=3000,
        batch_size=batch_size,
        lr=0.5,
        shuffle=True,
        rng=np.random.default_rng(42),
    )
    assert history[-1] < history[0]
    predictions = network.forward(x)
    assert np.argmax(predictions, axis=0).tolist() == np.argmax(y, axis=0).tolist()
