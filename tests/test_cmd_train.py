"""Tests for the ``train`` command (DOCS.md 6.2)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, List

import numpy as np
import pytest

import cli
from plainnn.core.metrics import dataset_loss, predict_classes
from plainnn.loaders import load_dataset
from plainnn.storage.model_io import load_model, save_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "dataset_example.csv"


def _init_model(
    model: Path,
    dataset: Path = DEFAULT_DATASET,
    hidden: List[str] = None,
    seed: int = 42,
) -> None:
    """Create a model file that a training session can use.

    Args:
        model: Path of the model file to create.
        dataset: Dataset used to determine the inputs and the classes.
        hidden: Hidden layer sizes.
        seed: Seed stored in the model.
    """
    argv = ["init", str(dataset), "--model", str(model), "--seed", str(seed), "--yes"]
    if hidden:
        argv.extend(["--hidden"] + list(hidden))
    assert cli.main(argv) == 0


def _write_csv(path: Path, rows: List[str]) -> None:
    """Write a small CSV file.

    Args:
        path: Path of the file to write.
        rows: The lines of the file.
    """
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_train_prints_the_header_and_the_result(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """A session prints the header, the epochs and the result block."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    capsys.readouterr()

    code = cli.main(
        [
            "train",
            str(DEFAULT_DATASET),
            "--model",
            str(model),
            "--lr",
            "0.5",
            "--epochs",
            "20",
            "--log-every",
            "5",
            "--yes",
            "--no-input",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "Model:      " in out
    assert "trained epochs so far: 0" in out
    assert "seed: 42" in out
    assert "Dataset:    dataset_example.csv | 4 samples | inputs: 2" in out
    assert "Network:    2 -> 20 -> 20 -> 2" in out
    assert "Hidden activation: sigmoid" in out
    assert "Output:     sigmoid + MSE loss (fixed pair)" in out
    assert "Training:   epochs 20 | batch size 1 (online SGD)" in out
    assert "learning rate 0.5 | shuffle on" in out
    assert "Before training: loss " in out
    assert "accuracy 50.0% (2/4)" in out
    assert "running mean loss during the epoch" in out
    assert "Epoch 5/20 | mean loss " in out
    assert "Epoch 20/20 | mean loss " in out
    assert "Result (loss and accuracy measured on the whole dataset" in out
    assert "  Loss:            " in out
    assert "  Accuracy:        " in out
    assert "  Trained epochs:  0 -> 20" in out
    assert "  Time:            " in out


def test_train_saves_the_weights_and_the_epoch_counter(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """A saved session increases ``trained_epochs`` and changes the weights."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    network_before, meta_before = load_model(str(model))
    capsys.readouterr()

    assert (
        cli.main(
            [
                "train",
                str(DEFAULT_DATASET),
                "--model",
                str(model),
                "--epochs",
                "10",
                "--yes",
                "--no-input",
            ]
        )
        == 0
    )
    capsys.readouterr()
    network_after, meta_after = load_model(str(model))
    assert meta_after.trained_epochs == meta_before.trained_epochs + 10
    changed = any(
        not np.array_equal(old, new)
        for old, new in zip(network_before.weights, network_after.weights)
    )
    assert changed


def test_two_sessions_accumulate_the_epochs(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Two saved sessions give the sum of their epochs."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    capsys.readouterr()
    for _ in range(2):
        assert (
            cli.main(
                [
                    "train",
                    str(DEFAULT_DATASET),
                    "--model",
                    str(model),
                    "--epochs",
                    "5",
                    "--yes",
                    "--no-input",
                ]
            )
            == 0
        )
        capsys.readouterr()
    _, meta = load_model(str(model))
    assert meta.trained_epochs == 10


def test_declining_the_save_keeps_the_file_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Answering ``n`` leaves the model file byte-identical."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    before = model.read_bytes()
    capsys.readouterr()

    def fake_input(prompt: str = "") -> str:
        """Check that fake input."""
        if "Save weights" in prompt:
            return "n"
        return ""

    monkeypatch.setattr("builtins.input", fake_input)
    code = cli.main(
        ["train", str(DEFAULT_DATASET), "--model", str(model), "--epochs", "5"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert model.read_bytes() == before
    assert "Training discarded, {0} unchanged".format(model) in out


def test_without_a_terminal_and_without_yes_the_session_does_not_start(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """Without a TTY the session fails before any epoch is trained."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    before = model.read_bytes()
    capsys.readouterr()

    code = cli.main(
        [
            "train",
            str(DEFAULT_DATASET),
            "--model",
            str(model),
            "--epochs",
            "5",
            "--no-input",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "--yes" in captured.err
    assert "Epoch " not in captured.out
    assert "Before training" not in captured.out
    assert model.read_bytes() == before


def test_a_missing_model_file_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``train`` never creates a model."""
    model = tmp_path / "missing.npz"
    code = cli.main(
        ["train", str(DEFAULT_DATASET), "--model", str(model), "--yes", "--no-input"]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "init" in captured.err
    assert not model.exists()


def test_a_dataset_with_wrong_inputs_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The number of dataset inputs must match the model."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    dataset = tmp_path / "wide.csv"
    _write_csv(dataset, ["x1,x2,x3,label", "0,0,0,false", "1,1,1,true"])
    capsys.readouterr()

    code = cli.main(
        [
            "train",
            str(dataset),
            "--model",
            str(model),
            "--epochs",
            "2",
            "--yes",
            "--no-input",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "inputs" in captured.err


def test_an_unknown_label_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Every label must be a class of the model."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    dataset = tmp_path / "other.csv"
    _write_csv(dataset, ["x1,x2,label", "0,0,maybe", "1,1,true"])
    capsys.readouterr()

    code = cli.main(
        [
            "train",
            str(dataset),
            "--model",
            str(model),
            "--epochs",
            "2",
            "--yes",
            "--no-input",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "maybe" in captured.err


def test_the_same_options_give_the_same_weights(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The same model file and the same options are reproducible."""
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    _init_model(first)
    _init_model(second)
    capsys.readouterr()

    argv = [
        "train",
        str(DEFAULT_DATASET),
        "--epochs",
        "7",
        "--lr",
        "0.3",
        "--yes",
        "--no-input",
    ]
    assert cli.main(argv + ["--model", str(first)]) == 0
    assert cli.main(argv + ["--model", str(second)]) == 0
    capsys.readouterr()

    network_a, _ = load_model(str(first))
    network_b, _ = load_model(str(second))
    for old, new in zip(network_a.weights, network_b.weights):
        assert np.array_equal(old, new)


def test_plot_out_writes_a_file(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``--plot-out`` saves the loss curve as an image file."""
    pytest.importorskip("matplotlib")
    model = tmp_path / "xor.npz"
    _init_model(model)
    target = tmp_path / "curve.png"
    capsys.readouterr()

    code = cli.main(
        [
            "train",
            str(DEFAULT_DATASET),
            "--model",
            str(model),
            "--epochs",
            "5",
            "--plot-out",
            str(target),
            "--yes",
            "--no-input",
        ]
    )
    assert code == 0
    assert target.is_file()
    assert target.stat().st_size > 0


def test_plot_opens_a_window(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """``--plot`` starts a plot process before the save question."""
    pytest.importorskip("matplotlib")
    model = tmp_path / "xor.npz"
    _init_model(model)
    capsys.readouterr()

    started: List[Any] = []

    class FakeProcess:
        """A stand-in for the spawned plot process."""

        def join(self) -> None:
            """Do nothing."""

        def is_alive(self) -> bool:
            """Report the process as finished."""
            return False

    def fake_show_plot(history: Any, title: Any = None) -> Any:
        """Record the call and return a fake process."""
        started.append((list(history), title))
        return FakeProcess()

    monkeypatch.setattr("plainnn.plotting.show_plot", fake_show_plot)
    code = cli.main(
        [
            "train",
            str(DEFAULT_DATASET),
            "--model",
            str(model),
            "--epochs",
            "5",
            "--plot",
            "--yes",
            "--no-input",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert len(started) == 1
    assert len(started[0][0]) == 5
    assert out.index("Epoch 5/5") < out.index("Model saved to")


def test_a_higher_loss_after_the_session_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """A session that makes the loss worse prints a warning."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    capsys.readouterr()

    code = cli.main(
        [
            "train",
            str(DEFAULT_DATASET),
            "--model",
            str(model),
            "--epochs",
            "5",
            "--lr",
            "1000.0",
            "--yes",
            "--no-input",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "Warning: loss increased" in out


def test_the_loss_of_the_result_block_matches_the_model(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The numbers printed after the session belong to the saved model."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    capsys.readouterr()

    code = cli.main(
        [
            "train",
            str(DEFAULT_DATASET),
            "--model",
            str(model),
            "--epochs",
            "30",
            "--yes",
            "--no-input",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    network, _ = load_model(str(model))

    data = load_dataset(str(DEFAULT_DATASET))
    expected = dataset_loss(network, data.x, data.one_hot())
    assert "{0:.4f}".format(expected) in out


def test_predictions_use_the_saved_weights(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The trained model predicts the dataset better than before."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    capsys.readouterr()

    assert (
        cli.main(
            [
                "train",
                str(DEFAULT_DATASET),
                "--model",
                str(model),
                "--epochs",
                "2000",
                "--lr",
                "0.5",
                "--yes",
                "--no-input",
            ]
        )
        == 0
    )
    capsys.readouterr()
    network, _ = load_model(str(model))

    from plainnn.loaders import load_dataset

    data = load_dataset(str(DEFAULT_DATASET))
    predicted = predict_classes(network, data.x)
    assert int(np.sum(predicted == data.y_idx)) > len(data.y_idx) // 2


def test_shuffling_differs_between_sessions_with_different_trained_epochs(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """Two sessions that start at different epochs shuffle differently.

    DOCS.md 10.2 uses ``default_rng([seed, trained_epochs])`` for the
    permutations, so a session that starts at epoch 0 and one that starts
    at epoch 100 visit the samples in a different order.
    """
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    _init_model(first)
    _init_model(second)

    network, meta = load_model(str(second))
    save_model(str(second), network, replace(meta, trained_epochs=100))
    capsys.readouterr()

    argv = [
        "train",
        str(DEFAULT_DATASET),
        "--epochs",
        "5",
        "--lr",
        "0.3",
        "--yes",
        "--no-input",
    ]
    assert cli.main(argv + ["--model", str(first)]) == 0
    assert cli.main(argv + ["--model", str(second)]) == 0
    capsys.readouterr()

    network_a, _ = load_model(str(first))
    network_b, _ = load_model(str(second))
    changed = any(
        not np.array_equal(old, new)
        for old, new in zip(network_a.weights, network_b.weights)
    )
    assert changed
