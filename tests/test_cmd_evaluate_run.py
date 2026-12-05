"""Tests for the ``evaluate`` and ``run`` commands (DOCS.md 6.3, 6.4)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pytest
from PIL import Image

import cli
from plainnn.core.metrics import format_accuracy, predict_classes
from plainnn.loaders import load_dataset
from plainnn.storage.model_io import load_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "dataset_example.csv"


def _init_model(
    model: Path,
    dataset: Path = DEFAULT_DATASET,
    seed: int = 42,
    size: str = None,
) -> None:
    """Create a model file that the other commands can use.

    Args:
        model: Path of the model file to create.
        dataset: Dataset used to determine the inputs and the classes.
        seed: Seed stored in the model.
        size: Image size, for image datasets only.
    """
    argv = ["init", str(dataset), "--model", str(model), "--seed", str(seed), "--yes"]
    if size:
        argv.extend(["--size", size])
    assert cli.main(argv) == 0


def _write_csv(path: Path, rows: List[str]) -> None:
    """Write a small CSV file.

    Args:
        path: Path of the file to write.
        rows: The lines of the file.
    """
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write_png(
    path: Path,
    size: int,
    color: Tuple[int, int, int, int] = (0, 0, 0, 255),
) -> Path:
    """Write a PNG file of the given square size.

    Args:
        path: Path of the file to write.
        size: The width and the height of the image.
        color: The color of the image.

    Returns:
        The path of the written file.
    """
    image = Image.new("RGBA", (size, size), color)
    image.save(str(path), "PNG")
    return path


def _accuracy_of(model: Path, dataset: Path) -> str:
    """Return the accuracy of a model on a dataset, as text.

    Args:
        model: Path of the model file.
        dataset: Path of the dataset.

    Returns:
        The accuracy text, for example ``50.0% (2/4)``.
    """
    network, meta = load_model(str(model))
    data = load_dataset(str(dataset), classes=list(meta.classes))
    true_index = [int(value) for value in data.y_idx]
    predicted = predict_classes(network, data.x)
    correct = sum(1 for a, b in zip(true_index, predicted) if int(a) == int(b))
    return format_accuracy(correct, len(true_index))


def test_evaluate_prints_the_summary_and_the_accuracy(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``evaluate`` prints the dataset summary and the accuracy."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    capsys.readouterr()

    code = cli.main(
        ["evaluate", str(DEFAULT_DATASET), "--model", str(model), "--no-input"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "Dataset: dataset_example.csv | 4 samples | inputs: 2" in out
    assert "outputs: 2 (classes: false, true)" in out
    assert "Accuracy: " in out
    assert _accuracy_of(model, DEFAULT_DATASET) in out


def test_evaluate_shows_a_better_accuracy_after_training(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Training the model raises the accuracy measured by ``evaluate``."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    capsys.readouterr()

    assert (
        cli.main(
            [
                "evaluate",
                str(DEFAULT_DATASET),
                "--model",
                str(model),
                "--no-input",
            ]
        )
        == 0
    )
    before = capsys.readouterr().out
    assert "Accuracy: " in before
    assert _accuracy_of(model, DEFAULT_DATASET) in before

    assert (
        cli.main(
            [
                "train",
                str(DEFAULT_DATASET),
                "--model",
                str(model),
                "--epochs",
                "5000",
                "--lr",
                "0.5",
                "--yes",
                "--no-input",
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        cli.main(
            [
                "evaluate",
                str(DEFAULT_DATASET),
                "--model",
                str(model),
                "--no-input",
            ]
        )
        == 0
    )
    after = capsys.readouterr().out
    assert "Accuracy: " in after
    assert _accuracy_of(model, DEFAULT_DATASET) in after
    assert "100.0% (4/4)" in after


def test_evaluate_prints_the_confusion_matrix(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``--confusion`` prints the matrix with the classes as labels."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    capsys.readouterr()

    code = cli.main(
        [
            "evaluate",
            str(DEFAULT_DATASET),
            "--model",
            str(model),
            "--confusion",
            "--no-input",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "true\\pred" in out

    lines = [line for line in out.splitlines() if line.strip()]
    header = lines[-3]
    rows = lines[-2:]
    assert header.split() == ["true\\pred", "false", "true"]
    assert rows[0].split()[0] == "false"
    assert rows[1].split()[0] == "true"
    for row in rows:
        assert len(row.split()) == 3
        for value in row.split()[1:]:
            assert int(value) >= 0

    network, meta = load_model(str(model))
    data = load_dataset(str(DEFAULT_DATASET), classes=list(meta.classes))
    predicted = predict_classes(network, data.x)
    true_index = [int(value) for value in data.y_idx]
    expected = [[0, 0], [0, 0]]
    for true_value, predicted_value in zip(true_index, predicted):
        expected[true_value][int(predicted_value)] += 1
    printed = [[int(value) for value in row.split()[1:]] for row in rows]
    assert printed == expected


def test_evaluate_without_the_confusion_matrix(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The matrix is only printed when it is asked for."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    capsys.readouterr()

    assert (
        cli.main(
            [
                "evaluate",
                str(DEFAULT_DATASET),
                "--model",
                str(model),
                "--no-input",
            ]
        )
        == 0
    )
    assert "true\\pred" not in capsys.readouterr().out


def test_evaluate_with_an_unknown_label_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Every label of the dataset must be a class of the model."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    dataset = tmp_path / "other.csv"
    _write_csv(dataset, ["x1,x2,label", "0,0,maybe", "1,1,true"])
    capsys.readouterr()

    code = cli.main(
        ["evaluate", str(dataset), "--model", str(model), "--no-input"]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "maybe" in captured.err
    assert "Accuracy" not in captured.out


def test_evaluate_with_wrong_inputs_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The number of dataset inputs must match the model."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    dataset = tmp_path / "wide.csv"
    _write_csv(dataset, ["x1,x2,x3,label", "0,0,0,false", "1,1,1,true"])
    capsys.readouterr()

    code = cli.main(
        ["evaluate", str(dataset), "--model", str(model), "--no-input"]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "inputs" in captured.err


def test_evaluate_without_a_model_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``evaluate`` never creates a model."""
    model = tmp_path / "missing.npz"
    code = cli.main(
        ["evaluate", str(DEFAULT_DATASET), "--model", str(model), "--no-input"]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "init" in captured.err
    assert not model.exists()


def test_run_with_a_vector_prints_the_winning_class(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The default output is the winning class and its value."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    capsys.readouterr()

    code = cli.main(
        ["run", "--vector", "0,1", "--model", str(model), "--no-input"]
    )
    out = capsys.readouterr().out.strip()
    assert code == 0
    parts = out.split()
    assert parts[0] in ("false", "true")
    assert len(parts) == 2
    assert parts[1].count(".") == 1
    assert len(parts[1].split(".")[1]) == 3


def test_run_with_show_all_prints_every_class(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``--show-all`` prints one line per class, in class order."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    capsys.readouterr()

    code = cli.main(
        [
            "run",
            "--vector",
            "0,1",
            "--model",
            str(model),
            "--show-all",
            "--no-input",
        ]
    )
    out = capsys.readouterr().out.strip().splitlines()
    assert code == 0
    assert len(out) == 2
    names = [line.split()[0] for line in out]
    values = [line.split()[1] for line in out]
    assert names == ["false", "true"]
    for value in values:
        assert len(value.split(".")[1]) == 3


def test_run_with_a_wrong_vector_length_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The vector needs exactly as many values as the model has inputs."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    capsys.readouterr()

    code = cli.main(
        ["run", "--vector", "1,2,3", "--model", str(model), "--no-input"]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "3" in captured.err
    assert "2" in captured.err


def test_run_with_a_non_numeric_vector_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Every value of the vector must be a number."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    capsys.readouterr()

    code = cli.main(
        ["run", "--vector", "0,abc", "--model", str(model), "--no-input"]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "abc" in captured.err


def test_run_with_an_image_on_an_image_model(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """An image of the stored size is accepted."""
    folder = tmp_path / "pictures"
    folder.mkdir()
    _write_png(folder / "a.png", 8)
    _write_png(folder / "b.png", 8)
    model = tmp_path / "images.npz"
    _init_model(model, dataset=folder, size="8x8")
    picture = _write_png(tmp_path / "one.png", 8)
    capsys.readouterr()

    code = cli.main(
        ["run", "--image", str(picture), "--model", str(model), "--no-input"]
    )
    out = capsys.readouterr().out.strip()
    assert code == 0
    assert out.split()[0] in ("a", "b")


def test_run_with_an_image_of_the_wrong_size_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """A wrong size is an error when ``--resize`` is not given."""
    folder = tmp_path / "pictures"
    folder.mkdir()
    _write_png(folder / "a.png", 8)
    _write_png(folder / "b.png", 8)
    model = tmp_path / "images.npz"
    _init_model(model, dataset=folder, size="8x8")
    picture = _write_png(tmp_path / "small.png", 4)
    capsys.readouterr()

    code = cli.main(
        ["run", "--image", str(picture), "--model", str(model), "--no-input"]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "8x8" in captured.err


def test_run_with_resize_accepts_a_wrong_size(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``--resize`` stretches the image to the size of the model."""
    folder = tmp_path / "pictures"
    folder.mkdir()
    _write_png(folder / "a.png", 8)
    _write_png(folder / "b.png", 8)
    model = tmp_path / "images.npz"
    _init_model(model, dataset=folder, size="8x8")
    picture = _write_png(tmp_path / "small.png", 4)
    capsys.readouterr()

    code = cli.main(
        [
            "run",
            "--image",
            str(picture),
            "--model",
            str(model),
            "--resize",
            "--no-input",
        ]
    )
    out = capsys.readouterr().out.strip()
    assert code == 0
    assert out.split()[0] in ("a", "b")


def test_run_with_both_inputs_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``--image`` and ``--vector`` cannot be used together."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    picture = _write_png(tmp_path / "one.png", 4)
    capsys.readouterr()

    code = cli.main(
        [
            "run",
            "--image",
            str(picture),
            "--vector",
            "0,1",
            "--model",
            str(model),
            "--no-input",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "not both" in captured.err


def test_run_without_an_input_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """One of ``--image`` and ``--vector`` is required."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    capsys.readouterr()

    code = cli.main(["run", "--model", str(model), "--no-input"])
    captured = capsys.readouterr()
    assert code == 1
    assert "image" in captured.err
    assert "vector" in captured.err


def test_run_without_a_model_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``run`` needs an existing model file."""
    model = tmp_path / "missing.npz"
    code = cli.main(
        ["run", "--vector", "0,1", "--model", str(model), "--no-input"]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "init" in captured.err
    assert not model.exists()


def test_run_with_an_image_on_a_vector_model_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """The kind of the input must match the kind of the model."""
    model = tmp_path / "xor.npz"
    _init_model(model)
    picture = _write_png(tmp_path / "one.png", 4)
    capsys.readouterr()

    code = cli.main(
        ["run", "--image", str(picture), "--model", str(model), "--no-input"]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "image" in captured.err
    assert "vector" in captured.err


def test_run_with_a_vector_on_an_image_model_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """A vector cannot be used with an image model."""
    folder = tmp_path / "pictures"
    folder.mkdir()
    _write_png(folder / "a.png", 8)
    _write_png(folder / "b.png", 8)
    model = tmp_path / "images.npz"
    _init_model(model, dataset=folder, size="8x8")
    capsys.readouterr()

    code = cli.main(
        ["run", "--vector", "0,1", "--model", str(model), "--no-input"]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "image" in captured.err
    assert "vector" in captured.err


@pytest.mark.parametrize("name", ["evaluate", "run"])
def test_the_new_commands_are_registered(name: str) -> None:
    """Every command of DOCS.md 4 has a handler."""
    assert name in cli.COMMANDS
