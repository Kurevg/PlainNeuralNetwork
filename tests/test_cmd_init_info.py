"""Tests for the ``init`` and ``info`` commands (DOCS.md 6.1 and 6.5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import pytest

import cli
from plainnn.storage.model_io import load_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "dataset_example.csv"


def _write_images(directory: Path, size: int = 8) -> None:
    """Write two small images with different names into a directory.

    Args:
        directory: The directory that receives the images.
        size: The width and height of the images.
    """
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (size, size), (255, 255, 255)).save(str(directory / "a.png"))
    Image.new("RGB", (size, size), (0, 0, 0)).save(str(directory / "b.png"))


def test_init_with_default_dataset(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``init`` without a dataset uses the example CSV next to ``cli.py``."""
    model = tmp_path / "model.npz"
    code = cli.main(["init", "--model", str(model), "--yes"])
    captured = capsys.readouterr()
    assert code == 0
    assert model.is_file()
    assert "dataset_example.csv" in captured.out
    assert "4 samples" in captured.out
    assert "inputs: 2" in captured.out
    assert "outputs: 2" in captured.out
    assert "Network:            2 -> 20 -> 20 -> 2" in captured.out
    assert "Hidden activation:  sigmoid" in captured.out
    assert "Output:             sigmoid + MSE loss (fixed pair)" in captured.out
    assert "Seed:" in captured.out


def test_init_with_all_parameters(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Every network option is accepted and shows up in the configuration."""
    model = tmp_path / "model.npz"
    code = cli.main(
        [
            "init",
            str(DEFAULT_DATASET),
            "--model",
            str(model),
            "--hidden",
            "4",
            "6",
            "--activation",
            "relu",
            "--output",
            "softmax",
            "--init",
            "he",
            "--seed",
            "1234",
            "--yes",
            "--no-input",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "Network:            2 -> 4 -> 6 -> 2" in captured.out
    assert "Hidden activation:  relu" in captured.out
    assert "Output:             softmax + cross-entropy loss (fixed pair)" in captured.out
    assert "Seed: 1234" in captured.out


def test_model_file_holds_classes_sizes_and_seed(tmp_path: Path) -> None:
    """The stored metadata describes the created model."""
    model = tmp_path / "model.npz"
    code = cli.main(
        [
            "init",
            "--model",
            str(model),
            "--hidden",
            "3",
            "--seed",
            "77",
            "--yes",
            "--no-input",
        ]
    )
    assert code == 0
    network, meta = load_model(str(model))
    assert meta.layer_sizes == [2, 3, 2]
    assert meta.classes == ["false", "true"]
    assert meta.seed == 77
    assert meta.trained_epochs == 0
    assert meta.input_kind == "vector"
    assert meta.image_size is None
    assert meta.invert is False
    assert network.layer_sizes == [2, 3, 2]


def test_seed_is_generated_and_stored(tmp_path: Path) -> None:
    """A model without ``--seed`` still stores a seed."""
    model = tmp_path / "model.npz"
    assert cli.main(["init", "--model", str(model), "--yes", "--no-input"]) == 0
    _, meta = load_model(str(model))
    assert meta.seed is not None
    assert isinstance(meta.seed, int)


def test_overwrite_with_yes(tmp_path: Path) -> None:
    """``--yes`` overwrites an existing model file."""
    model = tmp_path / "model.npz"
    assert cli.main(["init", "--model", str(model), "--yes", "--no-input"]) == 0
    assert cli.main(
        ["init", "--model", str(model), "--yes", "--no-input", "--hidden", "5"]
    ) == 0
    _, meta = load_model(str(model))
    assert meta.layer_sizes == [2, 5, 2]


def test_overwrite_declined_by_the_user(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """Answering ``n`` leaves the existing file unchanged."""
    model = tmp_path / "model.npz"
    assert cli.main(["init", "--model", str(model), "--yes", "--no-input"]) == 0
    before = model.read_bytes()

    def fake_input(prompt: str = "") -> str:
        """Check that fake input."""
        if "Overwrite?" in prompt:
            return "n"
        return ""

    monkeypatch.setattr("builtins.input", fake_input)
    code = cli.main(["init", "--model", str(model)])
    captured = capsys.readouterr()
    assert code == 0
    assert model.read_bytes() == before
    assert "unchanged" in captured.out


def test_overwrite_without_terminal_and_without_yes(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Without a terminal the confirmation cannot be asked."""
    model = tmp_path / "model.npz"
    assert cli.main(["init", "--model", str(model), "--yes", "--no-input"]) == 0
    code = cli.main(["init", "--model", str(model)])
    captured = capsys.readouterr()
    assert code == 1
    assert "--yes" in captured.err


def test_init_of_an_image_dataset_stores_preprocessing(tmp_path: Path) -> None:
    """The image size and the inversion are stored in the model."""
    images = tmp_path / "images"
    _write_images(images)
    model = tmp_path / "model.npz"
    code = cli.main(
        [
            "init",
            str(images),
            "--model",
            str(model),
            "--size",
            "8x8",
            "--invert",
            "--yes",
            "--no-input",
        ]
    )
    assert code == 0
    _, meta = load_model(str(model))
    assert meta.input_kind == "image"
    assert meta.image_size == (8, 8)
    assert meta.invert is True
    assert meta.layer_sizes == [64, 20, 20, 2]


def test_info_prints_the_facts_of_a_model(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``info`` shows the configuration, the classes and the seed."""
    model = tmp_path / "model.npz"
    assert (
        cli.main(
            [
                "init",
                "--model",
                str(model),
                "--hidden",
                "3",
                "--seed",
                "99",
                "--yes",
                "--no-input",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert cli.main(["info", "--model", str(model)]) == 0
    out = capsys.readouterr().out
    assert "Format version: 1" in out
    assert "Network:            2 -> 3 -> 2" in out
    assert "Hidden activation:  sigmoid" in out
    assert "Output:             sigmoid + MSE loss (fixed pair)" in out
    assert "Parameters:" in out
    assert "Classes: false, true" in out
    assert "Input kind: vector" in out
    assert "Initialization: xavier" in out
    assert "Seed: 99" in out
    assert "Trained epochs: 0" in out


def test_info_of_a_missing_file_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """A missing model file gives a short error and the code 1."""
    code = cli.main(["info", "--model", str(tmp_path / "missing.npz")])
    captured = capsys.readouterr()
    assert code == 1
    assert "missing.npz" in captured.err


def test_info_without_model_is_an_error(capsys: pytest.CaptureFixture) -> None:
    """``info`` needs a model file."""
    code = cli.main(["info", "--no-input"])
    captured = capsys.readouterr()
    assert code == 1
    assert "model" in captured.err


def test_init_without_model_is_an_error(capsys: pytest.CaptureFixture) -> None:
    """``init`` needs a model file."""
    code = cli.main(["init", "--no-input"])
    captured = capsys.readouterr()
    assert code == 1
    assert "model" in captured.err
