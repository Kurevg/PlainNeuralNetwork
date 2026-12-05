"""Tests for the quick start of ``README.md`` (DOCS.md 2.3, 12 item 9)."""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

import cli
from plainnn import plotting
from plainnn.storage.model_io import load_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
README = PROJECT_ROOT / "README.md"
EXAMPLE_DATASET = PROJECT_ROOT / "dataset_example.csv"

XOR_SECTION = "Try it in 2 minutes: XOR"
IMAGES_SECTION = "Try it on your own images"

ACCURACY_PATTERN = re.compile(r"Accuracy:\s*([0-9.]+)%")
SCORE_PATTERN = re.compile(r"^(\S+)\s+([0-9.]+)$")


class FakeProcess:
    """Minimal stand-in for a plot process."""

    def is_alive(self) -> bool:
        """Return False: the stub never stays alive."""
        return False

    def terminate(self) -> None:
        """Do nothing: the stub has nothing to terminate."""

    def join(self, timeout=None) -> None:
        """Do nothing: the stub finishes immediately."""


def _readme_text() -> str:
    """Return the text of ``README.md``."""
    return README.read_text(encoding="utf-8")


def _section_lines(title: str) -> List[str]:
    """Return the lines of a ``README.md`` section.

    Args:
        title: The heading text of the section.

    Returns:
        The lines of the section, without the heading itself.

    Raises:
        ValueError: If the section is not found.
    """
    lines = _readme_text().splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.strip() == "## " + title:
            start = index + 1
            break
    if start is None:
        raise ValueError("section not found in README.md: " + title)
    end = len(lines)
    for index in range(start, len(lines)):
        if lines[index].startswith("## "):
            end = index
            break
    return lines[start:end]


def _command_lines(title: str) -> List[str]:
    """Return the ``python cli.py`` lines of a section.

    Args:
        title: The heading text of the section.

    Returns:
        The command lines, in the order they appear.
    """
    commands = []
    for line in _section_lines(title):
        stripped = line.strip()
        if not stripped.startswith("python cli.py"):
            continue
        if len(shlex.split(stripped)) <= 2:
            continue
        commands.append(stripped)
    return commands


def _command_arguments(line: str) -> List[str]:
    """Convert a ``python cli.py ...`` line into command line arguments.

    Args:
        line: The command line of the README.

    Returns:
        The arguments without the interpreter and the script name.
    """
    parts = shlex.split(line)
    return parts[2:]


def _run(command: str, arguments: List[str], root: Path, capsys: pytest.CaptureFixture) -> Tuple[int, str]:
    """Run one command in ``root`` and return its exit code and output.

    Args:
        command: The name of the command.
        arguments: The arguments of the command.
        root: The working directory of the command.
        capsys: The pytest capture fixture.

    Returns:
        A pair ``(exit_code, output)``.
    """
    previous = os.getcwd()
    os.chdir(str(root))
    try:
        code = cli.main([command] + arguments)
    finally:
        os.chdir(previous)
    return code, capsys.readouterr().out


def _parse_scores(output: str) -> Dict[str, float]:
    """Return the scores of a ``run --show-all`` output.

    Args:
        output: The printed output of the command.

    Returns:
        A mapping from the class name to its value.
    """
    scores = {}
    for line in output.splitlines():
        match = SCORE_PATTERN.match(line.strip())
        if match is not None:
            scores[match.group(1)] = float(match.group(2))
    return scores


def test_readme_xor_sequence_reaches_full_accuracy(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The XOR commands of the README run and reach 100% accuracy."""
    commands = _command_lines(XOR_SECTION)
    assert commands, "no python cli.py commands found in the XOR section"

    (tmp_path / EXAMPLE_DATASET.name).write_bytes(EXAMPLE_DATASET.read_bytes())

    outputs = []
    for line in commands:
        arguments = _command_arguments(line)
        if arguments[0] in ("init", "train"):
            arguments = arguments + ["--yes"]
        code, output = _run(arguments[0], arguments[1:], tmp_path, capsys)
        outputs.append(output)
        assert code == 0, "command failed: {0}".format(line)

    assert (tmp_path / "xor.npz").exists()

    accuracy_text = ""
    for output in outputs:
        match = ACCURACY_PATTERN.search(output)
        if match is not None:
            accuracy_text = match.group(1)
    assert accuracy_text == "100.0", "the XOR model did not reach 100% accuracy"

    for vector, expected in (
        ("0,0", "false"),
        ("0,1", "true"),
        ("1,0", "true"),
        ("1,1", "false"),
    ):
        code, output = _run(
            "run",
            ["--vector", vector, "--model", "xor.npz", "--show-all"],
            tmp_path,
            capsys,
        )
        assert code == 0
        scores = _parse_scores(output)
        assert scores, "no scores in the run output"
        winner = max(scores, key=lambda name: scores[name])
        assert winner == expected, "wrong answer for {0}: {1}".format(vector, output)


def _write_digit(path: Path, value: int, size: int = 8) -> None:
    """Write a small PNG that looks like a digit.

    Args:
        path: The path of the file to write.
        value: The digit the picture shows.
        size: The width and the height of the picture.
    """
    from PIL import Image

    picture = Image.new("L", (size, size), 255)
    pixels = picture.load()
    rows = {
        0: ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
        1: ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
        2: ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
        3: ("11111", "00010", "00100", "00010", "00001", "10001", "01110"),
    }
    pattern = rows[value]
    for y, line in enumerate(pattern):
        for x, symbol in enumerate(line):
            if symbol == "1":
                pixels[x + 1, y + 1] = 0
    picture.save(str(path))


def test_readme_images_sequence_runs(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """The commands of the "own images" section run on small pictures."""
    pytest.importorskip("matplotlib")
    monkeypatch.setattr(plotting, "_start_process", lambda target, args: FakeProcess())
    images = tmp_path / "images"
    images.mkdir()
    for value in range(4):
        _write_digit(images / "{0}.png".format(value), value)
    my_digit = tmp_path / "my_digit.png"
    _write_digit(my_digit, 1)

    commands = _command_lines(IMAGES_SECTION)
    assert commands, "no python cli.py commands found in the images section"

    for line in commands:
        arguments = _command_arguments(line)
        rewritten = []
        for argument in arguments:
            if argument == "path/to/images":
                rewritten.append(str(images))
            elif argument == "32x32":
                rewritten.append("8x8")
            elif argument == "my_digit.png":
                rewritten.append(str(my_digit))
            else:
                rewritten.append(argument)
        if rewritten[0] in ("init", "train"):
            rewritten = rewritten + ["--yes"]
        code, _ = _run(rewritten[0], rewritten[1:], tmp_path, capsys)
        assert code == 0, "command failed: {0}".format(line)

    assert (tmp_path / "digits.npz").exists()
    network, meta = load_model(str(tmp_path / "digits.npz"))
    assert network.layer_sizes[0] == 64
    assert meta.input_kind == "image"


def test_init_without_dataset_uses_the_example_next_to_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``init`` finds ``dataset_example.csv`` next to ``cli.py``."""
    monkeypatch.chdir(tmp_path)
    model = tmp_path / "xor.npz"
    code = cli.main(["init", "--model", str(model), "--yes"])
    output = capsys.readouterr().out
    assert code == 0
    assert EXAMPLE_DATASET.name in output
    assert model.exists()

    network, meta = load_model(str(model))
    assert list(network.layer_sizes) == [2, 20, 20, 2]
    assert list(meta.classes) == ["false", "true"]
