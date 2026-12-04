"""Smoke tests for the project scaffold."""

from __future__ import annotations

from pathlib import Path

import pytest

import cli
import plainnn


def test_help_exits_with_zero() -> None:
    """`main(["--help"])` must exit through SystemExit with code 0."""
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])
    assert excinfo.value.code == 0


def test_example_dataset_exists_next_to_cli() -> None:
    """The example dataset must live next to cli.py and contain four rows."""
    dataset_path = Path(cli.__file__).with_name("dataset_example.csv")
    assert dataset_path.exists()
    lines = dataset_path.read_text(encoding="utf-8").splitlines()
    data_rows = [line for line in lines[1:] if line.strip()]
    assert len(data_rows) == 4


def test_package_version() -> None:
    """The package exposes a version string."""
    assert plainnn.__version__ == "0.1.0"
