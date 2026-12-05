"""Tests for the command-line infrastructure of ``cli.py``."""

from __future__ import annotations

import argparse

import pytest

import cli
from plainnn.ui import CliError


def test_parser_has_all_commands() -> None:
    """Every command of DOCS.md 4 has a subparser."""
    parser = cli.build_parser()
    for name in ("init", "train", "evaluate", "run", "info"):
        args = parser.parse_args([name])
        assert args.command == name


def test_shared_options_are_available() -> None:
    """The shared option groups are added to the subparsers."""
    parser = cli.build_parser()
    args = parser.parse_args(
        ["train", "--model", "m.npz", "--yes", "--no-input", "--resize", "--label-from", "folder"]
    )
    assert args.model == "m.npz"
    assert args.yes is True
    assert args.no_input is True
    assert args.resize is True
    assert args.label_from == "folder"


def test_option_helpers_can_be_used_on_a_standalone_parser() -> None:
    """The helpers work on any parser."""
    parser = argparse.ArgumentParser()
    cli.add_model_option(parser)
    cli.add_common_flags(parser)
    cli.add_dataset_loading_options(parser)
    args = parser.parse_args(["--model", "m.npz"])
    assert args.model == "m.npz"
    assert args.yes is False
    assert args.no_input is False
    assert args.resize is False
    assert args.label_from == "name"


def test_no_command_prints_help_and_returns_two(capsys: pytest.CaptureFixture) -> None:
    """Without a command the help text is printed and the code is 2."""
    code = cli.main([])
    assert code == 2
    assert "usage" in capsys.readouterr().out.lower()


def test_run_command_returns_zero_on_success(capsys: pytest.CaptureFixture) -> None:
    """A successful command returns 0 without printing an error."""
    calls = []

    def handler(args) -> None:
        """Check that handler."""
        calls.append(args)

    assert cli.run_command(handler, "value") == 0
    assert calls == ["value"]
    assert capsys.readouterr().err == ""


def test_run_command_turns_cli_error_into_message(capsys: pytest.CaptureFixture) -> None:
    """A CliError is printed to stderr without a traceback."""
    def handler(args) -> None:
        """Check that handler."""
        raise CliError("something went wrong")

    assert cli.run_command(handler, None) == 1
    captured = capsys.readouterr()
    assert captured.err.strip() == "Error: something went wrong"
    assert captured.out == ""


@pytest.mark.parametrize(
    "error",
    [ValueError("bad value"), FileNotFoundError("no such file")],
)
def test_run_command_handles_expected_errors(error: Exception, capsys: pytest.CaptureFixture) -> None:
    """ValueError and FileNotFoundError are user errors as well."""
    def handler(args) -> None:
        """Check that handler."""
        raise error

    assert cli.run_command(handler, None) == 1
    assert capsys.readouterr().err.startswith("Error: ")


def test_run_command_does_not_swallow_unexpected_errors() -> None:
    """Unexpected exceptions are not swallowed."""
    def handler(args) -> None:
        """Check that handler."""
        raise KeyError("unexpected")

    with pytest.raises(KeyError):
        cli.run_command(handler, None)


def test_main_reports_cli_error_from_a_command(capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """A command raising CliError makes main return 1 and print the message."""
    def handler(args) -> None:
        """Check that handler."""
        raise CliError("missing required parameters: model")

    monkeypatch.setitem(cli.COMMANDS, "info", handler)
    assert cli.main(["info", "--model", "m.npz"]) == 1
    captured = capsys.readouterr()
    assert captured.err.strip() == "Error: missing required parameters: model"
    assert captured.out == ""


def test_main_returns_zero_for_a_successful_command(capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """A command that does nothing succeeds."""
    seen = []

    def handler(args) -> None:
        """Check that handler."""
        seen.append(args.command)

    monkeypatch.setitem(cli.COMMANDS, "info", handler)
    assert cli.main(["info", "--model", "m.npz"]) == 0
    assert seen == ["info"]
    assert capsys.readouterr().err == ""
