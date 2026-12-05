"""Tests for the interactive menu of ``cli.py`` (DOCS.md 5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Sequence

import pytest

import cli
from plainnn import plotting


class ScriptedInput:
    """A replacement for ``input`` that replays scripted answers."""

    def __init__(self, answers: Sequence[str]) -> None:
        """Store the answers that are returned one after another.

        Args:
            answers: The answers, in the order they are asked for.
        """
        self.answers: List[str] = list(answers)
        self.prompts: List[str] = []

    def __call__(self, prompt: str = "") -> str:
        """Return the next scripted answer.

        Args:
            prompt: The question shown to the user.

        Returns:
            The next answer of the script.

        Raises:
            AssertionError: When the script has no answer left.
        """
        self.prompts.append(prompt)
        if not self.answers:
            raise AssertionError("unexpected question: {0!r}".format(prompt))
        return self.answers.pop(0)

    def count(self, text: str) -> int:
        """Return how many questions contain the given text.

        Args:
            text: The text to look for.

        Returns:
            The number of matching questions.
        """
        return len([prompt for prompt in self.prompts if text in prompt])


class FakeProcess:
    """Minimal stand-in for multiprocessing.Process."""

    def __init__(self, alive: bool = True) -> None:
        """Create the stand-in.

        Args:
            alive: True when the process is still running.
        """
        self.alive = alive
        self.terminated = False
        self.joined = False

    def is_alive(self) -> bool:
        """Return True when the process is still running."""
        return self.alive

    def terminate(self) -> None:
        """Stop the process."""
        self.terminated = True
        self.alive = False

    def join(self, timeout: Any = None) -> None:
        """Wait for the process to end."""
        self.joined = True


class InputInstaller:
    """Installs a scripted ``input`` into the running session."""

    def __init__(self, monkeypatch: Any) -> None:
        """Store the monkeypatch fixture.

        Args:
            monkeypatch: The pytest fixture used to replace ``input``.
        """
        self._monkeypatch = monkeypatch

    def __call__(self, answers: Sequence[str]) -> ScriptedInput:
        """Replace ``input`` with the given answers.

        Args:
            answers: The answers of the script.

        Returns:
            The installed scripted input.
        """
        replacement = ScriptedInput(answers)
        self._monkeypatch.setattr("builtins.input", replacement)
        return replacement


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> InputInstaller:
    """Install a scripted ``input`` and an interactive session.

    Args:
        monkeypatch: The pytest fixture used to replace functions.

    Returns:
        An installer that puts the scripted answers in place.
    """
    monkeypatch.setattr(cli, "is_interactive", lambda: True)
    monkeypatch.setattr("plainnn.ui.is_interactive", lambda: True)
    return InputInstaller(monkeypatch)


def _full_script(model: Path) -> List[str]:
    """Return the answers of a full menu session.

    Args:
        model: The path of the model file.

    Returns:
        The answers of the session.
    """
    return [
        # 1. create the model
        "1",
        "",  # dataset path (default)
        str(model),
        "",  # hidden layer sizes
        "",  # hidden activation
        "",  # output activation
        "",  # weight initialization
        "",  # seed
        "y",  # create the model?
        # 2. train
        "2",
        "",  # dataset path (default)
        "1",  # show the loss curve in a window: no
        "",  # learning rate
        "2",  # epochs
        "",  # batch size
        "",  # log every
        "y",  # save the weights?
        # 3. evaluate
        "3",
        "",  # dataset path (default)
        "1",  # print the confusion matrix: no
        # 4. run one input
        "4",
        "2",  # input kind: vector
        "0,1",  # vector values
        # 5. model info
        "5",
        # exit
        "0",
    ]


def test_menu_creates_trains_evaluates_runs_and_infos(
    tmp_path: Path, capsys: pytest.CaptureFixture, scripted: InputInstaller
) -> None:
    """A full menu session runs every command and leaves with 0."""
    model = tmp_path / "xor.npz"
    answers = scripted(_full_script(model))

    assert cli.run_menu() == 0
    captured = capsys.readouterr()

    assert model.exists()
    assert "Model saved to" in captured.out
    assert "Accuracy:" in captured.out
    assert captured.err == ""
    assert answers.count("Model file") == 1


def test_menu_shows_the_numbered_items_and_the_current_model(
    tmp_path: Path, capsys: pytest.CaptureFixture, scripted: InputInstaller
) -> None:
    """The menu shows the items of DOCS.md 5 and the current model."""
    model = tmp_path / "xor.npz"
    scripted(_full_script(model))

    cli.run_menu()
    captured = capsys.readouterr()

    assert "Current model: (none)" in captured.out
    assert "1. Create model (init)" in captured.out
    assert "2. Train" in captured.out
    assert "3. Evaluate" in captured.out
    assert "4. Run one input" in captured.out
    assert "5. Model info" in captured.out
    assert "6. Select model file" in captured.out
    assert "0. Exit" in captured.out
    assert "Current model: {0}".format(model) in captured.out


def test_menu_remembers_the_dataset_path(tmp_path: Path, capsys: pytest.CaptureFixture, scripted: InputInstaller) -> None:
    """The dataset path is asked once and offered as the default."""
    model = tmp_path / "xor.npz"
    answers = scripted(_full_script(model))

    cli.run_menu()
    captured = capsys.readouterr()

    assert answers.count("Dataset path") == 3
    assert "Dataset:" in captured.out


def test_menu_item_six_selects_the_model_file(tmp_path: Path, capsys: pytest.CaptureFixture, scripted: InputInstaller) -> None:
    """Item 6 asks for the model file again."""
    model = tmp_path / "xor.npz"
    other = tmp_path / "other.npz"
    answers = scripted(
        [
            "6",
            str(other),
            "5",
            "0",
        ]
    )

    assert cli.run_menu() == 0
    captured = capsys.readouterr()

    assert answers.count("Model file") == 1
    assert "Current model: {0}".format(other) in captured.out


def test_menu_survives_an_error_inside_a_command(tmp_path: Path, capsys: pytest.CaptureFixture, scripted: InputInstaller) -> None:
    """An error of a command is printed and the menu continues."""
    model = tmp_path / "xor.npz"
    scripted(
        [
            # 1. create the model
            "1",
            "",
            str(model),
            "",
            "",
            "",
            "",
            "",
            "y",
            # 4. run one input with a vector of the wrong length
            "4",
            "2",
            "0,1,2",
            # 5. model info still works
            "5",
            "0",
        ]
    )

    assert cli.run_menu() == 0
    captured = capsys.readouterr()

    assert "Error: the vector has 3 values but the model expects 2" in captured.err
    assert "Format version:" in captured.out


def test_menu_closes_the_plot_windows_on_exit(
    tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch, scripted: InputInstaller
) -> None:
    """The plot windows stay open while the menu runs and are closed on exit."""
    pytest.importorskip("matplotlib")
    model = tmp_path / "xor.npz"
    process = FakeProcess()
    monkeypatch.setattr(
        plotting, "show_plot", lambda history, title=None: process
    )

    def fail_wait(processes: Any) -> None:
        """Fail when the menu tries to wait for the plot windows."""
        raise AssertionError("the menu must not wait for the plot windows")

    monkeypatch.setattr(plotting, "wait_for_windows", fail_wait)

    scripted(
        [
            "1",
            "",
            str(model),
            "",
            "",
            "",
            "",
            "",
            "y",
            "2",
            "",
            "2",  # show the loss curve in a window: yes
            "",
            "2",
            "",
            "",
            "y",
            "0",
        ]
    )

    assert cli.run_menu() == 0
    capsys.readouterr()

    assert process.terminated
    assert process.joined


def test_menu_exits_on_end_of_input(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch, scripted: InputInstaller) -> None:
    """A closed input stream leaves the menu cleanly."""
    def raise_eof(prompt: str = "") -> str:
        """Close the input stream.

        Args:
            prompt: The question that would be shown.

        Returns:
            Never returns.

        Raises:
            EOFError: Always.
        """
        raise EOFError(prompt)

    monkeypatch.setattr("builtins.input", raise_eof)

    assert cli.run_menu() == 0


def test_menu_exits_on_keyboard_interrupt(
    tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch, scripted: InputInstaller
) -> None:
    """Ctrl-C leaves the menu cleanly."""
    def raise_interrupt(prompt: str = "") -> str:
        """Interrupt the program.

        Args:
            prompt: The question that would be shown.

        Returns:
            Never returns.

        Raises:
            KeyboardInterrupt: Always.
        """
        raise KeyboardInterrupt(prompt)

    monkeypatch.setattr("builtins.input", raise_interrupt)

    assert cli.run_menu() == 0


def test_main_without_arguments_and_without_a_tty_prints_help(
    capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a terminal the help text is printed and the code is not 0."""
    monkeypatch.setattr(cli, "is_interactive", lambda: False)

    assert cli.main([]) != 0
    captured = capsys.readouterr()
    assert "usage" in captured.out.lower()


def test_main_without_arguments_in_a_terminal_opens_the_menu(
    capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a terminal the menu is opened instead of the help text."""
    calls = []
    monkeypatch.setattr(cli, "is_interactive", lambda: True)
    monkeypatch.setattr(cli, "run_menu", lambda: calls.append("menu") or 0)

    assert cli.main([]) == 0
    assert calls == ["menu"]
    assert "usage" not in capsys.readouterr().out.lower()
