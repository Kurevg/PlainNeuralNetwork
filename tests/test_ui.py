"""Tests for the interactive helpers in ``plainnn.ui``."""

from __future__ import annotations

from typing import Any, List

import builtins

import pytest

from plainnn import ui
from plainnn.ui import (
    CliError,
    MissingParameters,
    ParamSpec,
    ask_choice,
    ask_number,
    ask_text,
    confirm,
    format_config_block,
    format_dataset_summary,
    is_interactive,
    require_confirmation,
    resolve_params,
)


class FakeInput:
    """Replacement for the built-in ``input`` returning queued answers."""

    def __init__(self, answers: list) -> None:
        """Store the answers that are returned one by one.

        Args:
            answers: The queued answers.
        """
        self.answers = list(answers)
        self.prompts: list = []

    def __call__(self, prompt: str = "") -> str:
        """Return the next queued answer.

        Args:
            prompt: The prompt shown to the user.

        Returns:
            The next answer.

        Raises:
            AssertionError: If no answers are left.
        """
        self.prompts.append(prompt)
        if not self.answers:
            raise AssertionError("no more answers queued for prompt: " + prompt)
        return self.answers.pop(0)


@pytest.fixture
def fake_input(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Return a factory that installs a fake ``input``."""
    def install(answers: List[str]) -> FakeInput:
        """Install a fake ``input`` that returns the given answers."""
        fake = FakeInput(answers)
        monkeypatch.setattr(builtins, "input", fake)
        return fake
    return install


def test_is_interactive_uses_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both stdin and stdout must be terminals for an interactive session."""
    monkeypatch.setattr(ui.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(ui.sys.stdout, "isatty", lambda: True, raising=False)
    assert is_interactive() is True

    monkeypatch.setattr(ui.sys.stdin, "isatty", lambda: False, raising=False)
    monkeypatch.setattr(ui.sys.stdout, "isatty", lambda: True, raising=False)
    assert is_interactive() is False

    monkeypatch.setattr(ui.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(ui.sys.stdout, "isatty", lambda: False, raising=False)
    assert is_interactive() is False


def test_ask_text_uses_default_on_empty(fake_input: Any) -> None:
    """An empty answer returns the default, typed text is returned as is."""
    fake = fake_input(["", "  typed  "])
    assert ask_text("Path", "default.csv") == "default.csv"
    assert ask_text("Path", "default.csv") == "typed"
    assert "default.csv" in fake.prompts[0]


def test_ask_choice_default_and_retry(fake_input: Any) -> None:
    """Enter takes the default and invalid numbers ask again."""
    fake = fake_input(["", "9", "2"])
    assert ask_choice("Hidden activation", ["sigmoid", "tanh", "relu"], 0) == "sigmoid"
    assert ask_choice("Hidden activation", ["sigmoid", "tanh", "relu"], 0) == "tanh"
    assert len(fake.prompts) == 3
    assert "1) sigmoid" in fake.prompts[0]
    assert "[1]" in fake.prompts[0]


def test_ask_number_validates_kind(fake_input: Any) -> None:
    """Invalid numbers ask again and the default is used on empty input."""
    fake = fake_input(["abc", "7"])
    assert ask_number("Epochs", 100, "int") == 7
    assert len(fake.prompts) == 2

    fake_input([""])
    assert ask_number("Epochs", 100, "int") == 100

    fake_input(["1.5"])
    assert ask_number("Rate", 0.1, "float") == 1.5

    with pytest.raises(ValueError):
        ask_number("Epochs", 100, "str")


def test_confirm_defaults(fake_input: Any) -> None:
    """The default is used on empty input and the marker shows the default."""
    fake = fake_input([""])
    assert confirm("Create model?", True) is True
    assert "(Y/n)" in fake.prompts[0]

    fake_input([""])
    assert confirm("Overwrite?", False) is False

    fake = fake_input(["y"])
    assert confirm("Create model?", False) is True
    assert "(y/N)" in fake.prompts[0]

    fake_input(["n"])
    assert confirm("Create model?", True) is False

    fake = fake_input(["maybe", "yes"])
    assert confirm("Create model?", True) is True
    assert len(fake.prompts) == 2


def test_resolve_params_asks_when_interactive(fake_input: Any) -> None:
    """Missing optional values are asked for in an interactive session."""
    fake_input(["chosen.csv"])
    specs = [ParamSpec(name="dataset", prompt="Dataset", default="default.csv")]
    values = resolve_params({}, specs, interactive=True, no_input=False)
    assert values["dataset"] == "chosen.csv"


def test_resolve_params_uses_default_with_no_input(fake_input: Any) -> None:
    """``--no-input`` disables the questions and uses the defaults."""
    fake = fake_input([])
    specs = [ParamSpec(name="dataset", prompt="Dataset", default="default.csv")]
    values = resolve_params({}, specs, interactive=True, no_input=True)
    assert values["dataset"] == "default.csv"
    assert fake.prompts == []


def test_resolve_params_uses_default_without_tty(fake_input: Any) -> None:
    """Without a terminal the behavior is the same as with ``--no-input``."""
    fake = fake_input([])
    specs = [ParamSpec(name="dataset", prompt="Dataset", default="default.csv")]
    values = resolve_params({}, specs, interactive=False, no_input=False)
    assert values["dataset"] == "default.csv"
    assert fake.prompts == []


def test_resolve_params_keeps_given_values(fake_input: Any) -> None:
    """Values that are already known are never asked for."""
    fake = fake_input([])
    specs = [ParamSpec(name="dataset", prompt="Dataset", default="default.csv")]
    values = resolve_params({"dataset": "given.csv"}, specs, interactive=True)
    assert values["dataset"] == "given.csv"
    assert fake.prompts == []


def test_resolve_params_reports_all_missing(fake_input: Any) -> None:
    """Every missing required parameter is listed in the error."""
    fake_input([])
    specs = [
        ParamSpec(name="model", prompt="Model file", required=True),
        ParamSpec(name="dataset", prompt="Dataset", required=True),
        ParamSpec(name="epochs", prompt="Epochs", default=100),
    ]
    with pytest.raises(MissingParameters) as excinfo:
        resolve_params({}, specs, interactive=False, no_input=False)
    assert excinfo.value.names == ["model", "dataset"]
    assert isinstance(excinfo.value, CliError)
    assert "model" in str(excinfo.value)
    assert "dataset" in str(excinfo.value)


def test_require_confirmation_rows(fake_input: Any) -> None:
    """The table of DOCS.md 4.2 is implemented."""
    fake_input([""])
    assert require_confirmation("Create model?", True, False, True) is True

    fake_input([""])
    assert require_confirmation("Model file exists. Overwrite?", False, False, True) is False

    assert require_confirmation("Create model?", True, True, False) is True
    assert require_confirmation("Create model?", False, True, False) is True

    with pytest.raises(CliError):
        require_confirmation("Create model?", True, False, False)
    with pytest.raises(CliError):
        require_confirmation("Model file exists. Overwrite?", False, False, False)
    with pytest.raises(CliError):
        require_confirmation("Save weights to model.npz?", True, False, False)


def test_format_helpers_delegate() -> None:
    """The format helpers delegate to the network and the dataset."""

    class FakeNetwork:
        def describe(self) -> str:
            """Check that describe."""
            return "Network: 2 -> 2"

    class FakeDataset:
        def summary(self) -> str:
            """Check that summary."""
            return "Dataset: data.csv | 4 samples"

    assert format_config_block(FakeNetwork()) == "Network: 2 -> 2"
    assert format_dataset_summary(FakeDataset()) == "Dataset: data.csv | 4 samples"
