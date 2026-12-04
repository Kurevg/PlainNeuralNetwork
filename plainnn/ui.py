"""Interactive prompts, confirmations and formatted output helpers (DOCS.md 4, 5.2).

This module contains no command logic: it only collects values from the user
and formats text for printing.  All questions go through the built-in
``input`` so that tests can replace it.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

__all__ = [
    "CliError",
    "MissingParameters",
    "ParamSpec",
    "is_interactive",
    "ask_text",
    "ask_choice",
    "ask_number",
    "confirm",
    "resolve_params",
    "require_confirmation",
    "format_config_block",
    "format_dataset_summary",
]


class CliError(Exception):
    """A user-facing error whose message is printed without a traceback."""

    def __init__(self, message: str) -> None:
        """Store the message of the error.

        Args:
            message: Text shown to the user.
        """
        super().__init__(message)
        self.message = message


class MissingParameters(CliError):
    """Raised when required parameters are still missing after resolving them."""

    def __init__(self, names: Sequence[str]) -> None:
        """Store the names of the missing parameters.

        Args:
            names: Names of the parameters that could not be resolved.
        """
        self.names: List[str] = list(names)
        super().__init__("missing required parameters: " + ", ".join(self.names))


@dataclass
class ParamSpec:
    """Description of one parameter that a command may ask for."""

    name: str
    prompt: str
    default: Any = None
    required: bool = False
    choices: Optional[Sequence[str]] = None
    kind: str = "text"


def is_interactive() -> bool:
    """Return True when stdin and stdout are both terminals."""
    try:
        return bool(sys.stdin.isatty()) and bool(sys.stdout.isatty())
    except (AttributeError, ValueError):
        return False


def ask_text(prompt: str, default: Optional[str] = None) -> Optional[str]:
    """Ask for a free text value.

    Args:
        prompt: Question shown to the user.
        default: Value used when the user presses Enter.

    Returns:
        The typed text, or the default when the input is empty.
    """
    if default is None:
        raw = input("{0}: ".format(prompt))
    else:
        raw = input("{0} [{1}]: ".format(prompt, default))
    text = raw.strip()
    if not text:
        return default
    return text


def ask_choice(prompt: str, options: Sequence[str], default_index: int = 0) -> Any:
    """Ask the user to pick one of the given numbered options (DOCS.md 5.2).

    Args:
        prompt: Question shown to the user.
        options: The available options, displayed as ``1) name``.
        default_index: Index of the option used when the user presses Enter.

    Returns:
        The selected option.

    Raises:
        ValueError: If ``options`` is empty or ``default_index`` is invalid.
    """
    if not options:
        raise ValueError("ask_choice needs at least one option")
    if not 0 <= default_index < len(options):
        raise ValueError("default_index is out of range")

    numbered = "  ".join(
        "{0}) {1}".format(number, option) for number, option in enumerate(options, 1)
    )
    header = "{0}: {1}".format(prompt, numbered)
    suffix = " [{0}]:".format(default_index + 1)
    while True:
        raw = input(header + suffix).strip()
        if not raw:
            return options[default_index]
        try:
            number = int(raw)
        except ValueError:
            print("Please enter a number between 1 and {0}.".format(len(options)))
            continue
        if 1 <= number <= len(options):
            return options[number - 1]
        print("Please enter a number between 1 and {0}.".format(len(options)))


def ask_number(prompt: str, default: Any, kind: str = "int") -> Any:
    """Ask the user for an integer or a floating point number.

    Args:
        prompt: Question shown to the user.
        default: Value used when the user presses Enter.
        kind: ``"int"`` or ``"float"``.

    Returns:
        The typed number, or the default when the input is empty.

    Raises:
        ValueError: If ``kind`` is neither ``"int"`` nor ``"float"``.
    """
    if kind == "int":
        convert = int
    elif kind == "float":
        convert = float
    else:
        raise ValueError("kind must be 'int' or 'float', got {0!r}".format(kind))

    while True:
        raw = input("{0} [{1}]: ".format(prompt, default)).strip()
        if not raw:
            return default
        try:
            return convert(raw)
        except ValueError:
            print("Please enter a valid {0}.".format(kind))


def confirm(question: str, default: bool = True) -> bool:
    """Ask a yes/no question.

    Args:
        question: The question, without the trailing marker.
        default: Answer used when the user presses Enter.

    Returns:
        True for yes, False for no.
    """
    marker = "(Y/n)" if default else "(y/N)"
    while True:
        raw = input("{0} {1}: ".format(question, marker)).strip()
        if not raw:
            return default
        answer = raw.lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please answer 'y' or 'n'.")


def _ask_for_spec(spec: ParamSpec) -> Any:
    """Ask the user for the value of a single parameter description."""
    if spec.choices:
        default_index = 0
        if spec.default is not None and spec.default in spec.choices:
            default_index = list(spec.choices).index(spec.default)
        return ask_choice(spec.prompt, spec.choices, default_index)
    if spec.kind in ("int", "float"):
        return ask_number(spec.prompt, spec.default, spec.kind)
    return ask_text(spec.prompt, spec.default)


def resolve_params(
    values: Dict[str, Any],
    specs: Sequence[ParamSpec],
    interactive: bool = False,
    no_input: bool = False,
) -> Dict[str, Any]:
    """Resolve parameter values, asking the user for the missing ones.

    A value that is not None is kept as it is.  Every other value is asked
    for when the session is interactive and questions are enabled, otherwise
    the default of the specification is used.

    Args:
        values: Known values, keyed by parameter name.
        specs: Descriptions of the parameters to resolve.
        interactive: True when a terminal is available.
        no_input: True when questions are disabled (DOCS.md 4.1).

    Returns:
        A new dictionary with the resolved values.

    Raises:
        MissingParameters: If a required parameter is still missing.
    """
    resolved = dict(values)
    missing: List[str] = []
    for spec in specs:
        if resolved.get(spec.name) is not None:
            continue
        if interactive and not no_input:
            resolved[spec.name] = _ask_for_spec(spec)
        else:
            resolved[spec.name] = spec.default
        if resolved.get(spec.name) is None and spec.required:
            missing.append(spec.name)
    if missing:
        raise MissingParameters(missing)
    return resolved


def require_confirmation(
    question: str,
    default: bool = True,
    assume_yes: bool = False,
    interactive: bool = False,
) -> bool:
    """Ask for a confirmation following the rules of DOCS.md 4.2.

    Args:
        question: The question shown to the user.
        default: Answer used when the user presses Enter.
        assume_yes: True when ``--yes`` was given; the question is skipped.
        interactive: True when a terminal is available.

    Returns:
        True when the action is confirmed.

    Raises:
        CliError: If the question cannot be asked and ``--yes`` was not given.
    """
    if assume_yes:
        return True
    if not interactive:
        raise CliError(
            "cannot ask '{0}' without a terminal: pass --yes to confirm".format(question)
        )
    return confirm(question, default)


def format_config_block(network: Any) -> str:
    """Return the configuration block of a network (DOCS.md 4.4)."""
    return network.describe()


def format_dataset_summary(dataset: Any) -> str:
    """Return the one line summary of a dataset (DOCS.md 4.5)."""
    return dataset.summary()
