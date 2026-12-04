"""Command-line entry point of PlainNeuralNetwork."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from plainnn import plotting, ui
from plainnn.plotting import MatplotlibMissingError
from plainnn.commands import (
    DEFAULT_DATASET,
    cmd_evaluate,
    cmd_info,
    cmd_init,
    cmd_run,
    cmd_train,
)
from plainnn.storage.model_io import ModelFileError
from plainnn.ui import CliError, ParamSpec, resolve_params

__all__ = [
    "build_parser",
    "add_dataset_loading_options",
    "add_model_option",
    "add_common_flags",
    "run_command",
    "is_interactive",
    "MenuSession",
    "MENU_ITEMS",
    "MENU_ACTIONS",
    "run_menu",
    "main",
]


COMMANDS: Dict[str, Callable[..., object]] = {}


def _register_commands() -> None:
    """Fill the command table with the implemented handlers."""
    COMMANDS["init"] = cmd_init
    COMMANDS["train"] = cmd_train
    COMMANDS["evaluate"] = cmd_evaluate
    COMMANDS["run"] = cmd_run
    COMMANDS["info"] = cmd_info


_register_commands()


def is_interactive() -> bool:
    """Return True when the session may ask questions.

    The check lives in :mod:`plainnn.ui`; this wrapper keeps the call
    dynamic so that the name can be replaced in tests.

    Returns:
        True when stdin and stdout are both terminals.
    """
    return bool(ui.is_interactive())


def add_dataset_loading_options(parser: argparse.ArgumentParser) -> None:
    """Add the shared dataset loading options to a subparser.

    Args:
        parser: The subparser to extend.
    """
    group = parser.add_argument_group("dataset loading options")
    group.add_argument(
        "--resize",
        action="store_true",
        help="Stretch images to the model size instead of skipping them",
    )
    group.add_argument(
        "--label-from",
        choices=["name", "folder"],
        default="name",
        help="Where the class label comes from",
    )


def add_model_option(parser: argparse.ArgumentParser) -> None:
    """Add the ``--model`` option to a subparser.

    Args:
        parser: The subparser to extend.
    """
    group = parser.add_argument_group("model")
    group.add_argument("--model", metavar="PATH", help="Path of the model file")


def add_common_flags(parser: argparse.ArgumentParser) -> None:
    """Add the shared confirmation flags to a subparser.

    Args:
        parser: The subparser to extend.
    """
    group = parser.add_argument_group("common flags")
    group.add_argument(
        "--yes",
        action="store_true",
        help="Answer confirmation questions affirmatively without asking",
    )
    group.add_argument(
        "--no-input",
        action="store_true",
        help="Disable questions",
    )


def add_init_options(parser: argparse.ArgumentParser) -> None:
    """Add the network and preprocessing options of ``init``.

    Args:
        parser: The subparser to extend.
    """
    group = parser.add_argument_group("network options")
    group.add_argument(
        "--hidden",
        nargs="+",
        metavar="N",
        help="Hidden layer sizes (default: 20 20)",
    )
    group.add_argument(
        "--activation",
        choices=["sigmoid", "tanh", "relu"],
        help="Hidden activation (default: sigmoid)",
    )
    group.add_argument(
        "--output",
        choices=["sigmoid", "softmax"],
        help="Output activation (default: sigmoid)",
    )
    group.add_argument(
        "--init",
        choices=["xavier", "he", "auto"],
        help="Weight initialization (default: auto)",
    )
    group.add_argument(
        "--seed",
        type=int,
        metavar="N",
        help="Seed stored in the model (default: random)",
    )
    group.add_argument(
        "--size",
        metavar="WxH",
        help="Image size (default: 32x32, images only)",
    )
    group.add_argument(
        "--invert",
        action="store_true",
        help="Invert image values (images only)",
    )


def add_train_options(parser: argparse.ArgumentParser) -> None:
    """Add the training options of ``train`` (DOCS.md 6.2).

    Args:
        parser: The subparser to extend.
    """
    group = parser.add_argument_group("training options")
    group.add_argument(
        "--lr",
        type=float,
        metavar="RATE",
        help="Learning rate (default: 0.1)",
    )
    group.add_argument(
        "--epochs",
        type=int,
        metavar="N",
        help="Number of passes over the dataset (default: 100)",
    )
    group.add_argument(
        "--batch-size",
        type=int,
        metavar="N",
        help="Samples per update (default: 1, online SGD)",
    )
    group.add_argument(
        "--no-shuffle",
        action="store_true",
        help="Disable shuffling between epochs",
    )
    group.add_argument(
        "--log-every",
        type=int,
        metavar="N",
        help="Print the loss every N epochs (default: 10)",
    )
    group.add_argument(
        "--plot",
        action="store_true",
        help="Show the loss curve in a separate window",
    )
    group.add_argument(
        "--plot-out",
        metavar="FILE",
        help="Save the loss curve to a file",
    )
    group.add_argument(
        "--keep-plot-windows",
        action="store_true",
        help="Keep the plot windows open instead of waiting for them",
    )


def add_evaluate_options(parser: argparse.ArgumentParser) -> None:
    """Add the options of ``evaluate`` (DOCS.md 6.3).

    Args:
        parser: The subparser to extend.
    """
    group = parser.add_argument_group("evaluation options")
    group.add_argument(
        "--confusion",
        action="store_true",
        help="Print the confusion matrix",
    )


def add_run_options(parser: argparse.ArgumentParser) -> None:
    """Add the options of ``run`` (DOCS.md 6.4).

    Args:
        parser: The subparser to extend.
    """
    group = parser.add_argument_group("input options")
    group.add_argument(
        "--image",
        metavar="PATH",
        help="Path of the image to run through the network",
    )
    group.add_argument(
        "--vector",
        metavar="VALUES",
        help="Input values separated by commas, for example '0,1'",
    )
    group.add_argument(
        "--resize",
        action="store_true",
        help="Stretch the image to the model size instead of rejecting it",
    )
    group.add_argument(
        "--show-all",
        dest="show_all",
        action="store_true",
        help="Print every class with its value",
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the command-line interface."""
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="PlainNeuralNetwork: train and inspect a small neural network.",
    )
    subparsers = parser.add_subparsers(dest="command", required=False)
    for name, help_text in (
        ("init", "create a model without training"),
        ("train", "run one training session"),
        ("evaluate", "measure quality on a dataset"),
        ("run", "run one input through the network"),
        ("info", "inspect a model"),
    ):
        subparser = subparsers.add_parser(name, help=help_text)
        if name in ("init", "train", "evaluate"):
            subparser.add_argument(
                "dataset",
                nargs="?",
                metavar="DATASET",
                help="Dataset of the command",
            )
        add_model_option(subparser)
        add_common_flags(subparser)
        if name in ("init", "train", "evaluate"):
            add_dataset_loading_options(subparser)
        if name == "init":
            add_init_options(subparser)
        if name == "train":
            add_train_options(subparser)
        if name == "evaluate":
            add_evaluate_options(subparser)
        if name == "run":
            add_run_options(subparser)
    return parser


def run_command(func: Callable[..., object], *args: Any, **kwargs: Any) -> int:
    """Run a command handler and turn user errors into a short message.

    Args:
        func: The command handler to call.
        args: Positional arguments of the handler.
        kwargs: Keyword arguments of the handler.

    Returns:
        ``0`` on success.

    Raises:
        Exception: Any exception that is not an expected user error.
    """
    try:
        func(*args, **kwargs)
    except (
        CliError,
        ValueError,
        FileNotFoundError,
        ModelFileError,
        MatplotlibMissingError,
    ) as error:
        print("Error: {0}".format(error), file=sys.stderr)
        return 1
    return 0


@dataclass
class MenuSession:
    """State of one interactive menu session (DOCS.md 5.1).

    The values live in memory only: they are forgotten when the program
    ends.
    """

    current_model: Optional[str] = None
    last_dataset: Optional[str] = None
    plot_processes: List[Any] = field(default_factory=list)


#: The numbered items of the menu, exactly as in DOCS.md 5.
MENU_ITEMS: Tuple[Tuple[int, str], ...] = (
    (1, "Create model (init)"),
    (2, "Train"),
    (3, "Evaluate"),
    (4, "Run one input"),
    (5, "Model info"),
    (6, "Select model file"),
    (0, "Exit"),
)


def _print_menu(session: MenuSession) -> None:
    """Print the menu with the current model in the header.

    Args:
        session: The state of the menu session.
    """
    print("Current model: {0}".format(session.current_model or "(none)"))
    for number, text in MENU_ITEMS:
        print("{0}. {1}".format(number, text))


def _ask_menu_number() -> int:
    """Ask the user for the number of a menu item.

    Returns:
        The number of the chosen item.

    Raises:
        EOFError: When the input stream is closed.
        KeyboardInterrupt: When the user interrupts the program.
    """
    highest = max(number for number, _ in MENU_ITEMS)
    known = [number for number, _ in MENU_ITEMS]
    while True:
        raw = input("Choose: ").strip()
        if not raw:
            continue
        try:
            number = int(raw)
        except ValueError:
            print("Please enter a number between 0 and {0}.".format(highest))
            continue
        if number in known:
            return number
        print("Please enter a number between 0 and {0}.".format(highest))


def _ask_text(name: str, prompt: str, default: Optional[str] = None) -> str:
    """Ask the user for a text value.

    Args:
        name: The name of the parameter, used in error messages.
        prompt: The question shown to the user.
        default: The value used when the user presses Enter.

    Returns:
        The typed text, or the default.

    Raises:
        CliError: If no text and no default are available.
    """
    resolved = resolve_params(
        {name: None},
        [ParamSpec(name, prompt, default=default, required=True, kind="text")],
        interactive=True,
        no_input=False,
    )
    return str(resolved[name])


def _ask_flag(name: str, prompt: str, default: str = "no") -> bool:
    """Ask a yes/no question with numbered choices (DOCS.md 5.2).

    Args:
        name: The name of the parameter.
        prompt: The question shown to the user.
        default: The default answer, ``"yes"`` or ``"no"``.

    Returns:
        True when the answer is yes.
    """
    resolved = resolve_params(
        {name: None},
        [
            ParamSpec(
                name,
                prompt,
                default=default,
                choices=["no", "yes"],
            )
        ],
        interactive=True,
        no_input=False,
    )
    return resolved[name] == "yes"


def _ask_model_path(session: MenuSession, ask_always: bool = False) -> str:
    """Return the model path of the session, asking for it when needed.

    Args:
        session: The state of the menu session.
        ask_always: True to ask even when a model is already known.

    Returns:
        The path of the current model file.
    """
    if session.current_model is not None and not ask_always:
        return session.current_model
    session.current_model = _ask_text("model", "Model file", session.current_model)
    return session.current_model


def _ask_dataset_path(session: MenuSession) -> str:
    """Return the dataset path, offering the last one as the default.

    Args:
        session: The state of the menu session.

    Returns:
        The path of the dataset.
    """
    default = session.last_dataset or DEFAULT_DATASET
    session.last_dataset = _ask_text("dataset", "Dataset path", default)
    return session.last_dataset


def _menu_arguments(command: str) -> argparse.Namespace:
    """Return the namespace of a command as the parser builds it.

    Args:
        command: The name of the command.

    Returns:
        An empty namespace with the same attributes as the parsed one.
    """
    return build_parser().parse_args([command])


def _menu_init(session: MenuSession) -> None:
    """Run the ``init`` command from the menu.

    Args:
        session: The state of the menu session.
    """
    args = _menu_arguments("init")
    args.dataset = _ask_dataset_path(session)
    args.model = _ask_model_path(session)
    COMMANDS["init"](args)


def _menu_train(session: MenuSession) -> None:
    """Run the ``train`` command from the menu.

    The plot windows are not waited for: they stay open while the menu
    is used and are closed when the menu ends (DOCS.md 11.1).

    Args:
        session: The state of the menu session.
    """
    args = _menu_arguments("train")
    args.dataset = _ask_dataset_path(session)
    args.model = _ask_model_path(session)
    args.plot = _ask_flag("plot", "Show the loss curve in a window")
    args.keep_plot_windows = True
    COMMANDS["train"](args)
    session.plot_processes.extend(list(getattr(args, "plot_processes", []) or []))


def _menu_evaluate(session: MenuSession) -> None:
    """Run the ``evaluate`` command from the menu.

    Args:
        session: The state of the menu session.
    """
    args = _menu_arguments("evaluate")
    args.dataset = _ask_dataset_path(session)
    args.model = _ask_model_path(session)
    args.confusion = _ask_flag("confusion", "Print the confusion matrix")
    COMMANDS["evaluate"](args)


def _menu_run(session: MenuSession) -> None:
    """Run the ``run`` command from the menu.

    Args:
        session: The state of the menu session.
    """
    args = _menu_arguments("run")
    args.model = _ask_model_path(session)
    COMMANDS["run"](args)


def _menu_info(session: MenuSession) -> None:
    """Run the ``info`` command from the menu.

    Args:
        session: The state of the menu session.
    """
    args = _menu_arguments("info")
    args.model = _ask_model_path(session)
    COMMANDS["info"](args)


def _menu_select_model(session: MenuSession) -> None:
    """Ask for the model file of the session.

    Args:
        session: The state of the menu session.
    """
    session.current_model = _ask_model_path(session, ask_always=True)


#: The action of every menu item except the exit.
MENU_ACTIONS: Dict[int, Callable[[MenuSession], None]] = {
    1: _menu_init,
    2: _menu_train,
    3: _menu_evaluate,
    4: _menu_run,
    5: _menu_info,
    6: _menu_select_model,
}


def run_menu() -> int:
    """Run the interactive menu (DOCS.md 5).

    The menu only collects arguments into the same namespace that
    ``argparse`` produces and calls the same command handlers of
    :mod:`plainnn.commands`; it holds no command logic of its own.

    Returns:
        ``0`` when the menu is left.
    """
    session = MenuSession()
    try:
        while True:
            _print_menu(session)
            number = _ask_menu_number()
            if number == 0:
                break
            action = MENU_ACTIONS.get(number)
            if action is None:
                continue
            try:
                action(session)
            except (
                CliError,
                ValueError,
                FileNotFoundError,
                ModelFileError,
                MatplotlibMissingError,
            ) as error:
                print("Error: {0}".format(error), file=sys.stderr)
    except (EOFError, KeyboardInterrupt):
        print("")
    finally:
        if session.plot_processes:
            plotting.close_windows(session.plot_processes)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command-line interface and return the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    command = getattr(args, "command", None)
    if command is None:
        if is_interactive():
            return run_menu()
        parser.print_help()
        return 2
    handler = COMMANDS.get(command)
    if handler is None:
        print(
            "Error: command '{0}' is not available yet".format(command),
            file=sys.stderr,
        )
        return 1
    return run_command(handler, args)


if __name__ == "__main__":
    sys.exit(main())
