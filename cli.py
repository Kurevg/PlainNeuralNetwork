"""Command-line entry point of PlainNeuralNetwork."""

from __future__ import annotations

import argparse
import sys
from typing import Any, Callable, Dict, Optional, Sequence

from plainnn.plotting import MatplotlibMissingError
from plainnn.commands import cmd_evaluate, cmd_info, cmd_init, cmd_run, cmd_train
from plainnn.storage.model_io import ModelFileError
from plainnn.ui import CliError

__all__ = [
    "build_parser",
    "add_dataset_loading_options",
    "add_model_option",
    "add_common_flags",
    "run_command",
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command-line interface and return the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    command = getattr(args, "command", None)
    if command is None:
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
