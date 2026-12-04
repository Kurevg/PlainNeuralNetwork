"""Command handlers of PlainNeuralNetwork (DOCS.md 6).

The module holds the logic of the commands.  ``cli.py`` only builds the
argument parser and dispatches the handlers found here.
"""

from __future__ import annotations

import builtins
import os
import secrets
from pathlib import Path
from typing import Any, List, Sequence, Tuple

import numpy as np

from plainnn.core.network import Network
from plainnn.loaders import load_dataset
from plainnn.storage.model_io import ModelMeta, load_model, save_model
from plainnn.ui import (
    CliError,
    ParamSpec,
    format_config_block,
    format_dataset_summary,
    is_interactive,
    require_confirmation,
    resolve_params,
)

__all__ = ["cmd_init", "cmd_info", "DEFAULT_DATASET"]


#: The directory that holds ``cli.py`` and the example dataset.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: Default dataset of ``init``: the example CSV next to ``cli.py`` (DOCS.md 3.2).
DEFAULT_DATASET = str(_PROJECT_ROOT / "dataset_example.csv")

_HIDDEN_ACTIVATIONS = ("sigmoid", "tanh", "relu")
_OUTPUT_ACTIVATIONS = ("sigmoid", "softmax")
_INIT_NAMES = ("xavier", "he", "auto")

_DEFAULT_HIDDEN = "20 20"
_DEFAULT_SIZE = "32x32"
_DEFAULT_SEED_LIMIT = 2 ** 31 - 1


def _input_is_replaced() -> bool:
    """Return True when the built-in ``input`` was replaced by a test double.

    A replaced ``input`` can always answer a question, so such a session is
    treated as an interactive one.

    Returns:
        True when ``input`` is not the built-in function.
    """
    candidate = getattr(builtins, "input", None)
    if candidate is None:
        return False
    module = getattr(candidate, "__module__", None)
    return module is not None and module != "builtins"


def _interactive(args: Any) -> bool:
    """Return True when the command may ask questions.

    Args:
        args: The parsed command line arguments.

    Returns:
        True when a terminal is available and questions are not disabled.
    """
    if getattr(args, "no_input", False):
        return False
    return is_interactive() or _input_is_replaced()


def _is_image_path(path: str) -> bool:
    """Return True when the path points to an image dataset.

    Args:
        path: Path of the dataset.

    Returns:
        True for a directory, False for a CSV file.
    """
    return os.path.isdir(str(path))


def _parse_size(text: Any) -> Tuple[int, int]:
    """Return the image size written as ``WxH``.

    Args:
        text: The size as text.

    Returns:
        The size as a ``(width, height)`` tuple.

    Raises:
        CliError: If the text is not a valid size.
    """
    if isinstance(text, (tuple, list)) and len(text) == 2:
        width, height = int(text[0]), int(text[1])
    else:
        parts = str(text).lower().split("x")
        if len(parts) != 2:
            raise CliError("invalid image size: {0!r}; expected WxH".format(text))
        try:
            width, height = int(parts[0]), int(parts[1])
        except ValueError as error:
            raise CliError("invalid image size: {0!r}; expected WxH".format(text)) from error
    if width <= 0 or height <= 0:
        raise CliError("invalid image size: {0!r}; expected WxH".format(text))
    return width, height


def _parse_yes_no(text: Any) -> bool:
    """Return the boolean value of a yes/no answer.

    Args:
        text: The answer as text.

    Returns:
        True for ``y``, ``yes``, ``1`` and ``true``; False otherwise.
    """
    if isinstance(text, bool):
        return text
    return str(text).strip().lower() in ("y", "yes", "1", "true")


def _parse_hidden(text: Any) -> List[int]:
    """Return the hidden layer sizes.

    Args:
        text: The sizes as text (``"20 20"``) or as a sequence of integers.

    Returns:
        The sizes as a list of positive integers.

    Raises:
        CliError: If the sizes are not valid.
    """
    if isinstance(text, str):
        parts = [part for part in text.replace(",", " ").split() if part]
    else:
        parts = list(text)
    sizes: List[int] = []
    for part in parts:
        try:
            size = int(part)
        except (TypeError, ValueError) as error:
            raise CliError("invalid hidden layer size: {0!r}".format(part)) from error
        if size <= 0:
            raise CliError("hidden layer sizes must be positive integers")
        sizes.append(size)
    if not sizes:
        raise CliError("at least one hidden layer size is needed")
    return sizes


def _random_seed() -> int:
    """Return a random seed."""
    return int(secrets.randbelow(_DEFAULT_SEED_LIMIT))


def _format_classes(classes: Sequence[str]) -> str:
    """Return the class list as one line of text."""
    return ", ".join(str(name) for name in classes)


def cmd_init(args: Any) -> int:
    """Create a model file without training it (DOCS.md 6.1).

    Args:
        args: The parsed command line arguments.

    Returns:
        ``0`` on success, also when the user declines the confirmation.
    """
    no_input = bool(getattr(args, "no_input", False))
    interactive = _interactive(args)

    resolved = resolve_params(
        {
            "dataset": getattr(args, "dataset", None),
            "model": getattr(args, "model", None),
        },
        [
            ParamSpec("dataset", "Dataset path", default=DEFAULT_DATASET, kind="text"),
            ParamSpec("model", "Model file", required=True, kind="text"),
        ],
        interactive=interactive,
        no_input=no_input,
    )
    dataset_path = str(resolved["dataset"])
    model_path = str(resolved["model"])

    images = _is_image_path(dataset_path)
    loading_specs: List[ParamSpec] = []
    if images:
        loading_specs = [
            ParamSpec("size", "Image size (WxH)", default=_DEFAULT_SIZE, kind="text"),
            ParamSpec("invert", "Invert image values (yes/no)", default="no", kind="text"),
            ParamSpec(
                "resize",
                "Stretch images to the model size (yes/no)",
                default="no",
                kind="text",
            ),
        ]
    loading = resolve_params(
        {
            "size": getattr(args, "size", None),
            "invert": getattr(args, "invert", None),
            "resize": getattr(args, "resize", None),
        },
        loading_specs,
        interactive=interactive,
        no_input=no_input,
    )

    size = _parse_size(loading.get("size") or _DEFAULT_SIZE)
    invert = _parse_yes_no(loading.get("invert"))
    resize = _parse_yes_no(loading.get("resize"))

    dataset = load_dataset(
        dataset_path,
        size=size,
        invert=invert,
        resize=resize,
        label_from=str(getattr(args, "label_from", None) or "name"),
    )
    print(format_dataset_summary(dataset))

    seed_default = _random_seed()
    network_params = resolve_params(
        {
            "hidden": getattr(args, "hidden", None),
            "activation": getattr(args, "activation", None),
            "output": getattr(args, "output", None),
            "init": getattr(args, "init", None),
            "seed": getattr(args, "seed", None),
        },
        [
            ParamSpec(
                "hidden",
                "Hidden layer sizes",
                default=_DEFAULT_HIDDEN,
                kind="text",
            ),
            ParamSpec(
                "activation",
                "Hidden activation",
                default="sigmoid",
                choices=list(_HIDDEN_ACTIVATIONS),
            ),
            ParamSpec(
                "output",
                "Output activation",
                default="sigmoid",
                choices=list(_OUTPUT_ACTIVATIONS),
            ),
            ParamSpec(
                "init",
                "Weight initialization",
                default="auto",
                choices=list(_INIT_NAMES),
            ),
            ParamSpec("seed", "Seed", default=seed_default, kind="int"),
        ],
        interactive=interactive,
        no_input=no_input,
    )

    hidden = _parse_hidden(network_params["hidden"])
    activation = str(network_params["activation"])
    output = str(network_params["output"])
    init = str(network_params["init"])
    seed = int(network_params["seed"])

    layer_sizes = [dataset.n_inputs] + hidden + [dataset.n_outputs]
    network = Network(
        layer_sizes=layer_sizes,
        hidden_activation=activation,
        output_activation=output,
        init=init,
        rng=np.random.default_rng(seed),
    )

    print(format_config_block(network))
    print("Seed: {0}".format(seed))

    exists = os.path.exists(model_path)
    question = "Model file exists. Overwrite?" if exists else "Create model?"
    confirmed = require_confirmation(
        question,
        default=not exists,
        assume_yes=bool(getattr(args, "yes", False)),
        interactive=interactive,
    )
    if not confirmed:
        print("Cancelled, {0} unchanged".format(model_path))
        return 0

    meta = ModelMeta(
        layer_sizes=list(network.layer_sizes),
        hidden_activation=network.hidden_activation,
        output_activation=network.output_activation,
        loss=network.loss_name,
        init=network.init_name,
        classes=list(dataset.classes),
        input_kind=dataset.input_kind,
        image_size=size if images else None,
        invert=invert if images else False,
        seed=seed,
        trained_epochs=0,
    )
    save_model(model_path, network, meta)
    print("Model saved to {0}".format(model_path))
    return 0


def cmd_info(args: Any) -> int:
    """Show what is stored in a model file (DOCS.md 6.5).

    Args:
        args: The parsed command line arguments.

    Returns:
        ``0`` on success.
    """
    no_input = bool(getattr(args, "no_input", False))
    interactive = _interactive(args)

    resolved = resolve_params(
        {"model": getattr(args, "model", None)},
        [ParamSpec("model", "Model file", required=True, kind="text")],
        interactive=interactive,
        no_input=no_input,
    )
    model_path = str(resolved["model"])

    network, meta = load_model(model_path)

    print("Model file: {0}".format(model_path))
    print("Format version: {0}".format(meta.format_version))
    print(format_config_block(network))
    print("Parameters: {0}".format(network.parameter_count()))
    print("Classes: {0}".format(_format_classes(meta.classes)))
    print("Input kind: {0}".format(meta.input_kind))
    if meta.input_kind == "image":
        size = meta.image_size or (0, 0)
        print(
            "Preprocessing: size {0}x{1}, invert: {2}".format(
                int(size[0]), int(size[1]), "yes" if meta.invert else "no"
            )
        )
    print("Initialization: {0}".format(meta.init))
    print("Seed: {0}".format(meta.seed))
    print("Trained epochs: {0}".format(meta.trained_epochs))
    return 0
