"""Command handlers of PlainNeuralNetwork (DOCS.md 6).

The module holds the logic of the commands.  ``cli.py`` only builds the
argument parser and dispatches the handlers found here.
"""

from __future__ import annotations

import builtins
import os
import secrets
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, List, Sequence, Tuple

import numpy as np

from plainnn import plotting
from plainnn.core.metrics import (
    accuracy,
    confusion_matrix,
    dataset_loss,
    format_accuracy,
    format_confusion,
    predict_classes,
)
from plainnn.core.network import Network
from plainnn.core.trainer import train
from plainnn.loaders import DEFAULT_IMAGE_SIZE, ImageSizeError, load_dataset, load_image
from plainnn.storage.model_io import ModelMeta, load_model, save_model
from plainnn.ui import (
    CliError,
    ParamSpec,
    ask_choice,
    ask_text,
    format_config_block,
    format_dataset_summary,
    is_interactive,
    require_confirmation,
    resolve_params,
)

__all__ = [
    "cmd_init",
    "cmd_train",
    "cmd_evaluate",
    "cmd_run",
    "cmd_info",
    "DEFAULT_DATASET",
]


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

_DEFAULT_LR = 0.1
_DEFAULT_EPOCHS = 100
_DEFAULT_BATCH_SIZE = 1
_DEFAULT_LOG_EVERY = 10

_LOSS_LABELS = {"mse": "MSE", "cross_entropy": "cross-entropy"}

_MODEL_LINE = "Model:      "
_DATASET_LINE = "Dataset:    "
_NETWORK_LINE = "Network:    "
_ACTIVATION_LINE = "Hidden activation: "
_OUTPUT_LINE = "Output:     "
_TRAINING_LINE = "Training:   "
_PREPROCESSING_LINE = "Preprocessing: "

_RUNNING_MEAN_NOTE = (
    "Epoch lines show the running mean loss during the epoch "
    "(weights change while it is computed)."
)

_RESULT_HEADER = (
    "Result (loss and accuracy measured on the whole dataset with fixed weights)"
)

_ACCURACY_LINE = "Accuracy: "
_VALUE_FORMAT = "{0:.3f}"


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


def _training_line(
    epochs: int,
    batch_size: int,
    lr: float,
    shuffle: bool,
    n_samples: int,
) -> str:
    """Return the line that describes the parameters of the session.

    Args:
        epochs: Number of epochs of the session.
        batch_size: Number of samples per update.
        lr: Learning rate.
        shuffle: Whether the samples are shuffled between epochs.
        n_samples: Number of samples of the dataset.

    Returns:
        The text of the line, for example
        ``Training:   epochs 100 | batch size 1 (online SGD) | learning rate 0.1 | shuffle on``.
    """
    if batch_size == 1:
        mode = "online SGD"
    elif batch_size >= n_samples:
        mode = "full batch"
    else:
        mode = "mini-batch"
    return "{0}epochs {1} | batch size {2} ({3}) | learning rate {4} | shuffle {5}".format(
        _TRAINING_LINE,
        epochs,
        batch_size,
        mode,
        lr,
        "on" if shuffle else "off",
    )


def _preprocessing_line(meta: ModelMeta) -> str:
    """Return the preprocessing line of an image model.

    Args:
        meta: The metadata of the model.

    Returns:
        The text of the line, for example
        ``Preprocessing: 32x32, grayscale, invert on``.
    """
    size = meta.image_size or DEFAULT_IMAGE_SIZE
    return "{0}{1}x{2}, grayscale, invert {3}".format(
        _PREPROCESSING_LINE,
        int(size[0]),
        int(size[1]),
        "on" if meta.invert else "off",
    )


def _result_block(
    loss_before: float,
    loss_after: float,
    accuracy_before: str,
    accuracy_after: str,
    epochs_before: int,
    epochs_after: int,
    seconds: float,
) -> str:
    """Return the result block printed after a training session.

    Args:
        loss_before: Loss of the model before the session.
        loss_after: Loss of the model after the session.
        accuracy_before: Accuracy before the session.
        accuracy_after: Accuracy after the session.
        epochs_before: Number of trained epochs before the session.
        epochs_after: Number of trained epochs after the session.
        seconds: Duration of the session in seconds.

    Returns:
        The text of the block.
    """
    lines = [
        _RESULT_HEADER,
        "  Loss:            {0:.4f} -> {1:.4f}".format(loss_before, loss_after),
        "  Accuracy:        {0} -> {1}".format(accuracy_before, accuracy_after),
        "  Trained epochs:  {0} -> {1}".format(epochs_before, epochs_after),
        "  Time:            {0:.1f} s".format(seconds),
    ]
    return "\n".join(lines)


def cmd_train(args: Any) -> int:
    """Run one training session on an existing model file (DOCS.md 6.2).

    Args:
        args: The parsed command line arguments.

    Returns:
        ``0`` on success, also when the user declines to save the weights.
    """
    no_input = bool(getattr(args, "no_input", False))
    interactive = _interactive(args)

    resolved = resolve_params(
        {
            "dataset": getattr(args, "dataset", None),
            "model": getattr(args, "model", None),
        },
        [
            ParamSpec("dataset", "Dataset path", required=True, kind="text"),
            ParamSpec("model", "Model file", required=True, kind="text"),
        ],
        interactive=interactive,
        no_input=no_input,
    )
    dataset_path = str(resolved["dataset"])
    model_path = str(resolved["model"])

    if not os.path.exists(model_path):
        raise CliError(
            "model file not found: {0}; create it with 'init' first".format(model_path)
        )

    options = resolve_params(
        {
            "lr": getattr(args, "lr", None),
            "epochs": getattr(args, "epochs", None),
            "batch_size": getattr(args, "batch_size", None),
            "log_every": getattr(args, "log_every", None),
        },
        [
            ParamSpec("lr", "Learning rate", default=_DEFAULT_LR, kind="float"),
            ParamSpec("epochs", "Epochs", default=_DEFAULT_EPOCHS, kind="int"),
            ParamSpec(
                "batch_size", "Batch size", default=_DEFAULT_BATCH_SIZE, kind="int"
            ),
            ParamSpec("log_every", "Log every", default=_DEFAULT_LOG_EVERY, kind="int"),
        ],
        interactive=interactive,
        no_input=no_input,
    )

    lr = float(options["lr"])
    epochs = int(options["epochs"])
    batch_size = int(options["batch_size"])
    log_every = int(options["log_every"])
    shuffle = not bool(getattr(args, "no_shuffle", False))

    if lr <= 0.0:
        raise CliError("learning rate must be a positive number")
    if epochs < 1:
        raise CliError("epochs must be at least 1")
    if batch_size < 1:
        raise CliError("batch size must be at least 1")
    if log_every < 1:
        raise CliError("log interval must be at least 1")

    network, meta = load_model(model_path)

    size = meta.image_size or DEFAULT_IMAGE_SIZE
    try:
        dataset = load_dataset(
            dataset_path,
            size=size,
            invert=bool(meta.invert),
            resize=bool(getattr(args, "resize", False)),
            label_from=str(getattr(args, "label_from", None) or "name"),
            classes=list(meta.classes),
        )
    except ValueError as error:
        raise CliError(str(error)) from error

    model_inputs = int(network.layer_sizes[0])
    if dataset.n_inputs != model_inputs:
        raise CliError(
            "dataset has {0} inputs but the model expects {1}".format(
                dataset.n_inputs, model_inputs
            )
        )
    if dataset.n_outputs != int(network.layer_sizes[-1]):
        raise CliError(
            "dataset has {0} classes but the model has {1} outputs".format(
                dataset.n_outputs, int(network.layer_sizes[-1])
            )
        )
    if batch_size > dataset.n_samples:
        raise CliError(
            "batch size {0} is larger than the dataset ({1} samples)".format(
                batch_size, dataset.n_samples
            )
        )

    epochs_before = int(meta.trained_epochs)
    seed = 0 if meta.seed is None else int(meta.seed)

    print(
        "{0}{1} (trained epochs so far: {2}, seed: {3})".format(
            _MODEL_LINE, model_path, epochs_before, seed
        )
    )
    dataset_summary = format_dataset_summary(dataset)
    print("{0}{1}".format(_DATASET_LINE, dataset_summary.split(": ", 1)[-1]))
    print(
        "{0}{1}".format(
            _NETWORK_LINE, " -> ".join(str(size) for size in network.layer_sizes)
        )
    )
    print("{0}{1}".format(_ACTIVATION_LINE, network.hidden_activation))
    print(
        "{0}{1} + {2} loss (fixed pair)".format(
            _OUTPUT_LINE,
            network.output_activation,
            _LOSS_LABELS.get(network.loss_name, network.loss_name),
        )
    )
    if meta.input_kind == "image":
        print(_preprocessing_line(meta))
    print(_training_line(epochs, batch_size, lr, shuffle, dataset.n_samples))

    assume_yes = bool(getattr(args, "yes", False))
    if not assume_yes and not interactive:
        raise CliError(
            "cannot ask 'Save weights to {0}?' without a terminal: "
            "pass --yes to confirm".format(model_path)
        )
    if bool(getattr(args, "plot", False)):
        plotting.require_matplotlib()

    x = dataset.x
    y = dataset.one_hot()
    true_index = [int(value) for value in dataset.y_idx]

    loss_before = dataset_loss(network, x, y)
    correct_before, total = accuracy(true_index, predict_classes(network, x))
    accuracy_before = format_accuracy(correct_before, total)
    print(
        "Before training: loss {0:.4f} | accuracy {1}".format(loss_before, accuracy_before)
    )

    print("")
    print(_RUNNING_MEAN_NOTE)

    def _on_epoch(epoch: int, total_epochs: int, mean_loss: float) -> None:
        """Print the progress line of one epoch."""
        if epoch % log_every == 0 or epoch == total_epochs:
            print(
                "Epoch {0}/{1} | mean loss {2:.4f}".format(
                    epoch, total_epochs, mean_loss
                )
            )

    generator = np.random.default_rng([seed, epochs_before])
    started = time.perf_counter()
    history = train(
        network,
        x,
        y,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        shuffle=shuffle,
        rng=generator if shuffle else None,
        on_epoch=_on_epoch,
    )
    seconds = time.perf_counter() - started

    loss_after = dataset_loss(network, x, y)
    correct_after, total_after = accuracy(true_index, predict_classes(network, x))
    accuracy_after = format_accuracy(correct_after, total_after)
    epochs_after = epochs_before + epochs

    print("")
    if loss_after > loss_before:
        print("Warning: loss increased")
    print(
        _result_block(
            loss_before,
            loss_after,
            accuracy_before,
            accuracy_after,
            epochs_before,
            epochs_after,
            seconds,
        )
    )

    plot_out = getattr(args, "plot_out", None)
    if plot_out:
        plotting.save_plot(history, str(plot_out), title="Loss curve")
        print("Plot saved to {0}".format(plot_out))

    processes = []
    if bool(getattr(args, "plot", False)):
        processes.append(plotting.show_plot(history, title="Loss curve"))

    print("")
    confirmed = require_confirmation(
        "Save weights to {0}?".format(model_path),
        default=True,
        assume_yes=assume_yes,
        interactive=interactive,
    )
    if confirmed:
        save_model(model_path, network, replace(meta, trained_epochs=epochs_after))
        print("Model saved to {0}".format(model_path))
    else:
        print("Training discarded, {0} unchanged".format(model_path))

    if processes:
        if bool(getattr(args, "keep_plot_windows", False)):
            setattr(args, "plot_processes", list(processes))
        else:
            plotting.wait_for_windows(processes)
    return 0


def _load_dataset_with_model(
    dataset_path: str, meta: ModelMeta, args: Any
) -> Any:
    """Load a dataset with the preprocessing stored in the model.

    Args:
        dataset_path: Path of the dataset.
        meta: The metadata of the model.
        args: The parsed command line arguments.

    Returns:
        The loaded dataset.

    Raises:
        CliError: If the dataset cannot be loaded.
    """
    size = meta.image_size or DEFAULT_IMAGE_SIZE
    try:
        return load_dataset(
            dataset_path,
            size=size,
            invert=bool(meta.invert),
            resize=bool(getattr(args, "resize", False)),
            label_from=str(getattr(args, "label_from", None) or "name"),
            classes=list(meta.classes),
        )
    except ValueError as error:
        raise CliError(str(error)) from error


def _check_dataset_compatibility(dataset: Any, network: Network) -> None:
    """Check that the dataset fits the model.

    Args:
        dataset: The loaded dataset.
        network: The network of the model.

    Raises:
        CliError: If the number of inputs or of classes does not match.
    """
    model_inputs = int(network.layer_sizes[0])
    if dataset.n_inputs != model_inputs:
        raise CliError(
            "dataset has {0} inputs but the model expects {1}".format(
                dataset.n_inputs, model_inputs
            )
        )
    model_outputs = int(network.layer_sizes[-1])
    if dataset.n_outputs != model_outputs:
        raise CliError(
            "dataset has {0} classes but the model has {1} outputs".format(
                dataset.n_outputs, model_outputs
            )
        )


def cmd_evaluate(args: Any) -> int:
    """Measure the quality of a model on a dataset (DOCS.md 6.3).

    Args:
        args: The parsed command line arguments.

    Returns:
        ``0`` on success.
    """
    no_input = bool(getattr(args, "no_input", False))
    interactive = _interactive(args)

    resolved = resolve_params(
        {
            "dataset": getattr(args, "dataset", None),
            "model": getattr(args, "model", None),
        },
        [
            ParamSpec("dataset", "Dataset path", required=True, kind="text"),
            ParamSpec("model", "Model file", required=True, kind="text"),
        ],
        interactive=interactive,
        no_input=no_input,
    )
    dataset_path = str(resolved["dataset"])
    model_path = str(resolved["model"])

    if not os.path.exists(model_path):
        raise CliError(
            "model file not found: {0}; create it with 'init' first".format(model_path)
        )

    network, meta = load_model(model_path)
    dataset = _load_dataset_with_model(dataset_path, meta, args)
    _check_dataset_compatibility(dataset, network)

    print(format_dataset_summary(dataset))

    true_index = [int(value) for value in dataset.y_idx]
    predicted = predict_classes(network, dataset.x)
    correct, total = accuracy(true_index, predicted)
    print("{0}{1}".format(_ACCURACY_LINE, format_accuracy(correct, total)))

    if bool(getattr(args, "confusion", False)):
        matrix = confusion_matrix(true_index, predicted, len(meta.classes))
        print(format_confusion(matrix, list(meta.classes)))
    return 0


def _parse_vector(text: str) -> List[float]:
    """Parse a comma separated list of numbers.

    Args:
        text: The text of the vector.

    Returns:
        The values of the vector.

    Raises:
        CliError: If the text is empty or holds a value that is not a
            number.
    """
    parts = [part.strip() for part in str(text).replace(";", ",").split(",")]
    parts = [part for part in parts if part]
    if not parts:
        raise CliError("the vector is empty")
    values: List[float] = []
    for part in parts:
        try:
            values.append(float(part))
        except ValueError as error:
            raise CliError(
                "invalid value in the vector: {0!r}; expected numbers".format(part)
            ) from error
    return values


def _resolve_run_input(
    args: Any, interactive: bool, no_input: bool
) -> Tuple[str, str]:
    """Return the kind and the value of the input of the ``run`` command.

    Args:
        args: The parsed command line arguments.
        interactive: True when the command may ask questions.
        no_input: True when questions are disabled.

    Returns:
        A pair ``(kind, value)`` where kind is ``"image"`` or ``"vector"``.

    Raises:
        CliError: If both inputs are given, or if no input is given and
            none can be resolved.
    """
    image = getattr(args, "image", None)
    vector = getattr(args, "vector", None)
    if image is not None and vector is not None:
        raise CliError("give either --image or --vector, not both")
    if image is not None:
        return "image", str(image)
    if vector is not None:
        return "vector", str(vector)
    if interactive and not no_input:
        kind = str(ask_choice("Input kind", ["image", "vector"], 0))
        if kind == "image":
            path = ask_text("Image path", None)
            if path:
                return "image", str(path)
        else:
            text = ask_text("Vector values (separated by commas)", None)
            if text:
                return "vector", str(text)
    raise CliError("missing required parameters: image or vector")


def _run_input_vector(
    kind: str, value: str, args: Any, meta: ModelMeta
) -> np.ndarray:
    """Return the input vector of the ``run`` command.

    Args:
        kind: Either ``"image"`` or ``"vector"``.
        value: The path of the image or the text of the vector.
        args: The parsed command line arguments.
        meta: The metadata of the model.

    Returns:
        The input as a float64 array of shape ``(features,)``.

    Raises:
        CliError: If the input does not fit the model.
    """
    if kind == "image":
        size = meta.image_size or DEFAULT_IMAGE_SIZE
        try:
            vector = load_image(
                value,
                size,
                invert=bool(meta.invert),
                resize=bool(getattr(args, "resize", False)),
            )
        except ImageSizeError as error:
            raise CliError(str(error)) from error
        except OSError as error:
            raise CliError("cannot read the image {0}: {1}".format(value, error)) from error
    else:
        values = _parse_vector(value)
        expected = int(meta.layer_sizes[0])
        if len(values) != expected:
            raise CliError(
                "the vector has {0} values but the model expects {1}".format(
                    len(values), expected
                )
            )
        vector = np.array(values, dtype=np.float64)
    return np.asarray(vector, dtype=np.float64).reshape(-1)


def cmd_run(args: Any) -> int:
    """Run one input through a model and print the result (DOCS.md 6.4).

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

    if not os.path.exists(model_path):
        raise CliError(
            "model file not found: {0}; create it with 'init' first".format(model_path)
        )

    kind, value = _resolve_run_input(args, interactive, no_input)

    network, meta = load_model(model_path)
    if meta.input_kind != kind:
        raise CliError(
            "the model takes {0} inputs, but the given input is of the {1} kind".format(
                meta.input_kind, kind
            )
        )

    vector = _run_input_vector(kind, value, args, meta)
    scores = np.asarray(network.predict_scores(vector), dtype=float).reshape(-1)
    classes = list(meta.classes)

    if bool(getattr(args, "show_all", False)):
        for index, name in enumerate(classes):
            print("{0}  {1}".format(name, _VALUE_FORMAT.format(float(scores[index]))))
    else:
        winner = int(np.argmax(scores))
        print(
            "{0}  {1}".format(
                classes[winner], _VALUE_FORMAT.format(float(scores[winner]))
            )
        )
    return 0
