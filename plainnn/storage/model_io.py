"""Saving and loading of model files (DOCS.md 8).

A model file is a single ``.npz`` archive that contains

- ``matrix_<i>``: the weights of layer ``i``, shape ``(out, in)``,
- ``bias_<i>``: the biases of layer ``i``, shape ``(out, 1)``,
- ``meta``: a JSON string with the configuration of the model.

Files are always read with ``allow_pickle=False``, and every shape stored in
the file is checked against the shapes declared in ``meta``. The module never
asks questions; deciding whether an existing file may be overwritten is the
job of the command line interface (DOCS.md 4.2).
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from plainnn.core.network import Network

__all__ = [
    "FORMAT_VERSION",
    "ModelFileError",
    "ModelMeta",
    "load_model",
    "save_model",
]

#: Version of the model file format written by this module.
FORMAT_VERSION = 1

_SUPPORTED_FORMAT_VERSIONS = (FORMAT_VERSION,)


class ModelFileError(ValueError):
    """Raised when a model file cannot be written or read."""


@dataclass
class ModelMeta:
    """Configuration of a model, stored inside the model file.

    Attributes:
        format_version: Version of the model file format.
        layer_sizes: Sizes of all layers, input layer first.
        hidden_activation: Name of the hidden activation.
        output_activation: Name of the output activation.
        loss: Name of the loss function.
        init: Name of the weight initializer.
        classes: Class names in output order.
        input_kind: ``"image"`` or ``"vector"``.
        image_size: ``(width, height)`` of the images, or ``None``.
        invert: Whether image values are inverted.
        seed: Seed used for the initialization, or ``None``.
        trained_epochs: Number of epochs the model was trained for.
    """

    format_version: int = FORMAT_VERSION
    layer_sizes: List[int] = field(default_factory=list)
    hidden_activation: str = "sigmoid"
    output_activation: str = "sigmoid"
    loss: str = "mse"
    init: str = "xavier"
    classes: List[str] = field(default_factory=list)
    input_kind: str = "vector"
    image_size: Optional[Tuple[int, int]] = None
    invert: bool = False
    seed: Optional[int] = None
    trained_epochs: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Return the metadata as a plain dictionary of JSON friendly values."""
        image_size: Optional[List[int]]
        if self.image_size is None:
            image_size = None
        else:
            image_size = [int(self.image_size[0]), int(self.image_size[1])]
        return {
            "format_version": int(self.format_version),
            "layer_sizes": [int(size) for size in self.layer_sizes],
            "hidden_activation": str(self.hidden_activation),
            "output_activation": str(self.output_activation),
            "loss": str(self.loss),
            "init": str(self.init),
            "classes": [str(name) for name in self.classes],
            "input_kind": str(self.input_kind),
            "image_size": image_size,
            "invert": bool(self.invert),
            "seed": None if self.seed is None else int(self.seed),
            "trained_epochs": int(self.trained_epochs),
        }

    @classmethod
    def from_dict(cls: type, data: Dict[str, Any]) -> "ModelMeta":
        """Return metadata built from a plain dictionary.

        Args:
            data: Dictionary with the fields of the metadata.

        Raises:
            ValueError: If a required field is missing or malformed.
        """
        if not isinstance(data, dict):
            raise ValueError("meta must be a JSON object")
        required = (
            "format_version",
            "layer_sizes",
            "hidden_activation",
            "output_activation",
            "loss",
            "init",
            "classes",
            "input_kind",
            "invert",
            "trained_epochs",
        )
        missing = [name for name in required if name not in data]
        if missing:
            raise ValueError("meta is missing: {0}".format(", ".join(missing)))
        try:
            layer_sizes = [int(size) for size in data["layer_sizes"]]
            classes = [str(name) for name in data["classes"]]
            format_version = int(data["format_version"])
            trained_epochs = int(data["trained_epochs"])
            invert = bool(data["invert"])
            seed = data.get("seed")
            seed = None if seed is None else int(seed)
        except (TypeError, ValueError) as exc:
            raise ValueError("meta contains invalid values: {0}".format(exc))
        image_size: Optional[Tuple[int, int]] = None
        raw_size = data.get("image_size")
        if raw_size is not None:
            try:
                width, height = (int(value) for value in raw_size)
            except (TypeError, ValueError) as exc:
                raise ValueError("meta has an invalid image_size: {0}".format(exc))
            image_size = (width, height)
        return cls(
            format_version=format_version,
            layer_sizes=layer_sizes,
            hidden_activation=str(data["hidden_activation"]),
            output_activation=str(data["output_activation"]),
            loss=str(data["loss"]),
            init=str(data["init"]),
            classes=classes,
            input_kind=str(data["input_kind"]),
            image_size=image_size,
            invert=invert,
            seed=seed,
            trained_epochs=trained_epochs,
        )


def save_model(path: str, network: Network, meta: ModelMeta) -> None:
    """Write a model file with the weights, the biases and the metadata.

    The archive is written to a temporary file in the target directory and
    then moved onto the target, so an interrupted write cannot destroy an
    existing model.

    Args:
        path: Path of the model file to write.
        network: Network whose parameters are stored.
        meta: Configuration of the model.

    Raises:
        ModelFileError: If the file cannot be written.
    """
    target = Path(path)
    directory = target.parent if str(target.parent) else Path(".")
    if not directory.is_dir():
        raise ModelFileError("directory does not exist: {0}".format(directory))
    payload: Dict[str, np.ndarray] = {}
    for index, (weight, bias) in enumerate(zip(network.weights, network.biases)):
        payload["matrix_{0}".format(index)] = np.asarray(weight, dtype=float)
        payload["bias_{0}".format(index)] = np.asarray(bias, dtype=float)
    payload["meta"] = np.array(json.dumps(meta.to_dict(), sort_keys=True))
    handle, temporary_name = tempfile.mkstemp(
        dir=str(directory), prefix=target.name + ".", suffix=".tmp"
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        with open(temporary, "wb") as stream:
            np.savez(stream, **payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(temporary), str(target))
    except ModelFileError:
        _remove_quietly(temporary)
        raise
    except OSError as exc:
        _remove_quietly(temporary)
        raise ModelFileError("cannot write model file {0}: {1}".format(target, exc))


def load_model(path: str) -> Tuple[Network, ModelMeta]:
    """Read a model file and return the network and its metadata.

    Args:
        path: Path of the model file to read.

    Returns:
        A tuple of the network and the metadata.

    Raises:
        ModelFileError: If the file is missing, is not a model file, is
            corrupted, has an unsupported format version or contains shapes
            that do not match the metadata.
    """
    target = Path(path)
    if not target.is_file():
        raise ModelFileError("model file not found: {0}".format(target))
    try:
        with np.load(str(target), allow_pickle=False) as archive:
            meta = _read_meta(archive)
            if meta.format_version not in _SUPPORTED_FORMAT_VERSIONS:
                raise ModelFileError(
                    "unsupported format version: {0}".format(meta.format_version)
                )
            weights, biases = _read_parameters(archive, meta)
    except ModelFileError:
        raise
    except FileNotFoundError:
        raise ModelFileError("model file not found: {0}".format(target))
    except Exception as exc:
        raise ModelFileError("cannot read model file {0}: {1}".format(target, exc))
    try:
        network = Network(
            layer_sizes=meta.layer_sizes,
            hidden_activation=meta.hidden_activation,
            output_activation=meta.output_activation,
            init=meta.init,
            weights=weights,
            biases=biases,
        )
    except ValueError as exc:
        raise ModelFileError("model file is inconsistent: {0}".format(exc))
    return network, meta


def _read_meta(archive: Any) -> ModelMeta:
    """Return the metadata stored in an open archive."""
    if "meta" not in archive.files:
        raise ModelFileError("file is not a model file: no 'meta' entry")
    raw = archive["meta"]
    try:
        text = raw.item() if raw.shape == () else str(raw)
    except ValueError as exc:
        raise ModelFileError("cannot read 'meta': {0}".format(exc))
    if not isinstance(text, str):
        raise ModelFileError("'meta' is not a string")
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ModelFileError("'meta' is not valid JSON: {0}".format(exc))
    try:
        return ModelMeta.from_dict(data)
    except ValueError as exc:
        raise ModelFileError("invalid 'meta': {0}".format(exc))


def _read_parameters(
    archive: Any, meta: ModelMeta
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Return the weights and the biases of an archive, checked against meta."""
    layer_count = len(meta.layer_sizes) - 1
    if layer_count < 1:
        raise ModelFileError("'meta' has no layers")
    weights: List[np.ndarray] = []
    biases: List[np.ndarray] = []
    for index in range(layer_count):
        fan_in = meta.layer_sizes[index]
        fan_out = meta.layer_sizes[index + 1]
        weight_key = "matrix_{0}".format(index)
        bias_key = "bias_{0}".format(index)
        for key in (weight_key, bias_key):
            if key not in archive.files:
                raise ModelFileError("model file is missing the entry {0!r}".format(key))
        weight = np.asarray(archive[weight_key], dtype=float)
        bias = np.asarray(archive[bias_key], dtype=float)
        if weight.shape != (fan_out, fan_in):
            raise ModelFileError(
                "{0} must have shape {1}, got {2}".format(
                    weight_key, (fan_out, fan_in), weight.shape
                )
            )
        if bias.shape != (fan_out, 1):
            raise ModelFileError(
                "{0} must have shape {1}, got {2}".format(
                    bias_key, (fan_out, 1), bias.shape
                )
            )
        weights.append(weight)
        biases.append(bias)
    extra = [
        name
        for name in archive.files
        if name not in ("meta",)
        and name not in ["matrix_{0}".format(i) for i in range(layer_count)]
        and name not in ["bias_{0}".format(i) for i in range(layer_count)]
    ]
    if extra:
        raise ModelFileError(
            "model file has unexpected entries: {0}".format(", ".join(sorted(extra)))
        )
    return weights, biases


def _remove_quietly(path: Path) -> None:
    """Delete a file and ignore the errors."""
    try:
        path.unlink()
    except OSError:
        pass
