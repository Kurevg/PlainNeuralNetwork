"""Dataset container and class handling (see DOCS.md 4.5 and 7.3).

The container keeps the inputs in the column-vector layout of the project:
``x`` has the shape ``(features, n)``, so one column is one sample. The
targets are stored as class indices; the class list defines which index
belongs to which label and is never re-sorted afterwards.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "build_class_list",
    "labels_to_indices",
    "Dataset",
]

# The kind of input a dataset holds.
_VECTOR = "vector"
_IMAGE = "image"


def _as_number(label: str) -> Optional[float]:
    """Return the numeric value of a label, or ``None`` if it is not numeric.

    Args:
        label: The label to inspect.

    Returns:
        The value of the label as a float, or ``None`` when the label is not
        a number.
    """
    try:
        return float(label)
    except (TypeError, ValueError):
        return None


def build_class_list(labels: Iterable[str]) -> List[str]:
    """Build the sorted list of unique class labels.

    If every label is numeric the labels are sorted as numbers (``2`` before
    ``10``); otherwise they are sorted as strings (DOCS.md 7.3).

    Args:
        labels: The labels of the samples; they are treated as strings.

    Returns:
        The unique labels in sorted order.

    Raises:
        ValueError: If the labels are empty.
    """
    names = [str(label) for label in labels]
    if not names:
        raise ValueError("cannot build a class list from an empty label sequence")
    unique = sorted(set(names))
    if all(_as_number(name) is not None for name in unique):
        unique.sort(key=lambda name: (_as_number(name), name))
    return unique


def labels_to_indices(labels: Iterable[str], classes: Sequence[str]) -> np.ndarray:
    """Map labels onto indices of the given class list.

    The class list is used as it is: it is never re-sorted, so the output
    neuron ``i`` keeps belonging to the class ``classes[i]`` (DOCS.md 7.3).

    Args:
        labels: The labels of the samples.
        classes: The class list the labels are matched against.

    Returns:
        The class index of every label, as an integer array.

    Raises:
        ValueError: If a label is not in the class list.
    """
    names = [str(label) for label in labels]
    known = [str(name) for name in classes]
    lookup = {name: index for index, name in enumerate(known)}
    unknown = sorted({name for name in names if name not in lookup})
    if unknown:
        raise ValueError(
            "unknown label(s): {0}; known classes: {1}".format(
                ", ".join(unknown), ", ".join(known)
            )
        )
    return np.array([lookup[name] for name in names], dtype=int)


@dataclass
class Dataset:
    """A dataset of samples with class labels.

    Attributes:
        x: The inputs, float64, of shape ``(features, n)``; one column per
            sample.
        y_idx: The class index of every sample, of shape ``(n,)``.
        classes: The class list; the index of a class is the index of its
            output neuron.
        input_kind: Either ``"vector"`` or ``"image"``.
        source: The path the dataset was loaded from; the file or folder
            name is shown in the summary.
        image_size: The size ``(width, height)`` of the images, or ``None``
            for vector datasets.
    """

    x: np.ndarray
    y_idx: np.ndarray
    classes: List[str] = field(default_factory=list)
    input_kind: str = _VECTOR
    source: str = ""
    image_size: Optional[Tuple[int, int]] = None

    def __post_init__(self) -> None:
        """Normalize the arrays and check the shapes.

        Raises:
            ValueError: If the shapes of the inputs and the targets do not
                fit each other, or if the input kind is unknown.
        """
        self.x = np.asarray(self.x, dtype=np.float64)
        if self.x.ndim == 1:
            self.x = self.x.reshape(1, -1)
        if self.x.ndim != 2:
            raise ValueError(
                "x must have the shape (features, n), got {0}".format(self.x.shape)
            )
        self.y_idx = np.asarray(self.y_idx, dtype=int).reshape(-1)
        if self.y_idx.size != self.x.shape[1]:
            raise ValueError(
                "x has {0} samples but y_idx has {1} entries".format(
                    self.x.shape[1], self.y_idx.size
                )
            )
        self.classes = [str(name) for name in self.classes]
        if self.input_kind not in (_VECTOR, _IMAGE):
            raise ValueError(
                "input_kind must be '{0}' or '{1}', got '{2}'".format(
                    _VECTOR, _IMAGE, self.input_kind
                )
            )

    @property
    def n_samples(self) -> int:
        """The number of samples in the dataset."""
        return int(self.x.shape[1])

    @property
    def n_inputs(self) -> int:
        """The number of input features of one sample."""
        return int(self.x.shape[0])

    @property
    def n_outputs(self) -> int:
        """The number of output neurons, one per class."""
        return len(self.classes)

    def one_hot(self) -> np.ndarray:
        """Return the one-hot targets of the dataset.

        Returns:
            The targets as a float64 array of shape ``(classes, n)``; one
            column per sample.
        """
        result = np.zeros((self.n_outputs, self.n_samples), dtype=np.float64)
        for sample, index in enumerate(self.y_idx):
            result[int(index), sample] = 1.0
        return result

    def name(self) -> str:
        """Return the name of the dataset source.

        Returns:
            The file or folder name of the source path, or ``"dataset"`` when
            the dataset has no source.
        """
        source = str(self.source).replace("\\", "/").rstrip("/")
        base = os.path.basename(source)
        return base if base else "dataset"

    def summary(self) -> str:
        """Return the one line summary of the dataset (DOCS.md 4.5).

        Returns:
            A line such as
            ``Dataset: dataset_example.csv | 4 samples | inputs: 2 | outputs: 2 (classes: false, true)``.
        """
        return "Dataset: {0} | {1} samples | inputs: {2} | outputs: {3} (classes: {4})".format(
            self.name(),
            self.n_samples,
            self.n_inputs,
            self.n_outputs,
            ", ".join(self.classes),
        )

    @classmethod
    def from_labels(
        cls: type,
        x: np.ndarray,
        labels: Iterable[str],
        classes: Optional[Sequence[str]] = None,
        input_kind: str = _VECTOR,
        source: str = "",
        image_size: Optional[Tuple[int, int]] = None,
    ) -> "Dataset":
        """Build a dataset from inputs and text labels.

        Args:
            x: The inputs, of shape ``(features, n)``; a one dimensional array
                is read as a single feature.
            labels: The label of every sample.
            classes: The class list to map the labels onto. When it is
                ``None`` the list is built from the labels.
            input_kind: Either ``"vector"`` or ``"image"``.
            source: The path the data was loaded from.
            image_size: The size ``(width, height)`` of the images, or
                ``None`` for vector datasets.

        Returns:
            The dataset with the class indices of the labels.

        Raises:
            ValueError: If the number of labels does not match the number of
                samples, or if a label is not in the given class list.
        """
        names = [str(label) for label in labels]
        data = np.asarray(x, dtype=np.float64)
        if data.ndim == 1:
            if data.size != len(names):
                raise ValueError(
                    "x has {0} values but {1} labels were given".format(
                        data.size, len(names)
                    )
                )
            data = data.reshape(1, -1)
        if data.ndim != 2:
            raise ValueError(
                "x must have the shape (features, n), got {0}".format(data.shape)
            )
        if data.shape[1] != len(names):
            raise ValueError(
                "x has {0} samples but {1} labels were given".format(
                    data.shape[1], len(names)
                )
            )
        class_list = (
            build_class_list(names) if classes is None else [str(c) for c in classes]
        )
        return cls(
            x=data,
            y_idx=labels_to_indices(names, class_list),
            classes=class_list,
            input_kind=input_kind,
            source=source,
            image_size=image_size,
        )
