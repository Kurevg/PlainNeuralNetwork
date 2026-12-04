"""Dataset loaders of the project.

The dataset type is detected from the path: a directory means images, a
file with the ``.csv`` extension means vectors (DOCS.md 7).
"""

from __future__ import annotations

import os
from typing import Optional, Sequence, Tuple

from .dataset import Dataset
from .images import (
    IMAGE_EXTENSIONS,
    ImageSizeError,
    load_image,
    load_image_vectors,
    scan_images,
)
from .tabular import DatasetFileError, load_csv

__all__ = [
    "Dataset",
    "DatasetFileError",
    "ImageSizeError",
    "IMAGE_EXTENSIONS",
    "load_csv",
    "load_dataset",
    "load_image",
    "load_image_vectors",
    "scan_images",
]

DEFAULT_IMAGE_SIZE = (32, 32)


def load_dataset(
    path: str,
    *,
    size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    invert: bool = False,
    resize: bool = False,
    label_from: str = "name",
    classes: Optional[Sequence[str]] = None,
) -> Dataset:
    """Load a dataset and detect its type from the path.

    A directory is read as an image dataset, a file with the ``.csv``
    extension is read as a vector dataset. Anything else is an error.

    Args:
        path: The path of the directory or of the CSV file.
        size: The size ``(width, height)`` of the images.
        invert: Whether the image values are inverted.
        resize: Whether images of another size are stretched to ``size``.
        label_from: Either ``"name"`` or ``"folder"``; used for images only.
        classes: The class list; when it is ``None`` the list is built
            from the labels.

    Returns:
        The dataset with its samples, labels and class list.

    Raises:
        ValueError: If the path does not exist, if its type is unknown,
            or if the data cannot be read.
    """
    source = str(path)
    if not os.path.exists(source):
        raise ValueError("no such file or directory: {0}".format(source))

    if os.path.isdir(source):
        x, labels = load_image_vectors(
            source,
            size,
            invert=invert,
            resize=resize,
            label_from=label_from,
        )
        return Dataset.from_labels(
            x,
            labels,
            classes=classes,
            input_kind="image",
            source=source,
            image_size=(int(size[0]), int(size[1])),
        )

    if source.lower().endswith(".csv"):
        x, labels = load_csv(source)
        return Dataset.from_labels(
            x,
            labels,
            classes=classes,
            input_kind="vector",
            source=source,
        )

    raise ValueError(
        "unknown dataset type: '{0}'; expected a directory with images or "
        "a .csv file".format(source)
    )
