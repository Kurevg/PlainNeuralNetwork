"""Loader for image datasets stored in a directory (see DOCS.md 7.1).

The directory is searched recursively; the supported extensions are ``png``,
``jpg``, ``jpeg`` and ``bmp``. The paths are processed in sorted order so
that the same dataset always gives the same result (DOCS.md 10.3).

Pipeline of a single image: open -> composite the alpha channel onto a
white background -> grayscale -> resize if requested -> scale to [0, 1] ->
invert if requested -> flatten to a one dimensional vector.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

__all__ = [
    "IMAGE_EXTENSIONS",
    "ImageSizeError",
    "scan_images",
    "load_image",
    "load_image_vectors",
]

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")

LABEL_FROM_NAME = "name"
LABEL_FROM_FOLDER = "folder"


class ImageSizeError(ValueError):
    """Raised when an image does not have the requested size."""


def _sort_key(path: Path) -> str:
    """Return the sorting key of a path.

    Args:
        path: The path to sort.

    Returns:
        The path as a lower case string with forward slashes.
    """
    return str(path).replace("\\", "/").lower()


def scan_images(directory: str) -> List[Path]:
    """Find the images of a directory, recursively.

    Args:
        directory: The directory to search.

    Returns:
        The paths of the supported image files, sorted (DOCS.md 7.1).

    Raises:
        ValueError: If the path does not exist or is not a directory.
    """
    root = Path(str(directory))
    if not root.exists():
        raise ValueError("no such directory: {0}".format(root))
    if not root.is_dir():
        raise ValueError("not a directory: {0}".format(root))
    found = [
        item
        for item in root.rglob("*")
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(found, key=_sort_key)


def _to_grayscale_on_white(image: Image.Image) -> Image.Image:
    """Composite an image onto a white background and convert it to gray.

    Args:
        image: The opened image.

    Returns:
        The image in mode ``"L"``.
    """
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    background.paste(rgba, mask=rgba.split()[3])
    return background.convert("L")


def load_image(
    path: str,
    size: Tuple[int, int],
    invert: bool = False,
    resize: bool = False,
) -> np.ndarray:
    """Load one image as a flat vector of values in [0, 1].

    Args:
        path: The path of the image file.
        size: The requested size ``(width, height)``.
        invert: Whether the values are inverted (``1 - value``).
        resize: Whether an image of another size is stretched to ``size``
            with bilinear interpolation instead of being rejected.

    Returns:
        A float64 array of ``width * height`` values in [0, 1].

    Raises:
        ImageSizeError: If the image size differs from ``size`` and
            ``resize`` is ``False``.
        OSError: If the file cannot be opened.
    """
    width, height = int(size[0]), int(size[1])
    with Image.open(str(path)) as image:
        gray = _to_grayscale_on_white(image)
        if gray.size != (width, height):
            if not resize:
                raise ImageSizeError(
                    "{0}: the image is {1}x{2} but {3}x{4} is required".format(
                        os.path.basename(str(path)),
                        gray.size[0],
                        gray.size[1],
                        width,
                        height,
                    )
                )
            gray = gray.resize((width, height), Image.Resampling.BILINEAR)
        values = np.asarray(gray, dtype=np.float64) / 255.0
    vector = values.reshape(-1)
    if invert:
        vector = 1.0 - vector
    return vector


def _label_of(path: Path, label_from: str) -> str:
    """Return the label of an image.

    Args:
        path: The path of the image file.
        label_from: Either ``"name"`` (the file stem) or ``"folder"`` (the
            name of the parent directory).

    Returns:
        The label of the image.

    Raises:
        ValueError: If ``label_from`` is unknown.
    """
    if label_from == LABEL_FROM_NAME:
        return path.stem
    if label_from == LABEL_FROM_FOLDER:
        return path.parent.name
    raise ValueError(
        "label_from must be '{0}' or '{1}', got '{2}'".format(
            LABEL_FROM_NAME, LABEL_FROM_FOLDER, label_from
        )
    )


def load_image_vectors(
    directory: str,
    size: Tuple[int, int],
    invert: bool = False,
    resize: bool = False,
    label_from: str = LABEL_FROM_NAME,
    warn: Optional[Callable[[str], None]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Load every image of a directory as vectors.

    Images whose size differs from ``size`` are skipped with a warning
    unless ``resize`` is ``True``.

    Args:
        directory: The directory to search.
        size: The required size ``(width, height)``.
        invert: Whether the values are inverted.
        resize: Whether images of another size are stretched to ``size``.
        label_from: Either ``"name"`` or ``"folder"``.
        warn: The callback used to report a skipped image; it takes one
            message. The default reports a standard warning.

    Returns:
        A pair ``(x, labels)`` where ``x`` is a float64 array of shape
        ``(features, n)`` with one column per sample and ``labels`` holds
        the label of every sample.

    Raises:
        ValueError: If the directory has no images, if no image is left
            after skipping, or if ``label_from`` is unknown.
    """
    if warn is None:
        def warn(message: str) -> None:
            warnings.warn(message, stacklevel=2)

    paths = scan_images(directory)
    if not paths:
        raise ValueError(
            "no images found in '{0}' (supported: {1})".format(
                str(directory), ", ".join(IMAGE_EXTENSIONS)
            )
        )

    width, height = int(size[0]), int(size[1])
    columns: List[np.ndarray] = []
    labels: List[str] = []
    for path in paths:
        try:
            vector = load_image(path, (width, height), invert=invert, resize=resize)
        except ImageSizeError as error:
            warn("{0}: skipped ({1})".format(path, error))
            continue
        columns.append(vector)
        labels.append(_label_of(path, label_from))

    if not columns:
        raise ValueError(
            "no image of the size {0}x{1} found in '{2}'".format(
                width, height, str(directory)
            )
        )

    x = np.array(columns, dtype=np.float64).T
    return x, labels
