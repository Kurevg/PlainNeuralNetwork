"""Tests of the image loader and of the dataset detection (DOCS.md 7, 7.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import warnings

import numpy as np
import pytest
from PIL import Image

from plainnn.loaders import load_dataset
from plainnn.loaders.images import (
    ImageSizeError,
    load_image,
    load_image_vectors,
    scan_images,
)


def _write_png(
    path: Path,
    size: Tuple[int, int],
    color: Tuple[int, int, int, int] = (0, 0, 0, 255),
    mode: str = "RGBA",
) -> Path:
    """Write a small PNG file and return its path."""
    image = Image.new(mode, size, color)
    image.save(str(path), "PNG")
    return path


def test_transparent_pixels_become_white(tmp_path: Path) -> None:
    """Check that transparent pixels become white."""
    path = _write_png(tmp_path / "a.png", (4, 4), (0, 0, 0, 0))
    vector = load_image(path, (4, 4))
    assert vector.shape == (16,)
    assert np.allclose(vector, 1.0)


def test_grayscale_conversion(tmp_path: Path) -> None:
    """Check that grayscale conversion."""
    path = _write_png(tmp_path / "a.png", (2, 2), (255, 0, 0, 255))
    vector = load_image(path, (2, 2))
    # pure red has luma 255*0.299 -> about 76
    assert np.allclose(vector, 76 / 255.0)


def test_values_are_scaled_to_unit_range(tmp_path: Path) -> None:
    """Check that values are scaled to unit range."""
    path = _write_png(tmp_path / "a.png", (2, 2), (128, 128, 128, 255))
    vector = load_image(path, (2, 2))
    assert vector.dtype == np.float64
    assert vector.min() >= 0.0 and vector.max() <= 1.0
    assert np.allclose(vector, 128 / 255.0)


def test_invert(tmp_path: Path) -> None:
    """Check that invert."""
    path = _write_png(tmp_path / "a.png", (2, 2), (0, 0, 0, 255))
    vector = load_image(path, (2, 2), invert=True)
    assert np.allclose(vector, 1.0)


def test_size_mismatch_raises(tmp_path: Path) -> None:
    """Check that size mismatch raises."""
    path = _write_png(tmp_path / "a.png", (4, 4))
    with pytest.raises(ImageSizeError):
        load_image(path, (8, 8))
    assert issubclass(ImageSizeError, ValueError)


def test_resize_stretches_the_image(tmp_path: Path) -> None:
    """Check that resize stretches the image."""
    path = _write_png(tmp_path / "a.png", (4, 4), (0, 0, 0, 255))
    vector = load_image(path, (8, 8), resize=True)
    assert vector.shape == (64,)
    assert np.allclose(vector, 0.0)


def test_scan_images_is_recursive_and_sorted(tmp_path: Path) -> None:
    """Check that scan images is recursive and sorted."""
    (tmp_path / "b").mkdir()
    _write_png(tmp_path / "b" / "2.png", (2, 2))
    _write_png(tmp_path / "a.png", (2, 2))
    _write_png(tmp_path / "b" / "1.jpg", (2, 2))
    (tmp_path / "note.txt").write_text("ignore me", encoding="utf-8")
    found = scan_images(tmp_path)
    names = [p.name for p in found]
    assert names == ["a.png", "1.jpg", "2.png"]


def test_load_image_vectors_skips_other_sizes_with_warning(tmp_path: Path) -> None:
    """Check that load image vectors skips other sizes with warning."""
    _write_png(tmp_path / "good.png", (4, 4))
    _write_png(tmp_path / "bad.png", (8, 8))
    messages = []
    x, labels = load_image_vectors(
        tmp_path, (4, 4), warn=messages.append
    )
    assert labels == ["good"]
    assert x.shape == (16, 1)
    assert len(messages) == 1
    assert "bad.png" in messages[0]


def test_load_image_vectors_warns_by_default(tmp_path: Path) -> None:
    """Check that load image vectors warns by default."""
    _write_png(tmp_path / "good.png", (4, 4))
    _write_png(tmp_path / "bad.png", (8, 8))
    with pytest.warns(UserWarning):
        load_image_vectors(tmp_path, (4, 4))


def test_load_image_vectors_without_resize_raises_when_nothing_left(tmp_path: Path) -> None:
    """Check that load image vectors without resize raises when nothing left."""
    _write_png(tmp_path / "bad.png", (8, 8))
    with pytest.raises(ValueError):
        load_image_vectors(tmp_path, (4, 4))


def test_load_image_vectors_on_empty_directory(tmp_path: Path) -> None:
    """Check that load image vectors on empty directory."""
    with pytest.raises(ValueError):
        load_image_vectors(tmp_path, (4, 4))


def test_label_from_name_and_folder(tmp_path: Path) -> None:
    """Check that label from name and folder."""
    folder = tmp_path / "cats"
    folder.mkdir()
    _write_png(folder / "001.png", (4, 4))
    _, labels = load_image_vectors(tmp_path, (4, 4), label_from="name")
    assert labels == ["001"]
    _, labels = load_image_vectors(tmp_path, (4, 4), label_from="folder")
    assert labels == ["cats"]


def test_load_dataset_detects_a_directory(tmp_path: Path) -> None:
    """Check that load dataset detects a directory."""
    _write_png(tmp_path / "cat.png", (4, 4), (0, 0, 0, 255))
    _write_png(tmp_path / "dog.png", (4, 4), (0, 0, 0, 255))
    dataset = load_dataset(str(tmp_path), size=(4, 4))
    assert dataset.input_kind == "image"
    assert dataset.image_size == (4, 4)
    assert dataset.n_samples == 2
    assert dataset.classes == ["cat", "dog"]
    assert dataset.n_inputs == 16


def test_load_dataset_detects_a_csv_file(tmp_path: Path) -> None:
    """Check that load dataset detects a csv file."""
    path = tmp_path / "data.csv"
    path.write_text("x1,x2,label\n0,0,false\n1,1,true\n", encoding="utf-8")
    dataset = load_dataset(str(path), size=(4, 4))
    assert dataset.input_kind == "vector"
    assert dataset.image_size is None
    assert dataset.n_samples == 2
    assert dataset.classes == ["false", "true"]


def test_load_dataset_rejects_unknown_extension(tmp_path: Path) -> None:
    """Check that load dataset rejects unknown extension."""
    path = tmp_path / "data.txt"
    path.write_text("nothing", encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(str(path))


def test_load_dataset_reports_a_missing_path(tmp_path: Path) -> None:
    """Check that load dataset reports a missing path."""
    with pytest.raises(ValueError):
        load_dataset(str(tmp_path / "nope"))
