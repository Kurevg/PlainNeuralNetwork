"""Tests for the dataset container and the CSV loader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from plainnn.loaders.dataset import Dataset, build_class_list, labels_to_indices
from plainnn.loaders.tabular import load_csv

XOR_CSV = "x1,x2,label\n0,0,false\n0,1,true\n1,0,true\n1,1,false\n"

THREE_CLASS_CSV = (
    "x,y,label\n"
    "0.1,0.2,left\n"
    "0.2,0.1,left\n"
    "0.9,0.8,right\n"
    "0.8,0.9,right\n"
    "0.5,0.9,up\n"
)


def write(tmp_path: Path, name: str, text: str) -> Path:
    """Write a text file and return its path."""
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_load_csv_xor(tmp_path: Path) -> None:
    """Check that load csv xor."""
    path = write(tmp_path, "dataset_example.csv", XOR_CSV)
    x, labels = load_csv(str(path))
    assert x.shape == (2, 4)
    assert labels == ["false", "true", "true", "false"]
    assert x.dtype == np.float64
    np.testing.assert_allclose(x[:, 0], [0.0, 0.0])
    np.testing.assert_allclose(x[:, 3], [1.0, 1.0])


def test_load_csv_three_classes(tmp_path: Path) -> None:
    """Check that load csv three classes."""
    path = write(tmp_path, "points.csv", THREE_CLASS_CSV)
    x, labels = load_csv(str(path))
    assert x.shape == (2, 5)
    assert labels == ["left", "left", "right", "right", "up"]
    np.testing.assert_allclose(x[:, 2], [0.9, 0.8])


def test_load_csv_strips_whitespace(tmp_path: Path) -> None:
    """Check that load csv strips whitespace."""
    path = write(tmp_path, "spaced.csv", "x1,x2,label\n 0 , 1 , true \n")
    x, labels = load_csv(str(path))
    assert labels == ["true"]
    np.testing.assert_allclose(x, [[0.0], [1.0]])


def test_build_class_list_numeric_sorting() -> None:
    """Check that build class list numeric sorting."""
    classes = build_class_list(["10", "2", "2", "1"])
    assert classes == ["1", "2", "10"]


def test_build_class_list_string_sorting() -> None:
    """Check that build class list string sorting."""
    classes = build_class_list(["up", "left", "right"])
    assert classes == ["left", "right", "up"]


def test_build_class_list_mixed_is_sorted_as_strings() -> None:
    """Check that build class list mixed is sorted as strings."""
    classes = build_class_list(["2", "10", "a"])
    assert classes == ["10", "2", "a"]


def test_labels_to_indices_unknown_label() -> None:
    """Check that labels to indices unknown label."""
    with pytest.raises(ValueError) as info:
        labels_to_indices(["a", "z"], ["a", "b"])
    message = str(info.value)
    assert "z" in message
    assert "a" in message and "b" in message


def test_labels_to_indices_keeps_the_class_order() -> None:
    """Check that labels to indices keeps the class order."""
    indices = labels_to_indices(["b", "a"], ["b", "a"])
    np.testing.assert_array_equal(indices, [0, 1])


def test_load_csv_unknown_label_in_dataset(tmp_path: Path) -> None:
    """Check that load csv unknown label in dataset."""
    path = write(tmp_path, "points.csv", THREE_CLASS_CSV)
    x, labels = load_csv(str(path))
    with pytest.raises(ValueError):
        Dataset.from_labels(x, labels, classes=["left", "right"])


def test_load_csv_empty_file(tmp_path: Path) -> None:
    """Check that load csv empty file."""
    path = write(tmp_path, "empty.csv", "")
    with pytest.raises(ValueError) as info:
        load_csv(str(path))
    assert "empty.csv" in str(info.value)


def test_load_csv_missing_header(tmp_path: Path) -> None:
    """Check that load csv missing header."""
    path = write(tmp_path, "noheader.csv", "0,0,false\n1,1,true\n")
    with pytest.raises(ValueError) as info:
        load_csv(str(path))
    message = str(info.value)
    assert "noheader.csv" in message
    assert "row 1" in message


def test_load_csv_wrong_number_of_columns(tmp_path: Path) -> None:
    """Check that load csv wrong number of columns."""
    path = write(tmp_path, "cols.csv", "x1,x2,label\n0,0,false\n1,true\n")
    with pytest.raises(ValueError) as info:
        load_csv(str(path))
    message = str(info.value)
    assert "cols.csv" in message
    assert "row 3" in message


def test_load_csv_non_numeric_value(tmp_path: Path) -> None:
    """Check that load csv non numeric value."""
    path = write(tmp_path, "text.csv", "x1,x2,label\n0,abc,false\n")
    with pytest.raises(ValueError) as info:
        load_csv(str(path))
    message = str(info.value)
    assert "text.csv" in message
    assert "row 2" in message


def test_load_csv_empty_label(tmp_path: Path) -> None:
    """Check that load csv empty label."""
    path = write(tmp_path, "nolabel.csv", "x1,x2,label\n0,0,\n")
    with pytest.raises(ValueError) as info:
        load_csv(str(path))
    message = str(info.value)
    assert "nolabel.csv" in message
    assert "row 2" in message


def test_load_csv_no_data_rows(tmp_path: Path) -> None:
    """Check that load csv no data rows."""
    path = write(tmp_path, "header.csv", "x1,x2,label\n")
    with pytest.raises(ValueError) as info:
        load_csv(str(path))
    assert "header.csv" in str(info.value)


def test_from_labels_with_a_given_class_list(tmp_path: Path) -> None:
    """Check that from labels with a given class list."""
    path = write(tmp_path, "points.csv", THREE_CLASS_CSV)
    x, labels = load_csv(str(path))
    dataset = Dataset.from_labels(
        x, labels, classes=["up", "right", "left"], source=str(path)
    )
    assert dataset.classes == ["up", "right", "left"]
    np.testing.assert_array_equal(dataset.y_idx, [2, 2, 1, 1, 0])
    assert dataset.n_outputs == 3


def test_from_labels_builds_the_class_list(tmp_path: Path) -> None:
    """Check that from labels builds the class list."""
    path = write(tmp_path, "points.csv", THREE_CLASS_CSV)
    x, labels = load_csv(str(path))
    dataset = Dataset.from_labels(x, labels, source=str(path))
    assert dataset.classes == ["left", "right", "up"]
    np.testing.assert_array_equal(dataset.y_idx, [0, 0, 1, 1, 2])


def test_dataset_one_hot(tmp_path: Path) -> None:
    """Check that dataset one hot."""
    path = write(tmp_path, "dataset_example.csv", XOR_CSV)
    x, labels = load_csv(str(path))
    dataset = Dataset.from_labels(x, labels, source=str(path))
    one_hot = dataset.one_hot()
    assert one_hot.shape == (2, 4)
    np.testing.assert_allclose(
        one_hot, [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]]
    )


def test_dataset_summary(tmp_path: Path) -> None:
    """Check that dataset summary."""
    path = write(tmp_path, "dataset_example.csv", XOR_CSV)
    x, labels = load_csv(str(path))
    dataset = Dataset.from_labels(x, labels, source=str(path))
    assert dataset.summary() == (
        "Dataset: dataset_example.csv | 4 samples | inputs: 2 | outputs: 2 "
        "(classes: false, true)"
    )


def test_dataset_counts(tmp_path: Path) -> None:
    """Check that dataset counts."""
    path = write(tmp_path, "points.csv", THREE_CLASS_CSV)
    x, labels = load_csv(str(path))
    dataset = Dataset.from_labels(x, labels, source=str(path))
    assert dataset.n_samples == 5
    assert dataset.n_inputs == 2
    assert dataset.n_outputs == 3
