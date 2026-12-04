"""Loader for tabular CSV datasets (see DOCS.md 7.2).

The first row of the file is a header. All columns except the last one hold
numeric inputs; the last column holds the class label. Every error points to
the file and to the row where the problem was found.
"""

from __future__ import annotations

import csv
import os
from typing import List, Tuple

import numpy as np

__all__ = ["load_csv"]


class DatasetFileError(ValueError):
    """Raised when a CSV dataset file cannot be read."""


def _is_number(value: str) -> bool:
    """Return whether a value can be read as a number.

    Args:
        value: The text to inspect.

    Returns:
        ``True`` when the text is a finite number.
    """
    try:
        number = float(value)
    except ValueError:
        return False
    return not (number != number or number in (float("inf"), float("-inf")))


def load_csv(path: str) -> Tuple[np.ndarray, List[str]]:
    """Load a CSV dataset.

    The header is the first row; every column but the last one holds a
    numeric input and the last column holds the class label.

    Args:
        path: The path of the CSV file.

    Returns:
        A pair ``(x, labels)`` where ``x`` is a float64 array of shape
        ``(features, n)`` with one column per sample and ``labels`` is the
        list of the string labels, one per sample.

    Raises:
        DatasetFileError: If the file is empty, has no header, has no data
            rows, has rows with the wrong number of columns, has a
            non-numeric value in an input column or an empty label.
        OSError: If the file cannot be opened.
    """
    name = os.path.basename(str(path))
    with open(str(path), "r", newline="", encoding="utf-8-sig") as handle:
        rows = [row for row in csv.reader(handle)]

    cleaned: List[List[str]] = []
    for row in rows:
        cells = [cell.strip() for cell in row]
        if not any(cells):
            continue
        cleaned.append(cells)

    if not cleaned:
        raise DatasetFileError("{0}: the file is empty".format(name))

    header = cleaned[0]
    if len(header) < 2:
        raise DatasetFileError(
            "{0}: row 1: the header needs an input column and a label column".format(
                name
            )
        )
    if _is_number(header[0]):
        raise DatasetFileError(
            "{0}: row 1: the header row is missing".format(name)
        )

    n_columns = len(header)
    features: List[List[float]] = []
    labels: List[str] = []

    for number, row in enumerate(cleaned[1:], start=2):
        if len(row) != n_columns:
            raise DatasetFileError(
                "{0}: row {1}: expected {2} columns, got {3}".format(
                    name, number, n_columns, len(row)
                )
            )
        values: List[float] = []
        for column, cell in enumerate(row[:-1], start=1):
            if not _is_number(cell):
                raise DatasetFileError(
                    "{0}: row {1}: column {2}: '{3}' is not a number".format(
                        name, number, column, cell
                    )
                )
            values.append(float(cell))
        label = row[-1]
        if not label:
            raise DatasetFileError(
                "{0}: row {1}: the label is empty".format(name, number)
            )
        features.append(values)
        labels.append(label)

    if not features:
        raise DatasetFileError("{0}: the file has no data rows".format(name))

    x = np.array(features, dtype=np.float64).T
    return x, labels
