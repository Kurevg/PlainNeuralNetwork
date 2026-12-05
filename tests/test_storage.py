"""Tests for the model file storage (DOCS.md 8, DOCS.md 12 item 7)."""

from __future__ import annotations

from pathlib import Path

import json

import numpy as np
import pytest

from plainnn.core.network import Network
from plainnn.storage.model_io import (
    FORMAT_VERSION,
    ModelFileError,
    ModelMeta,
    load_model,
    save_model,
)


def make_meta(**overrides) -> ModelMeta:
    """Return metadata for a small network."""
    values = {
        "format_version": FORMAT_VERSION,
        "layer_sizes": [3, 4, 2],
        "hidden_activation": "tanh",
        "output_activation": "softmax",
        "loss": "cross_entropy",
        "init": "xavier",
        "classes": ["cat", "dog"],
        "input_kind": "image",
        "image_size": (8, 6),
        "invert": True,
        "seed": 12345,
        "trained_epochs": 7,
    }
    values.update(overrides)
    return ModelMeta(**values)


def make_network(meta: ModelMeta, seed: int = 3) -> Network:
    """Return a network with deterministic weights for the given metadata."""
    network = Network(
        layer_sizes=meta.layer_sizes,
        hidden_activation=meta.hidden_activation,
        output_activation=meta.output_activation,
        init=meta.init,
        rng=np.random.default_rng(seed),
    )
    for index, weight in enumerate(network.weights):
        network.weights[index] = weight + 0.5 * (index + 1)
    return network


def test_round_trip_preserves_weights_biases_and_meta(tmp_path: Path) -> None:
    """Check that round trip preserves weights biases and meta."""
    meta = make_meta()
    network = make_network(meta)
    path = tmp_path / "model.npz"

    save_model(str(path), network, meta)
    loaded_network, loaded_meta = load_model(str(path))

    assert loaded_meta == meta
    assert len(loaded_network.weights) == len(network.weights)
    for saved, loaded in zip(network.weights, loaded_network.weights):
        np.testing.assert_allclose(saved, loaded)
    for saved, loaded in zip(network.biases, loaded_network.biases):
        np.testing.assert_allclose(saved, loaded)
    assert loaded_network.layer_sizes == meta.layer_sizes
    assert loaded_network.hidden_activation == meta.hidden_activation
    assert loaded_network.output_activation == meta.output_activation


def test_round_trip_keeps_vector_kind_without_image_size(tmp_path: Path) -> None:
    """Check that round trip keeps vector kind without image size."""
    meta = make_meta(input_kind="vector", image_size=None, invert=False)
    network = make_network(meta)
    path = tmp_path / "model.npz"

    save_model(str(path), network, meta)
    _, loaded_meta = load_model(str(path))

    assert loaded_meta.input_kind == "vector"
    assert loaded_meta.image_size is None
    assert loaded_meta.invert is False


def test_saved_file_uses_documented_keys(tmp_path: Path) -> None:
    """Check that saved file uses documented keys."""
    meta = make_meta()
    network = make_network(meta)
    path = tmp_path / "model.npz"

    save_model(str(path), network, meta)

    with np.load(str(path), allow_pickle=False) as archive:
        assert set(archive.files) == {"matrix_0", "bias_0", "matrix_1", "bias_1", "meta"}
        assert archive["matrix_0"].shape == (4, 3)
        assert archive["bias_0"].shape == (4, 1)
        assert archive["matrix_1"].shape == (2, 4)
        assert archive["bias_1"].shape == (2, 1)
        data = json.loads(archive["meta"].item())
    assert data["format_version"] == FORMAT_VERSION
    assert data["layer_sizes"] == [3, 4, 2]
    assert data["seed"] == 12345
    assert data["trained_epochs"] == 7


def test_shape_mismatch_is_an_error(tmp_path: Path) -> None:
    """Check that shape mismatch is an error."""
    meta = make_meta()
    network = make_network(meta)
    path = tmp_path / "model.npz"
    save_model(str(path), network, meta)

    with np.load(str(path), allow_pickle=False) as archive:
        payload = {name: archive[name] for name in archive.files}
    payload["matrix_0"] = np.zeros((5, 3))
    with open(path, "wb") as stream:
        np.savez(stream, **payload)

    with pytest.raises(ModelFileError):
        load_model(str(path))


def test_missing_key_is_an_error(tmp_path: Path) -> None:
    """Check that missing key is an error."""
    meta = make_meta()
    network = make_network(meta)
    path = tmp_path / "model.npz"
    save_model(str(path), network, meta)

    with np.load(str(path), allow_pickle=False) as archive:
        payload = {name: archive[name] for name in archive.files}
    del payload["bias_1"]
    with open(path, "wb") as stream:
        np.savez(stream, **payload)

    with pytest.raises(ModelFileError):
        load_model(str(path))


def test_tampered_meta_is_an_error(tmp_path: Path) -> None:
    """Check that tampered meta is an error."""
    meta = make_meta()
    network = make_network(meta)
    path = tmp_path / "model.npz"
    save_model(str(path), network, meta)

    with np.load(str(path), allow_pickle=False) as archive:
        payload = {name: archive[name] for name in archive.files}
    payload["meta"] = np.array("{not json")
    with open(path, "wb") as stream:
        np.savez(stream, **payload)

    with pytest.raises(ModelFileError):
        load_model(str(path))


def test_unsupported_format_version_is_an_error(tmp_path: Path) -> None:
    """Check that unsupported format version is an error."""
    meta = make_meta(format_version=99)
    network = make_network(meta)
    path = tmp_path / "model.npz"
    save_model(str(path), network, meta)

    with pytest.raises(ModelFileError):
        load_model(str(path))


def test_file_that_is_not_a_model_is_rejected(tmp_path: Path) -> None:
    """Check that file that is not a model is rejected."""
    path = tmp_path / "not-a-model.npz"
    np.savez(str(path), something=np.zeros(3))

    with pytest.raises(ModelFileError):
        load_model(str(path))


def test_non_npz_file_is_rejected(tmp_path: Path) -> None:
    """Check that non npz file is rejected."""
    path = tmp_path / "plain.txt"
    path.write_text("this is not a model file", encoding="utf-8")

    with pytest.raises(ModelFileError):
        load_model(str(path))


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    """Check that missing file is rejected."""
    path = tmp_path / "absent.npz"

    with pytest.raises(ModelFileError):
        load_model(str(path))


def test_pickled_content_is_rejected(tmp_path: Path) -> None:
    """Check that pickled content is rejected."""
    path = tmp_path / "pickled.npz"
    payload = {"meta": np.array({"a": 1}, dtype=object)}
    with open(path, "wb") as stream:
        np.savez(stream, **payload, allow_pickle=True)

    with pytest.raises(ModelFileError):
        load_model(str(path))


def test_save_replaces_existing_content(tmp_path: Path) -> None:
    """Check that save replaces existing content."""
    meta = make_meta()
    network = make_network(meta)
    path = tmp_path / "model.npz"
    save_model(str(path), network, meta)

    other_meta = make_meta(layer_sizes=[3, 5, 2], classes=["cat", "dog", "bird"])
    other_network = Network(
        layer_sizes=other_meta.layer_sizes,
        hidden_activation=other_meta.hidden_activation,
        output_activation=other_meta.output_activation,
        init=other_meta.init,
        rng=np.random.default_rng(11),
    )
    save_model(str(path), other_network, other_meta)

    loaded_network, loaded_meta = load_model(str(path))
    assert loaded_meta.layer_sizes == [3, 5, 2]
    assert loaded_network.layer_sizes == [3, 5, 2]


def test_save_leaves_no_temporary_files(tmp_path: Path) -> None:
    """Check that save leaves no temporary files."""
    meta = make_meta()
    network = make_network(meta)
    path = tmp_path / "model.npz"

    save_model(str(path), network, meta)

    names = sorted(entry.name for entry in tmp_path.iterdir())
    assert names == ["model.npz"]


def test_failed_write_leaves_no_temporary_files(tmp_path: Path) -> None:
    """Check that failed write leaves no temporary files."""
    meta = make_meta()
    network = make_network(meta)
    path = tmp_path / "missing-dir" / "model.npz"

    with pytest.raises(ModelFileError):
        save_model(str(path), network, meta)

    assert list(tmp_path.iterdir()) == []
