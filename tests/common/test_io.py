import os

import numpy as np
import pytest

from genrec.common.io import load_item_array, load_json, save_json


def test_save_json_roundtrip_numpy_and_nested_dir(tmp_path):
    path = tmp_path / "a" / "b" / "x.json"
    save_json({"b": np.float32(1.5), "a": np.arange(3), "n": np.int64(2)}, path)
    assert load_json(path) == {"a": [0, 1, 2], "b": 1.5, "n": 2}
    assert path.read_text().startswith('{\n  "a"')  # indent=2, sorted keys


def test_save_json_replaces_the_file_atomically(tmp_path):
    """Steps are skipped when their JSON exists: a failed write must not leave half a file."""
    path = tmp_path / "x.json"
    save_json({"a": 1}, path)
    with pytest.raises(TypeError, match="not JSON serializable"):
        save_json({"a": 2, "z": object()}, path)  # fails after part of the text was produced
    assert load_json(path) == {"a": 1}  # the old content is intact
    assert [p.name for p in tmp_path.iterdir()] == ["x.json"]  # and no temporary file is left


def test_save_json_breaks_a_hard_link_instead_of_writing_through_it(tmp_path):
    """`selected/` holds hard links: rewriting one name must leave the other name untouched."""
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    save_json({"v": 1}, first)
    os.link(first, second)
    save_json({"v": 2}, first)
    assert load_json(first) == {"v": 2} and load_json(second) == {"v": 1}


def test_load_item_array_checks_rows_and_ndim(tmp_path):
    path = tmp_path / "x.npy"
    np.save(path, np.zeros((5, 3), dtype=np.float32))
    assert load_item_array(path, 5, ndim=2).shape == (5, 3)
    assert load_item_array(path, 5, mmap=True).shape == (5, 3)
    with pytest.raises(ValueError, match="expected 6 rows, got 5"):
        load_item_array(path, 6)
    with pytest.raises(ValueError, match="dims"):
        load_item_array(path, 5, ndim=1)


def test_load_item_array_rejects_scalar(tmp_path):
    path = tmp_path / "s.npy"
    np.save(path, np.float32(1.0))
    with pytest.raises(ValueError, match="scalar"):
        load_item_array(path, 1)
