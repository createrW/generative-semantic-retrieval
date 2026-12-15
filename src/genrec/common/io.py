"""JSON and per-item array helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def _default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"object of type {type(obj).__name__} is not JSON serializable")


def save_json(obj: Any, path: str | Path) -> None:
    """Write `obj` as indented, key-sorted JSON; creates parent directories.

    The file is replaced atomically (hidden temporary file in the same directory, then a rename): a
    reader, or a job killed while writing, sees the old content or the new one, never half a file.
    Pipeline steps are skipped when "their" JSON exists, so a half-written one must never exist.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True, default=_default, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_item_array(
    path: str | Path, n_items: int, *, ndim: int | None = None, mmap: bool = False
) -> np.ndarray:
    """np.load a per-item array and check its first dimension (and optionally ndim)."""
    arr = np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)
    if arr.ndim == 0:
        raise ValueError(f"{path}: expected an array with a leading item dimension, got a scalar")
    if arr.shape[0] != n_items:
        raise ValueError(f"{path}: expected {n_items} rows, got {arr.shape[0]}")
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{path}: expected {ndim} dims, got shape {arr.shape}")
    return arr
