"""Leave-one-out split rule (single source of truth, see data-contracts.md section 3).

For a chronological sequence s[0..n-1]:
  train sample t (1 <= t <= n-3): history s[:t], target s[t]
  val:  history s[:n-2], target s[n-2]
  test: history s[:n-1], target s[n-1]
Histories keep only the most recent `max_history` items, in chronological order.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

MIN_SEQ_LEN = 3  # the rule needs >= 3 items; real data guarantees >= 5 (checked in preprocess)


def _check_len(items: Sequence[int]) -> int:
    n = len(items)
    if n < MIN_SEQ_LEN:
        raise ValueError(f"sequence too short for leave-one-out split: {n} < {MIN_SEQ_LEN}")
    return n


def _tail(items: Sequence[int], end: int, max_history: int) -> list[int]:
    if max_history < 1:
        raise ValueError(f"max_history must be >= 1, got {max_history}")
    return [int(x) for x in items[max(0, end - max_history) : end]]


def split_sequence(items: Sequence[int]) -> tuple[list[int], int, int]:
    """Return (train_items = s[:-2], val_target = s[-2], test_target = s[-1])."""
    _check_len(items)
    seq = [int(x) for x in items]
    return seq[:-2], seq[-2], seq[-1]


def iter_train_samples(items: Sequence[int], max_history: int) -> Iterator[tuple[list[int], int]]:
    """Yield (history, target) for t in 1..n-3 with history = s[max(0, t-max_history):t]."""
    n = _check_len(items)
    _tail(items, 1, max_history)  # fail fast on a bad max_history (a generator would defer it)
    return ((_tail(items, t, max_history), int(items[t])) for t in range(1, n - 2))


def eval_sample(
    items: Sequence[int], split: Literal["val", "test"], max_history: int
) -> tuple[list[int], int]:
    """val: (s[:n-2][-max_history:], s[n-2]); test: (s[:n-1][-max_history:], s[n-1])."""
    n = _check_len(items)
    if split == "val":
        return _tail(items, n - 2, max_history), int(items[n - 2])
    if split == "test":
        return _tail(items, n - 1, max_history), int(items[n - 1])
    raise ValueError(f"split must be 'val' or 'test', got {split!r}")


def load_sequences(path: str | Path) -> list[np.ndarray]:
    """Read processed/sequences.parquet -> list indexed by user_idx of int32 item arrays."""
    df = pd.read_parquet(path, columns=["user_idx", "items"])
    users = df["user_idx"].to_numpy()
    if not np.array_equal(users, np.arange(len(df))):
        raise ValueError(f"{path}: user_idx must equal arange({len(df)}) in row order")
    return [np.asarray(x, dtype=np.int32) for x in df["items"]]


def train_interactions(sequences: Sequence[np.ndarray]) -> list[np.ndarray]:
    """[s[:-2] for s in sequences]: the only interactions anything fitted may see."""
    for u, s in enumerate(sequences):
        if len(s) < MIN_SEQ_LEN:
            raise ValueError(f"user {u}: sequence length {len(s)} < {MIN_SEQ_LEN}")
    return [np.asarray(s)[:-2] for s in sequences]
