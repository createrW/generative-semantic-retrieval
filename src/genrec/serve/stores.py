"""In-memory stores of the serving process.

All of them are single-replica stand-ins for the shared services a multi-replica deployment
would use (documented seams): `CandidateCache` -> Redis, `HistoryStore` -> feature store,
`CandidateStore` -> key-value store read by the downstream ranker.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from genrec.data.splits import load_sequences
from genrec.infer.generate import write_candidates
from genrec.sid.vocab import sid_to_tokens, validate_sid_table

UNKNOWN_TARGET = -1  # jobs have no ground-truth next item


class ItemIndex:
    """`parent_asin` <-> `item_idx` and the SID string of every item."""

    def __init__(self, asins: Sequence[str], sid: np.ndarray) -> None:
        sid = np.asarray(sid)
        if len(asins) != sid.shape[0]:
            raise ValueError(f"{len(asins)} items but the SID table has {sid.shape[0]} rows")
        validate_sid_table(sid)
        self._asins = list(asins)
        self._index = {a: i for i, a in enumerate(self._asins)}
        if len(self._index) != len(self._asins):
            raise ValueError("duplicate parent_asin in the item table")
        self._sid = sid
        self.n_items = len(self._asins)

    @classmethod
    def from_data_dir(cls, data_dir: str | Path) -> ItemIndex:
        data_dir = Path(data_dir)
        items = pd.read_parquet(data_dir / "processed" / "items.parquet",
                                columns=["item_idx", "parent_asin"])
        if not np.array_equal(items["item_idx"].to_numpy(), np.arange(len(items))):
            raise ValueError("items.parquet: item_idx must equal arange(N) in row order")
        sid = np.load(data_dir / "sid" / "sid.npy", allow_pickle=False)
        return cls(items["parent_asin"].tolist(), sid)

    def idx(self, parent_asin: str) -> int:
        """item_idx of `parent_asin`; KeyError when unknown."""
        return self._index[parent_asin]

    def asin(self, item_idx: int) -> str:
        return self._asins[int(item_idx)]

    def sid(self, item_idx: int) -> str:
        """SID string such as "<a_1><b_2><c_3><d_0>"."""
        return sid_to_tokens(self._sid[int(item_idx)])


class HistoryStore:
    """user_id -> chronological item_idx list; thread-safe, appendable (near-line events)."""

    def __init__(self, user_ids: Sequence[str], sequences: Sequence[Sequence[int]]) -> None:
        if len(user_ids) != len(sequences):
            raise ValueError(f"{len(user_ids)} users but {len(sequences)} sequences")
        self._lock = threading.Lock()
        self._seq: dict[str, list[int]] = {
            u: [int(i) for i in s] for u, s in zip(user_ids, sequences, strict=True)
        }
        if len(self._seq) != len(user_ids):
            raise ValueError("duplicate user_id in the user table")
        self._user_idx = {u: i for i, u in enumerate(user_ids)}

    @classmethod
    def from_data_dir(cls, data_dir: str | Path) -> HistoryStore:
        proc = Path(data_dir) / "processed"
        users = pd.read_parquet(proc / "users.parquet", columns=["user_idx", "user_id"])
        sequences = load_sequences(proc / "sequences.parquet")
        if not np.array_equal(users["user_idx"].to_numpy(), np.arange(len(users))):
            raise ValueError("users.parquet: user_idx must equal arange(U) in row order")
        return cls(users["user_id"].tolist(), sequences)

    def get(self, user_id: str) -> list[int]:
        """Copy of the user's history; KeyError when unknown."""
        with self._lock:
            return list(self._seq[user_id])

    def append(self, user_id: str, item_idx: int) -> None:
        with self._lock:
            self._seq.setdefault(user_id, []).append(int(item_idx))

    def user_idx(self, user_id: str) -> int:
        """Dense user index, -1 for users created at runtime; KeyError when unknown."""
        with self._lock:
            if user_id not in self._seq:
                raise KeyError(user_id)
            return self._user_idx.get(user_id, -1)

    def __contains__(self, user_id: str) -> bool:
        with self._lock:
            return user_id in self._seq

    def __len__(self) -> int:
        with self._lock:
            return len(self._seq)


class CandidateCache:
    """LRU + TTL cache. Keys are tuples whose first element is the user id.

    `clock` is injectable so tests control expiry. Thread-safe.
    """

    def __init__(
        self,
        max_entries: int,
        ttl_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self._clock = clock
        self._lock = threading.Lock()
        self._data: OrderedDict[Hashable, tuple[float, object]] = OrderedDict()
        self._by_user: dict[str, set[Hashable]] = {}
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _drop(self, key: Hashable) -> None:
        self._data.pop(key, None)
        user = key[0]  # type: ignore[index]
        keys = self._by_user.get(user)
        if keys is not None:
            keys.discard(key)
            if not keys:
                del self._by_user[user]

    def get(self, key: Hashable):
        """The cached value or None (miss / expired)."""
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires, value = entry
            if self._clock() >= expires:
                self._drop(key)
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return value

    def put(self, key: Hashable, value: object) -> None:
        with self._lock:
            self._data[key] = (self._clock() + self.ttl_s, value)
            self._data.move_to_end(key)
            self._by_user.setdefault(key[0], set()).add(key)  # type: ignore[index]
            while len(self._data) > self.max_entries:
                oldest = next(iter(self._data))
                self._drop(oldest)
                self.evictions += 1

    def invalidate_user(self, user_id: str) -> int:
        """Remove every entry of `user_id`; returns how many were removed."""
        with self._lock:
            keys = list(self._by_user.get(user_id, ()))
            for key in keys:
                self._drop(key)
            return len(keys)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "size": len(self._data),
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
            }


class CandidateStore:
    """Persisted job results: one parquet per job in the candidates schema (data contract)."""

    def __init__(self, store_dir: str | Path) -> None:
        self.store_dir = Path(store_dir)

    def path(self, job_id: str) -> Path:
        return self.store_dir / f"{job_id}.parquet"

    def write(
        self,
        job_id: str,
        user_idx: np.ndarray,
        targets: np.ndarray,
        cand_items: np.ndarray,
        cand_scores: np.ndarray,
    ) -> Path:
        path = self.path(job_id)
        write_candidates(path, user_idx, targets, cand_items, cand_scores)
        return path
