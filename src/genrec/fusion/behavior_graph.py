"""Item co-occurrence graph from training interactions only.

Two items co-occur when they are at most `window` positions apart in a user's training
sequence; each occurrence adds `1 / positional distance` to the pair weight.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass
class BehaviorGraph:
    n_items: int
    pairs: np.ndarray  # [P, 2] int32, i < j, unique
    weights: np.ndarray  # [P] float32, sum over occurrences of 1 / positional distance

    def _directed(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        src = np.concatenate([self.pairs[:, 0], self.pairs[:, 1]]).astype(np.int64)
        dst = np.concatenate([self.pairs[:, 1], self.pairs[:, 0]]).astype(np.int64)
        w = np.concatenate([self.weights, self.weights])
        return src, dst, w

    def neighbor_table(self, max_neighbors: int) -> tuple[np.ndarray, np.ndarray]:
        """Strongest neighbours per item: idx [N, M] int32 (-1 pad), w [N, M] float32."""
        if max_neighbors < 1:
            raise ValueError(f"max_neighbors must be >= 1, got {max_neighbors}")
        src, dst, w = self._directed()
        idx = np.full((self.n_items, max_neighbors), -1, dtype=np.int32)
        out_w = np.zeros((self.n_items, max_neighbors), dtype=np.float32)
        if len(src) == 0:
            return idx, out_w
        order = np.lexsort((dst, -w, src))  # by src, then strongest first, then dst for determinism
        src, dst, w = src[order], dst[order], w[order]
        starts = np.searchsorted(src, src, side="left")  # first row of each src group
        rank = np.arange(len(src)) - starts
        keep = rank < max_neighbors
        idx[src[keep], rank[keep]] = dst[keep]
        out_w[src[keep], rank[keep]] = w[keep]
        return idx, out_w

    def degree(self) -> np.ndarray:
        """[N] number of distinct neighbours."""
        return np.bincount(self.pairs.reshape(-1), minlength=self.n_items).astype(np.int64)

    def item_weight(self) -> np.ndarray:
        """[N] weighted degree (sampling frequency of an item when pairs are drawn by weight)."""
        src, _, w = self._directed()
        return np.bincount(src, weights=w, minlength=self.n_items).astype(np.float64)


def build_behavior_graph(
    train_seqs: Sequence[np.ndarray], n_items: int, window: int
) -> BehaviorGraph:
    """Symmetric co-occurrence graph; `train_seqs` must be training interactions (s[:-2])."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    lens = np.array([len(s) for s in train_seqs], dtype=np.int64)
    flat = (
        np.concatenate([np.asarray(s, dtype=np.int64) for s in train_seqs])
        if len(train_seqs)
        else np.zeros(0, dtype=np.int64)
    )
    if flat.size and (flat.min() < 0 or flat.max() >= n_items):
        raise ValueError(f"item ids must lie in [0, {n_items}), got [{flat.min()}, {flat.max()}]")
    user = np.repeat(np.arange(len(lens)), lens)
    keys: list[np.ndarray] = []
    wts: list[np.ndarray] = []
    for d in range(1, window + 1):
        if len(flat) <= d:
            break
        same = user[:-d] == user[d:]
        a, b = flat[:-d][same], flat[d:][same]
        keep = a != b
        a, b = a[keep], b[keep]
        keys.append(np.minimum(a, b) * n_items + np.maximum(a, b))
        wts.append(np.full(len(a), 1.0 / d))
    if not keys:
        return BehaviorGraph(n_items, np.zeros((0, 2), np.int32), np.zeros(0, np.float32))
    key = np.concatenate(keys)
    w = np.concatenate(wts)
    uniq, inv = np.unique(key, return_inverse=True)
    wsum = np.bincount(inv, weights=w, minlength=len(uniq))
    pairs = np.stack([uniq // n_items, uniq % n_items], axis=1).astype(np.int32)
    return BehaviorGraph(n_items, pairs, wsum.astype(np.float32))
