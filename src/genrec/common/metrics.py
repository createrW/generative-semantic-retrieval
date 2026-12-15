"""The only HR / NDCG implementation (single ground-truth item per sample)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

DEFAULT_KS: tuple[int, ...] = (1, 5, 10, 20, 50)


def ranks_from_candidates(cand_items: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """cand_items [S, K] (best first), targets [S] -> [S] int64 1-based ranks, 0 if absent."""
    cand_items = np.asarray(cand_items)
    targets = np.asarray(targets)
    if cand_items.ndim != 2 or targets.shape != (cand_items.shape[0],):
        raise ValueError(
            f"expected cand_items [S, K] and targets [S], got {cand_items.shape}, {targets.shape}"
        )
    hit = cand_items == targets[:, None]
    found = hit.any(axis=1)
    return np.where(found, hit.argmax(axis=1) + 1, 0).astype(np.int64)


def ranking_metrics(ranks: np.ndarray, ks: Sequence[int] = DEFAULT_KS) -> dict[str, float]:
    """ranks: [S] int, 1-based rank of the target, 0 when absent.

    Returns {"HR@k", "NDCG@k"} as fractions in [0, 1]; rank 0 or rank > k is a miss.
    """
    ranks = np.asarray(ranks)
    if ranks.ndim != 1 or ranks.size == 0:
        raise ValueError(f"ranks must be a non-empty 1-D array, got shape {ranks.shape}")
    present = ranks > 0
    safe = np.where(present, ranks, 1).astype(np.float64)
    gain = 1.0 / np.log2(safe + 1.0)
    out: dict[str, float] = {}
    for k in ks:
        within = present & (ranks <= k)
        out[f"HR@{k}"] = float(within.mean())
        out[f"NDCG@{k}"] = float(np.where(within, gain, 0.0).mean())
    return out
