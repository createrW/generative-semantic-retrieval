"""Per-dimension centering and a single global RMS scale for the fused item vectors."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np


def fit_norm_stats(emb: np.ndarray) -> dict[str, np.ndarray]:
    """emb [N, D] -> {"mean": float32 [D], "rms": float32 scalar array}.

    `rms` is the root of the mean squared centred value over all entries, so the average
    per-dimension variance of the normalized data is 1 (no per-dimension whitening).
    """
    emb = np.asarray(emb)
    if emb.ndim != 2 or emb.shape[0] == 0:
        raise ValueError(f"emb must have shape [N, D] with N > 0, got {emb.shape}")
    if not np.isfinite(emb).all():
        raise ValueError("emb contains NaN or Inf")
    mean = emb.astype(np.float64).mean(axis=0)
    centred = emb.astype(np.float64) - mean
    rms = float(np.sqrt((centred**2).mean()))
    if rms <= 0.0:
        raise ValueError("emb has zero variance: cannot compute an RMS scale")
    return {"mean": mean.astype(np.float32), "rms": np.asarray(rms, dtype=np.float32)}


def apply_norm(emb: np.ndarray, stats: Mapping[str, np.ndarray]) -> np.ndarray:
    """(emb - mean) / rms as float32; emb [N, D]."""
    emb = np.asarray(emb)
    mean = np.asarray(stats["mean"])
    if emb.ndim != 2 or emb.shape[1] != mean.shape[0]:
        raise ValueError(f"emb shape {emb.shape} does not match norm stats of width {mean.shape}")
    out = (emb.astype(np.float64) - mean.astype(np.float64)) / float(stats["rms"])
    return out.astype(np.float32)


def save_norm_stats(path: str | Path, stats: Mapping[str, np.ndarray]) -> None:
    """Write `sid/norm_stats.npz` with `mean` float32 [D] and `rms` float32 scalar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        mean=np.asarray(stats["mean"], dtype=np.float32),
        rms=np.asarray(stats["rms"], dtype=np.float32),
    )


def load_norm_stats(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        stats = {"mean": f["mean"].astype(np.float32), "rms": f["rms"].astype(np.float32)}
    if stats["mean"].ndim != 1 or stats["rms"].ndim != 0:
        raise ValueError(
            f"{path}: expected mean [D] and scalar rms, got {stats['mean'].shape}, "
            f"{stats['rms'].shape}"
        )
    return stats
