"""Validate a candidates parquet and compute HR / NDCG (`python -m genrec.infer.evaluate`)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from genrec.common.config import config_to_dict, load_config
from genrec.common.io import save_json
from genrec.common.logging import get_logger
from genrec.common.metrics import DEFAULT_KS, ranking_metrics, ranks_from_candidates

log = get_logger(__name__)

COLUMNS = ("user_idx", "target", "cand_items", "cand_scores")


def _matrix(df: pd.DataFrame, column: str, k: int, dtype) -> np.ndarray:
    lengths = df[column].map(len).to_numpy()
    bad = np.flatnonzero(lengths != k)
    if bad.size:
        raise ValueError(
            f"{column}: {bad.size} rows do not have exactly K={k} entries "
            f"(first bad row {int(bad[0])} has {int(lengths[bad[0]])})"
        )
    return np.stack(df[column].to_numpy()).astype(dtype, copy=False)


def _check_columns(df: pd.DataFrame) -> None:
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"candidates are missing columns {missing}; have {list(df.columns)}")
    if len(df) == 0:
        raise ValueError("candidates are empty")


def validate_candidates(df: pd.DataFrame, n_items: int, k: int) -> None:
    """Raise ValueError unless every row has exactly `k` distinct in-range items and finite,
    non-increasing scores."""
    _check_columns(df)
    items = _matrix(df, "cand_items", k, np.int64)
    scores = _matrix(df, "cand_scores", k, np.float64)
    if items.min() < 0 or items.max() >= n_items:
        raise ValueError(
            f"cand_items outside [0, {n_items}): min={items.min()}, max={items.max()}"
        )
    srt = np.sort(items, axis=1)
    dup_rows = np.flatnonzero((srt[:, 1:] == srt[:, :-1]).any(axis=1))
    if dup_rows.size:
        raise ValueError(
            f"{dup_rows.size} rows contain duplicate items (first bad row {int(dup_rows[0])})"
        )
    if not np.isfinite(scores).all():
        raise ValueError("cand_scores contain non-finite values")
    unsorted = np.flatnonzero((np.diff(scores, axis=1) > 0).any(axis=1))
    if unsorted.size:
        raise ValueError(
            f"{unsorted.size} rows have increasing scores (first bad row {int(unsorted[0])})"
        )
    targets = df["target"].to_numpy()
    if targets.min() < 0 or targets.max() >= n_items:
        raise ValueError(f"target outside [0, {n_items})")


def evaluate_candidates(
    df: pd.DataFrame, n_items: int, ks: Sequence[int] = DEFAULT_KS, k: int | None = None
) -> dict[str, float | int]:
    """HR@k / NDCG@k, `n_samples` and catalogue coverage of the recommended items.

    Every row must hold exactly `k` candidates (default: the length of the first row).
    `coverage` = distinct recommended items (all K candidates of all samples) / n_items;
    `coverage@10` uses only the first 10 candidates.
    """
    _check_columns(df)
    k_cand = len(df["cand_items"].iloc[0]) if k is None else int(k)
    validate_candidates(df, n_items, k_cand)
    if max(ks) > k_cand:
        raise ValueError(f"cannot evaluate k={max(ks)}: rows hold only K={k_cand} candidates")
    items = np.stack(df["cand_items"].to_numpy()).astype(np.int64)
    ranks = ranks_from_candidates(items, df["target"].to_numpy().astype(np.int64))
    out: dict[str, float | int] = dict(ranking_metrics(ranks, ks))
    out["n_samples"] = len(df)
    out["K"] = k_cand
    out["coverage"] = float(len(np.unique(items)) / n_items)
    out["coverage@10"] = float(len(np.unique(items[:, :10])) / n_items)
    return out


def evaluate_file(
    candidates_path: str | Path,
    n_items: int,
    metrics_path: str | Path,
    config: dict,
    k: int | None = None,
) -> dict:
    """Read a candidates parquet, evaluate it and write the metrics JSON with a config snapshot.

    `k` = required number of candidates per row (rows of any other length raise); None infers it
    from the first row.  HR / NDCG are reported at the default ks that are <= K.
    """
    df = pd.read_parquet(candidates_path)
    _check_columns(df)
    k_cand = len(df["cand_items"].iloc[0]) if k is None else int(k)
    ks = [x for x in DEFAULT_KS if x <= k_cand]
    metrics = evaluate_candidates(df, n_items, ks, k_cand)
    save_json({**metrics, "candidates": str(candidates_path), "config": config}, metrics_path)
    log.info(
        "%s: %s",
        candidates_path,
        {m: round(v, 4) for m, v in metrics.items() if isinstance(v, float)},
    )
    return metrics


def main(argv: Sequence[str] | None = None) -> None:
    cfg = load_config(argv, description="Evaluate generated candidates (HR / NDCG / coverage)")
    out_dir = Path(cfg.output_dir)
    path = out_dir / f"{cfg.split}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run genrec.infer.generate first")
    n_items = int(np.load(Path(cfg.data_dir) / "sid" / "sid.npy", mmap_mode="r").shape[0])
    k = None if cfg.get("num_beams") is None else int(cfg.num_beams)
    metrics = evaluate_file(
        path, n_items, out_dir / f"{cfg.split}.metrics.json", config_to_dict(cfg), k
    )
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
