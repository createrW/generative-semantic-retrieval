"""Raw ratings + metadata -> processed/{users,items,interactions,sequences}.parquet + stats.json.

`meta.jsonl` is streamed line by line (1.1 GB): only the 5-core items are kept in memory.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import DictConfig

from genrec.common.config import config_to_dict, load_config
from genrec.common.io import save_json
from genrec.common.logging import get_logger
from genrec.data.splits import iter_train_samples, split_sequence

log = get_logger(__name__)

RATING_COLUMNS = ("user_id", "parent_asin", "rating", "timestamp")
LONG_TEXT_CHARS = 2000
IMAGE_URL_PREFERENCE = ("large", "hi_res", "thumb")
_WS = re.compile(r"\s+")


# --------------------------------------------------------------------------- ratings / metadata


def load_ratings(path: str | Path) -> pd.DataFrame:
    """Read the 5-core CSV; adds `row` = original row order (used as the timestamp tie-break)."""
    df = pd.read_csv(
        path,
        dtype={"user_id": "str", "parent_asin": "str", "rating": "float32", "timestamp": "int64"},
    )
    missing = [c for c in RATING_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if df[list(RATING_COLUMNS)].isna().any().any():
        raise ValueError(f"{path}: null values in {list(RATING_COLUMNS)}")
    n_dup = int(df.duplicated(["user_id", "parent_asin"]).sum())
    if n_dup:
        raise ValueError(f"{path}: {n_dup} duplicate (user_id, parent_asin) pairs")
    df["row"] = np.arange(len(df), dtype=np.int64)
    return df


def _clean(text: Any) -> str:
    return _WS.sub(" ", text).strip() if isinstance(text, str) else ""


def _str_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [s for s in (_clean(v) for v in value if isinstance(v, str)) if s]


def _float_or_none(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def select_image_url(images: Any) -> str | None:
    """URL of the MAIN image (else the first element), preferring large > hi_res > thumb.

    If the chosen element carries no URL, the remaining elements are tried in order.
    """
    if not isinstance(images, list):
        return None
    records = [r for r in images if isinstance(r, dict)]
    if not records:
        return None
    main = next((r for r in records if r.get("variant") == "MAIN"), records[0])
    for record in [main, *records]:
        for key in IMAGE_URL_PREFERENCE:
            url = record.get(key)
            if isinstance(url, str) and url.strip():
                return url.strip()
    return None


def _extract_meta(record: dict[str, Any]) -> dict[str, Any]:
    """Keep only the fields the pipeline uses."""
    return {
        "title": _clean(record.get("title")),
        "store": _clean(record.get("store")),
        "main_category": _clean(record.get("main_category")),
        "categories": _str_list(record.get("categories")),
        "features": _str_list(record.get("features")),
        "description": _str_list(record.get("description")),
        "price": _float_or_none(record.get("price")),
        "average_rating": _float_or_none(record.get("average_rating")),
        "rating_number": _float_or_none(record.get("rating_number")),
        "image_url": select_image_url(record.get("images")),
    }


def stream_item_meta(meta_path: str | Path, wanted: set[str]) -> dict[str, dict[str, Any]]:
    """One pass over a metadata JSONL file; returns {parent_asin: selected fields} for `wanted`.

    Only one line is parsed at a time. The whole file is scanned (no early exit) so that a
    duplicated `parent_asin` anywhere in it raises instead of silently keeping the first copy.
    """
    found: dict[str, dict[str, Any]] = {}
    with open(meta_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            asin = record.get("parent_asin")
            if asin not in wanted:
                continue
            if asin in found:
                raise ValueError(f"{meta_path}:{line_no}: duplicate parent_asin {asin}")
            found[asin] = _extract_meta(record)
    return found


def compose_item_text(meta: dict[str, Any], max_chars: int) -> str:
    """`title | store | last two category levels` (title first), truncated to `max_chars`.

    Without a title (only when title-less items are kept) fall back to store, categories and
    the first feature bullet.
    """
    categories = " > ".join(meta["categories"][-2:])
    if meta["title"]:
        parts = [meta["title"], meta["store"], categories]
    else:
        first_feature = meta["features"][0] if meta["features"] else ""
        parts = [meta["store"], categories, first_feature]
    return " | ".join(p for p in parts if p)[:max_chars].strip()


# --------------------------------------------------------------------------- tables


def _summary(values: np.ndarray, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_min": int(values.min()),
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_p99": float(np.percentile(values, 99)),
        f"{prefix}_max": int(values.max()),
    }


def _join_long(parts: list[str]) -> str:
    return " ".join(parts)[:LONG_TEXT_CHARS]


def _item_table(asins: np.ndarray, meta: dict[str, dict[str, Any]], text_max: int) -> pa.Table:
    rows = [meta[a] for a in asins]
    n = len(asins)

    def nullable(key: str, typ: pa.DataType, cast: type) -> pa.Array:
        vals = [None if r[key] is None else cast(r[key]) for r in rows]
        return pa.array(vals, type=typ)

    return pa.table(
        {
            "item_idx": pa.array(np.arange(n), type=pa.int32()),
            "parent_asin": pa.array(list(asins), type=pa.string()),
            "title": pa.array([r["title"] for r in rows], type=pa.string()),
            "store": pa.array([r["store"] for r in rows], type=pa.string()),
            "main_category": pa.array([r["main_category"] for r in rows], type=pa.string()),
            "categories": pa.array([r["categories"] for r in rows], type=pa.list_(pa.string())),
            "features": pa.array([_join_long(r["features"]) for r in rows], type=pa.string()),
            "description": pa.array([_join_long(r["description"]) for r in rows], type=pa.string()),
            "price": nullable("price", pa.float32(), float),
            "average_rating": nullable("average_rating", pa.float32(), float),
            "rating_number": nullable("rating_number", pa.int32(), int),
            "image_url": pa.array([r["image_url"] for r in rows], type=pa.string()),
            "text": pa.array([compose_item_text(r, text_max) for r in rows], type=pa.string()),
        }
    )


def build_tables(
    ratings: pd.DataFrame, meta: dict[str, dict[str, Any]], cfg: DictConfig
) -> tuple[pa.Table, pa.Table, pa.Table, pa.Table, dict[str, Any]]:
    """Return (users, items, interactions, sequences, stats) following data-contracts.md."""
    pcfg = cfg.preprocess
    asins_all = np.unique(ratings["parent_asin"].to_numpy(dtype=object))
    missing = [a for a in asins_all if a not in meta]
    if missing:
        raise ValueError(f"{len(missing)} rated items have no metadata, e.g. {missing[:5]}")

    no_title = {a for a in asins_all if not meta[a]["title"]}
    n_inter_before = len(ratings)
    n_users_raw = ratings["user_id"].nunique()
    if pcfg.drop_items_without_title and no_title:
        ratings = ratings[~ratings["parent_asin"].isin(no_title)]
        log.info("dropped %d item(s) without title and their interactions", len(no_title))
    else:
        no_title = set()
    n_dropped_items = len(no_title)
    n_dropped_inter = n_inter_before - len(ratings)

    user_ids = np.unique(ratings["user_id"].to_numpy(dtype=object))
    if len(user_ids) != n_users_raw:
        raise ValueError(
            f"title filter removed {n_users_raw - len(user_ids)} user(s) entirely; users must "
            "never be dropped (one test sample per user)"
        )
    asins = np.unique(ratings["parent_asin"].to_numpy(dtype=object))
    user_idx = np.searchsorted(user_ids, ratings["user_id"].to_numpy(dtype=object))
    item_idx = np.searchsorted(asins, ratings["parent_asin"].to_numpy(dtype=object))
    df = pd.DataFrame(
        {
            "user_idx": user_idx.astype(np.int32),
            "item_idx": item_idx.astype(np.int32),
            "rating": ratings["rating"].to_numpy(dtype=np.float32),
            "timestamp": ratings["timestamp"].to_numpy(dtype=np.int64),
            "row": ratings["row"].to_numpy(dtype=np.int64),
        }
    )
    # stable chronological order; timestamp ties keep the original CSV row order
    df = df.sort_values(["user_idx", "timestamp", "row"], kind="stable").reset_index(drop=True)
    n_users, n_items, n_inter = len(user_ids), len(asins), len(df)

    counts = np.bincount(df["user_idx"].to_numpy(), minlength=n_users)
    short = np.flatnonzero(counts < pcfg.min_seq_len)
    if short.size:
        raise ValueError(
            f"{short.size} user(s) have fewer than min_seq_len={pcfg.min_seq_len} interactions "
            f"(first: {user_ids[short[0]]} with {counts[short[0]]})"
        )

    bounds = np.concatenate([[0], np.cumsum(counts)])
    item_arr = df["item_idx"].to_numpy()
    ts_arr = df["timestamp"].to_numpy()
    seq_items = [item_arr[bounds[u] : bounds[u + 1]] for u in range(n_users)]
    seq_ts = [ts_arr[bounds[u] : bounds[u + 1]] for u in range(n_users)]

    users = pa.table(
        {
            "user_idx": pa.array(np.arange(n_users), type=pa.int32()),
            "user_id": pa.array(list(user_ids), type=pa.string()),
        }
    )
    items = _item_table(asins, meta, int(pcfg.text_max_chars))
    empty_text = [a for a, t in zip(asins, items["text"].to_pylist(), strict=True) if not t]
    if empty_text:
        raise ValueError(f"{len(empty_text)} item(s) have empty text, e.g. {empty_text[:5]}")
    interactions = pa.table(
        {
            "user_idx": pa.array(df["user_idx"].to_numpy(), type=pa.int32()),
            "item_idx": pa.array(df["item_idx"].to_numpy(), type=pa.int32()),
            "rating": pa.array(df["rating"].to_numpy(), type=pa.float32()),
            "timestamp": pa.array(df["timestamp"].to_numpy(), type=pa.int64()),
        }
    )
    sequences = pa.table(
        {
            "user_idx": pa.array(np.arange(n_users), type=pa.int32()),
            "items": pa.array([s.tolist() for s in seq_items], type=pa.list_(pa.int32())),
            "timestamps": pa.array([t.tolist() for t in seq_ts], type=pa.list_(pa.int64())),
        }
    )

    stats = _stats(items, seq_items, ts_arr, pcfg, n_dropped_items, n_dropped_inter)
    assert stats["n_users"] == n_users and stats["n_items"] == n_items
    assert stats["n_interactions"] == n_inter
    return users, items, interactions, sequences, stats


def _stats(
    items: pa.Table,
    seq_items: list[np.ndarray],
    timestamps: np.ndarray,
    pcfg: DictConfig,
    n_dropped_items: int,
    n_dropped_inter: int,
) -> dict[str, Any]:
    n_users, n_items = len(seq_items), items.num_rows
    lens = np.array([len(s) for s in seq_items])
    n_inter = int(lens.sum())

    train_sets = [split_sequence(s)[0] for s in seq_items]
    train_seen = np.zeros(n_items, dtype=bool)
    for t in train_sets:
        train_seen[t] = True
    val_t = np.array([split_sequence(s)[1] for s in seq_items])
    test_t = np.array([split_sequence(s)[2] for s in seq_items])
    n_train_samples = sum(
        1 for s in seq_items for _ in iter_train_samples(s.tolist(), int(pcfg.max_history))
    )
    if n_train_samples != n_inter - 3 * n_users:
        raise ValueError(
            f"n_train_samples {n_train_samples} != n_interactions - 3*n_users "
            f"({n_inter - 3 * n_users})"
        )
    item_counts = np.bincount(np.concatenate(seq_items), minlength=n_items)

    def coverage(col: str) -> float:
        values = items[col].to_pylist()
        return float(np.mean([bool(v) for v in values]))

    return {
        "n_users": n_users,
        "n_items": n_items,
        "n_interactions": n_inter,
        "n_train_samples": n_train_samples,
        "seq_len_min": int(lens.min()),
        "seq_len_mean": float(lens.mean()),
        "seq_len_median": float(np.median(lens)),
        "seq_len_max": int(lens.max()),
        "density": float(n_inter / (n_users * n_items)),
        "ts_min": int(timestamps.min()),
        "ts_max": int(timestamps.max()),
        "title_coverage": coverage("title"),
        "image_url_coverage": coverage("image_url"),
        "store_coverage": coverage("store"),
        "category_coverage": coverage("categories"),
        "n_items_dropped_no_title": n_dropped_items,
        "n_interactions_dropped": n_dropped_inter,
        **_summary(lens, "user_len"),
        **_summary(item_counts, "item_count"),
        "n_cold_items": int((~train_seen).sum()),
        "n_val_targets_cold": int((~train_seen[val_t]).sum()),
        "n_test_targets_cold": int((~train_seen[test_t]).sum()),
    }


# --------------------------------------------------------------------------- driver


def write_tables(
    out_dir: Path, users: pa.Table, items: pa.Table, inter: pa.Table, seqs: pa.Table
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("users", users),
        ("items", items),
        ("interactions", inter),
        ("sequences", seqs),
    ):
        pq.write_table(table, out_dir / f"{name}.parquet")


def run_preprocess(cfg: DictConfig) -> dict[str, Any]:
    raw = Path(cfg.data_dir) / "raw"
    out_dir = Path(cfg.data_dir) / "processed"
    ratings = load_ratings(raw / "ratings_5core.csv")
    wanted = set(ratings["parent_asin"].unique())
    log.info("ratings: %d rows, %d items; streaming meta.jsonl", len(ratings), len(wanted))
    meta = stream_item_meta(raw / "meta.jsonl", wanted)
    users, items, inter, seqs, stats = build_tables(ratings, meta, cfg)
    write_tables(out_dir, users, items, inter, seqs)
    stats["config"] = config_to_dict(cfg)
    save_json(stats, out_dir / "stats.json")
    log.info(
        "wrote %s: %d users, %d items, %d interactions, %d train samples",
        out_dir,
        stats["n_users"],
        stats["n_items"],
        stats["n_interactions"],
        stats["n_train_samples"],
    )
    return stats


def main(argv: Sequence[str] | None = None) -> None:
    cfg = load_config(argv, description="Preprocess the 5-core ratings and item metadata")
    stats = run_preprocess(cfg)
    summary = {k: v for k, v in stats.items() if k != "config"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
