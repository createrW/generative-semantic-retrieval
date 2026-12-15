"""Deterministic, offline synthetic artifacts and a tiny Qwen2-architecture LM.

Everything here is contract-compliant (see data-contracts.md) so that every module can be
developed and tested on CPU without data or model downloads.

Latent structure: items belong to `n_clusters` clusters; each user has a primary cluster and
draws most items from it. Text embeddings are cluster centroid + noise; image embeddings are
centroid + noise for the first half of the clusters (reliable image) and pure noise for the
second half (unreliable image).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from genrec.common.io import save_json
from genrec.sid.vocab import CODEBOOK_SIZE, register_sid_tokens, validate_sid_table

PRIMARY_CLUSTER_PROB = 0.8
MAX_TEXT_LEN = 64


def _rng(seed: int, salt: int) -> np.random.Generator:
    return np.random.default_rng([seed, salt])


def _normalize(x: np.ndarray) -> np.ndarray:
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def _centroids(n_clusters: int, dim: int, seed: int) -> np.ndarray:
    return _rng(seed, 101).normal(size=(n_clusters, dim)).astype(np.float32)


def _item_cluster(data_dir: Path) -> np.ndarray:
    path = data_dir / "processed" / "item_cluster.npy"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing: call make_synthetic_dataset first")
    return np.load(path)


def make_synthetic_dataset(
    data_dir: str | Path,
    n_users: int = 200,
    n_items: int = 120,
    n_clusters: int = 8,
    min_len: int = 5,
    max_len: int = 14,
    seed: int = 0,
) -> dict:
    """Write processed/{users,items,interactions,sequences}.parquet, stats.json, item_cluster.npy.

    No duplicate (user, item) pairs; every item appears at least once. Returns the stats dict.
    """
    data_dir = Path(data_dir)
    out = data_dir / "processed"
    out.mkdir(parents=True, exist_ok=True)
    if min_len < 5 or max_len < min_len:
        raise ValueError(f"need 5 <= min_len <= max_len, got {min_len}, {max_len}")
    if n_items < n_clusters or n_items < max_len:
        raise ValueError("n_items must be >= max(n_clusters, max_len)")
    rng = _rng(seed, 1)

    cluster = (np.arange(n_items) % n_clusters).astype(np.int32)
    rng.shuffle(cluster)
    pools = [np.flatnonzero(cluster == c) for c in range(n_clusters)]

    seqs: list[list[int]] = []
    for _ in range(n_users):
        primary = int(rng.integers(n_clusters))
        length = int(rng.integers(min_len, max_len + 1))
        chosen: list[int] = []
        seen: set[int] = set()
        while len(chosen) < length:
            pool = pools[primary] if rng.random() < PRIMARY_CLUSTER_PROB else np.arange(n_items)
            item = int(rng.choice(pool))
            if item not in seen:
                seen.add(item)
                chosen.append(item)
        seqs.append(chosen)

    # Make sure every item is used at least once without removing another item's last use.
    counts = np.bincount(np.concatenate(seqs), minlength=n_items)
    for missing in np.flatnonzero(counts == 0):
        for _ in range(10 * n_users):
            u = int(rng.integers(n_users))
            if int(missing) in seqs[u]:
                continue
            pos = int(rng.integers(len(seqs[u])))
            old = seqs[u][pos]
            if counts[old] > 1:
                seqs[u][pos] = int(missing)
                counts[old] -= 1
                counts[missing] += 1
                break
        else:
            raise ValueError("could not cover every item; increase n_users or sequence length")

    base_ts = 1_500_000_000_000
    ts_seqs = [
        (base_ts + np.cumsum(rng.integers(1, 5_000_000, size=len(s)))).astype(np.int64)
        for s in seqs
    ]
    ratings = [rng.integers(1, 6, size=len(s)).astype(np.float32) for s in seqs]

    users = pa.table(
        {
            "user_idx": pa.array(np.arange(n_users), type=pa.int32()),
            "user_id": pa.array([f"U{u:05d}" for u in range(n_users)], type=pa.string()),
        }
    )
    pq.write_table(users, out / "users.parquet")

    has_image = rng.random(n_items) > 0.1
    price = rng.uniform(1, 100, n_items).astype(np.float32)
    avg_rating = rng.uniform(1, 5, n_items).astype(np.float32)
    rating_number = rng.integers(5, 500, n_items).astype(np.int32)
    # data-contracts.md section 1: every kept item has a non-empty title
    titles = [f"Item {i} of cluster {cluster[i]}" for i in range(n_items)]
    stores = [f"Store {cluster[i]}" for i in range(n_items)]
    categories = [["Industrial", f"Cluster {cluster[i]}"] for i in range(n_items)]
    features = [f"feature of item {i}" for i in range(n_items)]
    descriptions = [f"description of item {i}" for i in range(n_items)]
    text = [
        f"Title: {titles[i]}\nStore: {stores[i]}\nFeatures: {features[i]}" for i in range(n_items)
    ]
    items = pa.table(
        {
            "item_idx": pa.array(np.arange(n_items), type=pa.int32()),
            "parent_asin": pa.array([f"B{i:05d}" for i in range(n_items)], type=pa.string()),
            "title": pa.array(titles, type=pa.string()),
            "store": pa.array(stores, type=pa.string()),
            "main_category": pa.array(["Industrial & Scientific"] * n_items, type=pa.string()),
            "categories": pa.array(categories, type=pa.list_(pa.string())),
            "features": pa.array(features, type=pa.string()),
            "description": pa.array(descriptions, type=pa.string()),
            "price": pa.array(price, type=pa.float32(), mask=rng.random(n_items) < 0.1),
            "average_rating": pa.array(avg_rating, type=pa.float32()),
            "rating_number": pa.array(rating_number, type=pa.int32()),
            "image_url": pa.array(
                [
                    f"https://example.invalid/{i}.jpg" if has_image[i] else None
                    for i in range(n_items)
                ],
                type=pa.string(),
            ),
            "text": pa.array(text, type=pa.string()),
        }
    )
    pq.write_table(items, out / "items.parquet")

    # interactions sorted by (user_idx, timestamp, item_idx); sequences are already chronological
    u_col = np.concatenate([np.full(len(s), u, dtype=np.int32) for u, s in enumerate(seqs)])
    i_col = np.concatenate([np.asarray(s, dtype=np.int32) for s in seqs])
    r_col = np.concatenate(ratings)
    t_col = np.concatenate(ts_seqs)
    order = np.lexsort((i_col, t_col, u_col))
    inter = pa.table(
        {
            "user_idx": pa.array(u_col[order], type=pa.int32()),
            "item_idx": pa.array(i_col[order], type=pa.int32()),
            "rating": pa.array(r_col[order], type=pa.float32()),
            "timestamp": pa.array(t_col[order], type=pa.int64()),
        }
    )
    pq.write_table(inter, out / "interactions.parquet")

    sequences = pa.table(
        {
            "user_idx": pa.array(np.arange(n_users), type=pa.int32()),
            "items": pa.array(
                [np.asarray(s, dtype=np.int32) for s in seqs], type=pa.list_(pa.int32())
            ),
            "timestamps": pa.array(ts_seqs, type=pa.list_(pa.int64())),
        }
    )
    pq.write_table(sequences, out / "sequences.parquet")
    np.save(out / "item_cluster.npy", cluster)

    lens = np.array([len(s) for s in seqs])
    n_inter = int(lens.sum())
    stats = {
        "n_users": n_users,
        "n_items": n_items,
        "n_interactions": n_inter,
        "n_train_samples": n_inter - 3 * n_users,
        "seq_len_min": int(lens.min()),
        "seq_len_mean": float(lens.mean()),
        "seq_len_median": float(np.median(lens)),
        "seq_len_max": int(lens.max()),
        "density": n_inter / (n_users * n_items),
        "ts_min": int(t_col.min()),
        "ts_max": int(t_col.max()),
        "title_coverage": 1.0,
        "image_url_coverage": float(has_image.mean()),
    }
    save_json(stats, out / "stats.json")
    return stats


def make_synthetic_features(
    data_dir: str | Path, dim: int = 32, missing_image_rate: float = 0.1, seed: int = 0
) -> None:
    """Write features/{text_emb,image_emb,image_mask}.npy and meta.json.

    Requires processed/item_cluster.npy. Missing images get an all-zero row and mask False.
    """
    data_dir = Path(data_dir)
    cluster = _item_cluster(data_dir)
    n = len(cluster)
    n_clusters = int(cluster.max()) + 1
    cents = _centroids(n_clusters, dim, seed)
    rng = _rng(seed, 2)
    text = _normalize(cents[cluster] + 0.5 * rng.normal(size=(n, dim)))
    reliable = cluster < max(1, n_clusters // 2)
    image = np.where(
        reliable[:, None],
        cents[cluster] + 0.5 * rng.normal(size=(n, dim)),
        rng.normal(size=(n, dim)),
    )
    image = _normalize(image)
    mask = rng.random(n) >= missing_image_rate
    if mask.all() and missing_image_rate > 0:
        mask[0] = False
    image[~mask] = 0.0
    feat = data_dir / "features"
    feat.mkdir(parents=True, exist_ok=True)
    np.save(feat / "text_emb.npy", text)
    np.save(feat / "image_emb.npy", image)
    np.save(feat / "image_mask.npy", mask)
    save_json(
        {
            "model_id": "synthetic",
            "dim": dim,
            "n_items": n,
            "n_images": int(mask.sum()),
            "max_text_len": MAX_TEXT_LEN,
            "dtype": "float32",
        },
        feat / "meta.json",
    )


def make_synthetic_item_emb(data_dir: str | Path, dim: int = 256, seed: int = 0) -> np.ndarray:
    """Write fusion/item_emb.npy: float32 [N, dim], L2-normalized, cluster-structured."""
    data_dir = Path(data_dir)
    cluster = _item_cluster(data_dir)
    n_clusters = int(cluster.max()) + 1
    cents = _centroids(n_clusters, dim, seed + 1)
    emb = _normalize(cents[cluster] + 0.5 * _rng(seed, 3).normal(size=(len(cluster), dim)))
    (data_dir / "fusion").mkdir(parents=True, exist_ok=True)
    np.save(data_dir / "fusion" / "item_emb.npy", emb)
    return emb


def make_synthetic_sid(
    data_dir: str | Path, seed: int = 0, n_collision_pairs: int = 3
) -> np.ndarray:
    """Write sid/sid.npy: int16 [N, 4] with unique rows.

    Items of the same cluster share the first code; a few rows differ from a sibling only in d.
    """
    data_dir = Path(data_dir)
    cluster = _item_cluster(data_dir)
    n_clusters = int(cluster.max()) + 1
    if n_clusters > CODEBOOK_SIZE:
        raise ValueError(f"n_clusters={n_clusters} exceeds the codebook size {CODEBOOK_SIZE}")
    rng = _rng(seed, 4)
    sid = np.zeros((len(cluster), 4), dtype=np.int16)
    sid[:, 0] = cluster
    for c in range(n_clusters):
        members = np.flatnonzero(cluster == c)
        if len(members) > CODEBOOK_SIZE * CODEBOOK_SIZE:
            raise ValueError("too many items in one cluster for a 2-level code")
        flat = rng.permutation(CODEBOOK_SIZE * CODEBOOK_SIZE)[: len(members)]
        sid[members, 1] = flat // CODEBOOK_SIZE
        sid[members, 2] = flat % CODEBOOK_SIZE
    done = 0
    for c in rng.permutation(n_clusters):
        members = np.flatnonzero(cluster == c)
        if done >= n_collision_pairs or len(members) < 2:
            continue
        p, q = members[0], members[1]
        sid[q, 1:3] = sid[p, 1:3]
        sid[q, 3] = 1
        done += 1
    validate_sid_table(sid)
    (data_dir / "sid").mkdir(parents=True, exist_ok=True)
    np.save(data_dir / "sid" / "sid.npy", sid)
    return sid


def build_tiny_tokenizer():
    """In-memory byte-level BPE tokenizer (no network) with ChatML special tokens.

    Special tokens: <|im_start|>, <|im_end|> (eos), <|endoftext|> (pad). Every string is
    encodable (byte-level), so SYSTEM_PROMPT and arbitrary text work.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tk = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(
        tokenizer_object=tk,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>"],
    )


def build_tiny_lm(
    seed: int = 0,
    hidden_size: int = 64,
    num_layers: int = 2,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    intermediate_size: int | None = None,
):
    """Return (tokenizer with SID tokens registered, random Qwen2 causal LM, sid_token_start).

    Defaults give the test fixture: hidden 64, 2 layers, 4 heads, 2 KV heads, embeddings resized
    to len(tokenizer). Larger sizes give a small from-scratch decoder (a TIGER-style baseline
    that trains on a laptop GPU) through the same code path as the real LLM.
    """
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    tok = build_tiny_tokenizer()
    cfg = Qwen2Config(
        vocab_size=len(tok),
        hidden_size=hidden_size,
        intermediate_size=intermediate_size or 2 * hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=1024,
        tie_word_embeddings=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        bos_token_id=None,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Qwen2ForCausalLM(cfg)
        start = register_sid_tokens(tok)
        model.resize_token_embeddings(len(tok))
    model.eval()
    return tok, model, start


__all__ = [
    "build_tiny_lm",
    "build_tiny_tokenizer",
    "make_synthetic_dataset",
    "make_synthetic_features",
    "make_synthetic_item_emb",
    "make_synthetic_sid",
]
