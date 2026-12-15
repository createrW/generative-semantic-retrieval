import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from genrec.common.io import load_json
from genrec.data.splits import load_sequences
from genrec.sid.vocab import validate_sid_table
from genrec.testing import make_synthetic_dataset


def test_processed_schemas(synthetic_data_dir):
    p = synthetic_data_dir / "processed"
    stats = load_json(p / "stats.json")
    n_users, n_items = stats["n_users"], stats["n_items"]

    users = pq.read_table(p / "users.parquet")
    assert str(users.schema.field("user_idx").type) == "int32"
    ids = users.column("user_id").to_pylist()
    assert ids == sorted(ids) and len(ids) == n_users

    items = pq.read_table(p / "items.parquet")
    assert items.column_names == [
        "item_idx", "parent_asin", "title", "store", "main_category", "categories",
        "features", "description", "price", "average_rating", "rating_number", "image_url", "text",
    ]  # fmt: skip
    types = {f.name: str(f.type) for f in items.schema}
    assert (
        types["item_idx"] == "int32"
        and types["price"] == "float"
        and types["rating_number"] == "int32"
    )
    assert types["categories"] == "list<element: string>"
    asin = items.column("parent_asin").to_pylist()
    assert asin == sorted(asin) and items.num_rows == n_items
    assert items.column("price").null_count > 0
    assert all(t for t in items.column("title").to_pylist())  # contract: no title-less items

    inter = pq.read_table(p / "interactions.parquet").to_pandas()
    assert inter.dtypes.astype(str).to_dict() == {
        "user_idx": "int32", "item_idx": "int32", "rating": "float32", "timestamp": "int64"
    }  # fmt: skip
    assert not inter.duplicated(["user_idx", "item_idx"]).any()
    key = inter.sort_values(["user_idx", "timestamp", "item_idx"], kind="stable")
    assert key.index.equals(inter.index)
    assert len(inter) == stats["n_interactions"]
    assert set(inter.item_idx) == set(range(n_items))

    seq = pq.read_table(p / "sequences.parquet")
    assert str(seq.schema.field("items").type) == "list<element: int32>"
    assert str(seq.schema.field("timestamps").type) == "list<element: int64>"
    seqs = load_sequences(p / "sequences.parquet")
    assert min(len(s) for s in seqs) >= 5
    ts = seq.column("timestamps").to_pylist()
    assert all(np.all(np.diff(t) > 0) for t in ts)
    flat = pd.DataFrame({"u": np.repeat(np.arange(n_users), [len(s) for s in seqs]),
                         "i": np.concatenate(seqs)})  # fmt: skip
    merged = flat.merge(inter, left_on=["u", "i"], right_on=["user_idx", "item_idx"])
    assert len(merged) == len(flat)
    assert stats["n_train_samples"] == stats["n_interactions"] - 3 * n_users


def test_feature_contracts(synthetic_data_dir):
    f = synthetic_data_dir / "features"
    n = load_json(synthetic_data_dir / "processed" / "stats.json")["n_items"]
    text, image, mask = (
        np.load(f / x) for x in ("text_emb.npy", "image_emb.npy", "image_mask.npy")
    )
    assert text.shape == (n, 32) and text.dtype == np.float32 and image.shape == text.shape
    assert mask.dtype == bool and mask.shape == (n,) and 0 < mask.sum() < n
    np.testing.assert_allclose(np.linalg.norm(text, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(image[mask], axis=1), 1.0, atol=1e-5)
    assert not image[~mask].any()
    meta = load_json(f / "meta.json")
    assert meta["n_images"] == int(mask.sum()) and meta["dim"] == 32 and meta["n_items"] == n


def test_cluster_signal_text_vs_unreliable_image(synthetic_data_dir):
    cluster = np.load(synthetic_data_dir / "processed" / "item_cluster.npy")
    f = synthetic_data_dir / "features"
    text, image, mask = (
        np.load(f / x) for x in ("text_emb.npy", "image_emb.npy", "image_mask.npy")
    )
    same = cluster[:, None] == cluster[None, :]
    off = ~np.eye(len(cluster), dtype=bool)

    def gap(emb, rows):
        sim = emb @ emb.T
        sel = rows[:, None] & rows[None, :] & off
        return sim[sel & same].mean() - sim[sel & ~same].mean()

    half = (cluster.max() + 1) // 2
    reliable = (cluster < half) & mask
    unreliable = (cluster >= half) & mask
    assert gap(text, np.ones(len(cluster), bool)) > 0.3
    assert gap(image, reliable) > 0.3
    assert abs(gap(image, unreliable)) < 0.1


def test_fused_emb_and_sid(synthetic_data_dir):
    emb = np.load(synthetic_data_dir / "fusion" / "item_emb.npy")
    n = load_json(synthetic_data_dir / "processed" / "stats.json")["n_items"]
    assert emb.shape == (n, 256) and emb.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)
    sid = np.load(synthetic_data_dir / "sid" / "sid.npy")
    cluster = np.load(synthetic_data_dir / "processed" / "item_cluster.npy")
    assert sid.shape == (n, 4) and sid.dtype == np.int16
    validate_sid_table(sid)
    assert (sid[:, 0] == cluster).all()
    assert (sid[:, 3] == 1).sum() >= 1
    abc = {tuple(r) for r in sid[:, :3].tolist()}
    assert len(abc) < n  # some rows differ only in d


def test_dataset_is_deterministic(tmp_path):
    a = make_synthetic_dataset(tmp_path / "a", seed=5)
    b = make_synthetic_dataset(tmp_path / "b", seed=5)
    assert a == b
    sa = pq.read_table(tmp_path / "a" / "processed" / "sequences.parquet")
    sb = pq.read_table(tmp_path / "b" / "processed" / "sequences.parquet")
    assert sa.equals(sb)


def test_tiny_lm_forward(tiny_lm):
    import time

    tok, model, start = tiny_lm
    assert start == 259 and len(tok) == start + 770
    emb = model.get_input_embeddings().weight
    assert emb.shape[0] == len(tok) and emb.shape[0] >= start + 770
    ids = torch.tensor([tok("<|im_start|>user\n<a_1><b_2><c_3><d_0><|im_end|>")["input_ids"]])
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=ids)
    assert out.logits.shape == (1, ids.shape[1], len(tok))
    assert time.perf_counter() - t0 < 10.0
    assert sum(p.numel() for p in model.parameters()) < 2_000_000
