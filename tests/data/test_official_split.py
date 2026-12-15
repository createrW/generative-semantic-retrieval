"""With title-dropping disabled the derived split must equal the official `last_out` files.

Skipped unless the real raw files are present (they are downloaded by `genrec.data.download`).
Item metadata is stubbed: the split depends only on the ratings file.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from genrec.data import preprocess as pp
from genrec.data.splits import split_sequence

RAW = Path("data/raw")
OFFICIAL = RAW / "official_split"
needs_files = pytest.mark.skipif(
    not (RAW / "ratings_5core.csv").is_file()
    or not all((OFFICIAL / f"last_out.{s}.csv").is_file() for s in ("train", "valid", "test")),
    reason="real raw files not downloaded",
)


@needs_files
def test_derived_split_equals_official_last_out():
    ratings = pp.load_ratings(RAW / "ratings_5core.csv")
    stub = {
        a: pp._extract_meta({"title": "t", "parent_asin": a})
        for a in ratings["parent_asin"].unique()
    }
    cfg = OmegaConf.create(
        {
            "preprocess": {
                "drop_items_without_title": False,
                "min_seq_len": 4,
                "max_history": 20,
                "text_max_chars": 600,
            }
        }
    )
    users, items, _, seqs, stats = pp.build_tables(ratings, stub, cfg)
    assert (stats["n_users"], stats["n_items"]) == (50985, 25848)
    assert (stats["n_interactions"], stats["n_train_samples"]) == (412947, 259992)

    user_ids = users["user_id"].to_pylist()
    asins = items["parent_asin"].to_pylist()
    derived = {"valid": {}, "test": {}}
    train_len = {}
    for uid, seq in zip(user_ids, seqs["items"].to_pylist(), strict=True):
        train, val, test = split_sequence(seq)
        derived["valid"][uid], derived["test"][uid] = asins[val], asins[test]
        train_len[uid] = len(train)
    for split in ("valid", "test"):
        off = pd.read_csv(OFFICIAL / f"last_out.{split}.csv")
        assert len(off) == len(user_ids)
        got = off["user_id"].map(derived[split])
        assert (got == off["parent_asin"]).all(), f"{split}: mismatching users"
    train = pd.read_csv(OFFICIAL / "last_out.train.csv")
    counts = train.groupby("user_id").size()
    assert (counts.reindex(user_ids).to_numpy() == [train_len[u] for u in user_ids]).all()
