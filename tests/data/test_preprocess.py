"""Preprocess tests on a tiny hand-written CSV + JSONL (offline)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf

from genrec.common.io import load_json
from genrec.data import preprocess as pp
from genrec.data.splits import load_sequences

# (user, asin, rating, timestamp); CSV row order is deliberately not sorted by user.
RATINGS = [
    ("U2", "B1", 5.0, 100),
    ("U2", "B3", 4.0, 200),
    ("U2", "B7", 3.0, 300),  # B7 has no title
    ("U2", "B4", 5.0, 400),
    ("U2", "B5", 2.0, 500),
    ("U1", "B1", 5.0, 10),
    ("U1", "B2", 4.0, 20),
    ("U1", "B3", 3.0, 30),
    ("U1", "B5", 5.0, 40),  # tie with B4: CSV order (B5 first) must win, not the asin order
    ("U1", "B4", 5.0, 40),
    ("U3", "B2", 5.0, 5),
    ("U3", "B6", 5.0, 6),
    ("U3", "B7", 5.0, 7),
    ("U3", "B1", 5.0, 8),
]


def _meta_records() -> list[dict]:
    img = lambda variant, n: {  # noqa: E731
        "thumb": f"t{n}",
        "large": f"https://img/{n}.jpg",
        "hi_res": f"https://img/{n}_hi.jpg",
        "variant": variant,
    }
    base = {"main_category": "Tools", "average_rating": 4.5, "rating_number": 12}
    return [
        {**base, "parent_asin": "B1", "title": "  Hex   Bolt\n M8 ", "store": "Acme",
         "categories": ["Industrial", "Fasteners", "Bolts"], "features": ["a", "b"],
         "description": ["d1", "d2"], "price": 3.5, "images": [img("MAIN", 1), img("PT01", 11)]},
        {**base, "parent_asin": "B2", "title": "Nut", "store": "", "categories": [],
         "features": [], "description": [], "price": None, "images": [img("PT01", 2)]},
        {**base, "parent_asin": "B3", "title": "Washer", "store": "Acme",
         "categories": ["Industrial"], "features": ["w"], "description": [], "price": "n/a",
         "images": [{"thumb": "https://img/3_thumb.jpg", "variant": "MAIN"}]},
        {**base, "parent_asin": "B4", "title": "Screw", "store": "S", "categories": ["x", "y"],
         "features": [], "description": [], "price": 1, "images": []},
        {**base, "parent_asin": "B5", "title": "Anchor", "store": "S", "categories": [],
         "features": [], "description": [], "price": 2.0, "images": [img("MAIN", 5)]},
        {**base, "parent_asin": "B6", "title": "Rod", "store": "S", "categories": [],
         "features": [], "description": [], "price": 2.0, "images": [img("MAIN", 6)]},
        {**base, "parent_asin": "B7", "title": "", "store": "Polisi", "categories": ["A", "B"],
         "features": ["Prints fast", "x"], "description": [], "price": None, "images": []},
        {**base, "parent_asin": "BX", "title": "Not rated", "images": []},
    ]


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame(RATINGS, columns=list(pp.RATING_COLUMNS)).to_csv(
        raw / "ratings_5core.csv", index=False
    )
    lines = [json.dumps(r) for r in _meta_records()]
    (raw / "meta.jsonl").write_text("\n".join(lines[:3]) + "\n\n" + "\n".join(lines[3:]) + "\n")
    return tmp_path


def _cfg(data_dir: Path, **pre) -> object:
    return OmegaConf.create(
        {
            "seed": 1,
            "data_dir": str(data_dir),
            "output_dir": str(data_dir / "out"),
            "preprocess": {
                "drop_items_without_title": True,
                "min_seq_len": 4,
                "max_history": 20,
                "text_max_chars": 600,
                **pre,
            },
        }
    )


def _meta(data_dir: Path) -> dict:
    return pp.stream_item_meta(data_dir / "raw" / "meta.jsonl", {r[1] for r in RATINGS})


# --------------------------------------------------------------------------- unit pieces


def test_select_image_url_prefers_main_then_first_and_large():
    imgs = [{"variant": "PT01", "large": "p1"}, {"variant": "MAIN", "large": "m", "hi_res": "h"}]
    assert pp.select_image_url(imgs) == "m"
    assert pp.select_image_url([{"variant": "PT01", "large": "p1"}, {"variant": "PT02"}]) == "p1"
    assert pp.select_image_url([{"variant": "MAIN", "hi_res": "h", "thumb": "t"}]) == "h"
    assert pp.select_image_url([{"variant": "MAIN", "thumb": "t"}]) == "t"
    # chosen element without any URL -> later elements are used
    assert pp.select_image_url([{"variant": "MAIN"}, {"variant": "PT01", "large": "p"}]) == "p"
    assert pp.select_image_url([]) is None
    assert pp.select_image_url(None) is None


def test_compose_item_text_title_first_truncated_and_fallback():
    meta = {"title": "Bolt", "store": "Acme", "categories": ["a", "b", "c"], "features": ["f"]}
    assert pp.compose_item_text(meta, 600) == "Bolt | Acme | b > c"
    assert pp.compose_item_text(meta, 6) == "Bolt |"
    assert pp.compose_item_text({**meta, "store": "", "categories": []}, 600) == "Bolt"
    no_title = {**meta, "title": ""}
    assert pp.compose_item_text(no_title, 600) == "Acme | b > c | f"


def test_stream_item_meta_keeps_only_wanted_and_normalizes(raw_dir: Path):
    meta = pp.stream_item_meta(raw_dir / "raw" / "meta.jsonl", {"B1", "B3"})
    assert set(meta) == {"B1", "B3"}
    assert meta["B1"]["title"] == "Hex Bolt M8"
    assert meta["B1"]["image_url"] == "https://img/1.jpg"
    assert meta["B3"]["price"] is None  # non-numeric price
    assert meta["B3"]["image_url"] == "https://img/3_thumb.jpg"


def test_stream_item_meta_rejects_duplicate_asin(tmp_path: Path):
    p = tmp_path / "m.jsonl"
    rows = [{"parent_asin": "A", "title": "x"}, {"parent_asin": "A", "title": "y"}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with pytest.raises(ValueError, match="duplicate parent_asin"):
        pp.stream_item_meta(p, {"A", "B"})


def test_stream_item_meta_detects_duplicate_after_all_wanted_found(tmp_path: Path):
    p = tmp_path / "m.jsonl"
    rows = [{"parent_asin": "A", "title": "x"}, {"parent_asin": "Z", "title": "z"}] * 2
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with pytest.raises(ValueError, match="duplicate parent_asin"):
        pp.stream_item_meta(p, {"A", "Z"})  # both found after 2 lines; the repeat must still raise


def test_load_ratings_rejects_duplicate_pairs(tmp_path: Path):
    p = tmp_path / "r.csv"
    pd.DataFrame(
        [("U", "A", 5.0, 1), ("U", "A", 4.0, 2)], columns=list(pp.RATING_COLUMNS)
    ).to_csv(p, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        pp.load_ratings(p)


# --------------------------------------------------------------------------- build_tables


def test_build_tables_drops_title_less_item_and_orders_chronologically(raw_dir: Path):
    ratings = pp.load_ratings(raw_dir / "raw" / "ratings_5core.csv")
    # U3 would fall to 3 interactions after the drop -> must raise, never silently drop a user
    with pytest.raises(ValueError, match="min_seq_len"):
        pp.build_tables(ratings, _meta(raw_dir), _cfg(raw_dir))

    cfg = _cfg(raw_dir, min_seq_len=3)
    users, items, inter, seqs, stats = pp.build_tables(ratings, _meta(raw_dir), cfg)
    assert users["user_id"].to_pylist() == ["U1", "U2", "U3"]
    assert items["parent_asin"].to_pylist() == ["B1", "B2", "B3", "B4", "B5", "B6"]  # B7 dropped
    s = {u: v for u, v in zip(seqs["user_idx"].to_pylist(), seqs["items"].to_pylist(), strict=True)}
    # U1: tie at ts=40 keeps CSV order B5 (idx 4) before B4 (idx 3)
    assert s[0] == [0, 1, 2, 4, 3]
    assert s[1] == [0, 2, 3, 4]  # U2 without B7
    assert s[2] == [1, 5, 0]
    assert stats["n_users"] == 3 and stats["n_items"] == 6 and stats["n_interactions"] == 12
    assert stats["n_items_dropped_no_title"] == 1 and stats["n_interactions_dropped"] == 2
    assert stats["n_train_samples"] == 12 - 3 * 3
    assert stats["title_coverage"] == 1.0
    # training interactions s[:-2]: U1 [0,1,2], U2 [0,2], U3 [1] -> items 3, 4, 5 are cold
    assert stats["n_cold_items"] == 3
    assert stats["n_val_targets_cold"] == 3  # val targets 4, 3, 5
    assert stats["n_test_targets_cold"] == 2  # test targets 3, 4, 0 -> item 0 is not cold


def test_build_tables_schema_and_dtypes(raw_dir: Path):
    ratings = pp.load_ratings(raw_dir / "raw" / "ratings_5core.csv")
    cfg = _cfg(raw_dir, min_seq_len=3)
    out = pp.build_tables(ratings, _meta(raw_dir), cfg)
    users, items, inter, seqs, _ = out
    assert str(items.schema.field("item_idx").type) == "int32"
    assert str(items.schema.field("categories").type) == "list<item: string>"
    assert str(items.schema.field("price").type) == "float"
    assert str(items.schema.field("rating_number").type) == "int32"
    assert str(inter.schema.field("timestamp").type) == "int64"
    assert str(inter.schema.field("rating").type) == "float"
    assert str(seqs.schema.field("items").type) == "list<item: int32>"
    assert items["image_url"].null_count == 1  # B4 has no images
    assert items["price"].null_count == 2  # B2 (None) and B3 (non numeric)
    assert all(t for t in items["text"].to_pylist())
    assert items["text"][0].as_py() == "Hex Bolt M8 | Acme | Fasteners > Bolts"
    df = inter.to_pandas()
    keys = df[["user_idx", "timestamp"]].to_numpy()
    assert (np.lexsort((keys[:, 1], keys[:, 0])) == np.arange(len(df))).all()
    assert not df.duplicated(["user_idx", "item_idx"]).any()
    # sequences and interactions describe the same chronology
    flat = np.concatenate([np.asarray(x) for x in seqs["items"].to_pylist()])
    assert (flat == df["item_idx"].to_numpy()).all()


def test_keeping_title_less_items_uses_fallback_text(raw_dir: Path):
    ratings = pp.load_ratings(raw_dir / "raw" / "ratings_5core.csv")
    cfg = _cfg(raw_dir, drop_items_without_title=False)
    _, items, inter, _, stats = pp.build_tables(ratings, _meta(raw_dir), cfg)
    assert stats["n_items"] == 7 and stats["n_interactions"] == 14
    assert stats["n_items_dropped_no_title"] == 0 and stats["n_interactions_dropped"] == 0
    assert stats["title_coverage"] == pytest.approx(6 / 7)
    assert items["text"][6].as_py() == "Polisi | A > B | Prints fast"
    assert stats["n_train_samples"] == 14 - 3 * 3


def test_title_filter_never_drops_a_user(raw_dir: Path):
    # U4 only rated the title-less B7: filtering would silently remove the user
    csv = raw_dir / "raw" / "ratings_5core.csv"
    extra = pd.DataFrame([("U4", "B7", 5.0, 1)], columns=list(pp.RATING_COLUMNS))
    pd.concat([pd.read_csv(csv), extra]).to_csv(csv, index=False)
    ratings = pp.load_ratings(csv)
    meta = pp.stream_item_meta(raw_dir / "raw" / "meta.jsonl", set(ratings["parent_asin"]))
    with pytest.raises(ValueError, match="removed 1 user"):
        pp.build_tables(ratings, meta, _cfg(raw_dir, min_seq_len=1))


def test_empty_item_text_raises(raw_dir: Path):
    ratings = pp.load_ratings(raw_dir / "raw" / "ratings_5core.csv")
    meta = _meta(raw_dir)
    meta["B7"].update(store="", categories=[], features=[])  # no title, nothing to fall back on
    cfg = _cfg(raw_dir, drop_items_without_title=False)
    with pytest.raises(ValueError, match="empty text"):
        pp.build_tables(ratings, meta, cfg)


def test_missing_metadata_raises(raw_dir: Path):
    ratings = pp.load_ratings(raw_dir / "raw" / "ratings_5core.csv")
    meta = _meta(raw_dir)
    del meta["B2"]
    with pytest.raises(ValueError, match="no metadata"):
        pp.build_tables(ratings, meta, _cfg(raw_dir, min_seq_len=3))


# --------------------------------------------------------------------------- end to end


def test_cli_end_to_end_writes_contract_files(raw_dir: Path):
    cfg_path = raw_dir / "data.yaml"
    cfg_path.write_text(OmegaConf.to_yaml(_cfg(raw_dir, min_seq_len=3)))
    pp.main(["--config", str(cfg_path)])
    proc = raw_dir / "processed"
    for name in ("users", "items", "interactions", "sequences"):
        assert (proc / f"{name}.parquet").is_file()
    stats = load_json(proc / "stats.json")
    assert stats["n_users"] == 3 and stats["config"]["preprocess"]["min_seq_len"] == 3
    seqs = load_sequences(proc / "sequences.parquet")  # c01 reader accepts our file
    assert [len(s) for s in seqs] == [5, 4, 3]
    assert pq.read_table(proc / "users.parquet").column_names == ["user_idx", "user_id"]


def test_cli_help(capsys):
    with pytest.raises(SystemExit) as exc:
        pp.main(["--help"])
    assert exc.value.code == 0
    assert "--config" in capsys.readouterr().out
