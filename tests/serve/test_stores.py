import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from genrec.serve.stores import CandidateCache, CandidateStore, ItemIndex
from genrec.sid.vocab import sid_to_tokens, tokens_to_sid


def test_item_index_round_trip(stores, synthetic_data_dir):
    _, items = stores
    sid = np.load(synthetic_data_dir / "sid" / "sid.npy")
    assert items.n_items == len(sid)
    for i in (0, 7, items.n_items - 1):
        assert items.idx(items.asin(i)) == i
        assert items.sid(i) == sid_to_tokens(sid[i])
        assert tokens_to_sid(items.sid(i)) == tuple(int(x) for x in sid[i])
    with pytest.raises(KeyError):
        items.idx("nope")


def test_item_index_rejects_size_mismatch():
    with pytest.raises(ValueError, match="rows"):
        ItemIndex(["a", "b"], np.zeros((3, 4), dtype=np.int16))


def test_history_store_get_append_user_idx(stores):
    history, _ = stores
    first = history.get("U00000")
    got = history.get("U00000")
    got.append(999)  # get returns a copy
    assert history.get("U00000") == first
    assert history.user_idx("U00000") == 0 and history.user_idx("U00003") == 3
    history.append("U00000", 5)
    assert history.get("U00000") == [*first, 5]
    history.append("brand-new", 7)  # creates the user
    assert history.get("brand-new") == [7] and history.user_idx("brand-new") == -1
    assert "brand-new" in history and "ghost" not in history
    with pytest.raises(KeyError):
        history.get("ghost")
    with pytest.raises(KeyError):
        history.user_idx("ghost")


def test_cache_ttl_with_injected_clock():
    now = [0.0]
    cache = CandidateCache(max_entries=10, ttl_s=5, clock=lambda: now[0])
    cache.put(("u", "h", 5, True), [(1, 0.5)])
    assert cache.get(("u", "h", 5, True)) == [(1, 0.5)]
    now[0] = 4.9
    assert cache.get(("u", "h", 5, True)) is not None
    now[0] = 5.0  # expired
    assert cache.get(("u", "h", 5, True)) is None
    assert len(cache) == 0
    assert cache.stats["hits"] == 2 and cache.stats["misses"] == 1


def test_cache_lru_eviction_keeps_recently_used():
    cache = CandidateCache(max_entries=2, ttl_s=100)
    cache.put(("a", 1), 1)
    cache.put(("b", 1), 2)
    assert cache.get(("a", 1)) == 1  # a is now most recent
    cache.put(("c", 1), 3)  # evicts b
    assert cache.get(("b", 1)) is None
    assert cache.get(("a", 1)) == 1 and cache.get(("c", 1)) == 3
    assert cache.stats["evictions"] == 1


def test_cache_invalidate_user_removes_only_that_user():
    cache = CandidateCache(max_entries=10, ttl_s=100)
    cache.put(("a", "h1", 5), 1)
    cache.put(("a", "h2", 5), 2)
    cache.put(("b", "h1", 5), 3)
    assert cache.invalidate_user("a") == 2
    assert cache.get(("a", "h1", 5)) is None and cache.get(("b", "h1", 5)) == 3
    assert cache.invalidate_user("a") == 0


def test_candidate_store_writes_candidates_schema(tmp_path):
    store = CandidateStore(tmp_path / "jobs")
    items = np.array([[3, 1, 2], [0, 4, 5]], dtype=np.int32)
    scores = np.array([[-1, -2, -3], [-0.5, -1, -2]], dtype=np.float32)
    path = store.write("j1", np.array([4, -1]), np.array([-1, -1]), items, scores)
    assert path == store.path("j1") and path.is_file()
    table = pq.read_table(path)
    assert table.schema.field("user_idx").type == pa.int32()
    assert table.schema.field("target").type == pa.int32()
    assert table.schema.field("cand_items").type == pa.list_(pa.int32())
    assert table.schema.field("cand_scores").type == pa.list_(pa.float32())
    assert table["user_idx"].to_pylist() == [4, -1]
    assert table["cand_items"].to_pylist() == items.tolist()
