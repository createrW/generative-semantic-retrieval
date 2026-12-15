import math

import numpy as np
import pytest

from genrec.common.metrics import ranking_metrics, ranks_from_candidates


def test_ranks_from_candidates_hit_and_absent():
    cands = np.array([[5, 3, 9], [1, 2, 3], [7, 7, 8]])
    targets = np.array([9, 4, 7])
    assert ranks_from_candidates(cands, targets).tolist() == [3, 0, 1]


def test_ranking_metrics_hand_computed():
    ranks = np.array([1, 3, 0, 60])  # hit@1, hit@3, absent, beyond k=50
    m = ranking_metrics(ranks, ks=(1, 5, 50))
    assert m["HR@1"] == pytest.approx(0.25)
    assert m["HR@5"] == pytest.approx(0.5)
    assert m["HR@50"] == pytest.approx(0.5)
    assert m["NDCG@1"] == pytest.approx(0.25)
    assert m["NDCG@5"] == pytest.approx((1.0 + 1.0 / math.log2(4)) / 4)
    assert m["NDCG@50"] == pytest.approx(m["NDCG@5"])


def test_ndcg_uses_log2_rank_plus_one():
    # rank 2 -> 1/log2(3); a 1/log2(rank) or 1/rank formula would give 1.0 or 0.5
    m = ranking_metrics(np.array([2]), ks=(2, 10))
    assert m["NDCG@2"] == pytest.approx(1.0 / math.log2(3))
    assert m["NDCG@10"] == pytest.approx(0.6309297535714574)
    assert ranking_metrics(np.array([2]), ks=(1,))["NDCG@1"] == 0.0  # beyond k is a miss


def test_ranking_metrics_default_keys_and_all_absent():
    m = ranking_metrics(np.zeros(4, dtype=int))
    assert set(m) == {f"{n}@{k}" for n in ("HR", "NDCG") for k in (1, 5, 10, 20, 50)}
    assert all(v == 0.0 for v in m.values())


def test_ranking_metrics_rejects_empty():
    with pytest.raises(ValueError):
        ranking_metrics(np.array([], dtype=int))
