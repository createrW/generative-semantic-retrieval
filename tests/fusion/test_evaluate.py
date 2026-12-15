import numpy as np
import torch

from genrec.common.io import load_item_array
from genrec.common.metrics import ranking_metrics
from genrec.fusion.evaluate import load_eval_sets, raw_baselines, vector_recall


def _brute(emb, histories, targets, history_len, decay, ks):
    emb = emb.astype(np.float64)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    ranks = []
    for h, t in zip(histories, targets, strict=True):
        recent = list(h[-history_len:])[::-1]  # age 0 = most recent
        v = sum(decay**a * emb[i] for a, i in enumerate(recent))
        v = v / np.linalg.norm(v)
        s = emb @ v
        tgt_score = s[t]
        s[list(h)] = -np.inf
        s[t] = -np.inf  # ties count against the target
        ranks.append(1 + int((s >= tgt_score).sum()))
    return ranking_metrics(np.array(ranks), ks)


def test_vector_recall_matches_bruteforce(synthetic_data_dir):
    d = synthetic_data_dir
    emb = load_item_array(d / "features" / "text_emb.npy", 120)
    hist, tgt = load_eval_sets(d)["val"]
    for history_len, decay in [(20, 0.7), (3, 0.5), (1, 1.0)]:
        got = vector_recall(
            emb, hist, tgt, history_len=history_len, decay=decay, ks=(1, 5, 10, 50),
            chunk_users=37, device=torch.device("cpu"),
        )  # fmt: skip
        exp = _brute(emb, hist, tgt, history_len, decay, (1, 5, 10, 50))
        assert got.keys() == exp.keys()
        for k in exp:
            assert abs(got[k] - exp[k]) < 1e-9, (history_len, decay, k)


def test_eval_sets_follow_split_rule(synthetic_data_dir):
    sets = load_eval_sets(synthetic_data_dir)
    (vh, vt), (th, tt) = sets["val"], sets["test"]
    assert len(vt) == len(tt) == 200
    for a, b in zip(vh, th, strict=True):
        assert len(b) == len(a) + 1  # the validation item joins the test history


def test_informative_embedding_beats_random(synthetic_data_dir):
    d = synthetic_data_dir
    hist, tgt = load_eval_sets(d)["val"]
    kw = dict(history_len=20, decay=0.7, ks=(10,), chunk_users=64, device="cpu")
    good = vector_recall(load_item_array(d / "features" / "text_emb.npy", 120), hist, tgt, **kw)
    rand = np.random.default_rng(0).normal(size=(120, 32)).astype(np.float32)
    assert good["HR@10"] > vector_recall(rand, hist, tgt, **kw)["HR@10"] + 0.1


def test_raw_baselines(synthetic_data_dir):
    d = synthetic_data_dir
    text = load_item_array(d / "features" / "text_emb.npy", 120)
    image = load_item_array(d / "features" / "image_emb.npy", 120)
    mask = load_item_array(d / "features" / "image_mask.npy", 120)
    b = raw_baselines(text, image, mask)
    assert set(b) == {"raw_text", "raw_image", "raw_mean"}
    assert np.array_equal(b["raw_image"][~mask], text[~mask])
    np.testing.assert_allclose(b["raw_mean"][~mask], text[~mask], atol=1e-6)
    np.testing.assert_allclose(b["raw_mean"][mask], (text + image)[mask] / np.linalg.norm(
        (text + image)[mask], axis=1, keepdims=True), atol=1e-6)  # fmt: skip


def test_collapsed_embedding_cannot_score_perfect_recall():
    """Constant embeddings tie every item: the target must rank behind all non-history items."""
    n = 50
    emb = np.ones((n, 4), dtype=np.float32)
    hist = [np.array([0, 1, 2, 3]), np.array([4, 5])]
    tgt = np.array([10, 11])
    out = vector_recall(
        emb, hist, tgt, history_len=3, decay=0.7, ks=(1, 10, 50), chunk_users=1, device="cpu"
    )
    assert out["HR@1"] == 0.0 and out["HR@10"] == 0.0
    assert out["HR@50"] == 1.0  # ranks are 46 and 48 (tied with every non-history item)


def test_ties_with_duplicate_items_match_bruteforce():
    rng = np.random.default_rng(3)
    base = rng.normal(size=(20, 6)).astype(np.float32)
    emb = np.concatenate([base, base[:10]])  # items 20..29 duplicate items 0..9 exactly
    hist = [rng.permutation(30)[:5] for _ in range(40)]
    tgt = np.array([int(rng.choice(np.setdiff1d(np.arange(30), h))) for h in hist])
    got = vector_recall(emb, hist, tgt, history_len=4, decay=0.8, ks=(1, 5, 10),
                        chunk_users=7, device="cpu")  # fmt: skip
    exp = _brute(emb, hist, tgt, 4, 0.8, (1, 5, 10))
    for k in exp:
        assert abs(got[k] - exp[k]) < 1e-9
