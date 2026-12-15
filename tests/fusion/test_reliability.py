import numpy as np
import torch

from genrec.common.io import load_item_array
from genrec.data.splits import load_sequences, train_interactions
from genrec.fusion.behavior_graph import build_behavior_graph
from genrec.fusion.reliability import estimate_reliability, modality_auc


def _brute_auc(emb, i, j, valid):
    sims = emb @ emb[i]
    others = [k for k in range(len(emb)) if valid[k] and k not in (i, j)]
    s = sims[others]
    return float(((s < sims[j]).sum() + 0.5 * (s == sims[j]).sum()) / len(others))


def test_modality_auc_matches_bruteforce():
    g = torch.Generator().manual_seed(0)
    emb = torch.nn.functional.normalize(torch.randn(30, 8, generator=g), dim=1)
    valid = torch.ones(30, dtype=torch.bool)
    valid[[3, 7]] = False
    idx = torch.tensor([[1, 2, -1], [0, 3, 5]] + [[-1, -1, -1]] * 28)
    w = torch.tensor([[1.0, 2.0, 0.0], [0.5, 1.0, 1.5]] + [[0.0] * 3] * 28)
    auc = modality_auc(emb, idx, w, valid, chunk=7)
    e = emb.numpy()
    v = valid.numpy()
    exp0 = (1.0 * _brute_auc(e, 0, 1, v) + 2.0 * _brute_auc(e, 0, 2, v)) / 3.0
    exp1 = (0.5 * _brute_auc(e, 1, 0, v) + 1.5 * _brute_auc(e, 1, 5, v)) / 2.0  # 3 is invalid
    assert abs(auc[0].item() - exp0) < 1e-5
    assert abs(auc[1].item() - exp1) < 1e-5
    assert torch.isnan(auc[2:]).all() and not torch.isnan(auc[:2]).any()
    assert torch.isnan(modality_auc(emb, idx, w, valid & False, 7)).all()


def test_reliable_image_items_score_higher(synthetic_data_dir):
    d = synthetic_data_dir
    seqs = load_sequences(d / "processed" / "sequences.parquet")
    n = 120
    graph = build_behavior_graph(train_interactions(seqs), n, window=3)
    text = load_item_array(d / "features" / "text_emb.npy", n)
    image = load_item_array(d / "features" / "image_emb.npy", n)
    mask = load_item_array(d / "features" / "image_mask.npy", n)
    cluster = np.load(d / "processed" / "item_cluster.npy")
    out = estimate_reliability(
        text, image, mask, graph, max_neighbors=30, kappa=2.0, eps=1e-6, chunk=64,
        device=torch.device("cpu"),
    )  # fmt: skip
    rel = out["reliability"]
    assert rel.dtype == np.float32 and rel.shape == (n,)
    assert (rel >= 0).all() and (rel <= 1).all()
    assert (rel[~mask] == 0).all()
    reliable = (cluster < 4) & mask
    unreliable = (cluster >= 4) & mask
    assert rel[reliable].mean() > rel[unreliable].mean() + 0.1
    assert out["auc_image"][reliable].mean() > out["auc_image"][unreliable].mean() + 0.1
    assert 0.0 < out["rho_bar"] < 1.0


def _brute_modality_auc(emb, graph, valid, max_neighbors):
    """O(N^2) float64 reference: weighted midrank AUC over the strongest `max_neighbors`."""
    emb = emb.astype(np.float64)
    idx, w = graph.neighbor_table(max_neighbors)
    n = len(emb)
    out = np.full(n, np.nan)
    for i in range(n):
        if not valid[i]:
            continue
        num = den = 0.0
        for j, wij in zip(idx[i], w[i], strict=True):
            if j < 0 or not valid[j]:
                continue
            others = [k for k in range(n) if valid[k] and k not in (i, j)]
            s = emb[others] @ emb[i]
            sj = emb[j] @ emb[i]
            num += wij * ((s < sj).sum() + 0.5 * (s == sj).sum()) / len(others)
            den += wij
        if den > 0:
            out[i] = num / den
    return out


def test_modality_auc_matches_bruteforce_on_fixture_with_ties(synthetic_data_dir):
    d = synthetic_data_dir
    n = 120
    seqs = load_sequences(d / "processed" / "sequences.parquet")
    graph = build_behavior_graph(train_interactions(seqs), n, window=3)
    image = load_item_array(d / "features" / "image_emb.npy", n).copy()
    mask = load_item_array(d / "features" / "image_mask.npy", n).copy()
    # exact duplicates create genuine similarity ties (dyadic values keep float32 dot products
    # exact, so the reference and the device agree on every comparison)
    rng = np.random.default_rng(0)
    q = rng.integers(-2, 3, size=(n, 4)).astype(np.float32)
    q[q.sum(1) == 0, 0] = 1.0
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q = np.round(q * 8) / 8  # coarse grid -> many equal similarities
    q[np.linalg.norm(q, axis=1) == 0] = 0.5
    for emb, valid in [(image, mask), (q, np.ones(n, bool)), (q, mask)]:
        emb_t = torch.as_tensor(emb, dtype=torch.float32)
        idx, w = graph.neighbor_table(8)
        got = modality_auc(
            emb_t, torch.as_tensor(idx, dtype=torch.long), torch.as_tensor(w),
            torch.as_tensor(valid), chunk=50,
        ).numpy()  # fmt: skip
        exp = _brute_modality_auc(emb, graph, valid, 8)
        assert np.array_equal(np.isnan(got), np.isnan(exp))
        np.testing.assert_allclose(got[~np.isnan(exp)], exp[~np.isnan(exp)], atol=1e-5)
    # the coarse grid really produced ties between an item's neighbour and other items
    sims = q @ q.T
    assert min(len(np.unique(row)) for row in sims) < n // 2


def test_zero_image_rows_never_count_as_negatives():
    """Invalid (all-zero) rows have similarity 0 to everyone: they must not dilute the rank."""
    g = torch.Generator().manual_seed(0)
    emb = torch.nn.functional.normalize(torch.randn(12, 6, generator=g), dim=1)
    valid = torch.ones(12, dtype=torch.bool)
    valid[6:] = False
    emb[6:] = 0.0
    idx = torch.full((12, 1), -1)
    idx[0, 0] = 1
    w = torch.ones(12, 1)
    auc = modality_auc(emb, idx, w, valid, chunk=5)
    s = (emb[2:6] @ emb[0]).numpy()
    expect = ((s < (emb[1] @ emb[0]).item()).sum()) / 4.0
    assert abs(auc[0].item() - expect) < 1e-6
