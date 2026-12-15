import numpy as np

from genrec.data.splits import load_sequences, train_interactions
from genrec.fusion.behavior_graph import build_behavior_graph


def _as_dict(g):
    return {(int(a), int(b)): float(w) for (a, b), w in zip(g.pairs, g.weights, strict=True)}


def test_toy_pairs_and_weights():
    seqs = [np.array([0, 1, 2, 3]), np.array([2, 0, 4])]
    g = build_behavior_graph(seqs, n_items=5, window=2)
    expected = {
        (0, 1): 1.0, (1, 2): 1.0, (2, 3): 1.0,  # distance 1
        (0, 2): 0.5 + 1.0,  # user0 distance 2, user1 distance 1
        (1, 3): 0.5,
        (0, 4): 1.0,
        (2, 4): 0.5,
    }  # fmt: skip
    assert _as_dict(g) == expected
    assert g.pairs.dtype == np.int32 and g.weights.dtype == np.float32
    assert (g.pairs[:, 0] < g.pairs[:, 1]).all()


def test_no_pairs_across_users_and_degree():
    g = build_behavior_graph([np.array([0, 1]), np.array([2, 3])], n_items=4, window=3)
    assert set(_as_dict(g)) == {(0, 1), (2, 3)}
    assert g.degree().tolist() == [1, 1, 1, 1]
    assert g.item_weight().tolist() == [1.0, 1.0, 1.0, 1.0]


def test_neighbor_table_sorted_and_padded():
    g = build_behavior_graph([np.array([0, 1, 2, 3])], n_items=5, window=3)
    idx, w = g.neighbor_table(2)
    assert idx.shape == (5, 2) and idx.dtype == np.int32 and w.dtype == np.float32
    assert idx[0].tolist() == [1, 2]  # weights 1, 1/2, 1/3 -> strongest two
    assert w[0].tolist() == [1.0, 0.5]
    assert idx[4].tolist() == [-1, -1] and w[4].tolist() == [0.0, 0.0]
    assert (np.diff(w, axis=1) <= 0).all()


def test_pairs_only_through_last_two_items_are_absent(synthetic_data_dir):
    seqs = load_sequences(synthetic_data_dir / "processed" / "sequences.parquet")
    n = int(max(s.max() for s in seqs)) + 1
    train = _as_dict(build_behavior_graph(train_interactions(seqs), n, window=3))
    # reference built independently from raw positions: only pairs with both ends in s[:-2]
    expect: dict[tuple[int, int], float] = {}
    for s in seqs:
        for d in range(1, 4):
            for t in range(len(s) - 2 - d):
                a, b = int(s[t]), int(s[t + d])
                if a != b:
                    key = (min(a, b), max(a, b))
                    expect[key] = expect.get(key, 0.0) + 1.0 / d
    assert set(train) == set(expect)
    assert all(abs(train[k] - expect[k]) < 1e-5 for k in expect)
    full = _as_dict(build_behavior_graph(seqs, n, window=3))
    assert set(full) - set(train), "fixture must contain pairs that exist only via s[-2:]"
