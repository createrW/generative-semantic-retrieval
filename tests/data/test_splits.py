import numpy as np
import pytest

from genrec.data.splits import (
    eval_sample,
    iter_train_samples,
    load_sequences,
    split_sequence,
    train_interactions,
)


def test_split_sequence():
    assert split_sequence([10, 11, 12, 13, 14]) == ([10, 11, 12], 13, 14)
    with pytest.raises(ValueError):
        split_sequence([1, 2])


def test_train_sample_count_and_targets():
    seq = [10, 11, 12, 13, 14, 15]
    samples = list(iter_train_samples(seq, max_history=20))
    assert samples == [([10], 11), ([10, 11], 12), ([10, 11, 12], 13)]
    train_items, val, test = split_sequence(seq)
    targets = [t for _, t in samples]
    assert val not in targets and test not in targets
    assert targets == train_items[1:]


def test_history_truncation_keeps_most_recent_in_order():
    seq = list(range(100, 110))
    samples = list(iter_train_samples(seq, max_history=3))
    assert samples[-1] == ([104, 105, 106], 107)
    assert samples[0] == ([100], 101)
    assert eval_sample(seq, "val", 3) == ([105, 106, 107], 108)
    assert eval_sample(seq, "test", 3) == ([106, 107, 108], 109)
    with pytest.raises(ValueError):
        eval_sample(seq, "train", 3)  # type: ignore[arg-type]


def test_iter_train_samples_validates_eagerly():
    with pytest.raises(ValueError):
        iter_train_samples([1, 2], max_history=5)  # no next() needed
    with pytest.raises(ValueError):
        iter_train_samples([1, 2, 3, 4], max_history=0)
    assert list(iter_train_samples([1, 2, 3], max_history=5)) == []  # n=3 -> no train sample


def test_eval_history_semantics():
    seq = [1, 2, 3, 4, 5]
    assert eval_sample(seq, "val", 20) == ([1, 2, 3], 4)
    assert eval_sample(seq, "test", 20) == ([1, 2, 3, 4], 5)  # val item joins the test history


def test_sample_count_formula_on_synthetic(synthetic_data_dir):
    seqs = load_sequences(synthetic_data_dir / "processed" / "sequences.parquet")
    n_inter = sum(len(s) for s in seqs)
    n_train = sum(len(list(iter_train_samples(s.tolist(), 20))) for s in seqs)
    assert n_train == n_inter - 3 * len(seqs)
    assert all(s.dtype == np.int32 for s in seqs)
    for s, t in zip(seqs, train_interactions(seqs), strict=True):
        assert t.tolist() == s[:-2].tolist()


def test_load_sequences_validates_user_idx(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "s.parquet"
    pq.write_table(
        pa.table({"user_idx": pa.array([1, 0], pa.int32()), "items": [[1, 2, 3], [4, 5, 6]]}), path
    )
    with pytest.raises(ValueError, match="user_idx"):
        load_sequences(path)
