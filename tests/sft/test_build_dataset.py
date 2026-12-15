import numpy as np
import pandas as pd
import pytest

from genrec.common.io import load_json
from genrec.data.splits import load_sequences
from genrec.sft.build_dataset import build_sft_tables

MAX_HISTORY = 4


@pytest.fixture(scope="module")
def sequences(synthetic_data_dir):
    return load_sequences(synthetic_data_dir / "processed" / "sequences.parquet")


@pytest.fixture(scope="module")
def tables(sequences):
    return build_sft_tables(sequences, MAX_HISTORY)


def test_counts_follow_the_split_rule(sequences, tables):
    n_inter, n_users = sum(len(s) for s in sequences), len(sequences)
    assert len(tables["train"]) == n_inter - 3 * n_users
    assert len(tables["val"]) == len(tables["test"]) == n_users


def test_schema(tables):
    for table in tables.values():
        assert list(table.columns) == ["user_idx", "history", "target"]
        assert table["user_idx"].dtype == np.int32 and table["target"].dtype == np.int32
        assert all(h.dtype == np.int32 for h in table["history"])


def test_val_test_histories_and_targets(sequences, tables):
    for u, seq in enumerate(sequences):
        val, test = tables["val"].iloc[u], tables["test"].iloc[u]
        assert val["user_idx"] == test["user_idx"] == u
        assert val["target"] == seq[-2] and test["target"] == seq[-1]
        # the val target is never inside its own history; the test history ends with it
        assert val["target"] not in val["history"].tolist()  # (user, item) pairs are unique
        assert test["history"][-1] == seq[-2]
        np.testing.assert_array_equal(val["history"], seq[:-2][-MAX_HISTORY:])
        np.testing.assert_array_equal(test["history"], seq[:-1][-MAX_HISTORY:])


def test_train_samples_are_chronological_prefixes(sequences, tables):
    train = tables["train"]
    assert train["history"].map(len).between(1, MAX_HISTORY).all()
    for u in (0, 7, 50):
        seq = sequences[u]
        rows = train[train["user_idx"] == u]
        assert len(rows) == len(seq) - 3
        for t, (_, row) in enumerate(rows.iterrows(), start=1):
            assert row["target"] == seq[t]
            np.testing.assert_array_equal(row["history"], seq[:t][-MAX_HISTORY:])
        # the last two interactions never appear as a train target
        assert seq[-1] not in rows["target"].tolist()


def test_cli_writes_parquet_and_stats(sft_data_dir, sequences):
    stats = load_json(sft_data_dir / "sft" / "stats.json")
    assert stats["n_samples"]["val"] == len(sequences)
    assert stats["n_samples"]["train"] == sum(len(s) for s in sequences) - 3 * len(sequences)
    assert sum(stats["history_length_histogram"]["train"].values()) == stats["n_samples"]["train"]
    train = pd.read_parquet(sft_data_dir / "sft" / "train.parquet")
    assert len(train) == stats["n_samples"]["train"]
    assert "config" in stats
