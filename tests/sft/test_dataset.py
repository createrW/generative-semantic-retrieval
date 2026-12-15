import numpy as np
import pytest
import torch

from genrec.sft.dataset import (
    IGNORE_INDEX,
    N_TARGET,
    NextItemDataset,
    collate_train,
    load_sft_table,
)
from genrec.sft.prompts import PromptBuilder
from genrec.sid.vocab import sid_to_token_ids


@pytest.fixture(scope="module")
def builder(tiny_lm, synthetic_data_dir):
    tokenizer, _, start = tiny_lm
    sid = np.load(synthetic_data_dir / "sid" / "sid.npy")
    return PromptBuilder(tokenizer, sid_to_token_ids(sid, start), max_history=4)


@pytest.fixture(scope="module")
def table(sft_data_dir):
    return load_sft_table(sft_data_dir, "train")


def test_sample_is_prompt_plus_target_with_masked_prompt(builder, table):
    ds = NextItemDataset(table, builder)
    row = table.iloc[3]
    sample = ds[3]
    prompt = builder.prompt_ids(row["history"].tolist())
    target = builder.target_ids(int(row["target"]))
    assert sample["input_ids"] == prompt + target
    assert sample["labels"] == [IGNORE_INDEX] * len(prompt) + target
    assert len(target) == N_TARGET and target[-1] == builder.eos_id


def test_without_target_returns_prompt_only(builder, table):
    sample = NextItemDataset(table, builder, with_target=False)[0]
    assert set(sample) == {"input_ids"}
    assert sample["input_ids"] == builder.prompt_ids(table.iloc[0]["history"].tolist())


def test_collate_left_pads_and_masks(builder, table):
    ds = NextItemDataset(table, builder)
    samples = [ds[i] for i in (0, 1, 2, 3)]
    assert len({len(s["input_ids"]) for s in samples}) > 1  # lengths differ -> padding happens
    pad_id = 257
    batch = collate_train(samples, pad_id=pad_id)
    width = max(len(s["input_ids"]) for s in samples)
    assert batch["input_ids"].shape == (4, width)
    for row, s in enumerate(samples):
        n_pad = width - len(s["input_ids"])
        assert batch["attention_mask"][row].tolist() == [0] * n_pad + [1] * len(s["input_ids"])
        assert batch["input_ids"][row, :n_pad].eq(pad_id).all()
        assert batch["input_ids"][row, n_pad:].tolist() == s["input_ids"]
        # labels are -100 exactly on padding and prompt; the target ids elsewhere
        assert batch["labels"][row, : width - N_TARGET].eq(IGNORE_INDEX).all()
        assert batch["labels"][row, width - N_TARGET :].tolist() == s["input_ids"][-N_TARGET:]
        assert batch["targets"][row].tolist() == s["input_ids"][-N_TARGET:]
        pos = batch["position_ids"][row]
        assert pos[n_pad:].tolist() == list(range(len(s["input_ids"])))
        assert pos[:n_pad].eq(0).all()
    assert batch["input_ids"].dtype == torch.long


def test_sample_lengths_match_getitem(builder, table):
    for with_target in (True, False):
        ds = NextItemDataset(table, builder, with_target=with_target)
        lengths = ds.sample_lengths()
        assert lengths.dtype == np.int32 and lengths.shape == (len(ds),)
        assert lengths.tolist() == [len(ds[i]["input_ids"]) for i in range(len(ds))]
    assert len(set(lengths.tolist())) > 1


def test_load_sft_table_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_sft_table(tmp_path, "train")
