import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from genrec.data.splits import eval_sample, load_sequences
from genrec.infer.beam import constrained_beam_search, left_pad
from genrec.infer.generate import generate_candidates, main
from genrec.sft.loading import save_model_and_tokenizer
from genrec.sft.prompts import PromptBuilder
from genrec.sid.trie import SIDTrie
from genrec.sid.vocab import sid_to_token_ids

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "infer.yaml"
N_SAMPLES = 13
K = 10


@pytest.fixture(scope="module")
def sharp_lm(tiny_lm):
    """The random tiny LM is nearly uniform (scores tie within 1e-5 and rankings are arbitrary);
    scaling the tied embedding makes the candidate ordering numerically stable."""
    tokenizer, model, start = tiny_lm
    model = copy.deepcopy(model)
    with torch.no_grad():
        model.get_input_embeddings().weight.mul_(10.0)
    return tokenizer, model, start


@pytest.fixture(scope="module")
def workspace(sharp_lm, synthetic_data_dir, tmp_path_factory):
    tokenizer, model, _ = sharp_lm
    root = tmp_path_factory.mktemp("infer_cli")
    run_dir = root / "run"
    save_model_and_tokenizer(
        model, tokenizer, run_dir, {"prompt_style": "chatml", "max_history": 4}
    )
    data = root / "data"
    (data / "sid").mkdir(parents=True)
    sid = np.load(synthetic_data_dir / "sid" / "sid.npy")
    np.save(data / "sid" / "sid.npy", sid)
    seqs = load_sequences(synthetic_data_dir / "processed" / "sequences.parquet")
    rows = [(u, *eval_sample(s, "test", max_history=4)) for u, s in enumerate(seqs)]
    (data / "sft").mkdir()
    pq.write_table(
        pa.table(
            {
                "user_idx": pa.array([r[0] for r in rows], type=pa.int32()),
                "history": pa.array([r[1] for r in rows], type=pa.list_(pa.int32())),
                "target": pa.array([r[2] for r in rows], type=pa.int32()),
            }
        ),
        data / "sft" / "test.parquet",
    )
    return {"root": root, "run": run_dir, "data": data, "sid": sid, "rows": rows}


def overrides(w, out, **extra):
    kw = {
        "data_dir": w["data"],
        "output_dir": w["root"] / out,
        "model_dir": w["run"],
        "device": "cpu",
        "split": "test",
        "num_beams": K,
        "batch_size": 4,
        "mixed_precision": "no",
        "max_samples": N_SAMPLES,
        **extra,
    }
    return ["--config", str(CONFIG), *[f"{k}={v}" for k, v in kw.items()]]


def test_unsharded_run_follows_contract_and_input_order(workspace):
    w = workspace
    main(overrides(w, "full"))
    path = w["root"] / "full" / "test.parquet"
    table = pq.read_table(path)
    assert table.schema.field("user_idx").type == pa.int32()
    assert table.schema.field("target").type == pa.int32()
    assert table.schema.field("cand_items").type == pa.list_(pa.int32())
    assert table.schema.field("cand_scores").type == pa.list_(pa.float32())
    df = table.to_pandas()
    assert len(df) == N_SAMPLES
    assert df["user_idx"].tolist() == [r[0] for r in w["rows"][:N_SAMPLES]]
    assert df["target"].tolist() == [r[2] for r in w["rows"][:N_SAMPLES]]
    items = np.stack(df["cand_items"].to_numpy())
    scores = np.stack(df["cand_scores"].to_numpy())
    assert items.shape == (N_SAMPLES, K)
    assert all(len(set(r)) == K for r in items.tolist())
    assert (np.diff(scores, axis=1) <= 0).all()
    metrics = json.loads((w["root"] / "full" / "test.metrics.json").read_text())
    assert metrics["n_samples"] == N_SAMPLES and "HR@10" in metrics and "HR@50" not in metrics
    assert metrics["config"]["num_beams"] == K


def test_each_row_matches_scoring_that_sample_alone(workspace, sharp_lm, same_ranking):
    # row order = input order even though samples are length-sorted internally
    w = workspace
    tokenizer, model, start = sharp_lm
    builder = PromptBuilder(
        tokenizer, sid_to_token_ids(w["sid"], start), max_history=4, style="chatml"
    )
    trie = SIDTrie.from_sid(w["sid"])
    df = pd.read_parquet(w["root"] / "full" / "test.parquet")
    for i in (0, 5, 12):
        ids, mask = left_pad([builder.prompt_ids(w["rows"][i][1])], int(tokenizer.pad_token_id))
        items, scores = constrained_beam_search(model, ids, mask, trie, start, K)
        same_ranking(
            df["cand_items"].iloc[i][None], df["cand_scores"].iloc[i][None],
            items.numpy(), scores.numpy(),
        )


def test_sharded_run_plus_merge_equals_unsharded(workspace, same_ranking):
    w = workspace
    for shard in range(2):
        main(overrides(w, "sharded", num_shards=2, shard_id=shard))
    sharded = w["root"] / "sharded"
    assert (sharded / "test.shard0of2.parquet").is_file()
    assert not (sharded / "test.parquet").exists()
    main(overrides(w, "sharded", num_shards=2, merge="true"))
    a = pd.read_parquet(w["root"] / "full" / "test.parquet")
    b = pd.read_parquet(sharded / "test.parquet")
    assert a["user_idx"].tolist() == b["user_idx"].tolist()
    a_items, a_scores, b_items, b_scores = (
        np.stack(x[col].to_numpy()) for x in (a, b) for col in ("cand_items", "cand_scores")
    )
    same_ranking(a_items, a_scores, b_items, b_scores)
    assert (sharded / "test.metrics.json").is_file()


def test_more_shards_than_samples_still_merges(workspace):
    w = workspace
    for shard in range(3):
        main(overrides(w, "tiny_shards", num_shards=3, shard_id=shard, max_samples=2))
    main(overrides(w, "tiny_shards", num_shards=3, merge="true", max_samples=2))
    df = pd.read_parquet(w["root"] / "tiny_shards" / "test.parquet")
    assert df["user_idx"].tolist() == [r[0] for r in w["rows"][:2]]


def test_merge_rejects_shards_of_a_different_split_selection(workspace):
    w = workspace
    for shard in range(2):
        main(overrides(w, "mismatch", num_shards=2, shard_id=shard))
    with pytest.raises(ValueError, match="shards hold"):
        main(overrides(w, "mismatch", num_shards=2, merge="true", max_samples=N_SAMPLES - 1))


def test_merge_requires_all_shards(workspace):
    with pytest.raises(FileNotFoundError, match="shard"):
        main(overrides(workspace, "lonely", num_shards=2, merge="true"))


def test_generate_candidates_restores_order_and_matches_single_batch(
    workspace, sharp_lm, same_ranking
):
    w = workspace
    tokenizer, model, start = sharp_lm
    builder = PromptBuilder(tokenizer, sid_to_token_ids(w["sid"], start), max_history=4)
    trie = SIDTrie.from_sid(w["sid"])
    hist = [r[1] for r in w["rows"][:9]]
    kw = dict(sid_token_start=start, pad_id=int(tokenizer.pad_token_id), num_beams=5, device="cpu")
    a_items, a_scores = generate_candidates(model, builder, trie, hist, batch_size=2, **kw)
    b_items, b_scores = generate_candidates(model, builder, trie, hist, batch_size=9, **kw)
    assert a_items.dtype == np.int32 and a_scores.dtype == np.float32
    same_ranking(a_items, a_scores, b_items, b_scores)


def test_help_runs():
    for mod in ("generate", "evaluate"):
        import importlib

        m = importlib.import_module(f"genrec.infer.{mod}")
        with pytest.raises(SystemExit) as e:
            m.main(["--help"])
        assert e.value.code == 0
