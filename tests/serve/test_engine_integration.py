import asyncio
import copy

import numpy as np
import pytest
import torch

from genrec.infer.beam import constrained_beam_search, left_pad
from genrec.serve.app import create_app, main
from genrec.serve.engine import GenerativeRecallEngine
from genrec.sft.loading import save_model_and_tokenizer
from genrec.sft.prompts import PromptBuilder
from genrec.sid.trie import SIDTrie
from genrec.sid.vocab import sid_to_token_ids

MAX_HISTORY = 4
K = 10


@pytest.fixture(scope="module")
def run_dir(tiny_lm, tmp_path_factory):
    """A saved run whose tied embedding is scaled so that candidate scores do not tie."""
    tokenizer, model, _ = tiny_lm
    model = copy.deepcopy(model)
    with torch.no_grad():
        model.get_input_embeddings().weight.mul_(10.0)
    path = tmp_path_factory.mktemp("serve_run") / "run"
    save_model_and_tokenizer(
        model, tokenizer, path, {"prompt_style": "chatml", "max_history": MAX_HISTORY}
    )
    return path


@pytest.fixture
def real_engine(run_dir, make_cfg):
    cfg = make_cfg()
    cfg.model_dir = str(run_dir)
    cfg.mixed_precision = "no"
    return GenerativeRecallEngine.from_config(cfg), cfg


def test_engine_matches_direct_beam_search_and_uses_run_meta(real_engine, synthetic_data_dir):
    engine, _ = real_engine
    assert engine.max_history == MAX_HISTORY and engine.builder.style == "chatml"
    sid = np.load(synthetic_data_dir / "sid" / "sid.npy")
    start = engine.sid_token_start
    builder = PromptBuilder(
        engine.builder.tokenizer, sid_to_token_ids(sid, start), MAX_HISTORY, style="chatml"
    )
    trie = SIDTrie.from_sid(sid)
    hists = [[1, 2, 3, 4, 5, 6], [7], [10, 11]]
    batched = engine.recall_batch(hists, K)
    for h, in_batch in zip(hists, batched, strict=True):
        got = engine.recall_batch([h], K)[0]
        ids, mask = left_pad([builder.prompt_ids(h)], engine.pad_id)
        items, scores = constrained_beam_search(engine.model, ids, mask, trie, start, K)
        assert [i for i, _ in got] == items[0].tolist()
        assert np.allclose([s for _, s in got], scores[0].numpy(), atol=1e-6)
        assert len({i for i, _ in got}) == K
        # the random tiny model is nearly uniform: batching only perturbs scores at ~1e-5,
        # which may reorder near-ties, so compare scores not item order
        assert np.allclose([s for _, s in in_batch], [s for _, s in got], atol=1e-3)


async def test_http_layer_with_real_engine(real_engine, running, stores, make_cfg):
    engine, cfg = real_engine
    history, items = stores
    app = create_app(engine, cfg, history_store=history, item_index=items)
    async with running(app) as client:
        rs = await asyncio.gather(*(
            client.post("/v1/recall", json={"user_id": f"U{u:05d}", "k": K}) for u in range(4)
        ))
        by_history = await client.post(
            "/v1/recall", json={"history": [items.asin(1), items.asin(2)], "k": K}
        )
        job = await client.post("/v1/recall/jobs", json={"user_ids": ["U00000", "U00001"], "k": K})
        while (await client.get(f"/v1/recall/jobs/{job.json()['job_id']}")).json()[
            "status"
        ] in ("queued", "running"):
            await asyncio.sleep(0.05)
        job_status = (await client.get(f"/v1/recall/jobs/{job.json()['job_id']}")).json()
    for u, r in enumerate(rs):
        assert r.status_code == 200
        cands = r.json()["candidates"]
        idx = [c["item_idx"] for c in cands]
        assert len(idx) == K and len(set(idx)) == K and all(0 <= i < items.n_items for i in idx)
        assert not set(history.get(f"U{u:05d}")) & set(idx)
        assert all(c["sid"] == items.sid(c["item_idx"]) for c in cands)
        scores = [c["score"] for c in cands]
        assert scores == sorted(scores, reverse=True) and all(np.isfinite(scores))
    assert by_history.status_code == 200 and len(by_history.json()["candidates"]) == K
    assert app.state.batcher.n_batches <= 3  # the four concurrent requests shared batches
    assert job_status["status"] == "succeeded", job_status


def test_help_runs():
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
