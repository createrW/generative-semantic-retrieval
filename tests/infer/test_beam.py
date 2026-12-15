import copy

import numpy as np
import pytest
import torch

from genrec.infer.beam import (
    constrained_beam_search,
    left_pad,
    reference_generate,
    score_all_items,
)
from genrec.sid.trie import SIDTrie
from genrec.sid.vocab import sid_to_token_ids

PROMPTS = [
    [5, 6, 7, 8, 9, 10, 11],
    [12, 13, 14],
    [20, 21, 22, 23, 24],
    [30, 31, 32, 33, 34, 35, 36, 37, 38],
]


@pytest.fixture(scope="module")
def setup(tiny_lm, synthetic_data_dir):
    tokenizer, model, start = tiny_lm
    # The random tiny LM is almost uniform (candidate scores tie within 1e-5, so rankings are
    # arbitrary); scaling the tied embedding sharpens the distribution so orderings are stable.
    model = copy.deepcopy(model)
    with torch.no_grad():
        model.get_input_embeddings().weight.mul_(10.0)
    sid = np.load(synthetic_data_dir / "sid" / "sid.npy")
    return {
        "model": model,
        "start": start,
        "pad": int(tokenizer.pad_token_id),
        "sid": sid,
        "trie": SIDTrie.from_sid(sid),
        "tok_ids": torch.from_numpy(sid_to_token_ids(sid, start)),
    }


def run(s, prompts, k, **kw):
    ids, mask = left_pad(prompts, s["pad"])
    return constrained_beam_search(s["model"], ids, mask, s["trie"], s["start"], k, **kw)


def test_left_pad_layout():
    ids, mask = left_pad([[1, 2, 3], [4]], pad_id=0)
    assert ids.tolist() == [[1, 2, 3], [0, 0, 4]]
    assert mask.tolist() == [[1, 1, 1], [0, 0, 1]]


def test_exact_against_brute_force_when_beams_cover_all_items(setup):
    s = setup
    n = len(s["sid"])
    items, scores = run(s, PROMPTS, n)
    assert items.shape == scores.shape == (len(PROMPTS), n)
    for b, prompt in enumerate(PROMPTS):
        ids, mask = left_pad([prompt], s["pad"])
        brute = score_all_items(s["model"], ids, mask, s["tok_ids"])
        order = torch.argsort(brute, descending=True, stable=True)
        assert sorted(items[b].tolist()) == list(range(n))  # every item exactly once
        assert torch.allclose(scores[b], brute[order], atol=1e-4, rtol=1e-4)
        assert torch.allclose(scores[b], brute[items[b]], atol=1e-4, rtol=1e-4)


def test_agrees_with_huggingface_reference_decoder(setup):
    s = setup
    k = 10
    ids, mask = left_pad(PROMPTS, s["pad"])
    ref_items, ref_scores = reference_generate(
        s["model"], ids, mask, s["trie"], s["start"], k, pad_token_id=s["pad"]
    )
    items, scores = constrained_beam_search(s["model"], ids, mask, s["trie"], s["start"], k)
    for b in range(len(PROMPTS)):
        assert len(ref_items[b]) == k
        assert set(items[b].tolist()) == set(ref_items[b])
        assert items[b].tolist() == ref_items[b]
        assert np.allclose(scores[b].numpy(), ref_scores[b], atol=1e-4)


def test_beam_search_is_a_prefix_of_nothing_but_valid_and_sorted(setup):
    s = setup
    items, scores = run(s, PROMPTS, 25)
    assert (items >= 0).all() and (items < len(s["sid"])).all()
    for b in range(len(PROMPTS)):
        assert len(set(items[b].tolist())) == 25
        assert (scores[b][1:] <= scores[b][:-1]).all()
    assert torch.isfinite(scores).all()


def test_batch_invariance_with_left_padding(setup):
    s = setup
    k = 15
    items, scores = run(s, PROMPTS, k)
    for b, prompt in enumerate(PROMPTS):
        one_items, one_scores = run(s, [prompt], k)
        assert one_items[0].tolist() == items[b].tolist()
        assert torch.allclose(one_scores[0], scores[b], atol=1e-4)


def test_more_beams_than_items(setup):
    s = setup
    n = len(s["sid"])
    with pytest.raises(ValueError, match="allow_fewer"):
        run(s, PROMPTS[:2], n + 5)
    items, scores = run(s, PROMPTS[:2], n + 5, allow_fewer=True)
    assert items.shape == (2, n + 5)
    assert (items[:, :n] >= 0).all() and (items[:, n:] == -1).all()
    assert torch.isinf(scores[:, n:]).all() and (scores[:, n:] < 0).all()
    assert torch.isfinite(scores[:, :n]).all()
    full, full_scores = run(s, PROMPTS[:2], n)
    assert torch.equal(full.sort(dim=1).values, items[:, :n].sort(dim=1).values)
    assert torch.allclose(full_scores, scores[:, :n], atol=1e-4)


def test_renormalize_sums_to_one_over_valid_items(setup):
    s = setup
    n = len(s["sid"])
    _, scores = run(s, PROMPTS[:2], n, renormalize=True)
    assert torch.allclose(scores.exp().sum(dim=1), torch.ones(2), atol=1e-4)
    _, raw = run(s, PROMPTS[:2], n)
    assert (raw.exp().sum(dim=1) < 1.0).all()


def test_padding_token_content_is_ignored(setup):
    # the mask, not the pad id, must hide left padding (a leak would change the scores)
    s = setup
    k = 12
    ids, mask = left_pad(PROMPTS, s["pad"])
    base_items, base_scores = constrained_beam_search(
        s["model"], ids, mask, s["trie"], s["start"], k
    )
    ids2 = torch.where(mask.bool(), ids, torch.full_like(ids, 77))
    assert not torch.equal(ids, ids2)
    items, scores = constrained_beam_search(s["model"], ids2, mask, s["trie"], s["start"], k)
    assert torch.equal(items, base_items)
    assert torch.allclose(scores, base_scores, atol=1e-5)


def test_level_logprobs_are_float32_normalised_over_full_vocab(setup):
    # bf16 logits must be promoted before log_softmax; compare with a float64 reference
    from genrec.infer.beam import _level_logprobs

    s = setup
    start, v = s["start"], s["model"].config.vocab_size
    logits = torch.randn(5, v).to(torch.bfloat16)
    lp = _level_logprobs(logits, s["trie"], 0, torch.zeros(5, dtype=torch.long), start, False)
    assert lp.dtype == torch.float32
    full = torch.log_softmax(logits.double(), dim=-1)[:, start : start + 256]
    allowed = s["trie"].allowed_mask(0, torch.zeros(5, dtype=torch.long))
    assert torch.allclose(lp[allowed].double(), full[allowed], atol=1e-5)
    assert torch.isneginf(lp[~allowed]).all() and (~allowed).any()


def test_rejects_right_padded_input(setup):
    s = setup
    ids = torch.tensor([[5, 6, 7, 0]])
    mask = torch.tensor([[1, 1, 1, 0]])
    with pytest.raises(ValueError, match="left-padded"):
        constrained_beam_search(s["model"], ids, mask, s["trie"], s["start"], 3)


def test_small_trie_with_few_items(setup):
    s = setup
    sid = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [1, 2, 3, 0]], dtype=np.int16)
    trie = SIDTrie.from_sid(sid)
    ids, mask = left_pad(PROMPTS[:2], s["pad"])
    items, scores = constrained_beam_search(s["model"], ids, mask, trie, s["start"], 3)
    assert sorted(items[0].tolist()) == [0, 1, 2]
    tok_ids = torch.from_numpy(sid_to_token_ids(sid, s["start"]))
    brute = score_all_items(s["model"], *left_pad([PROMPTS[0]], s["pad"]), tok_ids)
    assert torch.allclose(scores[0], brute[items[0]], atol=1e-4)
