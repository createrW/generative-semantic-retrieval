"""Trie-constrained beam search over 4-token Semantic IDs with a cached decoder.

One forward pass over the left-padded prompts, then three cached single-token steps (the fourth
SID token is predicted from the logits of the third step).  Every step masks the level's
contiguous token-id slice with the trie, adds the log-probabilities to the beam scores and keeps
the top K; the KV cache is re-indexed to follow the surviving beams.  No Python loop over beams
or samples runs inside the decode steps.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from genrec.sid.trie import SIDTrie
from genrec.sid.vocab import LEVEL_OFFSETS, LEVEL_SIZES, NUM_LEVELS

NEG_INF = float("-inf")
_REFERENCE_DEAD_SCORE = -1e8  # generate() pads missing beams with scores around -1e9


def left_pad(
    prompts: Sequence[Sequence[int]], pad_id: int, device: torch.device | str | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """prompts: B id lists -> (input_ids [B, T] long, attention_mask [B, T] long), left-padded."""
    if len(prompts) == 0:
        raise ValueError("need at least one prompt")
    if any(len(p) == 0 for p in prompts):
        raise ValueError("prompts must not be empty")
    t = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), t), int(pad_id), dtype=torch.long)
    mask = torch.zeros((len(prompts), t), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, t - len(p) :] = torch.tensor(list(p), dtype=torch.long)
        mask[i, t - len(p) :] = 1
    return ids.to(device), mask.to(device)


def _reorder_cache(cache, index: torch.Tensor) -> None:
    """In place: new row i = old row index[i] (absolute indices; output size = len(index))."""
    cache.reorder_cache(index)


def _level_logprobs(
    logits: torch.Tensor,
    trie: SIDTrie,
    depth: int,
    node_ids: torch.Tensor,
    sid_token_start: int,
    renormalize: bool,
) -> torch.Tensor:
    """logits [M, V] (any float dtype) -> [M, width_depth] float32 log-probs, -inf where the
    trie forbids the code.  Normalised over the FULL vocabulary unless `renormalize`."""
    lo = sid_token_start + LEVEL_OFFSETS[depth]
    width = LEVEL_SIZES[depth]
    if lo + width > logits.shape[-1]:
        raise ValueError(f"vocabulary of {logits.shape[-1]} rows does not cover SID level {depth}")
    logits = logits.float()
    lp = logits[:, lo : lo + width] - torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = lp.masked_fill(~trie.allowed_mask(depth, node_ids), NEG_INF)
    if renormalize:
        lp = lp - torch.logsumexp(lp, dim=-1, keepdim=True)
    return lp


@torch.no_grad()
def constrained_beam_search(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    trie: SIDTrie,
    sid_token_start: int,
    num_beams: int = 50,
    renormalize: bool = False,
    allow_fewer: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """input_ids / attention_mask: [B, T] LEFT-padded (last column all ones).

    Returns (items [B, K] long, scores [B, K] float32) sorted by descending sequence
    log-probability; missing entries (only with `allow_fewer`) are -1 / -inf.
    """
    if input_ids.shape != attention_mask.shape or input_ids.ndim != 2:
        raise ValueError(
            f"input_ids and attention_mask must both be [B, T], "
            f"got {tuple(input_ids.shape)} and {tuple(attention_mask.shape)}"
        )
    if not bool((attention_mask[:, -1] == 1).all()):
        raise ValueError("prompts must be left-padded: the last column of the mask must be all 1")
    if num_beams < 1:
        raise ValueError(f"num_beams must be >= 1, got {num_beams}")
    batch, _ = input_ids.shape
    device = input_ids.device
    k = int(num_beams)
    trie = trie.to(device)
    rows = torch.arange(batch, device=device)[:, None]

    pos = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=pos,
        use_cache=True,
        logits_to_keep=1,
    )
    cache = out.cache
    logits = out.logits[:, -1]
    last_pos = pos[:, -1]

    scores = torch.zeros(batch, 1, dtype=torch.float32, device=device)
    nodes = torch.zeros(batch, 1, dtype=torch.long, device=device)
    codes = torch.zeros(batch, 1, dtype=torch.long, device=device)
    parent_rows = torch.arange(batch, device=device)  # cache row each beam reads from

    for t in range(NUM_LEVELS):
        nb = scores.shape[1]
        if t > 0:
            # parent_rows came from the previous selection (kept beams -> rows of the old cache)
            _reorder_cache(cache, parent_rows)
            tokens = (sid_token_start + LEVEL_OFFSETS[t - 1] + codes).reshape(-1, 1)
            step_mask = torch.cat(
                [attention_mask, attention_mask.new_ones(batch, t)], dim=1
            ).repeat_interleave(nb, dim=0)
            step_pos = (last_pos + t).repeat_interleave(nb)[:, None]
            out = model(
                input_ids=tokens,
                attention_mask=step_mask,
                position_ids=step_pos,
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.cache
            logits = out.logits[:, -1]

        width = LEVEL_SIZES[t]
        lp = _level_logprobs(logits, trie, t, nodes.reshape(-1), sid_token_start, renormalize)
        cand = (scores.reshape(-1, 1) + lp).view(batch, nb * width)
        top, idx = cand.topk(min(k, nb * width), dim=1)  # sorted descending
        parent = idx // width
        codes = idx % width
        nxt = trie.step(t, nodes.gather(1, parent).reshape(-1), codes.reshape(-1)).view_as(top)
        alive = torch.isfinite(top) & (nxt >= 0)
        scores = top.masked_fill(~alive, NEG_INF)
        nodes = nxt.masked_fill(~alive, 0 if t < NUM_LEVELS - 1 else -1)
        parent_rows = (rows * nb + parent).reshape(-1)

    items = nodes
    if items.shape[1] < k:  # fewer than K candidates even before masking (K > prefixes * width)
        pad = k - items.shape[1]
        items = torch.cat([items, items.new_full((batch, pad), -1)], dim=1)
        scores = torch.cat([scores, scores.new_full((batch, pad), NEG_INF)], dim=1)
    if not allow_fewer and not bool(torch.isfinite(scores).all()):
        n_valid = int(torch.isfinite(scores).sum(dim=1).min())
        raise ValueError(
            f"only {n_valid} valid items reachable for some prompt but num_beams={k}; "
            f"lower num_beams or pass allow_fewer=True"
        )
    return items, scores


@torch.no_grad()
def score_all_items(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    sid_token_ids: torch.Tensor,
    chunk: int = 256,
) -> torch.Tensor:
    """Brute force (tests / tiny models): teacher-forced log-probability of every item's four
    SID tokens given ONE prompt. input_ids / attention_mask [1, T], sid_token_ids [N, 4] -> [N]."""
    if input_ids.shape[0] != 1:
        raise ValueError(f"score_all_items takes a single prompt, got batch {input_ids.shape[0]}")
    t_len = input_ids.shape[1]
    out = []
    for start in range(0, sid_token_ids.shape[0], chunk):
        sid = sid_token_ids[start : start + chunk].to(input_ids.device)
        n = sid.shape[0]
        ids = torch.cat([input_ids.expand(n, -1), sid[:, :3]], dim=1)
        mask = torch.cat([attention_mask.expand(n, -1), attention_mask.new_ones(n, 3)], dim=1)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=pos).logits
        lp = torch.log_softmax(logits[:, t_len - 1 :].float(), dim=-1)  # [n, 4, V]
        out.append(lp.gather(2, sid.unsqueeze(-1)).squeeze(-1).sum(dim=1))
    return torch.cat(out)


@torch.no_grad()
def reference_generate(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    trie: SIDTrie,
    sid_token_start: int,
    num_beams: int,
    pad_token_id: int = 0,
) -> tuple[list[list[int]], list[list[float]]]:
    """Hugging Face `generate` with `prefix_allowed_tokens_fn` (tests only).

    Returns per-prompt item lists and sequence log-probabilities, best first, with the
    -1e9-padded beams that generate() adds when fewer than `num_beams` items exist removed.
    """
    prompt_len = input_ids.shape[1]

    def allowed(batch_id: int, sent: torch.Tensor) -> list[int]:
        gen = sent[prompt_len:].tolist()
        prefix = [tok - sid_token_start - LEVEL_OFFSETS[i] for i, tok in enumerate(gen)]
        depth = len(prefix)
        return [sid_token_start + LEVEL_OFFSETS[depth] + c for c in trie.allowed_codes(prefix)]

    out = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        num_beams=num_beams,
        num_return_sequences=num_beams,
        max_new_tokens=NUM_LEVELS,
        do_sample=False,
        repetition_penalty=1.0,
        length_penalty=0.0,
        early_stopping=True,
        eos_token_id=None,
        pad_token_id=pad_token_id,
        prefix_allowed_tokens_fn=allowed,
        return_dict_in_generate=True,
        output_scores=True,
    )
    batch = input_ids.shape[0]
    gen = out.sequences[:, prompt_len:].reshape(batch, num_beams, NUM_LEVELS).tolist()
    sc = out.sequences_scores.reshape(batch, num_beams).tolist()
    items: list[list[int]] = []
    scores: list[list[float]] = []
    for b in range(batch):
        row_items, row_scores = [], []
        for seq, s in zip(gen[b], sc[b], strict=True):
            if s <= _REFERENCE_DEAD_SCORE:
                continue
            codes = [tok - sid_token_start - LEVEL_OFFSETS[i] for i, tok in enumerate(seq)]
            row_items.append(trie.item_for_codes(codes))
            row_scores.append(float(s))
        items.append(row_items)
        scores.append(row_scores)
    return items, scores
