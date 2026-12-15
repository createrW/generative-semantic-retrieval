"""SID token contract (single source of truth, see data-contracts.md section 4)."""

from __future__ import annotations

import re

import numpy as np

NUM_LEVELS = 4
CODEBOOK_SIZE = 256
NUM_DISAMBIG = 2
LEVEL_PREFIXES = ("a", "b", "c", "d")
LEVEL_SIZES = (256, 256, 256, 2)
LEVEL_OFFSETS = (0, 256, 512, 768)
NUM_SID_TOKENS = 770

_SID_RE = re.compile(r"<a_(0|[1-9]\d*)><b_(0|[1-9]\d*)><c_(0|[1-9]\d*)><d_(0|[1-9]\d*)>")


def all_sid_tokens() -> list[str]:
    """The 770 tokens in contract order: a_0..a_255, b_0.., c_0.., d_0, d_1."""
    return [
        f"<{prefix}_{v}>"
        for prefix, size in zip(LEVEL_PREFIXES, LEVEL_SIZES, strict=True)
        for v in range(size)
    ]


def _check_code(code: tuple[int, ...]) -> None:
    if len(code) != NUM_LEVELS:
        raise ValueError(f"SID code must have {NUM_LEVELS} entries, got {code}")
    for level, (v, size) in enumerate(zip(code, LEVEL_SIZES, strict=True)):
        if not 0 <= v < size:
            raise ValueError(f"SID code {code}: level {level} value {v} outside [0, {size})")


def sid_to_tokens(code: tuple[int, ...] | list[int] | np.ndarray) -> str:
    """(1, 2, 3, 0) -> "<a_1><b_2><c_3><d_0>"."""
    c = tuple(int(x) for x in code)
    _check_code(c)
    return "".join(f"<{p}_{v}>" for p, v in zip(LEVEL_PREFIXES, c, strict=True))


def tokens_to_sid(text: str) -> tuple[int, int, int, int]:
    """Inverse of `sid_to_tokens`; raises ValueError on malformed text or out-of-range codes."""
    m = _SID_RE.fullmatch(text)
    if m is None:
        raise ValueError(f"malformed SID string: {text!r}")
    code = tuple(int(g) for g in m.groups())
    _check_code(code)
    return code  # type: ignore[return-value]


def sid_to_token_ids(sid: np.ndarray, sid_token_start: int) -> np.ndarray:
    """sid: [N, 4] int -> [N, 4] int64 token ids = start + LEVEL_OFFSETS[l] + sid[:, l]."""
    sid = np.asarray(sid)
    if sid.ndim != 2 or sid.shape[1] != NUM_LEVELS:
        raise ValueError(f"sid must have shape [N, {NUM_LEVELS}], got {sid.shape}")
    offsets = np.asarray(LEVEL_OFFSETS, dtype=np.int64)
    return sid.astype(np.int64) + offsets[None, :] + int(sid_token_start)


def validate_sid_table(sid: np.ndarray) -> None:
    """Raise ValueError unless sid is [N, 4] integer, in range per level, with unique rows."""
    sid = np.asarray(sid)
    if sid.ndim != 2 or sid.shape[1] != NUM_LEVELS:
        raise ValueError(f"sid must have shape [N, {NUM_LEVELS}], got {sid.shape}")
    if not np.issubdtype(sid.dtype, np.integer):
        raise ValueError(f"sid must have an integer dtype, got {sid.dtype}")
    for level, size in enumerate(LEVEL_SIZES):
        col = sid[:, level]
        if col.size and (col.min() < 0 or col.max() >= size):
            raise ValueError(
                f"sid level {level} out of range [0, {size}): min={col.min()}, max={col.max()}"
            )
    n_unique = len(np.unique(sid.astype(np.int64), axis=0))
    if n_unique != len(sid):
        raise ValueError(f"sid rows must be unique: {len(sid) - n_unique} duplicate rows")


def register_sid_tokens(tokenizer) -> int:
    """Add the 770 SID tokens to a Hugging Face tokenizer (idempotent); return sid_token_start.

    Tokens are added as non-special, non-normalized, non-stripping AddedTokens: they are
    matched atomically (never split) but are kept by `skip_special_tokens=True`.
    """
    from transformers import AddedToken

    tokens = all_sid_tokens()
    first = tokens[0]
    existing = tokenizer.convert_tokens_to_ids(first)
    unk = getattr(tokenizer, "unk_token_id", None)
    already = existing is not None and existing != unk and first in tokenizer.get_vocab()
    if not already:
        start_expected = len(tokenizer)
        added = tokenizer.add_tokens(
            [
                AddedToken(t, special=False, normalized=False, lstrip=False, rstrip=False)
                for t in tokens
            ]
        )
        if added != NUM_SID_TOKENS:
            raise RuntimeError(f"expected to add {NUM_SID_TOKENS} SID tokens, added {added}")
        start = tokenizer.convert_tokens_to_ids(first)
        if start != start_expected:
            raise RuntimeError(
                f"SID tokens start at {start}, expected len(tokenizer)={start_expected}"
            )
    else:
        start = int(existing)

    ids = tokenizer.convert_tokens_to_ids(tokens)
    if ids != list(range(start, start + NUM_SID_TOKENS)):
        raise RuntimeError("SID token ids are not contiguous in contract order")
    decoder = tokenizer.added_tokens_decoder
    special = [t for t, i in zip(tokens, ids, strict=True) if i in decoder and decoder[i].special]
    if special:
        raise RuntimeError(
            f"SID tokens must be non-special so skip_special_tokens keeps them; "
            f"{len(special)} are special (first: {special[0]})"
        )
    lengths = {len(x) for x in tokenizer(tokens, add_special_tokens=False)["input_ids"]}
    if lengths != {1}:
        raise RuntimeError(f"every SID token must encode to exactly one id, got lengths {lengths}")
    sample = sid_to_tokens((1, 2, 3, 0))
    enc = tokenizer(sample, add_special_tokens=False)["input_ids"]
    expected = [
        start + LEVEL_OFFSETS[0] + 1,
        start + LEVEL_OFFSETS[1] + 2,
        start + LEVEL_OFFSETS[2] + 3,
        start + LEVEL_OFFSETS[3] + 0,
    ]
    if enc != expected:
        raise RuntimeError(f"SID string encodes to {enc}, expected {expected}")
    return int(start)
