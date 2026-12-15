import numpy as np
import pytest

from genrec.sid.vocab import (
    LEVEL_OFFSETS,
    NUM_SID_TOKENS,
    all_sid_tokens,
    register_sid_tokens,
    sid_to_token_ids,
    sid_to_tokens,
    tokens_to_sid,
    validate_sid_table,
)
from genrec.testing import build_tiny_tokenizer


def test_token_list():
    toks = all_sid_tokens()
    assert len(toks) == NUM_SID_TOKENS == 770
    assert toks[0] == "<a_0>" and toks[255] == "<a_255>" and toks[256] == "<b_0>"
    assert toks[512] == "<c_0>" and toks[768:] == ["<d_0>", "<d_1>"]
    assert len(set(toks)) == 770


def test_roundtrip_code_text():
    assert sid_to_tokens((1, 2, 3, 0)) == "<a_1><b_2><c_3><d_0>"
    assert tokens_to_sid("<a_1><b_2><c_3><d_0>") == (1, 2, 3, 0)
    for bad in ("<a_1><b_2><c_3>", "<a_1><b_2><c_3><d_0>x", "<a_300><b_0><c_0><d_0>"):
        with pytest.raises(ValueError):
            tokens_to_sid(bad)
    with pytest.raises(ValueError):
        sid_to_tokens((0, 0, 0, 2))


def test_register_contiguous_idempotent_and_roundtrip():
    tok = build_tiny_tokenizer()
    base = len(tok)
    start = register_sid_tokens(tok)
    assert start == base and len(tok) == base + 770
    assert register_sid_tokens(tok) == start and len(tok) == base + 770
    assert tok.convert_tokens_to_ids(all_sid_tokens()) == list(range(start, start + 770))
    ids = tok("<a_1><b_2><c_3><d_0>", add_special_tokens=False)["input_ids"]
    sid = np.array([[1, 2, 3, 0]], dtype=np.int16)
    assert (
        ids
        == sid_to_token_ids(sid, start)[0].tolist()
        == [
            start + 1,
            start + 256 + 2,
            start + 512 + 3,
            start + 768,
        ]
    )
    assert tok.convert_ids_to_tokens(ids) == ["<a_1>", "<b_2>", "<c_3>", "<d_0>"]
    # non-special: survives skip_special_tokens
    assert "<a_1>" in tok.decode(ids, skip_special_tokens=True)


def test_tokens_to_sid_is_strict():
    for bad in ("<a_1><b_2><c_3><d_0>\n", "<a_01><b_2><c_3><d_0>", "<a_1><b_2><c_3><d_2>"):
        with pytest.raises(ValueError):
            tokens_to_sid(bad)


def test_register_guards_fire():
    from transformers import AddedToken

    toks = all_sid_tokens()
    # partially registered -> ids cannot be contiguous
    tok = build_tiny_tokenizer()
    tok.add_tokens(toks[:10])
    with pytest.raises(RuntimeError, match="contiguous"):
        register_sid_tokens(tok)
    # registered in the wrong order
    tok = build_tiny_tokenizer()
    tok.add_tokens(toks[::-1])
    with pytest.raises(RuntimeError, match="contiguous"):
        register_sid_tokens(tok)
    # registered as special tokens -> skip_special_tokens would drop them
    tok = build_tiny_tokenizer()
    tok.add_tokens([AddedToken(t, special=True) for t in toks])
    with pytest.raises(RuntimeError, match="non-special"):
        register_sid_tokens(tok)

    # tokenizer whose len() disagrees with where new ids start
    class Offset:
        def __init__(self, inner):
            self._inner = inner

        def __len__(self):
            return len(self._inner) + 5

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def __call__(self, *args, **kwargs):
            return self._inner(*args, **kwargs)

    with pytest.raises(RuntimeError, match="start at"):
        register_sid_tokens(Offset(build_tiny_tokenizer()))


def test_sid_to_token_ids_shape_checks():
    out = sid_to_token_ids(np.array([[0, 0, 0, 1], [255, 255, 255, 0]], dtype=np.int16), 1000)
    assert out.dtype == np.int64
    assert out.tolist() == [[1000, 1256, 1512, 1769], [1255, 1511, 1767, 1768]]
    assert LEVEL_OFFSETS == (0, 256, 512, 768)
    with pytest.raises(ValueError):
        sid_to_token_ids(np.zeros((3, 3), dtype=np.int16), 0)


def test_validate_sid_table():
    ok = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [255, 255, 255, 0]], dtype=np.int16)
    validate_sid_table(ok)
    with pytest.raises(ValueError, match="unique"):
        validate_sid_table(np.array([[1, 2, 3, 0], [1, 2, 3, 0]], dtype=np.int16))
    with pytest.raises(ValueError, match="level 0"):
        validate_sid_table(np.array([[256, 0, 0, 0]], dtype=np.int32))
    with pytest.raises(ValueError, match="level 3"):
        validate_sid_table(np.array([[0, 0, 0, 2]], dtype=np.int16))
    with pytest.raises(ValueError, match="level 1"):
        validate_sid_table(np.array([[0, -1, 0, 0]], dtype=np.int16))
    with pytest.raises(ValueError, match="integer"):
        validate_sid_table(np.zeros((2, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        validate_sid_table(np.zeros((2, 3), dtype=np.int16))
