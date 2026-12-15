import numpy as np
import pytest

from genrec.sft.prompts import (
    IM_END,
    STYLES,
    SYSTEM_PROMPT,
    PromptBuilder,
    build_prompt_builder,
)
from genrec.sid.vocab import sid_to_token_ids
from genrec.testing import build_tiny_tokenizer


@pytest.fixture(params=STYLES)
def builder(request, tiny_lm, synthetic_data_dir):
    tok, _, start = tiny_lm
    sid = np.load(synthetic_data_dir / "sid" / "sid.npy")
    pb = PromptBuilder(tok, sid_to_token_ids(sid, start), max_history=5, style=request.param)
    return pb, tok, sid, start


def test_prompt_structure(builder):
    pb, tok, sid, start = builder
    ids = pb.prompt_ids([3, 7, 9])
    assert ids[: len(pb.head_ids)] == pb.head_ids
    assert ids[-len(pb.tail_ids) :] == pb.tail_ids
    body = ids[len(pb.head_ids) : -len(pb.tail_ids)]
    assert len(body) == 12
    assert body[:4] == sid_to_token_ids(sid[[3]], start)[0].tolist()
    assert body[8:] == sid_to_token_ids(sid[[9]], start)[0].tolist()
    assert len(ids) == len(pb.head_ids) + 12 + len(pb.tail_ids)


def test_piecewise_ids_equal_whole_string_encoding(builder):
    pb, tok, _, _ = builder
    whole = tok(pb.render([1, 2], target=None), add_special_tokens=False)["input_ids"]
    assert whole == pb.prompt_ids([1, 2])
    full = tok(pb.render([1, 2], target=4), add_special_tokens=False)["input_ids"]
    assert full == pb.prompt_ids([1, 2]) + pb.target_ids(4)


def test_chatml_layout(tiny_lm):
    tok, _, start = tiny_lm
    pb = PromptBuilder(tok, np.zeros((3, 4), dtype=np.int64) + start, style="chatml")
    assert pb.eos_id == tok.convert_tokens_to_ids(IM_END)
    assert pb.tail_ids[0] == pb.eos_id
    assert pb.head_ids[0] == tok.convert_tokens_to_ids("<|im_start|>")
    assert tok.decode(pb.tail_ids) == "<|im_end|>\n<|im_start|>assistant\n"
    assert tok.decode(pb.head_ids).endswith("<|im_start|>user\n")


def test_plain_layout(tiny_lm):
    tok, _, start = tiny_lm
    pb = PromptBuilder(tok, np.zeros((3, 4), dtype=np.int64) + start)  # default style
    assert pb.style == "plain"
    assert pb.eos_id == tok.eos_token_id
    assert tok.decode(pb.head_ids) == f"{SYSTEM_PROMPT}\n\n### History:\n"
    assert tok.decode(pb.tail_ids) == "\n### Next item:\n"
    special = {tok.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>")}
    assert not special & set(pb.head_ids + pb.tail_ids)  # no ChatML markers in the plain prompt


def test_history_truncation_keeps_most_recent(builder):
    pb, *_ = builder
    long = list(range(10))
    assert pb.prompt_ids(long) == pb.prompt_ids(long[-5:])
    assert len(pb.prompt_ids(long)) == len(pb.head_ids) + 20 + len(pb.tail_ids)


def test_target_ids(builder):
    pb, _, sid, start = builder
    t = pb.target_ids(11)
    assert len(t) == 5 and t[-1] == pb.eos_id
    assert t[:4] == sid_to_token_ids(sid[[11]], start)[0].tolist()


def test_errors(builder):
    pb, tok, *_ = builder
    with pytest.raises(ValueError, match="empty"):
        pb.prompt_ids([])
    with pytest.raises(ValueError, match="outside"):
        pb.prompt_ids([pb.n_items])
    with pytest.raises(ValueError, match="outside"):
        pb.target_ids(-1)
    assert SYSTEM_PROMPT in pb.render([0])
    with pytest.raises(ValueError, match="style"):
        PromptBuilder(tok, pb.sid_token_ids, style="alpaca")


def test_build_prompt_builder_follows_run_meta(tiny_lm):
    tok, _, start = tiny_lm
    table = np.zeros((3, 4), dtype=np.int64) + start
    default = build_prompt_builder(tok, table, {})
    assert (default.style, default.max_history, default.system_prompt) == (
        "plain",
        20,
        SYSTEM_PROMPT,
    )
    assert build_prompt_builder(tok, table, {"system_prompt": None}).system_prompt == SYSTEM_PROMPT
    short = build_prompt_builder(
        tok, table, {"prompt_style": "plain", "max_history": 7, "system_prompt": ""}
    )
    assert short.max_history == 7 and short.system_prompt == ""
    assert tok.decode(short.head_ids) == "\n\n### History:\n"
    assert len(short.head_ids) < len(default.head_ids)
    chat = build_prompt_builder(tok, table, {"prompt_style": "chatml"})
    assert chat.style == "chatml" and chat.eos_id == tok.convert_tokens_to_ids(IM_END)


def test_tokenizer_requirements():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tk = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bare = PreTrainedTokenizerFast(tokenizer_object=tk)  # no ChatML tokens, no eos token
    table = np.zeros((3, 4), dtype=np.int64)
    with pytest.raises(ValueError, match="single known token"):
        PromptBuilder(bare, table, style="chatml")
    with pytest.raises(ValueError, match="eos token"):
        PromptBuilder(bare, table, style="plain")
    PromptBuilder(build_tiny_tokenizer(), table, style="chatml")
    PromptBuilder(build_tiny_tokenizer(), table, style="plain")


@pytest.mark.network
@pytest.mark.parametrize(
    ("name", "style", "eos"),
    [
        ("Qwen/Qwen2.5-1.5B", "plain", "<|endoftext|>"),
        ("Qwen/Qwen2.5-1.5B-Instruct", "chatml", "<|im_end|>"),
    ],
)
def test_real_qwen_tokenizer_piecewise_equals_whole_string(name, style, eos):
    """Needs the Qwen2.5 tokenizers in the local Hugging Face cache."""
    from transformers import AutoTokenizer

    from genrec.sid.vocab import register_sid_tokens

    try:
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    except OSError:
        pytest.skip(f"{name} tokenizer not in the local cache")
    base = len(tok)
    start = register_sid_tokens(tok)
    assert start == base == 151665
    sid = np.array([[1, 2, 3, 0], [255, 0, 7, 1], [10, 20, 30, 0]], dtype=np.int16)
    pb = PromptBuilder(tok, sid_to_token_ids(sid, start), max_history=5, style=style)
    assert pb.eos_id == tok.convert_tokens_to_ids(eos)
    whole = tok(pb.render([0, 1], target=2), add_special_tokens=False)["input_ids"]
    assert whole == pb.prompt_ids([0, 1]) + pb.target_ids(2)
    assert len(pb.prompt_ids([0, 1])) == len(pb.head_ids) + 8 + len(pb.tail_ids)
