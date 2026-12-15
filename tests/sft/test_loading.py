import copy

import pytest
import torch

from genrec.sft.loading import (
    load_model_and_tokenizer,
    load_run_meta,
    resolve_dtype,
    save_model_and_tokenizer,
)
from genrec.sid.vocab import NUM_SID_TOKENS, sid_to_tokens
from genrec.testing import build_tiny_tokenizer


def test_round_trip_keeps_sid_ids_and_weights(tiny_lm, tmp_path):
    tokenizer, model, start = tiny_lm
    model = copy.deepcopy(model)
    save_model_and_tokenizer(model, tokenizer, tmp_path / "run")

    tok2, model2, start2 = load_model_and_tokenizer(tmp_path / "run", torch.device("cpu"))

    assert start2 == start
    assert len(tok2) == len(tokenizer)
    text = sid_to_tokens((5, 6, 7, 1))
    assert tok2(text, add_special_tokens=False)["input_ids"] == [
        start + 5,
        start + 256 + 6,
        start + 512 + 7,
        start + 768 + 1,
    ]
    assert not model2.training
    w1 = model.get_input_embeddings().weight
    w2 = model2.get_input_embeddings().weight
    assert w2.shape[0] >= start + NUM_SID_TOKENS
    assert torch.equal(w1, w2)


def test_rejects_tokenizer_without_sid_tokens(tiny_lm, tmp_path):
    _, model, _ = tiny_lm
    plain = build_tiny_tokenizer()  # no SID tokens registered
    save_model_and_tokenizer(copy.deepcopy(model), plain, tmp_path / "plain")
    with pytest.raises(ValueError, match="no SID tokens"):
        load_model_and_tokenizer(tmp_path / "plain", torch.device("cpu"))


def test_missing_dir_and_dtype_validation(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model_and_tokenizer(tmp_path / "nope", torch.device("cpu"))
    assert resolve_dtype("auto", torch.device("cpu")) == torch.float32
    assert resolve_dtype("bf16", torch.device("cpu")) == torch.bfloat16
    with pytest.raises(ValueError):
        resolve_dtype("int8", torch.device("cpu"))


def test_run_meta_round_trip_and_defaults(tiny_lm, tmp_path):
    tokenizer, model, _ = tiny_lm
    save_model_and_tokenizer(
        copy.deepcopy(model), tokenizer, tmp_path / "a", meta={"prompt_style": "chatml", "x": 1}
    )
    assert load_run_meta(tmp_path / "a") == {
        "prompt_style": "chatml",
        "max_history": 20,
        "system_prompt": None,
        "x": 1,
    }
    (tmp_path / "b").mkdir()
    assert load_run_meta(tmp_path / "b") == {
        "prompt_style": "plain",
        "max_history": 20,
        "system_prompt": None,
    }
