"""Save / load helpers for SID language models (shared by sft, infer and serve)."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from genrec.common.io import load_json, save_json
from genrec.common.logging import get_logger
from genrec.sid.vocab import NUM_SID_TOKENS, all_sid_tokens, register_sid_tokens

logger = get_logger(__name__)

_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
RUN_META_FILE = "genrec_meta.json"
RUN_META_DEFAULTS = {"prompt_style": "plain", "max_history": 20, "system_prompt": None}


def resolve_dtype(dtype: str, device: torch.device) -> torch.dtype:
    """"auto" -> bf16 on CUDA, fp32 elsewhere; otherwise one of fp32 / bf16 / fp16."""
    if dtype == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    if dtype not in _DTYPES:
        raise ValueError(f"unknown dtype {dtype!r}; expected 'auto' or one of {sorted(_DTYPES)}")
    return _DTYPES[dtype]


def save_model_and_tokenizer(
    model, tokenizer, out_dir: str | Path, meta: dict | None = None
) -> None:
    """Write a Hugging Face model directory (safetensors weights + tokenizer files).

    `meta` (prompt_style, max_history, base model name, ...) is stored next to the weights in
    genrec_meta.json so inference and serving rebuild exactly the prompt used in training.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    save_json({**RUN_META_DEFAULTS, **(meta or {})}, out / RUN_META_FILE)
    logger.info("saved model and tokenizer to %s", out)


def load_run_meta(model_dir: str | Path) -> dict:
    """Read genrec_meta.json of a run directory; defaults when the file is absent."""
    path = Path(model_dir) / RUN_META_FILE
    if not path.exists():
        return dict(RUN_META_DEFAULTS)
    return {**RUN_META_DEFAULTS, **load_json(path)}


def load_model_and_tokenizer(model_dir: str | Path, device: torch.device, dtype: str = "auto"):
    """Load a directory written by `save_model_and_tokenizer`.

    Returns (tokenizer, model in eval mode on `device`, sid_token_start).
    Raises ValueError when the directory is not a SID model (tokens missing or the
    embedding matrix does not cover them).
    """
    path = Path(model_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"model directory not found: {path}")
    tokenizer = AutoTokenizer.from_pretrained(path)
    first = all_sid_tokens()[0]
    if first not in tokenizer.get_vocab():
        raise ValueError(f"{path}: tokenizer has no SID tokens (missing {first}); not a SID model")
    sid_token_start = register_sid_tokens(tokenizer)  # idempotent; verifies the contract

    model = AutoModelForCausalLM.from_pretrained(path, dtype=resolve_dtype(dtype, device))
    n_rows = model.get_input_embeddings().weight.shape[0]
    needed = sid_token_start + NUM_SID_TOKENS
    if n_rows < needed:
        raise ValueError(f"{path}: embedding matrix has {n_rows} rows, SID tokens need {needed}")
    model.to(device)
    model.eval()
    return tokenizer, model, sid_token_start
