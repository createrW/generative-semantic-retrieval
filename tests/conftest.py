"""Shared synthetic fixtures. Session-scoped fixtures are read-only for tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from genrec.testing import (
    build_tiny_lm,
    make_synthetic_dataset,
    make_synthetic_features,
    make_synthetic_item_emb,
    make_synthetic_sid,
)


@pytest.fixture(scope="session")
def synthetic_data_dir(tmp_path_factory) -> Path:
    """processed/ + features/ + fusion/ + sid/ generated once (read-only; copy to write)."""
    d = tmp_path_factory.mktemp("synthetic_data")
    make_synthetic_dataset(d)
    make_synthetic_features(d)
    make_synthetic_item_emb(d)
    make_synthetic_sid(d)
    return d


@pytest.fixture(scope="session")
def tiny_lm():
    """(tokenizer with SID tokens registered, tiny Qwen2 causal LM, sid_token_start)."""
    return build_tiny_lm()
