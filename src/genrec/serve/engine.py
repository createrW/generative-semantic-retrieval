"""Recall engines: the blocking model call behind the micro-batcher.

`RecallEngine.recall_batch` is a plain blocking function. The serving layer always calls it on
the single inference thread of `MicroBatcher` (never on the event loop), so an engine needs no
internal locking.
"""

from __future__ import annotations

import time
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from omegaconf import DictConfig

from genrec.common.device import get_device
from genrec.common.logging import get_logger
from genrec.infer.generate import generate_candidates
from genrec.sft.loading import RUN_META_FILE, load_model_and_tokenizer, load_run_meta
from genrec.sft.prompts import build_prompt_builder
from genrec.sid.trie import SIDTrie
from genrec.sid.vocab import sid_to_token_ids

log = get_logger(__name__)


class RecallEngine(Protocol):
    def recall_batch(
        self, histories: list[list[int]], k: int
    ) -> list[list[tuple[int, float]]]:
        """Blocking. histories: item_idx lists (oldest first). Returns k (item_idx, score)
        pairs per history, distinct items, best first."""
        ...


class FakeEngine:
    """Deterministic engine for tests: score(history, item) is a seeded hash, no model.

    `calls` records `(batch_size, k)` of every `recall_batch` call; `delay_s` simulates a slow
    forward pass; `fail_with` makes every call raise.
    """

    def __init__(
        self,
        n_items: int,
        *,
        seed: int = 0,
        delay_s: float = 0.0,
        max_history: int | None = None,
        fail_with: Exception | None = None,
    ) -> None:
        self.n_items = n_items
        self.seed = seed
        self.delay_s = delay_s
        self.max_history = max_history
        self.fail_with = fail_with
        self.calls: list[tuple[int, int]] = []

    def _scores(self, history: Sequence[int]) -> np.ndarray:
        h = zlib.crc32(np.asarray(history, dtype=np.int64).tobytes())
        return -5.0 * np.random.default_rng([self.seed, h]).random(self.n_items)

    def recall_batch(self, histories: list[list[int]], k: int) -> list[list[tuple[int, float]]]:
        self.calls.append((len(histories), k))
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail_with is not None:
            raise self.fail_with
        if k > self.n_items:
            raise ValueError(f"k={k} exceeds the {self.n_items} items")
        out = []
        for history in histories:
            scores = self._scores(history[-self.max_history :] if self.max_history else history)
            top = np.argsort(-scores, kind="stable")[:k]
            out.append([(int(i), float(scores[i])) for i in top])
        return out


class GenerativeRecallEngine:
    """Fine-tuned Qwen + SID trie + trie-constrained beam search (`genrec.infer`).

    The prompt is built only through `build_prompt_builder` with the run's `genrec_meta.json`,
    so serving sees exactly the prompt of training and offline inference.
    """

    def __init__(
        self,
        model,
        tokenizer,
        sid: np.ndarray,
        sid_token_start: int,
        meta: dict,
        device: torch.device | str,
        autocast_dtype: torch.dtype | None = None,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.sid_token_start = sid_token_start
        self.pad_id = int(tokenizer.pad_token_id)
        self.autocast_dtype = autocast_dtype
        self.n_items = int(sid.shape[0])
        self.builder = build_prompt_builder(tokenizer, sid_to_token_ids(sid, sid_token_start), meta)
        self.max_history = self.builder.max_history
        self.trie = SIDTrie.from_sid(sid).to(self.device)

    @classmethod
    def from_config(cls, cfg: DictConfig) -> GenerativeRecallEngine:
        device = get_device(str(cfg.device))
        model_dir = Path(cfg.model_dir)
        tokenizer, model, sid_start = load_model_and_tokenizer(model_dir, device)
        meta = load_run_meta(model_dir)
        if not (model_dir / RUN_META_FILE).is_file():
            log.warning("%s has no %s: prompt style and max_history are loader DEFAULTS",
                        model_dir, RUN_META_FILE)
        sid = np.load(Path(cfg.data_dir) / "sid" / "sid.npy", allow_pickle=False)
        use_amp = str(cfg.mixed_precision) == "bf16" and device.type == "cuda"
        return cls(
            model, tokenizer, sid, sid_start, meta, device,
            torch.bfloat16 if use_amp else None,
        )

    def recall_batch(self, histories: list[list[int]], k: int) -> list[list[tuple[int, float]]]:
        k = min(int(k), self.n_items)
        items, scores = generate_candidates(
            self.model,
            self.builder,
            self.trie,
            histories,
            sid_token_start=self.sid_token_start,
            pad_id=self.pad_id,
            num_beams=k,
            batch_size=len(histories),
            device=self.device,
            autocast_dtype=self.autocast_dtype,
            progress=False,
        )
        return [
            [(int(i), float(s)) for i, s in zip(row_i, row_s, strict=True)]
            for row_i, row_s in zip(items, scores, strict=True)
        ]
