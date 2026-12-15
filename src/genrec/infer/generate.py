"""Batch candidate generation (`python -m genrec.infer.generate`).

Loads a trained run directory, scores every sample of `sft/<split>.parquet` with the
trie-constrained beam search and writes `<output_dir>/<split>.parquet` (data contract section 2).
Optional sharding (`num_shards`, `shard_id`) writes `<split>.shard<i>of<n>.parquet`; `merge=true`
stitches the shards back into the unsharded file and evaluates it.
"""

from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from genrec.common.config import config_to_dict, load_config
from genrec.common.device import get_device
from genrec.common.logging import get_logger
from genrec.common.seed import seed_everything
from genrec.infer.beam import constrained_beam_search, left_pad
from genrec.infer.evaluate import evaluate_file
from genrec.sft.loading import RUN_META_FILE, load_model_and_tokenizer, load_run_meta
from genrec.sft.prompts import PromptBuilder, build_prompt_builder
from genrec.sid.trie import SIDTrie
from genrec.sid.vocab import sid_to_token_ids

log = get_logger(__name__)


def generate_candidates(
    model,
    builder: PromptBuilder,
    trie: SIDTrie,
    histories: Sequence[Sequence[int]],
    *,
    sid_token_start: int,
    pad_id: int,
    num_beams: int,
    batch_size: int,
    device: torch.device | str,
    autocast_dtype: torch.dtype | None = None,
    renormalize: bool = False,
    progress: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-`num_beams` items per history -> ([S, K] int32, [S, K] float32), input order.

    Samples are sorted by prompt length so batches carry little padding; the original order
    is restored before returning.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    device = torch.device(device)
    trie = trie.to(device)
    prompts = [builder.prompt_ids(h) for h in histories]
    n = len(prompts)
    order = np.argsort([len(p) for p in prompts], kind="stable")
    items = np.full((n, num_beams), -1, dtype=np.int32)
    scores = np.full((n, num_beams), -np.inf, dtype=np.float32)
    amp = (
        torch.autocast(device_type=device.type, dtype=autocast_dtype)
        if autocast_dtype is not None
        else contextlib.nullcontext()
    )
    n_batches = (n + batch_size - 1) // batch_size
    log_every = max(1, n_batches // 10)
    t0 = time.time()
    for b, start in enumerate(range(0, n, batch_size)):
        idx = order[start : start + batch_size]
        ids, mask = left_pad([prompts[i] for i in idx], pad_id, device)
        with amp:
            it, sc = constrained_beam_search(
                model, ids, mask, trie, sid_token_start, num_beams, renormalize
            )
        items[idx] = it.cpu().numpy().astype(np.int32)
        scores[idx] = sc.cpu().numpy().astype(np.float32)
        if progress and ((b + 1) % log_every == 0 or b + 1 == n_batches):
            done = min(start + batch_size, n)
            log.info(
                "generated %d/%d samples (%.1f samples/s)",
                done,
                n,
                done / max(time.time() - t0, 1e-9),
            )
    return items, scores


def _list_column(values: np.ndarray, dtype: pa.DataType) -> pa.Array:
    s, k = values.shape
    offsets = pa.array(np.arange(0, (s + 1) * k, k, dtype=np.int32))
    return pa.ListArray.from_arrays(offsets, pa.array(values.reshape(-1), type=dtype))


def write_candidates(
    path: str | Path,
    user_idx: np.ndarray,
    targets: np.ndarray,
    cand_items: np.ndarray,
    cand_scores: np.ndarray,
) -> None:
    """Candidates parquet: user_idx:int32, target:int32, cand_items:list<int32>,
    cand_scores:list<float32> (best first)."""
    if not (len(user_idx) == len(targets) == len(cand_items) == len(cand_scores)):
        raise ValueError("user_idx, targets, cand_items and cand_scores must have the same length")
    table = pa.table(
        {
            "user_idx": pa.array(np.asarray(user_idx), type=pa.int32()),
            "target": pa.array(np.asarray(targets), type=pa.int32()),
            "cand_items": _list_column(np.asarray(cand_items, dtype=np.int32), pa.int32()),
            "cand_scores": _list_column(np.asarray(cand_scores, dtype=np.float32), pa.float32()),
        }
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def _read_split(data_dir: Path, split: str, max_samples: int | None) -> pd.DataFrame:
    path = data_dir / "sft" / f"{split}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run genrec.sft.build_dataset first")
    df = pd.read_parquet(path, columns=["user_idx", "history", "target"])
    if max_samples is not None:
        df = df.iloc[: int(max_samples)]
    if len(df) == 0:
        raise ValueError(f"{path}: no samples selected")
    return df.reset_index(drop=True)


def _shard_path(out_dir: Path, split: str, shard_id: int, num_shards: int) -> Path:
    return out_dir / f"{split}.shard{shard_id}of{num_shards}.parquet"


def merge_shards(out_dir: Path, split: str, num_shards: int, ref: pd.DataFrame) -> Path:
    """Interleave shard files (shard i holds rows i, i+n, ...) back into `<split>.parquet`
    and check the result against the input split `ref`."""
    parts = []
    for i in range(num_shards):
        path = _shard_path(out_dir, split, i, num_shards)
        if not path.is_file():
            raise FileNotFoundError(f"shard file {path} missing; run shard {i} first")
        parts.append(pd.read_parquet(path))
    total = sum(len(p) for p in parts)
    if total != len(ref):
        raise ValueError(f"shards hold {total} rows but the split selects {len(ref)}")
    users = np.empty(total, dtype=np.int32)
    targets = np.empty(total, dtype=np.int32)
    k = len(next(p for p in parts if len(p))["cand_items"].iloc[0])
    items = np.empty((total, k), dtype=np.int32)
    scores = np.empty(items.shape, dtype=np.float32)
    for i, p in enumerate(parts):
        pos = np.arange(i, total, num_shards)
        if len(pos) != len(p):
            raise ValueError(f"shard {i} has {len(p)} rows, expected {len(pos)}")
        if len(p) == 0:  # more shards than samples
            continue
        users[pos] = p["user_idx"].to_numpy()
        targets[pos] = p["target"].to_numpy()
        items[pos] = np.stack(p["cand_items"].to_numpy())
        scores[pos] = np.stack(p["cand_scores"].to_numpy())
    if not np.array_equal(users, ref["user_idx"].to_numpy()) or not np.array_equal(
        targets, ref["target"].to_numpy()
    ):
        raise ValueError("merged shards do not match the rows of the input split")
    path = out_dir / f"{split}.parquet"
    write_candidates(path, users, targets, items, scores)
    return path


def main(argv: Sequence[str] | None = None) -> None:
    cfg = load_config(argv, description="Generate K constrained candidates per user")
    seed_everything(int(cfg.seed))
    split = str(cfg.split)
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")
    num_shards, shard_id = int(cfg.num_shards), int(cfg.shard_id)
    if num_shards < 1 or not 0 <= shard_id < num_shards:
        raise ValueError(f"bad sharding: shard_id={shard_id}, num_shards={num_shards}")
    data_dir, out_dir = Path(cfg.data_dir), Path(cfg.output_dir)
    max_samples = None if cfg.max_samples is None else int(cfg.max_samples)
    df = _read_split(data_dir, split, max_samples)
    sid = np.load(data_dir / "sid" / "sid.npy", allow_pickle=False)
    config = config_to_dict(cfg)

    if bool(cfg.merge):
        path = merge_shards(out_dir, split, num_shards, df)
    else:
        device = get_device(str(cfg.device))
        tokenizer, model, sid_start = load_model_and_tokenizer(cfg.model_dir, device)
        meta = load_run_meta(cfg.model_dir)
        if not (Path(cfg.model_dir) / RUN_META_FILE).is_file():
            log.warning(
                "%s has no %s: prompt style %r and max_history %d are loader DEFAULTS and may "
                "not match training",
                cfg.model_dir, RUN_META_FILE, meta["prompt_style"], int(meta["max_history"]),
            )
        builder = build_prompt_builder(tokenizer, sid_to_token_ids(sid, sid_start), meta)
        trie = SIDTrie.from_sid(sid).to(device)
        use_amp = str(cfg.mixed_precision) == "bf16" and device.type == "cuda"
        rows = np.arange(shard_id, len(df), num_shards)
        sub = df.iloc[rows]
        log.info(
            "split=%s shard %d/%d: %d samples, K=%d, batch=%d, device=%s",
            split, shard_id, num_shards, len(sub), int(cfg.num_beams), int(cfg.batch_size), device,
        )
        items, scores = generate_candidates(
            model,
            builder,
            trie,
            [list(h) for h in sub["history"]],
            sid_token_start=sid_start,
            pad_id=int(tokenizer.pad_token_id),
            num_beams=int(cfg.num_beams),
            batch_size=int(cfg.batch_size),
            device=device,
            autocast_dtype=torch.bfloat16 if use_amp else None,
            renormalize=bool(cfg.renormalize),
        )
        path = (
            out_dir / f"{split}.parquet"
            if num_shards == 1
            else _shard_path(out_dir, split, shard_id, num_shards)
        )
        write_candidates(
            path, sub["user_idx"].to_numpy(), sub["target"].to_numpy(), items, scores
        )
        log.info("wrote %s", path)
        if num_shards > 1:
            return

    metrics = evaluate_file(
        path, len(sid), out_dir / f"{split}.metrics.json", config, int(cfg.num_beams)
    )
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
