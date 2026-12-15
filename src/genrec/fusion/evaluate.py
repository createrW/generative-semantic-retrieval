"""Vector-recall evaluation (one function for every item representation) and the ablation CLI."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from genrec.common.config import config_to_dict, load_config
from genrec.common.device import get_device
from genrec.common.io import load_item_array, load_json, save_json
from genrec.common.logging import get_logger
from genrec.common.metrics import ranking_metrics
from genrec.common.seed import seed_everything
from genrec.data.splits import eval_sample, load_sequences

log = get_logger(__name__)


def _pack_histories(histories: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    lens = np.array([len(h) for h in histories], dtype=np.int64)
    if (lens == 0).any():
        raise ValueError(f"{int((lens == 0).sum())} histories are empty")
    flat = np.concatenate([np.asarray(h, dtype=np.int64) for h in histories])
    return flat, np.cumsum(lens)  # ends[u] = end offset of user u in `flat`


@torch.no_grad()
def vector_recall(
    item_emb: torch.Tensor | np.ndarray,
    histories: Sequence[np.ndarray],
    targets: np.ndarray,
    *,
    history_len: int,
    decay: float,
    ks: Sequence[int],
    chunk_users: int,
    device: torch.device | str,
) -> dict[str, float]:
    """Full-ranking recall of `targets` [S] given `histories` (chronological item arrays).

    User vector = L2-normalized sum of the (row-normalized) embeddings of the last `history_len`
    history items weighted by decay**age (age 0 = most recent). Score = dot product with all N
    items; every item in the full history is masked (-inf) before ranking. Ties are counted
    against the target (rank = 1 + number of other items scoring >= the target), so a collapsed
    or constant embedding cannot score a perfect rank. Returns HR@k / NDCG@k fractions.
    """
    if history_len < 1:
        raise ValueError(f"history_len must be >= 1, got {history_len}")
    emb = F.normalize(torch.as_tensor(item_emb, dtype=torch.float32, device=device), dim=1)
    targets = np.asarray(targets, dtype=np.int64)
    if len(histories) != len(targets):
        raise ValueError(f"{len(histories)} histories but {len(targets)} targets")
    flat, ends = _pack_histories(histories)
    n_users = len(histories)
    lens = np.diff(ends, prepend=0)
    n = emb.shape[0]
    if flat.max() >= n or targets.max() >= n:
        raise ValueError(f"item id out of range for {n} items")

    # [S, L] item ids of the most recent history items (age 0 first) and their decay weights
    ages = np.arange(history_len)
    pos = np.clip(ends[:, None] - 1 - ages[None, :], 0, None)
    recent = flat[pos]
    present = ages[None, :] < lens[:, None]
    w_all = torch.as_tensor(decay**ages, dtype=torch.float32, device=device)

    flat_t = torch.as_tensor(flat, device=device)
    ranks = np.zeros(n_users, dtype=np.int64)
    for s in range(0, n_users, chunk_users):
        e = min(s + chunk_users, n_users)
        idx = torch.as_tensor(recent[s:e], device=device)
        w = w_all[None, :] * torch.as_tensor(present[s:e], device=device)
        user = F.normalize((emb[idx] * w.unsqueeze(-1)).sum(dim=1), dim=1)
        scores = user @ emb.T  # [c, N]
        tgt = torch.as_tensor(targets[s:e], device=device)
        tgt_score = scores.gather(1, tgt[:, None])
        lo = int(ends[s - 1]) if s > 0 else 0
        rows = torch.as_tensor(np.repeat(np.arange(e - s), lens[s:e]), device=device)
        scores[rows, flat_t[lo : int(ends[e - 1])]] = float("-inf")
        scores.scatter_(1, tgt[:, None], float("-inf"))  # the target never competes with itself
        ranks[s:e] = (1 + (scores >= tgt_score).sum(dim=1)).cpu().numpy()
    return ranking_metrics(ranks, ks)


def raw_baselines(
    text_emb: np.ndarray, image_emb: np.ndarray, image_mask: np.ndarray
) -> dict[str, np.ndarray]:
    """raw_text; raw_image (text where the image is missing); raw_mean (normalized t + v)."""
    text = np.asarray(text_emb, dtype=np.float32)
    image = np.asarray(image_emb, dtype=np.float32)
    mask = np.asarray(image_mask, dtype=bool)[:, None]
    mean = text + np.where(mask, image, 0.0)
    mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12)
    return {
        "raw_text": text,
        "raw_image": np.where(mask, image, text),
        "raw_mean": mean.astype(np.float32),
    }


def load_eval_sets(
    data_dir: Path,
) -> dict[str, tuple[list[np.ndarray], np.ndarray]]:
    """{'val': (histories, targets), 'test': ...}; histories are the full chronological history."""
    seqs = load_sequences(data_dir / "processed" / "sequences.parquet")
    sets = {}
    for split in ("val", "test"):
        hist, tgt = [], []
        for s in seqs:
            h, t = eval_sample(s, split, max_history=len(s))
            hist.append(np.asarray(h, dtype=np.int64))
            tgt.append(t)
        sets[split] = (hist, np.asarray(tgt, dtype=np.int64))
    return sets


def find_trained_embeddings(fusion_dir: Path, n_items: int) -> dict[str, np.ndarray]:
    """Trained item embeddings on disk: `gated` at fusion/, other variants at fusion/variants/*/."""
    found: dict[str, np.ndarray] = {}
    main = fusion_dir / "item_emb.npy"
    if main.is_file():
        found["gated"] = load_item_array(main, n_items, ndim=2)
    for p in sorted((fusion_dir / "variants").glob("*/item_emb.npy")):
        found[p.parent.name] = load_item_array(p, n_items, ndim=2)
    return found


def main(argv: Sequence[str] | None = None) -> None:
    cfg = load_config(argv, description="Evaluate raw baselines and trained fusion variants")
    seed_everything(cfg.seed)
    device = get_device(cfg.device)
    data_dir = Path(cfg.data_dir)
    n_items = int(load_json(data_dir / "processed" / "stats.json")["n_items"])
    text = load_item_array(data_dir / "features" / "text_emb.npy", n_items, ndim=2)
    image = load_item_array(data_dir / "features" / "image_emb.npy", n_items, ndim=2)
    mask = load_item_array(data_dir / "features" / "image_mask.npy", n_items, ndim=1)
    sets = load_eval_sets(data_dir)
    e = cfg.eval

    def run(emb: np.ndarray, split: str, history_len: int, decay: float) -> dict[str, float]:
        hist, tgt = sets[split]
        return vector_recall(
            emb, hist, tgt, history_len=history_len, decay=decay, ks=list(e.ks),
            chunk_users=int(e.chunk_users), device=device,
        )  # fmt: skip

    reps = raw_baselines(text, image, mask)
    reps.update(find_trained_embeddings(data_dir / "fusion", n_items))
    results = {}
    for name, emb in reps.items():
        t0 = time.time()
        results[name] = {
            "val": run(emb, "val", int(e.history_len), float(e.decay)),
            "test": run(emb, "test", int(e.history_len), float(e.decay)),
        }
        val_str = _fmt(results[name]["val"], e.select_metric)
        log.info("%-12s val %s (%.1fs)", name, val_str, time.time() - t0)
    out = {
        "protocol": {
            "history_len": int(e.history_len), "decay": float(e.decay), "ks": list(e.ks),
            "n_val": len(sets["val"][1]), "n_test": len(sets["test"][1]),
            "selection": "validation only; test is reported, never used for selection",
        },
        "results": results,
    }  # fmt: skip
    if bool(e.sweep):
        out["sweep_raw_text_val"] = {
            f"L{hl}_decay{dc}": run(reps["raw_text"], "val", hl, dc)
            for hl in (5, 10, 20, 50)
            for dc in (0.5, 0.7, 0.9, 1.0)
        }
    out["config"] = config_to_dict(cfg)
    save_json(out, data_dir / "fusion" / "ablation.json")
    log.info("\n%s", _table(results, e.select_metric))


def _fmt(m: dict[str, float], key: str) -> str:
    return f"{key}={100 * m[key]:.2f}%"


def _table(results: dict, key: str) -> str:
    lines = [f"{'variant':<14}{'val ' + key:>12}{'test ' + key:>12}"]
    for name, r in results.items():
        lines.append(f"{name:<14}{100 * r['val'][key]:>11.2f}%{100 * r['test'][key]:>11.2f}%")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
