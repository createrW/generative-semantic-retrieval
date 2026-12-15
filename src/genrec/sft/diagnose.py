"""Diagnose "predictions collapse onto a few codes" (`python -m genrec.sft.diagnose`).

For a saved run and a split it reports, per SID level: target frequency, item-side codebook
utilization, teacher-forcing accuracy (within-level and full-vocabulary argmax), concentration of
the model's predictions (top-1 / top-10 share, effective number of codes, KL(pred || target)),
embedding health and the popularity-recall reference. Writes diagnostics.json, diagnostics.md
and PNG charts.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from genrec.common.config import config_to_dict, load_config
from genrec.common.device import get_device
from genrec.common.io import save_json
from genrec.common.logging import get_logger
from genrec.common.seed import seed_everything
from genrec.sft.dataset import NextItemDataset, collate_train, load_sft_table
from genrec.sft.loading import load_model_and_tokenizer, load_run_meta
from genrec.sft.model_init import embedding_weights
from genrec.sft.prompts import build_prompt_builder
from genrec.sft.train import target_logits
from genrec.sid.vocab import (
    LEVEL_OFFSETS,
    LEVEL_PREFIXES,
    LEVEL_SIZES,
    NUM_LEVELS,
    NUM_SID_TOKENS,
    sid_to_token_ids,
    validate_sid_table,
)

log = get_logger(__name__)

COLLAPSE_RATIO = 0.5  # flag a level when predicted effective codes < ratio * target effective codes


def code_histogram(codes: np.ndarray, size: int) -> np.ndarray:
    """codes: [S] int in [0, size) -> [size] float64 counts."""
    codes = np.asarray(codes).astype(np.int64)
    if codes.size and (codes.min() < 0 or codes.max() >= size):
        raise ValueError(f"codes outside [0, {size}): min={codes.min()}, max={codes.max()}")
    return np.bincount(codes, minlength=size).astype(np.float64)


def concentration(hist: np.ndarray) -> dict:
    """{"n_distinct", "top1_share", "top10_share", "entropy" (nats), "effective_codes" (exp H)}."""
    hist = np.asarray(hist, dtype=np.float64)
    total = hist.sum()
    if total <= 0:
        raise ValueError("histogram is empty")
    p = hist / total
    nz = p[p > 0]
    entropy = float(-(nz * np.log(nz)).sum())
    ordered = np.sort(p)[::-1]
    return {
        "n_distinct": int((hist > 0).sum()),
        "top1_share": float(ordered[0]),
        "top10_share": float(ordered[:10].sum()),
        "entropy": entropy,
        "effective_codes": float(np.exp(entropy)),
    }


def kl_divergence(p_hist: np.ndarray, q_hist: np.ndarray, eps: float = 1e-9) -> float:
    """KL(p || q) in nats between two count histograms (both smoothed by eps and normalised)."""
    p = np.asarray(p_hist, dtype=np.float64) + eps
    q = np.asarray(q_hist, dtype=np.float64) + eps
    if p.shape != q.shape:
        raise ValueError(f"histogram shapes differ: {p.shape} vs {q.shape}")
    p, q = p / p.sum(), q / q.sum()
    return float((p * np.log(p / q)).sum())


@torch.no_grad()
def collect_teacher_forcing(model, loader, sid_token_start: int) -> dict[str, np.ndarray]:
    """Teacher-forced pass over `loader` (batches from `collate_train`).

    Returns arrays over samples S: `gold` [S, 4] (code within level), `pred_within` [S, 4]
    (argmax restricted to the level's slice, as constrained decoding sees it), `full_argmax_ok`
    [S, 4] bool (argmax over the whole vocabulary equals the gold token), `full_argmax_in_level`
    [S, 4] bool (that argmax lies in the level's slice, i.e. mass does not leak to other
    tokens), `gold_logprob` [S, 4] (log-probability of the gold token, full vocabulary).
    """
    model.eval()
    device = next(model.parameters()).device
    out: dict[str, list[np.ndarray]] = {
        k: []
        for k in ("gold", "pred_within", "full_argmax_ok", "full_argmax_in_level", "gold_logprob")
    }
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = target_logits(model, batch)[:, :NUM_LEVELS]  # [B, 4, V]
        targets = batch["targets"][:, :NUM_LEVELS]
        logprob = F.log_softmax(logits, dim=-1)
        full = logits.argmax(dim=-1)
        gold, within, in_level = [], [], []
        for level in range(NUM_LEVELS):
            lo = sid_token_start + LEVEL_OFFSETS[level]
            hi = lo + LEVEL_SIZES[level]
            gold.append(targets[:, level] - lo)
            within.append(logits[:, level, lo:hi].argmax(dim=-1))
            in_level.append((full[:, level] >= lo) & (full[:, level] < hi))
        out["gold"].append(torch.stack(gold, 1).cpu().numpy())
        out["pred_within"].append(torch.stack(within, 1).cpu().numpy())
        out["full_argmax_ok"].append((full == targets).cpu().numpy())
        out["full_argmax_in_level"].append(torch.stack(in_level, 1).cpu().numpy())
        out["gold_logprob"].append(
            logprob.gather(-1, targets.unsqueeze(-1)).squeeze(-1).cpu().numpy()
        )
    return {k: np.concatenate(v) for k, v in out.items()}


@torch.no_grad()
def embedding_health(model, sid_token_start: int) -> dict:
    """Row-norm statistics of SID rows vs the original rows, and mean pairwise cosine among SID
    rows of each level (near 1 = rows still near-identical = codes cannot be told apart).
    """
    end = sid_token_start + NUM_SID_TOKENS
    report: dict = {}
    for name, weight in zip(
        ("input_embedding", "output_head"), embedding_weights(model), strict=False
    ):
        w = weight.detach().float().cpu()

        def norms(rows: torch.Tensor) -> dict:
            n = rows.norm(dim=1)
            return {
                "mean": float(n.mean()),
                "std": float(n.std()),
                "min": float(n.min()),
                "max": float(n.max()),
            }

        entry = {
            "original_rows_norm": norms(w[:sid_token_start]),
            "sid_rows_norm": norms(w[sid_token_start:end]),
            "mean_pairwise_cosine": {},
        }
        for level, prefix in enumerate(LEVEL_PREFIXES):
            lo = sid_token_start + LEVEL_OFFSETS[level]
            rows = F.normalize(w[lo : lo + LEVEL_SIZES[level]], dim=1)
            k = rows.shape[0]
            cos = rows @ rows.T
            entry["mean_pairwise_cosine"][prefix] = float(
                (cos.sum() - cos.diag().sum()) / (k * (k - 1))
            )
        report[name] = entry
    return report


def popularity_reference(
    train_table: pd.DataFrame, eval_table: pd.DataFrame, n_items: int, k: int = 50
) -> float:
    """HR@k of recommending the k most frequent training-sample targets to every user."""
    counts = np.bincount(train_table["target"].to_numpy().astype(np.int64), minlength=n_items)
    top = np.argsort(-counts, kind="stable")[:k]
    return float(np.isin(eval_table["target"].to_numpy(), top).mean())


def level_report(collected: dict[str, np.ndarray], sid: np.ndarray) -> dict:
    """Per-level diagnostics from `collect_teacher_forcing` output and the item SID table."""
    levels = {}
    for level, prefix in enumerate(LEVEL_PREFIXES):
        size = LEVEL_SIZES[level]
        target_hist = code_histogram(collected["gold"][:, level], size)
        pred_hist = code_histogram(collected["pred_within"][:, level], size)
        item_hist = code_histogram(sid[:, level], size)
        item_conc = concentration(item_hist)
        levels[prefix] = {
            "codebook_size": size,
            "target_hist": target_hist.tolist(),
            "pred_hist": pred_hist.tolist(),
            "target_concentration": concentration(target_hist),
            "pred_concentration": concentration(pred_hist),
            "kl_pred_to_target": kl_divergence(pred_hist, target_hist),
            "item_utilization": {
                "used_fraction": item_conc["n_distinct"] / size,
                "perplexity": item_conc["effective_codes"],
            },
            "acc_within_level": float(
                (collected["pred_within"][:, level] == collected["gold"][:, level]).mean()
            ),
            "acc_full_vocab": float(collected["full_argmax_ok"][:, level].mean()),
            "argmax_in_level_slice": float(collected["full_argmax_in_level"][:, level].mean()),
            "gold_nll": float(-collected["gold_logprob"][:, level].mean()),
        }
    return levels


def verdict(levels: dict) -> list[str]:
    """Plain-language findings per level (rule: effective predicted codes < 0.5 x target's)."""
    lines = []
    for prefix, r in levels.items():
        pred, tgt = r["pred_concentration"], r["target_concentration"]
        ratio = pred["effective_codes"] / tgt["effective_codes"]
        flag = "COLLAPSE SUSPECTED" if ratio < COLLAPSE_RATIO else "ok"
        lines.append(
            f"- level {prefix}: {flag}. Predicted effective codes {pred['effective_codes']:.1f} vs "
            f"target {tgt['effective_codes']:.1f} (ratio {ratio:.2f}); top-1 share predicted "
            f"{pred['top1_share']:.3f} vs target {tgt['top1_share']:.3f}; teacher-forcing "
            f"accuracy {r['acc_within_level']:.4f}; KL(pred||target) {r['kl_pred_to_target']:.3f}."
        )
    return lines


def _write_charts(levels: dict, out_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, NUM_LEVELS, figsize=(4 * NUM_LEVELS, 3.2))
    for ax, (prefix, r) in zip(axes, levels.items(), strict=True):
        x = np.arange(r["codebook_size"])
        ax.bar(
            x,
            np.asarray(r["target_hist"]) / sum(r["target_hist"]),
            width=1.0,
            alpha=0.6,
            label="target",
        )
        ax.bar(
            x,
            np.asarray(r["pred_hist"]) / sum(r["pred_hist"]),
            width=1.0,
            alpha=0.6,
            label="predicted",
        )
        ax.set_title(f"level {prefix}")
        ax.set_xlabel("code")
        ax.set_ylabel("share")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "code_histograms.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    names = list(levels)
    xs = np.arange(len(names))
    axes[0].bar(xs - 0.2, [levels[n]["acc_within_level"] for n in names], 0.4, label="within-level")
    axes[0].bar(
        xs + 0.2, [levels[n]["acc_full_vocab"] for n in names], 0.4, label="full vocabulary"
    )
    axes[0].set_xticks(xs, names)
    axes[0].set_title("teacher-forcing top-1 accuracy")
    axes[0].legend()
    axes[1].bar(
        xs - 0.2,
        [levels[n]["pred_concentration"]["top1_share"] for n in names],
        0.4,
        label="predicted",
    )
    axes[1].bar(
        xs + 0.2,
        [levels[n]["target_concentration"]["top1_share"] for n in names],
        0.4,
        label="target",
    )
    axes[1].set_xticks(xs, names)
    axes[1].set_title("top-1 code share")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy_and_concentration.png", dpi=120)
    plt.close(fig)
    return ["code_histograms.png", "accuracy_and_concentration.png"]


def _markdown(report: dict, findings: list[str], charts: list[str]) -> str:
    head = (
        f"# SFT diagnostics\n\nmodel: `{report['model_dir']}`, split: {report['split']}, "
        f"samples: {report['n_samples']}\n\n## Verdict (rule: predicted effective codes < "
        f"{COLLAPSE_RATIO} x target effective codes)\n\n"
    )
    pop = (
        f"\nPopularity reference: HR@50 of the 50 most frequent training targets = "
        f"{report['popularity_hr50']:.4f}\n"
    )
    cosines = {
        name: {k: round(v, 3) for k, v in e["mean_pairwise_cosine"].items()}
        for name, e in report["embedding_health"].items()
    }
    emb = f"\nMean pairwise cosine among SID rows per level: {cosines}\n"
    imgs = "\n" + "\n".join(f"![{c}]({c})" for c in charts) + "\n"
    return head + "\n".join(findings) + "\n" + pop + emb + imgs


def main(argv: Sequence[str] | None = None) -> None:
    cfg = load_config(argv, description="Diagnose SID prediction collapse of a saved SFT run")
    seed_everything(int(cfg.seed))
    d = cfg.diagnose
    model_dir, split, out_dir = Path(d.model_dir), str(d.split), Path(d.out_dir)
    device = get_device(str(cfg.get("device", "auto")))
    tokenizer, model, start = load_model_and_tokenizer(model_dir, device)
    meta = load_run_meta(model_dir)

    data_dir = Path(cfg.data_dir)
    sid = np.load(data_dir / "sid" / "sid.npy", allow_pickle=False)
    validate_sid_table(sid)
    builder = build_prompt_builder(tokenizer, sid_to_token_ids(sid, start), meta)
    table = load_sft_table(data_dir, split)
    n = min(int(d.max_samples), len(table))
    subset = table.sample(n=n, random_state=int(cfg.seed)).sort_index().reset_index(drop=True)
    loader = DataLoader(
        NextItemDataset(subset, builder),
        batch_size=int(d.get("batch_size", 64)),
        collate_fn=functools.partial(collate_train, pad_id=int(tokenizer.pad_token_id)),
    )
    collected = collect_teacher_forcing(model, loader, start)
    levels = level_report(collected, sid)
    report = {
        "model_dir": str(model_dir),
        "split": split,
        "n_samples": int(n),
        "run_meta": meta,
        "levels": levels,
        "acc_all4_teacher_forcing": float(
            (collected["pred_within"] == collected["gold"]).all(axis=1).mean()
        ),
        "embedding_health": embedding_health(model, start),
        "popularity_hr50": popularity_reference(
            load_sft_table(data_dir, "train"), subset, n_items=len(sid), k=50
        ),
        "config": config_to_dict(cfg),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    charts = _write_charts(levels, out_dir)
    (out_dir / "diagnostics.md").write_text(
        _markdown(report, verdict(levels), charts), encoding="utf-8"
    )
    # written last: the pipeline skips this step when diagnostics.json exists, so a job killed
    # while the charts are drawn must not leave the marker of a complete directory behind
    save_json(report, out_dir / "diagnostics.json")
    log.info("wrote diagnostics to %s", out_dir)


if __name__ == "__main__":
    main()
