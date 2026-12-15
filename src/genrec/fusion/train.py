"""Train the fusion model; early-stop on validation vector-recall and write the fusion artifacts."""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig

from genrec.common.config import config_to_dict, load_config
from genrec.common.device import get_device
from genrec.common.io import load_item_array, load_json, save_json
from genrec.common.logging import get_logger
from genrec.common.seed import seed_everything
from genrec.data.splits import load_sequences, train_interactions
from genrec.fusion.behavior_graph import BehaviorGraph, build_behavior_graph
from genrec.fusion.evaluate import load_eval_sets, vector_recall
from genrec.fusion.losses import fusion_loss
from genrec.fusion.model import GATE_VARIANTS, VARIANTS, GatedFusion
from genrec.fusion.reliability import estimate_reliability

log = get_logger(__name__)
LOSS_KEYS = ("total", "beh", "beh_text", "beh_image", "align", "gate")


def output_dir(data_dir: Path, variant: str) -> Path:
    base = data_dir / "fusion"
    return base if variant == "gated" else base / "variants" / variant


def effective_loss_cfg(cfg: DictConfig) -> DictConfig:
    """Loss section adjusted to the variant: no gate term for gated_noreg; single-modality
    variants are trained on the behavior loss only."""
    loss = copy.deepcopy(cfg.loss)
    if cfg.variant == "gated_noreg" or cfg.variant not in GATE_VARIANTS:
        loss.lambda_gate = 0.0
    if cfg.variant in ("text_only", "image_only"):
        loss.alpha_modality = 0.0
        loss.beta_align = 0.0
    return loss


def lr_lambda(step: int, total: int, warmup: int) -> float:
    """Linear warm-up then cosine decay to 0."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def embed_all(
    model: GatedFusion, text: torch.Tensor, image: torch.Tensor, mask: torch.Tensor, batch: int
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Eval-mode fused embeddings [N, out_dim] and per-item mean gate [N] (None without gate)."""
    was_training = model.training
    model.eval()
    embs, gates = [], []
    for s in range(0, text.shape[0], batch):
        out = model(text[s : s + batch], image[s : s + batch], mask[s : s + batch])
        embs.append(out.e)
        if out.gate is not None:
            gates.append(out.gate.mean(dim=1))
    model.train(was_training)
    return torch.cat(embs), (torch.cat(gates) if gates else None)


def gate_stats(gate_mean: np.ndarray, reliability: np.ndarray, mask: np.ndarray) -> dict:
    g, r = gate_mean[mask], reliability[mask]
    corr = None
    if len(g) > 2 and g.std() > 0 and r.std() > 0:
        corr = float(np.corrcoef(g, r)[0, 1])
    return {
        "mean": float(g.mean()), "std": float(g.std()),
        "p10": float(np.percentile(g, 10)), "p50": float(np.percentile(g, 50)),
        "p90": float(np.percentile(g, 90)),
        "pearson_gate_reliability": corr, "n_items_with_image": int(mask.sum()),
    }  # fmt: skip


def sample_pairs(
    graph_pairs: torch.Tensor, weights: torch.Tensor, n: int, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw n pairs proportionally to weight with a random orientation -> (ids_i, ids_j)."""
    pick = torch.multinomial(weights, n, replacement=True, generator=gen)
    pairs = graph_pairs[pick]
    flip = torch.rand(n, device=pairs.device, generator=gen) < 0.5
    first = torch.where(flip, pairs[:, 1], pairs[:, 0])
    second = torch.where(flip, pairs[:, 0], pairs[:, 1])
    return first, second


def train_fusion(
    cfg: DictConfig,
    text: torch.Tensor,
    image: torch.Tensor,
    mask: torch.Tensor,
    graph: BehaviorGraph,
    reliability: torch.Tensor,
    rho_bar: float,
    val_set: tuple[list[np.ndarray], np.ndarray],
    device: torch.device,
) -> tuple[GatedFusion, dict]:
    """Run the training loop; returns the model with the best weights loaded and the history."""
    mcfg, tcfg, ecfg = cfg.model, cfg.train, cfg.eval
    loss_cfg = effective_loss_cfg(cfg)
    model = GatedFusion(
        text.shape[1], int(mcfg.out_dim), int(mcfg.proj_hidden), int(mcfg.gate_hidden),
        float(mcfg.dropout), cfg.variant, gate_init=min(max(rho_bar, 0.02), 0.98),
    ).to(device)  # fmt: skip
    opt = torch.optim.AdamW(
        model.parameters(), lr=float(tcfg.lr), weight_decay=float(tcfg.weight_decay)
    )
    n_pairs = len(graph.pairs)
    batch = int(tcfg.batch_size)
    steps_per_epoch = max(1, math.ceil(n_pairs / batch))
    total = steps_per_epoch * int(tcfg.epochs)
    warmup = int(float(tcfg.warmup_ratio) * total)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, total, warmup))

    pairs_t = torch.as_tensor(graph.pairs, dtype=torch.long, device=device)
    weights_t = torch.as_tensor(graph.weights, dtype=torch.float32, device=device)
    freq = graph.item_weight()
    log_q = torch.as_tensor(
        np.log(np.maximum(freq, 1e-12) / freq.sum()), dtype=torch.float32, device=device
    )
    gen = torch.Generator(device=device)
    gen.manual_seed(int(cfg.seed))
    val_hist, val_tgt = val_set

    def validate() -> dict[str, float]:
        emb, _ = embed_all(model, text, image, mask, batch=8192)
        return vector_recall(
            emb, val_hist, val_tgt, history_len=int(ecfg.history_len), decay=float(ecfg.decay),
            ks=list(ecfg.ks), chunk_users=int(ecfg.chunk_users), device=device,
        )  # fmt: skip

    history: list[dict] = []
    best_metric, best_epoch, best_state, bad = -1.0, -1, None, 0
    key = str(ecfg.select_metric)
    model.train()
    for epoch in range(int(tcfg.epochs)):
        t0 = time.time()
        first, second = sample_pairs(pairs_t, weights_t, steps_per_epoch * batch, gen)
        sums = {k: torch.zeros((), device=device) for k in LOSS_KEYS}
        for step in range(steps_per_epoch):
            sl = slice(step * batch, (step + 1) * batch)
            ids_i, ids_j = first[sl], second[sl]
            uniq, inv = torch.unique(torch.cat([ids_i, ids_j]), return_inverse=True)
            out = model(text[uniq], image[uniq], mask[uniq])
            out_i, out_j = out.index(inv[: len(ids_i)]), out.index(inv[len(ids_i) :])
            losses = fusion_loss(
                out_i, out_j, ids_i, ids_j, reliability[ids_i], reliability[ids_j],
                mask[ids_i], mask[ids_j], loss_cfg, log_q=log_q,
            )  # fmt: skip
            opt.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for k in LOSS_KEYS:
                sums[k] += losses[k].detach()
        val = validate()
        rec = {"epoch": epoch, **{k: float(v.item()) / steps_per_epoch for k, v in sums.items()}}
        rec.update({f"val_{k}": v for k, v in val.items()})
        history.append(rec)
        log.info(
            "epoch %d loss %.4f val %s (%.1fs)", epoch, rec["total"], f"{key}={val[key]:.4f}",
            time.time() - t0,
        )  # fmt: skip
        if val[key] > best_metric:
            best_metric, best_epoch, bad = val[key], epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= int(tcfg.patience):
                log.info("early stop at epoch %d (best %d)", epoch, best_epoch)
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    return model, {"history": history, "best_epoch": best_epoch, "steps_per_epoch": steps_per_epoch}


def main(argv: Sequence[str] | None = None) -> None:
    cfg = load_config(argv, description="Train the reliability-gated fusion model")
    if cfg.variant not in VARIANTS:
        raise ValueError(f"unknown variant {cfg.variant!r}; expected one of {VARIANTS}")
    seed_everything(cfg.seed)
    device = get_device(cfg.device)
    data_dir = Path(cfg.data_dir)
    n_items = int(load_json(data_dir / "processed" / "stats.json")["n_items"])
    text_np = load_item_array(data_dir / "features" / "text_emb.npy", n_items, ndim=2)
    image_np = load_item_array(data_dir / "features" / "image_emb.npy", n_items, ndim=2)
    mask_np = load_item_array(data_dir / "features" / "image_mask.npy", n_items, ndim=1)
    if text_np.shape != image_np.shape:
        raise ValueError(f"text {text_np.shape} and image {image_np.shape} embeddings differ")

    seqs = load_sequences(data_dir / "processed" / "sequences.parquet")
    graph = build_behavior_graph(train_interactions(seqs), n_items, int(cfg.graph.window))
    log.info("behavior graph: %d pairs over %d items", len(graph.pairs), n_items)
    rel = estimate_reliability(
        text_np, image_np, mask_np, graph, max_neighbors=int(cfg.graph.max_neighbors),
        kappa=float(cfg.reliability.kappa), eps=float(cfg.reliability.eps),
        chunk=int(cfg.reliability.chunk), device=device,
    )  # fmt: skip
    log.info("reliability: rho_bar=%.4f", rel["rho_bar"])

    text = torch.as_tensor(text_np, dtype=torch.float32, device=device)
    image = torch.as_tensor(image_np, dtype=torch.float32, device=device)
    mask = torch.as_tensor(mask_np, dtype=torch.bool, device=device)
    reliability = torch.as_tensor(rel["reliability"], device=device)
    sets = load_eval_sets(data_dir)

    model, run = train_fusion(
        cfg, text, image, mask, graph, reliability, rel["rho_bar"], sets["val"], device
    )
    emb_t, gate_t = embed_all(model, text, image, mask, batch=8192)
    item_emb = emb_t.cpu().numpy().astype(np.float32)
    if gate_t is not None:
        gate_mean = np.where(mask_np, gate_t.cpu().numpy(), 0.0).astype(np.float32)
    else:
        gate_mean = (0.5 * mask_np if cfg.variant == "mean" else np.zeros(n_items)).astype(
            np.float32
        )

    ecfg = cfg.eval
    final = {
        split: vector_recall(
            item_emb, *sets[split], history_len=int(ecfg.history_len), decay=float(ecfg.decay),
            ks=list(ecfg.ks), chunk_users=int(ecfg.chunk_users), device=device,
        )
        for split in ("val", "test")
    }  # fmt: skip

    out_dir = output_dir(data_dir, cfg.variant)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "item_emb.npy", item_emb)
    np.save(out_dir / "gate_mean.npy", gate_mean)
    np.save(out_dir / "reliability.npy", rel["reliability"])
    config = config_to_dict(cfg)
    torch.save(
        {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "config": config},
        out_dir / "model.pt",
    )
    metrics = {
        "variant": cfg.variant,
        "best_epoch": run["best_epoch"],
        "val": final["val"],
        "test": final["test"],
        "n_val": len(sets["val"][1]),
        "n_test": len(sets["test"][1]),
        "history": run["history"],
        "gate_stats": gate_stats(gate_mean, rel["reliability"], mask_np) if gate_t is not None
        else None,
        "reliability_stats": {
            "rho_bar": rel["rho_bar"],
            "mean_auc_text": float(np.nanmean(rel["auc_text"])),
            "mean_auc_image": float(np.nanmean(rel["auc_image"])),
            "mean_reliability_with_image": float(rel["reliability"][mask_np].mean()),
        },
        "n_pairs": len(graph.pairs),
        "config": config,
    }  # fmt: skip
    save_json(metrics, out_dir / "metrics.json")
    log.info("wrote %s: val %s", out_dir, final["val"][str(ecfg.select_metric)])


if __name__ == "__main__":
    main()
