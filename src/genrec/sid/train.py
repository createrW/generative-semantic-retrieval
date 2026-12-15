"""Train the RQ-VAE on normalized fused item embeddings (`python -m genrec.sid.train`)."""

from __future__ import annotations

import copy
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig

from genrec.common.config import config_to_dict, load_config
from genrec.common.device import get_device
from genrec.common.io import save_json
from genrec.common.logging import get_logger
from genrec.common.seed import seed_everything
from genrec.sid.normalize import apply_norm, fit_norm_stats, save_norm_stats
from genrec.sid.rqvae import RQVAE

log = get_logger(__name__)


def collision_stats(codes: np.ndarray) -> dict:
    """codes [N, L] int -> n_items, n_unique, collision_rate = (N - n_unique) / N, n_groups,
    n_items_in_groups (items whose full code is shared), max_group."""
    codes = np.asarray(codes)
    if codes.ndim != 2:
        raise ValueError(f"codes must have shape [N, L], got {codes.shape}")
    n = len(codes)
    _, counts = np.unique(codes.astype(np.int64), axis=0, return_counts=True)
    grouped = counts[counts > 1]
    return {
        "n_items": int(n),
        "n_unique": int(len(counts)),
        "collision_rate": float((n - len(counts)) / max(n, 1)),
        "n_groups": int(len(grouped)),
        "n_items_in_groups": int(grouped.sum()),
        "max_group": int(counts.max()) if n else 0,
    }


def utilization(codes: np.ndarray, codebook_size: int | Sequence[int]) -> dict:
    """Per level: used_fraction (codes used / size) and perplexity exp(H) of the usage histogram.

    `codebook_size` is one int for all levels or one size per level.
    """
    codes = np.asarray(codes)
    n_levels = codes.shape[1]
    sizes = [codebook_size] * n_levels if isinstance(codebook_size, int) else list(codebook_size)
    if len(sizes) != n_levels:
        raise ValueError(f"{len(sizes)} codebook sizes for {n_levels} levels")
    used, perp = [], []
    for level, size in enumerate(sizes):
        counts = np.bincount(codes[:, level].astype(np.int64), minlength=size).astype(np.float64)
        p = counts[counts > 0] / counts.sum()
        used.append(float((counts > 0).sum() / size))
        perp.append(float(np.exp(-(p * np.log(p)).sum())))
    return {"used_fraction": used, "perplexity": perp}


@torch.no_grad()
def encode_dataset(
    model: RQVAE, x: torch.Tensor, batch_size: int = 4096
) -> tuple[np.ndarray, np.ndarray, float]:
    """Encode all items. x [N, D] -> (codes [N, L] int64, last-level residual [N, d] float32,
    reconstruction MSE per element)."""
    model.eval()
    codes, residuals, sq_err = [], [], 0.0
    for start in range(0, len(x), batch_size):
        xb = x[start : start + batch_size]
        out = model(xb)
        codes.append(out["codes"].cpu())
        residuals.append(model.last_level_residual(xb).cpu())
        sq_err += float(((out["recon"] - xb) ** 2).sum())
    return (
        torch.cat(codes).numpy().astype(np.int64),
        torch.cat(residuals).numpy().astype(np.float32),
        sq_err / x.numel(),
    )


def build_model(model_cfg: DictConfig | dict, in_dim: int) -> RQVAE:
    return RQVAE(
        in_dim=in_dim,
        hidden_dims=list(model_cfg["hidden_dims"]),
        latent_dim=int(model_cfg["latent_dim"]),
        num_levels=int(model_cfg["num_levels"]),
        codebook_size=int(model_cfg["codebook_size"]),
        beta=float(model_cfg["beta"]),
    )


def load_rqvae(path: str | Path, device: torch.device) -> RQVAE:
    """Load `sid/rqvae.pt` ({"state_dict", "config"}; config holds `model` and `in_dim`)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["config"]["model"], int(ckpt["config"]["in_dim"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def selection_key(rec: dict, max_collision_rate: float) -> tuple[int, float]:
    """Checkpoint ranking (smaller is better).

    Collisions are removed afterwards by the conflict stage, so fidelity comes first: among
    evaluations whose raw collision rate is acceptable (<= max_collision_rate) the lowest
    reconstruction error wins; evaluations above the limit rank behind them by collision rate.
    """
    if rec["collision_rate"] <= max_collision_rate:
        return (0, float(rec["recon_mse"]))
    return (1, float(rec["collision_rate"]))


def train_rqvae(x: torch.Tensor, cfg: DictConfig, device: torch.device) -> tuple[RQVAE, list[dict]]:
    """Train on all normalized items x [N, D]; return the best model by `selection_key` (lowest
    reconstruction MSE among evaluations with an acceptable collision rate) and the history."""
    tc, mc = cfg.train, cfg.model
    x = x.to(device)
    gen = torch.Generator(device="cpu").manual_seed(int(cfg.seed))
    model = build_model(mc, x.shape[1]).to(device)
    model.init_codebooks(x, int(mc.kmeans_iters), gen)

    opt = torch.optim.AdamW(
        model.parameters(), lr=float(tc.lr), weight_decay=float(tc.weight_decay)
    )
    warmup = max(int(tc.warmup_epochs), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda ep: min(1.0, (ep + 1) / warmup))

    n, bs = len(x), int(tc.batch_size)
    history: list[dict] = []
    best_key, best_state = None, None
    loss_sum, loss_cnt, n_reset = 0.0, 0, 0
    t0 = time.time()
    for epoch in range(1, int(tc.epochs) + 1):
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        for start in range(0, n, bs):
            out = model(x[perm[start : start + bs]])
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc.grad_clip))
            opt.step()
            loss_sum += float(out["loss"].detach())
            loss_cnt += 1
        sched.step()

        reset_every = int(tc.dead_code_reset_every)
        if reset_every > 0 and epoch % reset_every == 0:
            n_reset += model.reset_dead_codes(x, gen)

        if epoch % int(tc.eval_every) == 0 or epoch == int(tc.epochs):
            model.eval()
            codes, _, recon_mse = encode_dataset(model, x)
            cs = collision_stats(codes)
            util = utilization(codes, int(mc.codebook_size))
            rec = {
                "epoch": epoch,
                "train_loss": loss_sum / max(loss_cnt, 1),
                "recon_mse": recon_mse,
                "collision_rate": cs["collision_rate"],
                "n_unique": cs["n_unique"],
                "used_fraction": util["used_fraction"],
                "perplexity": util["perplexity"],
                "dead_codes_reset_total": n_reset,
            }
            history.append(rec)
            loss_sum, loss_cnt = 0.0, 0
            key = selection_key(rec, float(tc.max_collision_rate))
            if best_key is None or key < best_key:
                best_key = key
                best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            log.info(
                "epoch %d loss %.5f recon %.5f collision %.4f used %s (%.0fs)",
                epoch,
                rec["train_loss"],
                recon_mse,
                cs["collision_rate"],
                [round(u, 2) for u in util["used_fraction"]],
                time.time() - t0,
            )
    assert best_state is not None, "no evaluation ran: check train.epochs / train.eval_every"
    model.load_state_dict(best_state)
    return model.eval(), history


def main(argv: Sequence[str] | None = None) -> None:
    cfg = load_config(argv, description="Train the RQ-VAE on normalized fused item embeddings")
    seed_everything(int(cfg.seed))
    device = get_device(str(cfg.device))
    sid_dir = Path(cfg.data_dir) / "sid"
    emb_path = Path(cfg.data_dir) / "fusion" / "item_emb.npy"
    emb = np.load(emb_path, allow_pickle=False)
    if emb.ndim != 2 or not np.isfinite(emb).all():
        raise ValueError(f"{emb_path}: expected a finite [N, D] array, got shape {emb.shape}")
    log.info("loaded %s %s, device %s", emb_path, emb.shape, device)

    stats = fit_norm_stats(emb)
    save_norm_stats(sid_dir / "norm_stats.npz", stats)
    x = torch.from_numpy(apply_norm(emb, stats))

    model, history = train_rqvae(x, cfg, device)
    config = config_to_dict(cfg)
    config["in_dim"] = int(emb.shape[1])
    sid_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "config": config},
        sid_dir / "rqvae.pt",
    )
    best = min(history, key=lambda r: selection_key(r, float(cfg.train.max_collision_rate)))
    save_json({"best": best, "history": history, "config": config}, sid_dir / "train_metrics.json")
    log.info(
        "best epoch %d: collision %.4f recon %.5f",
        best["epoch"],
        best["collision_rate"],
        best["recon_mse"],
    )


if __name__ == "__main__":
    main()
