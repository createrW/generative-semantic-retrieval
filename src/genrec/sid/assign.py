"""Encode all items, resolve conflicts and write the SID table (`python -m genrec.sid.assign`)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from genrec.common.config import config_to_dict, load_config
from genrec.common.device import get_device
from genrec.common.io import save_json
from genrec.common.logging import get_logger
from genrec.common.seed import seed_everything
from genrec.sid.conflict import resolve_conflicts
from genrec.sid.normalize import apply_norm, load_norm_stats
from genrec.sid.train import collision_stats, encode_dataset, load_rqvae, utilization
from genrec.sid.vocab import LEVEL_SIZES, NUM_DISAMBIG, NUM_LEVELS, validate_sid_table

log = get_logger(__name__)


def main(argv: Sequence[str] | None = None) -> None:
    cfg = load_config(argv, description="Assign unique 4-token Semantic IDs to every item")
    seed_everything(int(cfg.seed))
    device = get_device(str(cfg.device))
    data_dir = Path(cfg.data_dir)
    sid_dir = data_dir / "sid"

    emb = np.load(data_dir / "fusion" / "item_emb.npy", allow_pickle=False)
    stats = load_norm_stats(sid_dir / "norm_stats.npz")
    model = load_rqvae(sid_dir / "rqvae.pt", device)
    if emb.ndim != 2 or emb.shape[1] != stats["mean"].shape[0]:
        raise ValueError(
            f"item_emb shape {emb.shape} does not match norm stats {stats['mean'].shape}"
        )
    n_levels = model.quantizer.num_levels
    if n_levels != NUM_LEVELS - 1 or model.quantizer.codebook_size != LEVEL_SIZES[0]:
        raise ValueError(
            f"the SID contract needs {NUM_LEVELS - 1} levels x {LEVEL_SIZES[0]} codes, "
            f"got {n_levels} x {model.quantizer.codebook_size}"
        )

    x = torch.from_numpy(apply_norm(emb, stats)).to(device)
    codes, residual, recon_mse = encode_dataset(model, x)
    codebook = model.quantizer.codebooks[-1].detach().cpu().numpy()

    cc = cfg.conflict
    if not 1 <= int(cc.num_disambig) <= NUM_DISAMBIG:
        raise ValueError(
            f"conflict.num_disambig must be in [1, {NUM_DISAMBIG}] (SID token contract), "
            f"got {cc.num_disambig}"
        )
    sid, report = resolve_conflicts(
        codes,
        residual,
        codebook,
        sinkhorn_eps=float(cc.sinkhorn_eps),
        sinkhorn_iters=int(cc.sinkhorn_iters),
        tolerance_rank=int(cc.tolerance_rank),
        num_disambig=int(cc.num_disambig),
    )
    validate_sid_table(sid)
    if report["n_collisions_after"] != 0:
        raise RuntimeError(f"collisions remain after conflict handling: {report}")

    np.save(sid_dir / "codes_raw.npy", codes.astype(np.int16))
    np.save(sid_dir / "sid.npy", sid)
    out = {
        **report,
        "raw": collision_stats(codes),
        "utilization_raw": utilization(codes, model.quantizer.codebook_size),
        "utilization_final": utilization(sid, LEVEL_SIZES),
        "recon_mse": recon_mse,
        "config": config_to_dict(cfg),
    }
    save_json(out, sid_dir / "stats.json")
    log.info(
        "collisions before %d groups / %d items; moved by Sinkhorn %d, force-moved %d, d=1 %d, "
        "collisions after %d",
        report["n_collision_groups_before"],
        report["n_items_in_collisions_before"],
        report["n_moved_sinkhorn"],
        report["n_force_moved"],
        report["n_disambig_1"],
        report["n_collisions_after"],
    )


if __name__ == "__main__":
    main()
