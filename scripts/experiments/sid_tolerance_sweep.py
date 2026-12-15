"""Conflict-handling tolerance sweep on the real codes (CPU): how many colliding items are moved by
Sinkhorn, force-moved, or kept with the disambiguation token for each `tolerance_rank`.

Usage: .venv/bin/python -I scripts/experiments/sid_tolerance_sweep.py [data_dir] [out_dir]
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from genrec.sid.conflict import resolve_conflicts
from genrec.sid.normalize import apply_norm, load_norm_stats
from genrec.sid.train import encode_dataset, load_rqvae

d = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/results")
emb = np.load(d / "fusion/item_emb.npy")
x = torch.from_numpy(apply_norm(emb, load_norm_stats(d / "sid/norm_stats.npz")))
model = load_rqvae(d / "sid/rqvae.pt", torch.device("cpu"))
codes, residual, recon = encode_dataset(model, x)
book = model.quantizer.codebooks.data[2].cpu().numpy()
rows = []
for rank in (1, 2, 3, 4, 6, 8, 16, 32):
    sid, rep = resolve_conflicts(
        codes,
        residual,
        book,
        sinkhorn_eps=0.003,
        sinkhorn_iters=100,
        tolerance_rank=rank,
        num_disambig=2,
    )
    rows.append(
        {
            "tolerance_rank": rank,
            "n_moved_sinkhorn": rep["n_moved_sinkhorn"],
            "n_force_moved": rep["n_force_moved"],
            "n_disambig_1": rep["n_disambig_1"],
            "mean_cost_before_moved": rep["mean_cost_before_moved"],
            "mean_cost_after_moved": rep["mean_cost_after_moved"],
            "n_unique": int(len(np.unique(sid, axis=0))),
        }
    )
    print(rows[-1], flush=True)
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "sid_tolerance_sweep.json").write_text(
    json.dumps({"n_items": int(len(codes)), "recon_mse": float(recon), "rows": rows}, indent=2)
)
