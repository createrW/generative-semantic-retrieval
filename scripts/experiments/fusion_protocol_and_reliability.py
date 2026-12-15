"""Side experiments for the fusion stage (results cited in docs/DESIGN.md).

1. Vector-recall protocol sweep: recency decay on the RAW embeddings (the protocol is fixed on the
   raw-text baseline before any trained variant is compared).
2. Gate analysis of the selected model: per-dimension routing, effective image share per item and
   its correlation with the behavior-derived reliability.
3. Post-hoc test: does re-weighting the text block vs the image block by per-item reliability help?

Usage (from the repo root):
    .venv/bin/python -I scripts/experiments/fusion_protocol_and_reliability.py [data_dir] [out_dir]
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from genrec.fusion.evaluate import load_eval_sets, raw_baselines, vector_recall
from genrec.fusion.model import GatedFusion

d = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/results")
out_dir.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
t_np, v_np = np.load(d / "features/text_emb.npy"), np.load(d / "features/image_emb.npy")
m_np = np.load(d / "features/image_mask.npy")
sets = load_eval_sets(d)


def ev(emb, decay=0.3):
    r = vector_recall(
        np.ascontiguousarray(emb, dtype=np.float32),
        *sets["val"],
        history_len=20,
        decay=decay,
        ks=[10, 50],
        chunk_users=2048,
        device=dev,
    )
    return {"HR@10": r["HR@10"], "HR@50": r["HR@50"]}


# 1. protocol sweep on raw embeddings
reps = raw_baselines(t_np, v_np, m_np)
sweep = {
    f"decay_{dc}": {name: ev(reps[name], dc) for name in reps}
    for dc in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
}
(out_dir / "vector_recall_protocol_sweep.json").write_text(
    json.dumps(
        {
            "split": "val",
            "history_len": 20,
            "note": "raw SigLIP2 embeddings; protocol fixed at decay 0.3 on raw_text",
            "sweep": sweep,
        },
        indent=2,
    )
)

# 2. gate analysis of the selected model
ck = torch.load(d / "fusion/model.pt", map_location="cpu", weights_only=True)
cfg = ck["config"]
model = GatedFusion(
    t_np.shape[1],
    cfg["model"]["out_dim"],
    cfg["model"]["proj_hidden"],
    cfg["model"]["gate_hidden"],
    cfg["model"]["dropout"],
    cfg["variant"],
    gate_init=0.5,
)
model.load_state_dict(ck["state_dict"])
model.eval()
t, v, m = torch.from_numpy(t_np), torch.from_numpy(v_np), torch.from_numpy(m_np)
with torch.no_grad():
    ht, hv, gg = [], [], []
    for s in range(0, len(t), 4096):
        o = model(t[s : s + 4096], v[s : s + 4096], m[s : s + 4096])
        ht.append(o.h_t), hv.append(o.h_v), gg.append(o.gate)
ht, hv, gg = torch.cat(ht).numpy(), torch.cat(hv).numpy(), torch.cat(gg).numpy()
rel = np.load(d / "fusion/reliability.npy").astype(np.float32)
g, r = gg[m_np], rel[m_np]
img = ((g * hv[m_np]) ** 2).sum(1)
txt = (((1 - g) * ht[m_np]) ** 2).sum(1)
share = img / (img + txt)
gate = {
    "n_items_with_image": int(m_np.sum()),
    "gate_global_mean": float(g.mean()),
    "per_item_mean_gate_std_across_items": float(g.mean(1).std()),
    "per_dim_mean_gate_std_across_dims": float(g.mean(0).std()),
    "within_dim_std_across_items_avg": float(g.std(0).mean()),
    "dims_routed_to_image": int((g.mean(0) > 0.5).sum()),
    "dims_total": int(g.shape[1]),
    "gate_percentiles_1_10_50_90_99": [float(x) for x in np.percentile(g, [1, 10, 50, 90, 99])],
    "reliability_mean": float(r.mean()),
    "reliability_std": float(r.std()),
    "reliability_p10": float(np.percentile(r, 10)),
    "reliability_p90": float(np.percentile(r, 90)),
    "corr_item_mean_gate_vs_reliability": float(np.corrcoef(g.mean(1), r)[0, 1]),
    "effective_image_share_mean": float(share.mean()),
    "effective_image_share_std": float(share.std()),
    "corr_effective_image_share_vs_reliability": float(np.corrcoef(share, r)[0, 1]),
}
(out_dir / "fusion_gate_analysis_main.json").write_text(json.dumps(gate, indent=2))

# 3. post-hoc re-weighting by reliability
mk = m_np[:, None].astype(np.float32)
txt_part, img_part = (1 - mk * gg) * ht, mk * gg * hv
rho_bar = float(r.mean())


def unit(z):
    return z / np.linalg.norm(z, axis=1, keepdims=True)


post = {"trained_gated_as_is": ev(unit(txt_part + img_part))}
for gamma in (0.25, 0.5, 1.0, 2.0):
    wt, wi = ((1 - rel) / (1 - rho_bar)) ** gamma, (rel / rho_bar) ** gamma
    post[f"reweight_by_reliability_gamma_{gamma}"] = ev(
        unit(wt[:, None] * txt_part + wi[:, None] * img_part)
    )
for a in (0.3, 0.4, 0.6, 0.7):
    post[f"global_image_weight_{a}"] = ev(unit((1 - a) * txt_part + a * img_part))
perm = rel[np.random.default_rng(0).permutation(len(rel))]
wt, wi = ((1 - perm) / (1 - rho_bar)) ** 0.5, (perm / rho_bar) ** 0.5
post["reweight_by_SHUFFLED_reliability_gamma_0.5"] = ev(
    unit(wt[:, None] * txt_part + wi[:, None] * img_part)
)
(out_dir / "fusion_reliability_posthoc.json").write_text(
    json.dumps(
        {"split": "val", "protocol": {"history_len": 20, "decay": 0.3}, "results": post}, indent=2
    )
)
print(
    json.dumps(
        {"gate": gate, "posthoc": {k: round(100 * x["HR@50"], 2) for k, x in post.items()}},
        indent=1,
    )
)
