"""Per-item modality reliability from the training behavior graph.

`modality_auc` measures, for item i, how often a behavior neighbour is more similar to i than a
random item is, in one modality's raw embedding space (weighted AUC). The image reliability is
the image's share of the evidence relative to text, shrunk toward the global mean.
"""

from __future__ import annotations

import numpy as np
import torch

from genrec.fusion.behavior_graph import BehaviorGraph


@torch.no_grad()
def modality_auc(
    emb: torch.Tensor,
    nbr_idx: torch.Tensor,
    nbr_w: torch.Tensor,
    valid: torch.Tensor,
    chunk: int,
) -> torch.Tensor:
    """Weighted neighbour-vs-random AUC per item.

    emb [N, D] L2-normalized on the device; nbr_idx [N, M] long (-1 pad); nbr_w [N, M] float;
    valid [N] bool (modality present). Returns [N] float, NaN where undefined (row invalid, no
    valid neighbour, or fewer than 3 valid items). AUC_i = sum_j w_ij * rank_i(j) / sum_j w_ij over
    valid neighbours j, rank_i(j) = P(sim(i,k) < sim(i,j)) + 0.5 P(tie) over valid k not in {i, j}.
    """
    n = emb.shape[0]
    n_valid = int(valid.sum().item())
    out = torch.full((n,), float("nan"), device=emb.device, dtype=torch.float32)
    if n_valid < 3:
        return out
    denom = float(n_valid - 2)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        rows = torch.arange(start, stop, device=emb.device)
        sims = emb[start:stop] @ emb.T  # [c, N]
        sims[:, ~valid] = float("inf")  # invalid items never count as "less similar"
        sims[rows - start, rows] = float("inf")  # exclude the item itself
        sorted_sims, _ = sims.sort(dim=1)
        idx = nbr_idx[start:stop]
        ok = (idx >= 0) & valid[idx.clamp(min=0)] & valid[start:stop, None]
        q = sims.gather(1, idx.clamp(min=0))  # [c, M] similarity to neighbours
        q = torch.where(ok, q, torch.zeros_like(q))
        less = torch.searchsorted(sorted_sims, q.contiguous(), right=False).float()
        leq = torch.searchsorted(sorted_sims, q.contiguous(), right=True).float()
        rank = (less + 0.5 * (leq - less - 1.0)) / denom  # j itself sits in the tie block
        w = torch.where(ok, nbr_w[start:stop].float(), torch.zeros_like(q))
        wsum = w.sum(dim=1)
        auc = (w * rank).sum(dim=1) / wsum.clamp(min=1e-12)
        out[start:stop] = torch.where(wsum > 0, auc, torch.full_like(auc, float("nan")))
    return out


@torch.no_grad()
def estimate_reliability(
    text_emb: np.ndarray | torch.Tensor,
    image_emb: np.ndarray | torch.Tensor,
    image_mask: np.ndarray | torch.Tensor,
    graph: BehaviorGraph,
    *,
    max_neighbors: int,
    kappa: float,
    eps: float,
    chunk: int,
    device: torch.device,
) -> dict:
    """Image reliability in [0, 1] per item.

    rho_hat = a_v / (a_v + a_t + eps) with a_m = max(AUC_m - 0.5, 0); shrunk to the global mean
    rho_bar by the number of image-bearing neighbours n: rho = (n rho_hat + kappa rho_bar) / (n +
    kappa). Items without behavior neighbours get rho_bar; items without an image get 0.
    Returns {"reliability", "auc_text", "auc_image", "n_neighbors"} as float32 [N] numpy arrays
    and "rho_bar" as a float.
    """
    text = torch.as_tensor(text_emb, dtype=torch.float32, device=device)
    image = torch.as_tensor(image_emb, dtype=torch.float32, device=device)
    mask = torch.as_tensor(image_mask, dtype=torch.bool, device=device)
    n = text.shape[0]
    idx_np, w_np = graph.neighbor_table(max_neighbors)
    idx = torch.as_tensor(idx_np, dtype=torch.long, device=device)
    w = torch.as_tensor(w_np, dtype=torch.float32, device=device)
    all_valid = torch.ones(n, dtype=torch.bool, device=device)
    auc_t = modality_auc(text, idx, w, all_valid, chunk)
    auc_v = modality_auc(image, idx, w, mask, chunk)
    n_nb = ((idx >= 0) & mask[idx.clamp(min=0)]).sum(dim=1).float()

    a_t = (auc_t - 0.5).clamp(min=0)
    a_v = (auc_v - 0.5).clamp(min=0)
    rho_hat = a_v / (a_v + a_t + eps)
    defined = mask & torch.isfinite(rho_hat)
    if not bool(defined.any()):
        raise ValueError("no item has both an image and behavior neighbours: cannot estimate rho")
    rho_bar = float(rho_hat[defined].mean().item())
    shrunk = (n_nb * rho_hat + kappa * rho_bar) / (n_nb + kappa)
    rho = torch.where(defined, shrunk, torch.full_like(shrunk, rho_bar))
    rho = torch.where(mask, rho, torch.zeros_like(rho)).clamp(0.0, 1.0)
    return {
        "reliability": rho.cpu().numpy().astype(np.float32),
        "auc_text": auc_t.cpu().numpy().astype(np.float32),
        "auc_image": auc_v.cpu().numpy().astype(np.float32),
        "rho_bar": rho_bar,
        "n_neighbors": n_nb.cpu().numpy().astype(np.float32),
    }
