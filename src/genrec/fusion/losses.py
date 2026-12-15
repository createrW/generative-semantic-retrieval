"""Behavior-contrastive, alignment and gate-reliability losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from genrec.fusion.model import FusionOutput


def _directed_nce(
    a: torch.Tensor,
    b: torch.Tensor,
    ids_a: torch.Tensor,
    ids_b: torch.Tensor,
    temperature: float,
    log_q_b: torch.Tensor | None,
) -> torch.Tensor:
    logits = a @ b.T / temperature  # [B, B]
    if log_q_b is not None:
        logits = logits - log_q_b[None, :]
    false_neg = (ids_b[None, :] == ids_a[:, None]) | (ids_b[None, :] == ids_b[:, None])
    false_neg &= ~torch.eye(len(a), dtype=torch.bool, device=a.device)
    logits = logits.masked_fill(false_neg, float("-inf"))
    return F.cross_entropy(logits, torch.arange(len(a), device=a.device))


def info_nce(
    a: torch.Tensor,
    b: torch.Tensor,
    ids_a: torch.Tensor,
    ids_b: torch.Tensor,
    temperature: float,
    log_q_a: torch.Tensor | None = None,
    log_q_b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric in-batch InfoNCE. a, b [B, D] L2-normalized; row k of `a` pairs with row k of `b`.

    logits[k, l] = a_k . b_l / T - log_q_b[l]. Entries l != k whose item equals the anchor's item
    or the positive's item are false negatives and set to -inf. Loss = mean of both directions.
    """
    if len(a) == 0:
        return a.sum() * 0.0
    fwd = _directed_nce(a, b, ids_a, ids_b, temperature, log_q_b)
    bwd = _directed_nce(b, a, ids_b, ids_a, temperature, log_q_a)
    return 0.5 * (fwd + bwd)


def gate_reliability_loss(
    gate: torch.Tensor, reliability: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Mean over image-bearing items of (mean_d gate - reliability)^2; gate [B, D], others [B]."""
    if not bool(mask.any()):
        return gate.sum() * 0.0
    diff = gate.mean(dim=1) - reliability
    return (diff[mask] ** 2).mean()


def _first_occurrence(ids: torch.Tensor) -> torch.Tensor:
    """Indices of the first occurrence of every distinct id in `ids` [n]."""
    uniq, inv = torch.unique(ids, return_inverse=True)
    pos = torch.full((len(uniq),), len(ids), dtype=torch.long, device=ids.device)
    pos.scatter_reduce_(0, inv, torch.arange(len(ids), device=ids.device), "amin")
    return pos


def fusion_loss(
    out_i: FusionOutput,
    out_j: FusionOutput,
    ids_i: torch.Tensor,
    ids_j: torch.Tensor,
    reliability_i: torch.Tensor,
    reliability_j: torch.Tensor,
    mask_i: torch.Tensor,
    mask_j: torch.Tensor,
    cfg,
    log_q: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """All loss terms for one batch of positive pairs (i_k, j_k).

    cfg: the `loss` config section (temperature, alpha_modality, beta_align, lambda_gate,
    logq_correction). log_q: [N] log sampling frequency per item (used when cfg.logq_correction).
    Returns total, beh, beh_text, beh_image, align, gate (unweighted terms; zero when a term has
    weight 0 or does not apply). Alignment and gate terms run on the distinct items of the batch.
    """
    t = float(cfg.temperature)
    use_q = log_q is not None and bool(cfg.logq_correction)
    lq_i = log_q[ids_i] if use_q else None
    lq_j = log_q[ids_j] if use_q else None
    zero = out_i.e.sum() * 0.0
    beh = info_nce(out_i.e, out_j.e, ids_i, ids_j, t, lq_i, lq_j)

    alpha, beta, lam = float(cfg.alpha_modality), float(cfg.beta_align), float(cfg.lambda_gate)
    beh_text = beh_image = align = gate = zero
    if alpha > 0:
        beh_text = info_nce(out_i.h_t, out_j.h_t, ids_i, ids_j, t, lq_i, lq_j)
        both = mask_i & mask_j
        if bool(both.any()):
            beh_image = info_nce(
                out_i.h_v[both],
                out_j.h_v[both],
                ids_i[both],
                ids_j[both],
                t,
                None if lq_i is None else lq_i[both],
                None if lq_j is None else lq_j[both],
            )

    need_unique = beta > 0 or (lam > 0 and out_i.gate is not None)
    if need_unique:
        ids = torch.cat([ids_i, ids_j])
        first = _first_occurrence(ids)
        u_ids = ids[first]
        u_mask = torch.cat([mask_i, mask_j])[first]
        if beta > 0 and bool(u_mask.any()):
            h_t = torch.cat([out_i.h_t, out_j.h_t])[first][u_mask]
            h_v = torch.cat([out_i.h_v, out_j.h_v])[first][u_mask]
            align = info_nce(h_t, h_v, u_ids[u_mask], u_ids[u_mask], t)
        if lam > 0 and out_i.gate is not None and out_j.gate is not None:
            u_gate = torch.cat([out_i.gate, out_j.gate])[first]
            u_rel = torch.cat([reliability_i, reliability_j])[first]
            gate = gate_reliability_loss(u_gate, u_rel, u_mask)

    total = beh + alpha * (beh_text + beh_image) / 2 + beta * align + lam * gate
    return {
        "total": total,
        "beh": beh,
        "beh_text": beh_text,
        "beh_image": beh_image,
        "align": align,
        "gate": gate,
    }
