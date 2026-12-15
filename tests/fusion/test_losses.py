import math

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from genrec.fusion.losses import fusion_loss, gate_reliability_loss, info_nce
from genrec.fusion.model import GatedFusion


def _unit(n, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(n, d, generator=g), dim=1)


def test_info_nce_equals_manual_cross_entropy():
    a, b = _unit(5, seed=0), _unit(5, seed=1)
    ids_a, ids_b = torch.arange(5), torch.arange(5, 10)
    t = 0.1
    logits = a @ b.T / t
    target = torch.arange(5)
    manual = 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))
    assert torch.allclose(info_nce(a, b, ids_a, ids_b, t), manual, atol=1e-6)


def test_info_nce_logq_correction():
    a, b = _unit(4, seed=0), _unit(4, seed=1)
    ids = torch.arange(4)
    lq = torch.tensor([-1.0, -2.0, -3.0, -4.0])
    t = 0.2
    target = torch.arange(4)
    fwd = F.cross_entropy(a @ b.T / t - lq[None, :], target)
    bwd = F.cross_entropy(b @ a.T / t - lq[None, :], target)
    got = info_nce(a, b, ids, ids + 10, t, log_q_a=lq, log_q_b=lq)
    assert torch.allclose(got, 0.5 * (fwd + bwd), atol=1e-6)


def test_false_negatives_are_masked():
    a, b = _unit(4, seed=0), _unit(4, seed=1)
    t = 0.1
    ids_a = torch.tensor([0, 1, 2, 3])
    ids_b = torch.tensor([10, 0, 12, 13])  # b[1] is item 0 -> a negative of anchor 0 and a clash
    got = info_nce(a, b, ids_a, ids_b, t)
    logits = a @ b.T / t
    fwd = logits.clone()
    fwd[0, 1] = -math.inf  # anchor item 0 vs candidate item 0
    bwd = logits.T.clone()
    bwd[1, 0] = -math.inf  # anchor b[1] (item 0) vs candidate a[0] (item 0)
    target = torch.arange(4)
    manual = 0.5 * (F.cross_entropy(fwd, target) + F.cross_entropy(bwd, target))
    assert torch.allclose(got, manual, atol=1e-6)
    assert not torch.allclose(got, info_nce(a, b, ids_a, ids_b + 100, t))


def test_gate_loss_zero_at_target_and_respects_mask():
    gate = torch.full((4, 6), 0.3)
    rel = torch.full((4,), 0.3)
    mask = torch.tensor([True, True, False, True])
    assert gate_reliability_loss(gate, rel, mask).item() < 1e-12
    rel2 = torch.tensor([0.3, 0.3, 1.0, 0.3])  # masked item with a wild target changes nothing
    assert gate_reliability_loss(gate, rel2, mask).item() < 1e-12
    assert abs(gate_reliability_loss(gate, torch.full((4,), 0.5), mask).item() - 0.04) < 1e-6
    assert gate_reliability_loss(gate, rel, torch.zeros(4, dtype=torch.bool)).item() == 0.0


def test_fusion_loss_terms_and_gradients():
    torch.manual_seed(0)
    model = GatedFusion(8, 8, 16, 16, 0.0, "gated", 0.3)
    text, image = _unit(6, seed=2), _unit(6, seed=3)
    mask = torch.tensor([True, True, True, False, True, True])
    out = model(text, image, mask)
    ids_i, ids_j = torch.tensor([0, 1, 2, 3]), torch.tensor([4, 5, 0, 1])
    cfg = OmegaConf.create(
        {"temperature": 0.1, "alpha_modality": 0.5, "beta_align": 0.2, "lambda_gate": 1.0,
         "logq_correction": True}
    )  # fmt: skip
    rel = torch.full((6,), 0.3)
    log_q = torch.log(torch.full((6,), 1 / 6))
    loss = fusion_loss(
        out.index(ids_i), out.index(ids_j), ids_i, ids_j, rel[ids_i], rel[ids_j],
        mask[ids_i], mask[ids_j], cfg, log_q=log_q,
    )  # fmt: skip
    expect = (
        loss["beh"] + 0.5 * (loss["beh_text"] + loss["beh_image"]) / 2
        + 0.2 * loss["align"] + loss["gate"]
    )  # fmt: skip
    assert torch.allclose(loss["total"], expect, atol=1e-6)
    assert all(torch.isfinite(v) for v in loss.values())
    loss["total"].backward()
    assert model.proj_v.lin.weight.grad is not None and model.gate_mlp[-1].bias.grad is not None
    # alignment is computed on distinct image-bearing items only: item 3 has no image
    assert loss["align"].item() > 0
