import math

import pytest
import torch

from genrec.fusion.model import VARIANTS, GatedFusion


def _inputs(b=16, d=32, missing=(2, 5)):
    g = torch.Generator().manual_seed(1)
    text = torch.nn.functional.normalize(torch.randn(b, d, generator=g), dim=1)
    image = torch.nn.functional.normalize(torch.randn(b, d, generator=g), dim=1)
    mask = torch.ones(b, dtype=torch.bool)
    mask[list(missing)] = False
    image[~mask] = 0.0
    return text, image, mask


def _model(variant, gate_init=0.3):
    torch.manual_seed(0)
    return GatedFusion(32, 16, 24, 20, 0.0, variant, gate_init).eval()


@pytest.mark.parametrize("variant", VARIANTS)
def test_missing_image_gives_text_projection(variant):
    model = _model(variant)
    # perturb all parameters so the check is not satisfied by a zero-initialised head
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    text, image, mask = _inputs()
    out = model(text, image, mask)
    assert out.e.shape == (16, 16)
    assert torch.allclose(out.e.norm(dim=1), torch.ones(16), atol=1e-5)
    assert torch.allclose(out.e[~mask], out.h_t[~mask], atol=1e-6)
    if variant != "text_only":
        assert not torch.allclose(out.e[mask], out.h_t[mask], atol=1e-3)


def test_mean_variant_is_closed_form_average():
    model = _model("mean")
    text, image, mask = _inputs()
    out = model(text, image, mask)
    expect = torch.nn.functional.normalize(out.h_t + 0.5 * (out.h_v - out.h_t), dim=1)
    assert torch.allclose(out.e[mask], expect[mask], atol=1e-6)
    assert out.gate is None


@pytest.mark.parametrize("variant", ["gated", "gated_noreg", "scalar_gate"])
def test_gate_range_and_initial_prior(variant):
    prior = 0.3
    model = _model(variant, gate_init=prior)
    text, image, mask = _inputs(b=64)
    out = model(text, image, mask)
    assert out.gate.shape == (64, 16)
    assert ((out.gate > 0) & (out.gate < 1)).all()
    assert abs(out.gate.mean().item() - prior) < 0.03
    if variant == "scalar_gate":
        assert torch.equal(out.gate, out.gate[:, :1].expand(-1, 16))


def test_gated_residual_formula():
    model = _model("gated")
    text, image, mask = _inputs()
    out = model(text, image, mask)
    z = out.h_t + mask.float().unsqueeze(-1) * out.gate * (out.h_v - out.h_t)
    assert torch.allclose(out.e, torch.nn.functional.normalize(z, dim=1), atol=1e-6)


def test_invalid_variant_and_gate_init():
    with pytest.raises(ValueError):
        GatedFusion(8, variant="nope")
    with pytest.raises(ValueError):
        GatedFusion(8, gate_init=1.0)
    assert math.isclose(_model("gated", 0.5).gate_mlp[-1].bias.mean().item(), 0.0, abs_tol=1e-6)
