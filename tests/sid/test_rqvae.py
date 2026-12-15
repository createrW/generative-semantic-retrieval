import numpy as np
import torch

from genrec.sid.normalize import apply_norm, fit_norm_stats
from genrec.sid.rqvae import RQVAE, ResidualQuantizer, kmeans
from genrec.sid.train import collision_stats, utilization


def _x(synthetic_data_dir) -> torch.Tensor:
    emb = np.load(synthetic_data_dir / "fusion" / "item_emb.npy")
    return torch.from_numpy(apply_norm(emb, fit_norm_stats(emb)))


def _model(beta: float = 0.25) -> RQVAE:
    return RQVAE(256, [64, 32], 8, 3, 16, beta)


def test_kmeans_recovers_separated_clusters():
    g = torch.Generator().manual_seed(0)
    true = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    x = true.repeat_interleave(50, 0) + 0.1 * torch.randn(200, 2, generator=g)
    c = kmeans(x, 4, 20, torch.Generator().manual_seed(1))
    assert c.shape == (4, 2)
    d = torch.cdist(true, c)
    assert d.min(1).values.max() < 0.1  # every true centre has a centroid on top of it
    assert len(set(d.argmin(1).tolist())) == 4


def test_kmeans_fewer_points_than_clusters():
    x = torch.randn(5, 3)
    c = kmeans(x, 8, 5, torch.Generator().manual_seed(0))
    assert c.shape == (8, 3) and torch.isfinite(c).all()


def test_kmeans_empty_clusters_are_reseeded():
    x = torch.cat([torch.zeros(30, 2), torch.ones(30, 2) * 5]) + 0.01 * torch.randn(60, 2)
    c = kmeans(x, 6, 10, torch.Generator().manual_seed(0))
    assert torch.isfinite(c).all() and c.shape == (6, 2)


def test_quantizer_codes_and_residual_structure():
    torch.manual_seed(0)
    q = ResidualQuantizer(8, 3, 16)
    z = torch.randn(40, 8)
    out = q(z)
    assert out["codes"].shape == (40, 3) and out["codes"].dtype == torch.long
    assert out["codes"].min() >= 0 and out["codes"].max() < 16
    assert torch.equal(out["codes"], q.encode(z))
    assert torch.equal(q.encode(z), q.encode(z))
    # straight-through value equals the sum of the selected codewords
    e = sum(q.codebooks[lv][out["codes"][:, lv]] for lv in range(3))
    torch.testing.assert_close(out["z_q"], e, atol=1e-5, rtol=0)
    # residual bookkeeping
    torch.testing.assert_close(q.residual_before_level(z, 0), z)
    torch.testing.assert_close(
        q.residual_before_level(z, 2),
        z - q.codebooks[0][out["codes"][:, 0]] - q.codebooks[1][out["codes"][:, 1]],
        atol=1e-5,
        rtol=0,
    )


def test_gradients_reach_encoder_and_codebooks(synthetic_data_dir):
    torch.manual_seed(0)
    x = _x(synthetic_data_dir)
    m = _model()
    m.init_codebooks(x, 5, torch.Generator().manual_seed(0))
    out = m(x)
    out["loss"].backward()
    first = m.encoder[0].weight.grad
    assert first is not None and torch.isfinite(first).all() and first.abs().sum() > 0
    assert m.quantizer.codebooks.grad is not None and m.quantizer.codebooks.grad.abs().sum() > 0
    # decoder gradient flows through the straight-through estimator to the encoder even when
    # only the reconstruction term is used
    m.zero_grad()
    m(x)["recon_loss"].backward()
    assert m.encoder[0].weight.grad.abs().sum() > 0


def test_reconstruction_loss_decreases(synthetic_data_dir):
    torch.manual_seed(0)
    x = _x(synthetic_data_dir)
    m = _model()
    m.init_codebooks(x, 10, torch.Generator().manual_seed(0))
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    first = float(m(x)["recon_loss"].detach())
    for _ in range(300):
        opt.zero_grad()
        m(x)["loss"].backward()
        opt.step()
    last = float(m(x)["recon_loss"].detach())
    assert last < 0.6 * first, (first, last)
    codes = m.encode(x)
    assert codes.shape == (120, 3) and codes.max() < 16


def test_init_codebooks_beats_random_codebooks(synthetic_data_dir):
    torch.manual_seed(0)
    x = _x(synthetic_data_dir)
    m = _model()
    before = float(m(x)["codebook_loss"].detach())
    m.init_codebooks(x, 10, torch.Generator().manual_seed(0))
    assert float(m(x)["codebook_loss"].detach()) < before


def test_reset_dead_codes_revives_codes():
    torch.manual_seed(0)
    x = torch.randn(200, 16)
    m = RQVAE(16, [16], 4, 2, 64, 0.25)
    m.init_codebooks(x, 5, torch.Generator().manual_seed(0))
    # kill the codebook: every code of level 0 collapses onto a single point
    m.quantizer.codebooks.data[0] = m.quantizer.codebooks.data[0][:1].repeat(64, 1)
    used_before = len(m.encode(x)[:, 0].unique())
    n = m.reset_dead_codes(x, torch.Generator().manual_seed(0))
    used_after = len(m.encode(x)[:, 0].unique())
    assert n >= 60 and used_before == 1 and used_after > 20


def test_collision_and_utilization_stats():
    codes = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [1, 1, 1], [1, 2, 3]])
    cs = collision_stats(codes)
    assert cs == {
        "n_items": 5,
        "n_unique": 3,
        "collision_rate": 2 / 5,
        "n_groups": 1,
        "n_items_in_groups": 3,
        "max_group": 3,
    }
    util = utilization(np.array([[0, 0], [1, 0], [2, 0], [3, 1]]), [4, 2])
    assert util["used_fraction"] == [1.0, 1.0]
    assert abs(util["perplexity"][0] - 4.0) < 1e-9
    assert abs(util["perplexity"][1] - np.exp(-(0.75 * np.log(0.75) + 0.25 * np.log(0.25)))) < 1e-9


def test_kmeans_single_point_is_finite():
    c = kmeans(torch.ones(1, 1), 4, 5, torch.Generator().manual_seed(0))
    assert c.shape == (4, 1) and torch.isfinite(c).all()


def test_quantizer_gradients_are_exact():
    """Commitment grad reaches z, codebook grad reaches only the codebooks (analytic values)."""
    torch.manual_seed(0)
    q = ResidualQuantizer(4, 2, 8)
    z = torch.randn(5, 4, requires_grad=True)
    out = q(z)
    out["commit_loss"].backward()
    c = out["codes"]
    e0, e1 = q.codebooks[0][c[:, 0]], q.codebooks[1][c[:, 1]]
    expected = (2 * (z - e0) / 20 + 2 * (z - e0 - e1) / 20) / 2  # mean over 5*4 elems, 2 levels
    torch.testing.assert_close(z.grad, expected.detach(), atol=1e-6, rtol=0)
    assert q.codebooks.grad is None  # the commitment term never moves the codebooks

    z.grad = None
    out = q(z)
    out["codebook_loss"].backward()
    assert z.grad is None  # the codebook term never moves the encoder output
    g0 = q.codebooks.grad[0]
    assert g0.abs().sum() > 0
    # only the used rows of each codebook receive gradient
    used = set(c[:, 0].tolist())
    assert {i for i in range(8) if g0[i].abs().sum() > 0} == used
    # the decoder-side (straight-through) path sends nothing to the codebooks
    q.zero_grad()
    z2 = torch.randn(5, 4, requires_grad=True)
    q(z2)["z_q"].sum().backward()
    assert q.codebooks.grad is None or q.codebooks.grad.abs().sum() == 0
    torch.testing.assert_close(z2.grad, torch.ones(5, 4))  # identity straight-through


def test_codebooks_move_during_training(synthetic_data_dir):
    torch.manual_seed(0)
    x = _x(synthetic_data_dir)
    m = _model()
    m.init_codebooks(x, 5, torch.Generator().manual_seed(0))
    before = m.quantizer.codebooks.detach().clone()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    for _ in range(5):
        opt.zero_grad()
        m(x)["loss"].backward()
        opt.step()
    assert (m.quantizer.codebooks.detach() - before).abs().max() > 1e-3


def test_selection_key_prefers_fidelity_under_the_collision_limit():
    from genrec.sid.train import selection_key

    early = {"collision_rate": 0.053, "recon_mse": 0.59}
    late = {"collision_rate": 0.061, "recon_mse": 0.50}
    bad = {"collision_rate": 0.30, "recon_mse": 0.10}
    worse = {"collision_rate": 0.40, "recon_mse": 0.05}
    # both acceptable -> lower reconstruction error wins, although its collision rate is higher
    assert selection_key(late, 0.10) < selection_key(early, 0.10)
    # above the limit ranks behind every acceptable evaluation, however good its reconstruction
    assert selection_key(early, 0.10) < selection_key(bad, 0.10)
    # two unacceptable evaluations are ordered by collision rate
    assert selection_key(bad, 0.10) < selection_key(worse, 0.10)
    # a limit of 0 reproduces "lowest collision rate first"
    assert selection_key(early, 0.0) < selection_key(late, 0.0)
