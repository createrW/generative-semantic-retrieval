import shutil

import numpy as np
import pytest

from genrec.common.io import load_json
from genrec.fusion import evaluate, train
from genrec.fusion.model import VARIANTS

CFG = "configs/fusion.yaml"


def _copy(synthetic_data_dir, tmp_path):
    dst = tmp_path / "data"
    shutil.copytree(synthetic_data_dir, dst)
    return dst


def _args(dst, *extra):
    return ["--config", CFG, f"data_dir={dst}", "device=cpu", "model.out_dim=32",
            "model.proj_hidden=64", "model.gate_hidden=32", "train.epochs=6",
            "train.batch_size=256", "train.patience=6", "train.lr=3e-3", *extra]  # fmt: skip


def test_train_smoke_writes_contract_artifacts(synthetic_data_dir, tmp_path):
    dst = _copy(synthetic_data_dir, tmp_path)
    train.main(_args(dst))
    out = dst / "fusion"
    emb = np.load(out / "item_emb.npy")
    assert emb.dtype == np.float32 and emb.shape == (120, 32)
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-4)
    gate_mean = np.load(out / "gate_mean.npy")
    rel = np.load(out / "reliability.npy")
    mask = np.load(dst / "features" / "image_mask.npy")
    assert gate_mean.dtype == rel.dtype == np.float32 and gate_mean.shape == rel.shape == (120,)
    assert (gate_mean[~mask] == 0).all() and (gate_mean[mask] > 0).all()
    assert (rel >= 0).all() and (rel <= 1).all()
    m = load_json(out / "metrics.json")
    losses = [h["total"] for h in m["history"]]
    assert losses[-1] < losses[0]
    assert 0.0 <= m["val"]["HR@50"] <= 1.0 and 0.0 <= m["test"]["HR@50"] <= 1.0
    assert m["n_val"] == 200 and m["config"]["seed"] == 42
    assert {"mean", "std", "p10", "p50", "p90", "pearson_gate_reliability"} <= set(m["gate_stats"])
    assert {"rho_bar", "mean_auc_text", "mean_auc_image"} <= set(m["reliability_stats"])
    import torch

    ckpt = torch.load(out / "model.pt", map_location="cpu")
    assert set(ckpt) == {"state_dict", "config"}


def test_variant_writes_to_variants_dir_and_ablation(synthetic_data_dir, tmp_path):
    dst = _copy(synthetic_data_dir, tmp_path)
    train.main(_args(dst, "variant=mean", "train.epochs=2"))
    assert not (dst / "fusion" / "model.pt").exists()  # selected model untouched
    assert (dst / "fusion" / "variants" / "mean" / "item_emb.npy").is_file()
    train.main(_args(dst, "train.epochs=2"))
    evaluate.main(_args(dst, "eval.sweep=true"))
    ab = load_json(dst / "fusion" / "ablation.json")
    assert {"raw_text", "raw_image", "raw_mean", "gated", "mean"} <= set(ab["results"])
    assert ab["results"]["raw_text"]["val"]["HR@50"] > 0
    assert len(ab["sweep_raw_text_val"]) == 16
    assert ab["config"]["variant"] == "gated"


def test_validation_and_test_targets_never_influence_training(synthetic_data_dir, tmp_path):
    """Rewriting the last two items of every user (val target, test target) must leave the graph,
    the reliability and the trained embedding bit-identical (one epoch: no val-based selection)."""
    import pandas as pd

    outs = []
    for tag in ("a", "b"):
        dst = _copy(synthetic_data_dir, tmp_path / tag)
        if tag == "b":
            path = dst / "processed" / "sequences.parquet"
            df = pd.read_parquet(path)
            rng = np.random.default_rng(7)
            df["items"] = [
                np.concatenate([np.asarray(x)[:-2], rng.integers(0, 120, 2)]).astype(np.int32)
                for x in df["items"]
            ]
            df.to_parquet(path)
        train.main(_args(dst, "train.epochs=1"))
        outs.append(dst / "fusion")
    for name in ("reliability.npy", "item_emb.npy", "gate_mean.npy"):
        np.testing.assert_array_equal(np.load(outs[0] / name), np.load(outs[1] / name), name)
    ma, mb = load_json(outs[0] / "metrics.json"), load_json(outs[1] / "metrics.json")
    assert ma["n_pairs"] == mb["n_pairs"]
    assert ma["val"] != mb["val"]  # the evaluation targets really did change


@pytest.mark.parametrize("variant", VARIANTS)
def test_loss_gradients_finite_with_missing_images(variant):
    import torch
    from omegaconf import OmegaConf

    from genrec.fusion.losses import fusion_loss
    from genrec.fusion.model import GatedFusion

    torch.manual_seed(0)
    cfg = OmegaConf.load(CFG)
    cfg.variant = variant
    loss_cfg = train.effective_loss_cfg(cfg)
    model = GatedFusion(8, 8, 16, 16, 0.0, variant, 0.3)
    text = torch.nn.functional.normalize(torch.randn(10, 8), dim=1)
    image = torch.nn.functional.normalize(torch.randn(10, 8), dim=1)
    for mask in (torch.tensor([True] * 6 + [False] * 4), torch.zeros(10, dtype=torch.bool)):
        image_m = torch.where(mask[:, None], image, torch.zeros_like(image))
        out = model(text, image_m, mask)
        ids_i, ids_j = torch.arange(5), torch.arange(5, 10)
        rel = torch.where(mask, torch.full((10,), 0.4), torch.zeros(10))
        loss = fusion_loss(
            out.index(ids_i), out.index(ids_j), ids_i, ids_j, rel[ids_i], rel[ids_j],
            mask[ids_i], mask[ids_j], loss_cfg, log_q=torch.full((10,), -2.3),
        )  # fmt: skip
        model.zero_grad()
        loss["total"].backward()
        assert all(torch.isfinite(v) for v in loss.values())
        for p in model.parameters():
            assert p.grad is None or torch.isfinite(p.grad).all()


@pytest.mark.parametrize("variant", [v for v in VARIANTS if v not in ("gated", "mean")])
def test_every_variant_trains(synthetic_data_dir, tmp_path, variant):
    dst = _copy(synthetic_data_dir, tmp_path)
    train.main(_args(dst, f"variant={variant}", "train.epochs=1"))
    emb = np.load(dst / "fusion" / "variants" / variant / "item_emb.npy")
    assert np.isfinite(emb).all()


@pytest.mark.parametrize("mod", [train, evaluate])
def test_help(mod, capsys):
    with pytest.raises(SystemExit) as e:
        mod.main(["--help"])
    assert e.value.code == 0
    assert "--config" in capsys.readouterr().out
