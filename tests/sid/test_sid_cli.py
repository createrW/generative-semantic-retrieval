import shutil
from pathlib import Path

import numpy as np
import pytest

from genrec.common.io import load_json
from genrec.sid import assign, train
from genrec.sid.vocab import validate_sid_table

CONFIG = str(Path(__file__).resolve().parents[2] / "configs" / "rqvae.yaml")
OVERRIDES = [
    "device=cpu",
    "train.epochs=30",
    "train.eval_every=10",
    "train.dead_code_reset_every=10",
    "train.batch_size=64",
    "train.warmup_epochs=5",
    "model.kmeans_iters=10",
]


@pytest.fixture(scope="module")
def sid_run(synthetic_data_dir, tmp_path_factory):
    """Run train + assign on a copy of the fixture with 6 items made exact duplicates."""
    data_dir = tmp_path_factory.mktemp("sid_cli")
    (data_dir / "fusion").mkdir()
    emb = np.load(synthetic_data_dir / "fusion" / "item_emb.npy")
    emb[1:6] = emb[0]  # identical vectors collide for certain
    np.save(data_dir / "fusion" / "item_emb.npy", emb)
    args = ["--config", CONFIG, f"data_dir={data_dir}", *OVERRIDES]
    train.main(args)
    assign.main(args)
    return data_dir


def test_help():
    for mod in (train, assign):
        with pytest.raises(SystemExit) as e:
            mod.main(["--help"])
        assert e.value.code == 0


def test_train_artifacts(sid_run):
    sid_dir = sid_run / "sid"
    with np.load(sid_dir / "norm_stats.npz") as f:
        assert f["mean"].shape == (256,) and f["mean"].dtype == np.float32
        assert f["rms"].shape == () and f["rms"].dtype == np.float32
    import torch

    ckpt = torch.load(sid_dir / "rqvae.pt", map_location="cpu", weights_only=True)
    assert set(ckpt) == {"state_dict", "config"} and ckpt["config"]["in_dim"] == 256
    metrics = load_json(sid_dir / "train_metrics.json")
    assert [h["epoch"] for h in metrics["history"]] == [10, 20, 30]
    assert metrics["config"]["train"]["epochs"] == 30


def test_assign_artifacts_follow_contract(sid_run):
    sid_dir = sid_run / "sid"
    raw = np.load(sid_dir / "codes_raw.npy")
    sid = np.load(sid_dir / "sid.npy")
    assert raw.dtype == np.int16 and raw.shape == (120, 3)
    assert sid.dtype == np.int16 and sid.shape == (120, 4)
    assert raw.min() >= 0 and raw.max() < 256
    validate_sid_table(sid)
    # raw codes of items outside any collision group are kept
    assert len(np.unique(raw, axis=0)) < 120  # the planted duplicates collide
    keep = np.array([(raw == r).all(1).sum() == 1 for r in raw])
    assert (sid[keep, :3] == raw[keep]).all() and (sid[keep, 3] == 0).all()
    assert (sid[:, :2] == raw[:, :2]).all()


def test_stats_json(sid_run):
    st = load_json(sid_run / "sid" / "stats.json")
    for key in (
        "n_items",
        "n_collision_groups_before",
        "n_items_in_collisions_before",
        "n_moved_sinkhorn",
        "n_force_moved",
        "n_disambig_1",
        "n_collisions_after",
        "mean_cost_before_moved",
        "mean_cost_after_moved",
        "raw",
        "utilization_raw",
        "utilization_final",
        "recon_mse",
        "config",
    ):
        assert key in st, key
    assert st["n_items"] == 120 and st["n_collisions_after"] == 0
    assert st["n_items_in_collisions_before"] >= 6
    assert st["n_moved_sinkhorn"] + st["n_force_moved"] + st["n_disambig_1"] >= 5
    assert st["raw"]["collision_rate"] > 0
    assert len(st["utilization_raw"]["perplexity"]) == 3
    assert len(st["utilization_final"]["used_fraction"]) == 4
    assert st["recon_mse"] > 0 and st["config"]["conflict"]["num_disambig"] == 2


def test_assign_fails_loudly_without_training(synthetic_data_dir, tmp_path):
    shutil.copytree(synthetic_data_dir / "fusion", tmp_path / "fusion")
    with pytest.raises(FileNotFoundError):
        assign.main(["--config", CONFIG, f"data_dir={tmp_path}", "device=cpu"])


def test_assign_rejects_num_disambig_above_contract(sid_run):
    with pytest.raises(ValueError, match="num_disambig"):
        assign.main(
            ["--config", CONFIG, f"data_dir={sid_run}", *OVERRIDES, "conflict.num_disambig=3"]
        )
