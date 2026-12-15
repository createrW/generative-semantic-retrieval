"""Per-epoch weights (`save_every_epoch`): LoRA snapshots, atomic epoch dirs, `last/` links."""

from __future__ import annotations

import copy
import os
import shutil
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

import genrec.sft.train as train_mod
from genrec.sft.loading import load_model_and_tokenizer
from genrec.sft.model_init import (
    MergedLoraView,
    configure_trainable,
    merged_lora_state_dict,
)
from genrec.sft.train import _validate_cfg
from genrec.sft.train import main as train_main

SMOKE_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "sft_smoke.yaml"
LORA_STAGE = {
    "name": "lora",
    "trainable": "lora",
    "epochs": 2,
    "lr": 1.0e-2,
    "weight_decay": 0.0,
    "warmup_ratio": 0.1,
    "lora": {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"]},
}


class Killed(RuntimeError):
    pass


def _weights(model_dir: Path) -> dict[str, torch.Tensor]:
    _, model, _ = load_model_and_tokenizer(model_dir, torch.device("cpu"), dtype="fp32")
    return model.state_dict()


def _same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _lora_config(tmp_path: Path, *, save_every_epoch: bool, epochs: int = 2, name="lora.yaml"):
    cfg = OmegaConf.load(SMOKE_CONFIG)
    stage = {**LORA_STAGE, "epochs": epochs, "save_every_epoch": save_every_epoch}
    cfg.stages = [stage]
    cfg.data.max_train_samples = 64
    cfg.train.eval_every = 0
    path = tmp_path / name
    OmegaConf.save(cfg, path)
    return str(path)


def _full_config(tmp_path: Path, *, epochs: int = 3, **train) -> str:
    """Smoke config: 96 samples (6 steps per epoch), emb_warmup 1 epoch + full_sft `epochs`."""
    cfg = OmegaConf.load(SMOKE_CONFIG)
    cfg.data.max_train_samples = 96
    cfg.train.log_every = 2
    cfg.train.eval_every = 0
    cfg.stages[1].epochs = epochs
    cfg.train.update(train)
    path = tmp_path / "full.yaml"
    OmegaConf.save(cfg, path)
    return str(path)


def _run(cfg: str, data_dir: Path, out: Path) -> None:
    train_main(["--config", cfg, f"data_dir={data_dir}", f"output_dir={out}"])


# ------------------------------------------------------------------------------ LoRA snapshots
def test_lora_stage_may_keep_every_epoch_but_still_needs_a_lora_block():
    cfg = OmegaConf.load(SMOKE_CONFIG)
    cfg.stages = [{**LORA_STAGE, "save_every_epoch": True}]
    _validate_cfg(cfg)
    cfg.stages = [{k: v for k, v in LORA_STAGE.items() if k != "lora"}]
    with pytest.raises(ValueError, match="lora"):
        _validate_cfg(cfg)


def test_lora_epoch_snapshots_load_as_plain_models_and_leave_training_untouched(
    sft_data_dir, tmp_path
):
    kept, plain = tmp_path / "kept", tmp_path / "plain"
    _run(_lora_config(tmp_path, save_every_epoch=True), sft_data_dir, kept)
    _run(_lora_config(tmp_path, save_every_epoch=False, name="plain.yaml"), sft_data_dir, plain)

    assert not (plain / "epoch_lora_1").exists()
    w1 = _weights(kept / "epoch_lora_1")
    assert not any("lora" in k or "base_layer" in k for k in w1)  # a plain Qwen2 state dict
    assert "model.layers.0.self_attn.q_proj.weight" in w1
    assert "model.layers.0.self_attn.q_proj.bias" in w1
    # the last epoch IS the stage directory (hard links, no second copy) and `last/`
    final = _weights(kept / "stage_lora")
    assert _same(_weights(kept / "epoch_lora_2"), final) and _same(_weights(kept / "last"), final)
    assert os.path.samefile(
        kept / "epoch_lora_2" / "model.safetensors", kept / "stage_lora" / "model.safetensors"
    )
    assert not _same(
        w1, final
    )  # epoch 1 differs from epoch 2: the snapshot is a real mid-run state
    # the snapshots must not disturb training: bit-identical final weights without the option
    assert _same(final, _weights(plain / "stage_lora")), "save_every_epoch changed the training run"
    assert _same(final, _weights(plain / "last"))


def _lora_model(tiny_lm):
    _tok, base, start = tiny_lm
    model = copy.deepcopy(base)
    stage = OmegaConf.create(LORA_STAGE)
    peft_model, _groups, _handles = configure_trainable(model, "lora", start, stage)
    gen = torch.Generator().manual_seed(0)
    for name, p in peft_model.named_parameters():
        if "lora_" in name:  # a freshly initialised adapter has B = 0: make the merge matter
            p.data = torch.randn(p.shape, generator=gen) * 0.05
    return peft_model


def test_merged_state_dict_equals_merge_and_unload_without_touching_the_live_model(tiny_lm):
    peft_model = _lora_model(tiny_lm)
    before = {k: v.clone() for k, v in peft_model.state_dict().items()}
    merged = merged_lora_state_dict(peft_model)
    # the live (adapted) model is bit-identical afterwards: no merge/unmerge round trip
    after = peft_model.state_dict()
    assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)

    reference = copy.deepcopy(peft_model).merge_and_unload().state_dict()
    assert set(merged) == set(reference)
    for key in reference:
        assert torch.equal(merged[key], reference[key]), key
    q = "model.layers.0.self_attn.q_proj.weight"
    assert not torch.equal(
        merged[q], before["base_model.model." + q.replace(".weight", ".base_layer.weight")]
    )
    assert not any("lora" in k or "base_layer" in k for k in merged)


def test_merged_view_saves_a_plain_model_directory(tiny_lm, tmp_path):
    from genrec.sft.loading import save_model_and_tokenizer

    tok = tiny_lm[0]
    peft_model = _lora_model(tiny_lm)
    save_model_and_tokenizer(
        MergedLoraView(peft_model), tok, tmp_path / "snap", meta={"stage": "x"}
    )
    saved = _weights(tmp_path / "snap")
    reference = copy.deepcopy(peft_model).merge_and_unload().state_dict()
    assert all(torch.equal(saved[k], reference[k]) for k in saved)
    assert set(saved) <= set(reference)  # a tied head may be absent from the file


def test_a_snapshot_leaves_no_adapter_state_behind_and_releases_its_tensors(tiny_lm, tmp_path):
    import gc
    import weakref

    from peft.tuners.lora import LoraLayer

    from genrec.sft.loading import save_model_and_tokenizer

    peft_model = _lora_model(tiny_lm)
    peft_model.train()
    flags = [(n, p.requires_grad) for n, p in peft_model.named_parameters()]
    key = "model.layers.0.self_attn.q_proj.weight"
    state = merged_lora_state_dict(peft_model)
    live = {id(p) for p in peft_model.parameters()}
    assert id(state[key]) not in live, "the merged weight must be a new tensor, not the live one"
    probe = weakref.ref(state[key])
    del state
    gc.collect()
    assert probe() is None, "the merged copy is still referenced after the snapshot"

    save_model_and_tokenizer(MergedLoraView(peft_model), tiny_lm[0], tmp_path / "snap", meta={})
    layers = [m for m in peft_model.modules() if isinstance(m, LoraLayer)]
    assert layers and not any(m.merged for m in layers), "adapters must stay unmerged"
    assert all(m.active_adapters == ["default"] for m in layers)
    assert peft_model.training, "the snapshot must not leave the model in eval mode"
    assert flags == [(n, p.requires_grad) for n, p in peft_model.named_parameters()]
    assert not any(p.grad is not None for p in peft_model.parameters())


# --------------------------------------------------------------------- atomic epoch directories
def test_a_killed_epoch_write_never_looks_complete_and_the_next_run_repairs_it(
    sft_data_dir, tmp_path, monkeypatch
):
    out = tmp_path / "run"
    real_save = train_mod.save_model_and_tokenizer

    def dying_save(model, tokenizer, out_dir, meta=None):
        real_save(model, tokenizer, out_dir, meta=meta)
        if Path(out_dir).name == "epoch_full_sft_1.tmp":
            (Path(out_dir) / "genrec_meta.json").unlink()  # the file written last is missing
            raise Killed

    monkeypatch.setattr(train_mod, "save_model_and_tokenizer", dying_save)
    cfg = _full_config(tmp_path)
    with pytest.raises(Killed):
        _run(cfg, sft_data_dir, out)
    assert not (out / "epoch_full_sft_1").exists(), "an incomplete epoch directory must not exist"
    assert (out / "epoch_full_sft_1.tmp" / "model.safetensors").is_file()

    monkeypatch.setattr(train_mod, "save_model_and_tokenizer", real_save)
    _run(cfg, sft_data_dir, out)
    for k in (1, 2, 3):
        assert (out / f"epoch_full_sft_{k}" / "genrec_meta.json").is_file(), k
    assert not list(out.glob("*.tmp")) and not list(out.glob("ckpt_*"))


def _kill_after(monkeypatch, stage: str, epoch: int) -> None:
    def hook(name: str, done: int) -> None:
        if (name, done) == (stage, epoch):
            raise Killed

    monkeypatch.setattr(train_mod, "_EPOCH_END_HOOK", hook)


def test_a_complete_epoch_directory_is_kept_when_training_resumes(
    sft_data_dir, tmp_path, monkeypatch
):
    """A kill between the epoch-2 directory and the epoch-2 checkpoint (the old, non-atomic order)
    leaves a complete `epoch_<stage>_2/`; the resumed run redoes epoch 2 but must keep that one."""
    out, cfg = tmp_path / "run", _full_config(tmp_path)
    _kill_after(monkeypatch, "full_sft", 1)
    with pytest.raises(Killed):
        _run(cfg, sft_data_dir, out)
    shutil.copytree(
        out / "epoch_full_sft_1", out / "epoch_full_sft_2"
    )  # fabricated complete epoch 2
    (out / "epoch_full_sft_2" / "marker.txt").write_text("written before the kill")
    inode = (out / "epoch_full_sft_2" / "model.safetensors").stat().st_ino
    monkeypatch.setattr(train_mod, "_EPOCH_END_HOOK", None)
    _run(cfg, sft_data_dir, out)
    kept = out / "epoch_full_sft_2"
    assert (kept / "marker.txt").read_text() == "written before the kill"
    assert (kept / "model.safetensors").stat().st_ino == inode
    assert (out / "epoch_full_sft_3" / "genrec_meta.json").is_file()


def test_an_incomplete_epoch_directory_from_an_older_run_is_replaced(
    sft_data_dir, tmp_path, monkeypatch
):
    out, cfg = tmp_path / "run", _full_config(tmp_path)
    _kill_after(monkeypatch, "full_sft", 1)
    with pytest.raises(Killed):
        _run(cfg, sft_data_dir, out)
    (out / "epoch_full_sft_2").mkdir()
    (out / "epoch_full_sft_2" / "model.safetensors").write_bytes(b"half written")
    monkeypatch.setattr(train_mod, "_EPOCH_END_HOOK", None)
    _run(cfg, sft_data_dir, out)
    assert (out / "epoch_full_sft_2" / "genrec_meta.json").is_file()
    assert _weights(out / "epoch_full_sft_2")  # loads: the half-written file is gone


# ---------------------------------------------------------------- last epoch and last/ as links
def test_last_and_the_final_epoch_share_the_weights_of_the_stage_directory(smoke_run):
    stage = smoke_run / "stage_full_sft" / "model.safetensors"
    for name in ("last", "epoch_full_sft_2"):  # smoke config: full_sft has 2 epochs
        assert os.path.samefile(smoke_run / name / "model.safetensors", stage), name
        assert (smoke_run / name / "genrec_meta.json").is_file()
    assert not os.path.samefile(smoke_run / "epoch_full_sft_1" / "model.safetensors", stage)
    assert not list(smoke_run.glob("*.tmp"))


def test_last_falls_back_to_a_copy_across_file_systems(sft_data_dir, tmp_path, monkeypatch):
    def no_link(*args, **kwargs):
        raise OSError("cross-device link")

    monkeypatch.setattr(train_mod.os, "link", no_link)
    out = tmp_path / "run"
    _run(_full_config(tmp_path, epochs=2), sft_data_dir, out)
    stage = _weights(out / "stage_full_sft")
    assert _same(_weights(out / "last"), stage)
    assert not os.path.samefile(
        out / "last" / "model.safetensors", out / "stage_full_sft" / "model.safetensors"
    )
    assert _same(_weights(out / "epoch_full_sft_2"), stage)
    assert not list(out.glob("*.tmp"))


def test_a_rerun_restores_a_missing_final_epoch_link(sft_data_dir, tmp_path):
    """Killed between `stage_<name>/` and `epoch_<name>_<E>/`: the stage counts as finished, so the
    link has to be repaired by the next invocation."""
    out = tmp_path / "run"
    cfg = _full_config(tmp_path, epochs=2)
    _run(cfg, sft_data_dir, out)
    shutil.rmtree(out / "epoch_full_sft_2")
    (out / "metrics.json").unlink()
    _run(cfg, sft_data_dir, out)
    assert os.path.samefile(
        out / "epoch_full_sft_2" / "model.safetensors", out / "stage_full_sft" / "model.safetensors"
    )
    assert (out / "metrics.json").is_file()


def test_an_old_full_copy_of_the_final_epoch_is_replaced_by_links(sft_data_dir, tmp_path):
    """Runs of the previous trainer wrote `epoch_<stage>_<E>/` as a second full copy."""
    out = tmp_path / "run"
    cfg = _full_config(tmp_path, epochs=2)
    _run(cfg, sft_data_dir, out)
    shutil.rmtree(out / "epoch_full_sft_2")
    shutil.copytree(out / "stage_full_sft", out / "epoch_full_sft_2")  # a copy, not links
    assert not os.path.samefile(
        out / "epoch_full_sft_2" / "model.safetensors", out / "stage_full_sft" / "model.safetensors"
    )
    _run(cfg, sft_data_dir, out)
    assert os.path.samefile(
        out / "epoch_full_sft_2" / "model.safetensors", out / "stage_full_sft" / "model.safetensors"
    )


def test_every_stage_that_asks_for_it_keeps_its_own_epochs(sft_data_dir, tmp_path):
    cfg = OmegaConf.load(_full_config(tmp_path, epochs=2))
    cfg.stages[0].epochs = 2
    cfg.stages[0].save_every_epoch = True
    path = tmp_path / "both.yaml"
    OmegaConf.save(cfg, path)
    out = tmp_path / "run"
    _run(str(path), sft_data_dir, out)
    for stage in ("emb_warmup", "full_sft"):
        first, final = out / f"epoch_{stage}_1", out / f"epoch_{stage}_2"
        assert (first / "genrec_meta.json").is_file() and not _same(
            _weights(first), _weights(final)
        ), stage
        assert os.path.samefile(
            final / "model.safetensors", out / f"stage_{stage}" / "model.safetensors"
        ), stage
    assert not (out / "epoch_emb_warmup_3").exists() and not list(out.glob("*.tmp"))


def test_a_stage_that_starts_from_scratch_discards_epoch_directories_of_a_dead_attempt(
    sft_data_dir, tmp_path
):
    """A LoRA stage has no epoch checkpoint: after a kill it trains again from epoch 0, and the
    epoch directories its dead attempt left must not be kept as epochs of the new run."""
    out = tmp_path / "run"
    stale = out / "epoch_lora_1"
    stale.mkdir(parents=True)
    (stale / "genrec_meta.json").write_text("{}")  # looks complete
    (stale / "marker.txt").write_text("from the dead attempt")
    (out / "epoch_lora_2.tmp").mkdir()
    _run(_lora_config(tmp_path, save_every_epoch=True), sft_data_dir, out)
    assert not (out / "epoch_lora_1" / "marker.txt").exists()
    assert (out / "epoch_lora_1" / "model.safetensors").is_file()  # written by this run
    assert os.path.samefile(
        out / "epoch_lora_2" / "model.safetensors", out / "stage_lora" / "model.safetensors"
    )
    assert not list(out.glob("*.tmp"))
