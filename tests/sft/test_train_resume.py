"""Epoch checkpoints, resume, LR schedule offset and telemetry of the SFT trainer (tiny, CPU)."""

import json
import threading
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

import genrec.sft.train as train_mod
from genrec.common.io import load_json
from genrec.sft.loading import load_model_and_tokenizer
from genrec.sft.train import (
    ProgressWriter,
    _lr_lambda,
    find_checkpoint,
)
from genrec.sft.train import main as train_main

SMOKE_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "sft_smoke.yaml"


class Killed(RuntimeError):
    pass


def _config(tmp_path: Path, **edit) -> str:
    """Smoke config: 96 samples (6 steps per epoch), emb_warmup 1 epoch + full_sft 3 epochs."""
    cfg = OmegaConf.load(SMOKE_CONFIG)
    cfg.data.max_train_samples = 96
    cfg.train.log_every = 2
    cfg.train.eval_every = 4
    cfg.stages[1].epochs = edit.pop("epochs", 3)
    cfg.stages[1].lr = edit.pop("lr", 3.0e-3)
    cfg.train.update(edit)
    path = tmp_path / "resume.yaml"
    OmegaConf.save(cfg, path)
    return str(path)


def _run(cfg_path: str, data_dir: Path, out: Path) -> None:
    train_main(["--config", cfg_path, f"data_dir={data_dir}", f"output_dir={out}"])


def _kill_after(monkeypatch, stage: str, epoch: int) -> None:
    def hook(name: str, done: int) -> None:
        if (name, done) == (stage, epoch):
            raise Killed

    monkeypatch.setattr(train_mod, "_EPOCH_END_HOOK", hook)


def _log(run: Path) -> list[dict]:
    return [json.loads(x) for x in (run / "train_log.jsonl").read_text().splitlines()]


def _weights(model_dir: Path) -> dict:
    _, model, _ = load_model_and_tokenizer(model_dir, torch.device("cpu"), dtype="fp32")
    return model.state_dict()


@pytest.fixture(scope="module")
def reference(sft_data_dir, tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("resume_ref")
    out = tmp / "run"
    _run(_config(tmp), sft_data_dir, out)
    return out


def _assert_same_weights(a: Path, b: Path) -> None:
    wa, wb = _weights(a), _weights(b)
    assert wa.keys() == wb.keys()
    for k in wa:
        assert torch.allclose(wa[k], wb[k], atol=1e-6), k


def test_resume_with_optimizer_state_equals_uninterrupted_run(
    reference, sft_data_dir, tmp_path, monkeypatch
):
    cfg, out = _config(tmp_path), tmp_path / "run"
    _kill_after(monkeypatch, "full_sft", 1)
    with pytest.raises(Killed):
        _run(cfg, sft_data_dir, out)
    ckpt = out / "ckpt_full_sft"
    state = load_json(ckpt / "trainer_state.json")
    assert state["epochs_done"] == 1 and state["optimizer_steps"] == 6 and state["has_optimizer"]
    assert (ckpt / "optimizer.pt").is_file() and (ckpt / "genrec_meta.json").is_file()
    assert not (out / "stage_full_sft").exists()

    monkeypatch.setattr(train_mod, "_EPOCH_END_HOOK", None)
    _run(cfg, sft_data_dir, out)
    _assert_same_weights(out / "last", reference / "last")
    resumes = [r for r in _log(out) if r.get("event") == "resume"]
    assert resumes == [
        {"event": "resume", "stage": "full_sft", "epoch": 1, "step": 6, "optimizer_state": True}
    ]
    assert not list(out.glob("ckpt_*"))  # removed once the stage directory is complete
    metrics = load_json(out / "metrics.json")
    assert [s["optimizer_steps"] for s in metrics["stages"]] == [6, 18]
    ref_lr = {
        r["step"]: r["lr"] for r in _log(reference) if "loss" in r and r["stage"] == "full_sft"
    }
    for r in _log(out):
        if "loss" in r and r["stage"] == "full_sft" and r["step"] > 6:
            assert r["lr"] == ref_lr[r["step"]]  # same LR schedule after the resume


def test_resume_two_epochs_in_equals_uninterrupted_run(
    reference, sft_data_dir, tmp_path, monkeypatch
):
    cfg, out = _config(tmp_path), tmp_path / "run"
    _kill_after(monkeypatch, "full_sft", 2)
    with pytest.raises(Killed):
        _run(cfg, sft_data_dir, out)
    monkeypatch.setattr(train_mod, "_EPOCH_END_HOOK", None)
    _run(cfg, sft_data_dir, out)
    _assert_same_weights(out / "last", reference / "last")


def test_resume_without_optimizer_state_ramps_the_lr(
    reference, sft_data_dir, tmp_path, monkeypatch
):
    cfg, out = _config(tmp_path, log_every=1, resume_ramp_steps=4), tmp_path / "run"
    _kill_after(monkeypatch, "full_sft", 1)
    with pytest.raises(Killed):
        _run(cfg, sft_data_dir, out)
    (out / "ckpt_full_sft" / "optimizer.pt").unlink()
    monkeypatch.setattr(train_mod, "_EPOCH_END_HOOK", None)
    _run(cfg, sft_data_dir, out)
    resume = [r for r in _log(out) if r.get("event") == "resume"]
    assert len(resume) == 1 and resume[0]["optimizer_state"] is False
    rows = {r["step"]: r["lr"] for r in _log(out) if "loss" in r and r["stage"] == "full_sft"}
    full = _lr_lambda(18, 2)  # warm-up ceil(0.1 * 18) = 2
    peak = 3.0e-3
    for i, factor in ((1, 2 / 4), (2, 3 / 4), (3, 1.0), (4, 1.0)):
        assert rows[6 + i] == pytest.approx(peak * full(6 + i) * factor)
    assert (out / "last" / "model.safetensors").is_file()
    assert not list(out.glob("ckpt_*"))


def test_resume_rejects_a_checkpoint_of_a_different_schedule(
    sft_data_dir, tmp_path, monkeypatch
):
    out = tmp_path / "run"
    _kill_after(monkeypatch, "full_sft", 1)
    with pytest.raises(Killed):
        _run(_config(tmp_path), sft_data_dir, out)
    monkeypatch.setattr(train_mod, "_EPOCH_END_HOOK", None)
    for edit, field in (({"epochs": 4}, "epochs_total"), ({"lr": 1.0e-3}, "lr")):
        with pytest.raises(ValueError, match=field) as exc:
            _run(_config(tmp_path, **edit), sft_data_dir, out)
        assert "delete" in str(exc.value) and "ckpt_full_sft" in str(exc.value)
    assert (out / "ckpt_full_sft" / "trainer_state.json").is_file()  # nothing was destroyed


def test_half_written_checkpoint_is_ignored_and_finished_ones_promoted(tmp_path):
    (tmp_path / "ckpt_a.tmp").mkdir()
    (tmp_path / "ckpt_a.tmp" / "model.safetensors").write_bytes(b"x")
    assert find_checkpoint(tmp_path, "a", repair=False) is None
    assert (tmp_path / "ckpt_a.tmp").exists()
    assert find_checkpoint(tmp_path, "a") is None
    assert not (tmp_path / "ckpt_a.tmp").exists()  # leftover deleted

    (tmp_path / "ckpt_b.tmp").mkdir()  # crash between "remove final" and "rename"
    (tmp_path / "ckpt_b.tmp" / "trainer_state.json").write_text("{}")
    assert find_checkpoint(tmp_path, "b") == tmp_path / "ckpt_b"
    assert (tmp_path / "ckpt_b" / "trainer_state.json").is_file()
    assert not (tmp_path / "ckpt_b.tmp").exists()

    (tmp_path / "ckpt_c").mkdir()
    (tmp_path / "ckpt_c" / "trainer_state.json").write_text("{}")
    (tmp_path / "ckpt_c.tmp").mkdir()  # an interrupted newer write next to a valid checkpoint
    assert find_checkpoint(tmp_path, "c") == tmp_path / "ckpt_c"
    assert (tmp_path / "ckpt_c" / "trainer_state.json").read_text() == "{}"

    # crash inside rmtree(final): the old directory is half deleted but may still hold its state
    # file; the finished .tmp is the newest complete write and must win
    (tmp_path / "ckpt_d").mkdir()
    (tmp_path / "ckpt_d" / "trainer_state.json").write_text('{"old": 1}')  # weights already gone
    (tmp_path / "ckpt_d.tmp").mkdir()
    (tmp_path / "ckpt_d.tmp" / "trainer_state.json").write_text('{"new": 1}')
    (tmp_path / "ckpt_d.tmp" / "model.safetensors").write_bytes(b"x")
    assert find_checkpoint(tmp_path, "d", repair=False) == tmp_path / "ckpt_d.tmp"
    assert find_checkpoint(tmp_path, "d") == tmp_path / "ckpt_d"
    assert load_json(tmp_path / "ckpt_d" / "trainer_state.json") == {"new": 1}
    assert (tmp_path / "ckpt_d" / "model.safetensors").is_file()
    assert not (tmp_path / "ckpt_d.tmp").exists()


def test_training_ignores_an_incomplete_tmp_checkpoint(
    reference, sft_data_dir, tmp_path, monkeypatch
):
    cfg, out = _config(tmp_path), tmp_path / "run"
    _kill_after(monkeypatch, "full_sft", 1)
    with pytest.raises(Killed):
        _run(cfg, sft_data_dir, out)
    (out / "ckpt_full_sft.tmp").mkdir()
    (out / "ckpt_full_sft.tmp" / "model.safetensors").write_bytes(b"garbage")
    monkeypatch.setattr(train_mod, "_EPOCH_END_HOOK", None)
    _run(cfg, sft_data_dir, out)
    _assert_same_weights(out / "last", reference / "last")
    assert not list(out.glob("ckpt_*"))


def test_training_resumes_from_a_promoted_tmp_checkpoint(
    reference, sft_data_dir, tmp_path, monkeypatch
):
    """Crash between `rmtree(final)` and the rename: only `ckpt_<stage>.tmp` is left."""
    cfg, out = _config(tmp_path), tmp_path / "run"
    _kill_after(monkeypatch, "full_sft", 2)
    with pytest.raises(Killed):
        _run(cfg, sft_data_dir, out)
    (out / "ckpt_full_sft").rename(out / "ckpt_full_sft.tmp")
    monkeypatch.setattr(train_mod, "_EPOCH_END_HOOK", None)
    _run(cfg, sft_data_dir, out)
    assert [r["epoch"] for r in _log(out) if r.get("event") == "resume"] == [2]
    _assert_same_weights(out / "last", reference / "last")
    assert not list(out.glob("ckpt_*"))


def test_single_epoch_and_lora_stages_never_write_a_checkpoint(sft_data_dir, tmp_path, monkeypatch):
    calls: list[tuple[str, int]] = []
    seen: list[list[str]] = []

    def hook(name: str, done: int) -> None:
        calls.append((name, done))
        seen.append(sorted(p.name for p in (tmp_path / "run").glob("ckpt_*")))

    monkeypatch.setattr(train_mod, "_EPOCH_END_HOOK", hook)
    _run(_config(tmp_path), sft_data_dir, tmp_path / "run")
    # emb_warmup has one epoch: no checkpoint; full_sft (3 epochs): after epochs 1 and 2 only
    assert calls == [("full_sft", 1), ("full_sft", 2)]
    assert seen == [["ckpt_full_sft"], ["ckpt_full_sft"]]

    calls.clear()
    cfg = OmegaConf.load(_config(tmp_path))
    cfg.stages = [
        {
            "name": "lora",
            "trainable": "lora",
            "epochs": 2,
            "lr": 1.0e-2,
            "weight_decay": 0.0,
            "warmup_ratio": 0.1,
            "lora": {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"]},
        }
    ]
    path, out = tmp_path / "lora.yaml", tmp_path / "lora_run"
    OmegaConf.save(cfg, path)
    assert cfg.train.checkpoint_every_epoch is True
    _run(str(path), sft_data_dir, out)
    assert calls == [] and not list(out.glob("ckpt_*"))
    assert (out / "last" / "model.safetensors").is_file()


def test_lr_lambda_without_offset_is_the_original_warmup_cosine_schedule():
    import math

    total, warm = 40, 4
    fn = _lr_lambda(total, warm)
    for i in range(total + 5):
        want = (
            (i + 1) / warm
            if i < warm
            else 0.5 * (1.0 + math.cos(math.pi * min(1.0, (i - warm) / (total - warm))))
        )
        assert fn(i) == want  # bit-identical to the pre-resume implementation


def test_lr_lambda_offset_is_the_tail_of_the_original_schedule():
    full = _lr_lambda(40, 4)
    tail = _lr_lambda(40, 4, offset=17)
    assert [tail(i) for i in range(23)] == [full(17 + i) for i in range(23)]
    assert _lr_lambda(40, 4, offset=0, ramp=None)(3) == full(3)
    ramped = _lr_lambda(40, 4, offset=17, ramp=5)
    assert ramped(0) == pytest.approx(full(17) / 5) and ramped(9) == full(26)


def test_telemetry_progress_file_and_log_fields(reference):
    progress = load_json(reference / "progress.json")
    assert set(progress) == set(ProgressWriter.FIELDS)
    assert progress["state"] == "done" and progress["stage"] == "full_sft"
    assert progress["stage_index"] == 1 and progress["n_stages"] == 2
    assert progress["step"] == 18 and progress["total_steps"] == 18
    assert progress["epoch"] == 3 and progress["epochs"] == 3 and progress["num_processes"] == 1
    assert progress["samples_per_s"] > 0 and progress["tokens_per_s"] > 0
    assert 0.0 <= progress["pad_fraction"] < 0.5 and progress["max_mem_gb"] is None
    assert progress["updated_at"] > 0
    assert not (reference / "progress.json.tmp").exists()
    rows = [r for r in _log(reference) if "loss" in r]
    assert rows
    for r in rows:
        for key in ("elapsed_s", "total_steps", "samples_per_s", "tokens_per_s", "pad_fraction"):
            assert key in r, key
        assert r["samples_per_s"] > 0 and 0.0 <= r["pad_fraction"] < 1.0
    full = [r for r in rows if r["stage"] == "full_sft"]
    assert full[-1]["total_steps"] == 18
    assert [r["elapsed_s"] for r in full] == sorted(r["elapsed_s"] for r in full)


def test_progress_json_is_valid_at_every_observed_moment(tmp_path):
    writer = ProgressWriter(tmp_path / "progress.json", "r", 2)
    writer.update(state="training")
    stop, bad = threading.Event(), []

    def reader():
        while not stop.is_set():
            try:
                json.loads((tmp_path / "progress.json").read_text())
            except (json.JSONDecodeError, FileNotFoundError) as e:
                bad.append(e)

    t = threading.Thread(target=reader)
    t.start()
    for i in range(300):
        writer.update(step=i, loss=1.0 / (i + 1))
    stop.set()
    t.join()
    assert not bad


# --------------------------------------------------------------- mixed precision in every stage
@pytest.fixture
def fresh_accelerate_state():
    """accelerate keeps one process-wide state and refuses a second Accelerator with another
    mixed-precision mode; these tests need bf16 while the rest of the suite uses "no"."""
    from accelerate.state import AcceleratorState

    AcceleratorState._reset_state(reset_partial_state=True)
    yield
    AcceleratorState._reset_state(reset_partial_state=True)


def _autocast_dtypes_per_stage(tmp_path, sft_data_dir, monkeypatch, *, reset: bool) -> dict:
    """Run warm-up + full SFT with bf16 autocast on CPU; record the dtype a Linear layer computes in
    during training, per stage (bfloat16 = autocast active, float32 = not)."""
    seen: dict[str, set] = {}
    current = {"stage": None}
    real_init = train_mod.init_model_and_tokenizer
    real_configure = train_mod.configure_trainable

    def init(cfg):
        tokenizer, model, start = real_init(cfg)
        layer = next(m for m in model.modules() if isinstance(m, torch.nn.Linear))

        def hook(_mod, _inp, out):
            if model.training:
                seen.setdefault(current["stage"], set()).add(str(out.dtype))

        layer.register_forward_hook(hook)
        return tokenizer, model, start

    def configure(model, mode, start, stage_cfg):
        current["stage"] = str(stage_cfg["name"])
        return real_configure(model, mode, start, stage_cfg)

    monkeypatch.setattr(train_mod, "init_model_and_tokenizer", init)
    monkeypatch.setattr(train_mod, "configure_trainable", configure)
    if not reset:
        monkeypatch.setattr(train_mod, "reset_accelerate_wrapping", lambda model: None)
    out = tmp_path / ("run_reset" if reset else "run_noreset")
    config = _config(tmp_path, epochs=1, mixed_precision="bf16", checkpoint_every_epoch=False)
    train_main(["--config", config, f"data_dir={sft_data_dir}", f"output_dir={out}"])
    return seen


def test_mixed_precision_is_active_in_every_stage(
    tmp_path, sft_data_dir, monkeypatch, fresh_accelerate_state
):
    """Regression (2026-11-26, A100): the second stage of a run silently trained in fp32, 4x slower.

    accelerate does not re-wrap a model it has already prepared, and unwrap_model keeps the mark.
    """
    seen = _autocast_dtypes_per_stage(tmp_path, sft_data_dir, monkeypatch, reset=True)
    assert seen == {"emb_warmup": {"torch.bfloat16"}, "full_sft": {"torch.bfloat16"}}, seen


def test_without_the_reset_the_second_stage_loses_autocast(
    tmp_path, sft_data_dir, monkeypatch, fresh_accelerate_state
):
    """The test above must be able to fail: without the reset the bug is reproduced."""
    seen = _autocast_dtypes_per_stage(tmp_path, sft_data_dir, monkeypatch, reset=False)
    assert seen["emb_warmup"] == {"torch.bfloat16"} and seen["full_sft"] == {"torch.float32"}, seen


def test_reset_accelerate_wrapping_restores_the_class_forward(fresh_accelerate_state):
    from accelerate import Accelerator

    from genrec.testing import build_tiny_lm

    _tok, model, _start = build_tiny_lm()  # private model: the session fixture stays untouched
    acc = Accelerator(mixed_precision="bf16", cpu=True)
    class_forward = type(model).forward
    prepared = acc.prepare(model)
    assert getattr(prepared, "_is_accelerate_prepared", False) and "forward" in prepared.__dict__
    plain = acc.unwrap_model(prepared, keep_fp32_wrapper=False)
    assert plain._is_accelerate_prepared  # accelerate keeps the mark: the reason for the helper
    train_mod.reset_accelerate_wrapping(plain)
    assert not plain._is_accelerate_prepared and "forward" not in plain.__dict__
    assert plain.forward.__func__ is class_forward
    acc.free_memory()
