import json
from pathlib import Path

import numpy as np
import pytest
import torch

from genrec.common.io import load_json
from genrec.sft.dataset import NextItemDataset, collate_train, load_sft_table
from genrec.sft.loading import load_model_and_tokenizer, load_run_meta
from genrec.sft.prompts import PromptBuilder
from genrec.sft.train import main as train_main
from genrec.sft.train import target_logits, target_loss, teacher_forcing_eval
from genrec.sid.vocab import sid_to_token_ids, sid_to_tokens

SMOKE_CONFIG = str(Path(__file__).resolve().parents[2] / "configs" / "sft_smoke.yaml")


def _log(run):
    return [json.loads(line) for line in (run / "train_log.jsonl").read_text().splitlines()]


def test_smoke_run_outputs(smoke_run):
    for name in (
        "stage_emb_warmup", "stage_full_sft", "last", "epoch_full_sft_1", "epoch_full_sft_2"
    ):
        assert (smoke_run / name / "model.safetensors").is_file(), name
        assert (smoke_run / name / "genrec_meta.json").is_file(), name
    metrics = load_json(smoke_run / "metrics.json")
    assert [s["stage"] for s in metrics["stages"]] == ["emb_warmup", "full_sft"]
    assert metrics["final_val_subset_eval"]["n"] == 64
    assert metrics["config"]["seed"] == 42
    # 256 samples / batch 16 = 16 steps per epoch; emb_warmup 1 epoch, full_sft 2 epochs
    assert [s["optimizer_steps"] for s in metrics["stages"]] == [16, 32]
    assert not list(smoke_run.glob("ckpt_*"))  # epoch checkpoints are removed with the stage


def test_training_loss_decreases_in_both_stages(smoke_run):
    rows = [r for r in _log(smoke_run) if "loss" in r]
    for stage in ("emb_warmup", "full_sft"):
        losses = [r["loss"] for r in rows if r["stage"] == stage]
        assert len(losses) >= 3
        assert losses[-1] < losses[0], (stage, losses)
    evals = [r for r in _log(smoke_run) if "eval" in r]
    assert any(r.get("final") for r in evals)


def test_last_reloads_and_keeps_sid_ids(smoke_run):
    tokenizer, model, start = load_model_and_tokenizer(smoke_run / "last", torch.device("cpu"))
    text = sid_to_tokens((3, 4, 5, 1))
    assert tokenizer(text, add_special_tokens=False)["input_ids"] == [
        start + 3,
        start + 256 + 4,
        start + 512 + 5,
        start + 768 + 1,
    ]
    meta = load_run_meta(smoke_run / "last")
    assert meta["stage"] == "full_sft" and meta["prompt_style"] == "plain"
    assert meta["max_history"] == 4 and meta["sid_init"] == "gaussian"
    assert model.get_input_embeddings().weight.shape[0] >= start + 770


def test_resume_skips_finished_stages(smoke_run, sft_data_dir):
    n_log = len(_log(smoke_run))
    stamp = (smoke_run / "stage_full_sft" / "model.safetensors").stat().st_mtime_ns
    train_main(["--config", SMOKE_CONFIG, f"data_dir={sft_data_dir}", f"output_dir={smoke_run}"])
    assert len(_log(smoke_run)) == n_log  # nothing was trained again
    assert (smoke_run / "stage_full_sft" / "model.safetensors").stat().st_mtime_ns == stamp
    assert (smoke_run / "last" / "model.safetensors").is_file()
    assert [s["stage"] for s in load_json(smoke_run / "metrics.json")["stages"]] == [
        "emb_warmup",
        "full_sft",
    ]


def test_help_exits_cleanly():
    with pytest.raises(SystemExit) as exc:
        train_main(["--help"])
    assert exc.value.code == 0


@pytest.fixture(scope="module")
def batch_and_model(tiny_lm, sft_data_dir):
    tokenizer, model, start = tiny_lm
    sid = np.load(sft_data_dir / "sid" / "sid.npy")
    builder = PromptBuilder(tokenizer, sid_to_token_ids(sid, start), max_history=4)
    ds = NextItemDataset(load_sft_table(sft_data_dir, "train"), builder)
    batch = collate_train([ds[i] for i in range(6)], pad_id=tokenizer.pad_token_id)
    return batch, model, start


def test_target_loss_equals_standard_shifted_cross_entropy(batch_and_model):
    batch, model, _ = batch_and_model
    model.eval()
    with torch.no_grad():
        ref = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            position_ids=batch["position_ids"],
            labels=batch["labels"],
        ).loss
        ours = target_loss(model, batch)
    assert torch.allclose(ours, ref, atol=1e-5), (ours, ref)


def test_left_padding_does_not_change_per_sample_logits(batch_and_model):
    batch, model, _ = batch_and_model
    model.eval()
    with torch.no_grad():
        padded = target_logits(model, batch)
        for row in range(batch["input_ids"].shape[0]):
            keep = batch["attention_mask"][row].bool()
            single = {k: v[row : row + 1][:, keep] for k, v in batch.items() if k != "targets"}
            single["targets"] = batch["targets"][row : row + 1]
            alone = target_logits(model, single)
            assert torch.allclose(padded[row : row + 1], alone, atol=1e-4)
    assert torch.isfinite(padded).all()


def test_teacher_forcing_eval_reports_all_levels(batch_and_model):
    batch, model, start = batch_and_model
    out = teacher_forcing_eval(model, [batch], start)
    assert out["n"] == 6
    for key in ("loss", "acc_a", "acc_b", "acc_c", "acc_d", "acc_all4"):
        assert 0.0 <= out[key] <= (20.0 if key == "loss" else 1.0)
    assert out["acc_all4"] <= min(out[f"acc_{c}"] for c in "abcd")


def _state(model_dir):
    _, model, _ = load_model_and_tokenizer(model_dir, torch.device("cpu"), dtype="fp32")
    return model.state_dict()


def test_trainer_warmup_stage_changes_only_the_sid_rows(smoke_run):
    """End to end through accelerate + AdamW: the warm-up checkpoint differs from the freshly
    initialised model on the 770 SID rows only; the full stage then moves the backbone."""
    from omegaconf import OmegaConf

    from genrec.sft.model_init import init_model_and_tokenizer
    from genrec.sid.vocab import NUM_SID_TOKENS

    _, init_model, start = init_model_and_tokenizer(OmegaConf.load(SMOKE_CONFIG))
    init = init_model.state_dict()
    warm = _state(smoke_run / "stage_emb_warmup")
    key = "model.embed_tokens.weight"
    sid = slice(start, start + NUM_SID_TOKENS)
    assert not torch.equal(warm[key][sid], init[key][sid])
    assert torch.equal(warm[key][:start], init[key][:start])
    assert torch.equal(warm[key][start + NUM_SID_TOKENS :], init[key][start + NUM_SID_TOKENS :])
    for k in init:
        if k not in (key, "lm_head.weight"):
            assert torch.equal(warm[k], init[k]), k
    full = _state(smoke_run / "stage_full_sft")
    assert not torch.equal(
        full["model.layers.0.self_attn.q_proj.weight"],
        warm["model.layers.0.self_attn.q_proj.weight"],
    )


def test_lr_schedule_length_under_gradient_accumulation(sft_data_dir, tmp_path):
    out = tmp_path / "accum"
    train_main(
        [
            "--config",
            SMOKE_CONFIG,
            f"data_dir={sft_data_dir}",
            f"output_dir={out}",
            "train.grad_accum_steps=2",
            "train.log_every=2",
            "train.eval_every=0",
            "data.max_train_samples=128",
        ]
    )
    rows = [r for r in _log(out) if "loss" in r and r["stage"] == "emb_warmup"]
    # 128 samples / batch 16 = 8 micro-batches -> 4 optimizer steps (warm-up ceil(0.1*4) = 1)
    assert [r["step"] for r in rows] == [2, 4]
    peak = 1.0e-2
    expected_step2 = peak * 0.5 * (1 + np.cos(np.pi * (2 - 1) / (4 - 1)))
    assert rows[0]["lr"] == pytest.approx(expected_step2)
    assert rows[1]["lr"] == pytest.approx(0.0, abs=1e-12)  # cosine reaches 0 exactly at the end
    assert load_json(out / "metrics.json")["stages"][0]["optimizer_steps"] == 4


def test_invalid_stage_config_fails_before_any_model_is_built(sft_data_dir, tmp_path):
    from omegaconf import OmegaConf

    def run(edit: dict) -> None:
        cfg = OmegaConf.load(SMOKE_CONFIG)
        if "model" in edit:
            cfg.merge_with(edit)
        else:
            cfg.stages[0].update(edit)
        path = tmp_path / "bad.yaml"
        OmegaConf.save(cfg, path)
        train_main(["--config", str(path), f"data_dir={sft_data_dir}", f"output_dir={tmp_path}/x"])

    with pytest.raises(ValueError, match="trainable"):
        run({"trainable": "bogus"})
    with pytest.raises(ValueError, match="sid_init"):
        run({"model": {"sid_init": "bogus"}})
    with pytest.raises(ValueError, match="lora"):
        run({"trainable": "lora"})
    with pytest.raises(ValueError, match="warmup_ratio"):
        run({"warmup_ratio": 1.0})
    assert not (tmp_path / "x" / "train_log.jsonl").exists()


def test_lora_stage_through_the_trainer_merges_and_reloads_without_peft(sft_data_dir, tmp_path):
    from omegaconf import OmegaConf

    from genrec.sft.model_init import init_model_and_tokenizer

    cfg = OmegaConf.load(SMOKE_CONFIG)
    cfg.stages = [
        {
            "name": "lora",
            "trainable": "lora",
            "epochs": 1,
            "lr": 1.0e-2,
            "weight_decay": 0.0,
            "warmup_ratio": 0.1,
            "lora": {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"]},
        }
    ]
    cfg.data.max_train_samples = 64
    path, out = tmp_path / "lora.yaml", tmp_path / "run"
    OmegaConf.save(cfg, path)
    train_main(["--config", str(path), f"data_dir={sft_data_dir}", f"output_dir={out}"])
    _, init_model, _ = init_model_and_tokenizer(cfg)
    init = init_model.state_dict()
    final = _state(out / "last")
    assert not any("lora" in k for k in final)
    assert set(final) <= set(init)  # a plain Qwen2 state dict (tied head may be absent)
    assert torch.equal(final["model.embed_tokens.weight"], init["model.embed_tokens.weight"])
    assert not torch.equal(
        final["model.layers.0.self_attn.q_proj.weight"],
        init["model.layers.0.self_attn.q_proj.weight"],
    )
    assert torch.equal(
        final["model.layers.0.self_attn.k_proj.weight"],
        init["model.layers.0.self_attn.k_proj.weight"],
    )  # k_proj was not a LoRA target
    assert load_run_meta(out / "last")["stage"] == "lora"
