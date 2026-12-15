from pathlib import Path

import pytest
from omegaconf import OmegaConf

from genrec.sft.train import _validate_cfg

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
NAMES = ["sft_warmup_full", "sft_ablation_no_warmup", "sft_baseline_lora", "sft_smoke"]


def _load(name: str):
    return OmegaConf.load(CONFIGS / f"{name}.yaml")


@pytest.mark.parametrize("name", NAMES)
def test_every_recipe_validates_and_resolves(name):
    cfg = _load(name)
    _validate_cfg(cfg)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert resolved["diagnose"]["model_dir"] == f"{cfg.output_dir}/last"
    assert cfg.data.prompt_style in ("plain", "chatml")
    assert {"seed", "data_dir", "output_dir"} <= set(cfg)


def test_recipes_encode_the_documented_designs():
    full, ablation, lora = (_load(n) for n in NAMES[:3])
    assert [s.trainable for s in full.stages] == ["sid_embeddings", "all"]
    assert full.stages[0].weight_decay == 0.0 and full.model.sid_init == "gaussian"
    assert [s.trainable for s in ablation.stages] == ["all"]
    assert ablation.stages[0] == full.stages[1]  # same full-SFT stage, minus the warm-up
    assert [s.trainable for s in lora.stages] == ["lora"] and lora.model.sid_init == "keep"
    assert len({full.output_dir, ablation.output_dir, lora.output_dir}) == 3
    for cfg in (full, ablation, lora):
        assert cfg.model.name == "Qwen/Qwen2.5-1.5B" and cfg.data.prompt_style == "plain"
        assert cfg.data.max_history == 20
    assert _load("sft_smoke").model.tiny is True


@pytest.mark.parametrize(
    "name",
    [
        "sft_warmup_full",
        "sft_ablation_no_warmup",
        "sft_naive_keep_init",
        "sft_baseline_lora",
        "sft_warmup_only",
        "sft_smoke",
    ],
)
def test_cloud_and_smoke_configs_enable_bucketing_and_epoch_checkpoints(name):
    train = _load(name).train
    assert train.length_bucketing is True and train.bucket_chunk_batches == 100
    assert train.checkpoint_every_epoch is True and train.checkpoint_optimizer is True
    assert train.resume_ramp_steps == 50


def test_scratch_config_keeps_the_old_behaviour():
    train = _load("sft_scratch_small").train
    assert not train.get("length_bucketing", False)
    assert not train.get("checkpoint_every_epoch", False)
