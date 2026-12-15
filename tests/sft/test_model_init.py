import copy

import pytest
import torch
from omegaconf import OmegaConf

from genrec.sft.dataset import N_TARGET
from genrec.sft.loading import load_model_and_tokenizer, save_model_and_tokenizer
from genrec.sft.model_init import (
    configure_trainable,
    finalize_stage,
    init_model_and_tokenizer,
    init_sid_embeddings,
    sid_row_mask,
)
from genrec.sid.vocab import NUM_SID_TOKENS


def _batch(vocab: int, start: int, n: int = 6, length: int = 24, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, start, (n, length), generator=g)
    ids[:, -N_TARGET:-1] = start + torch.randint(0, NUM_SID_TOKENS, (n, 4), generator=g)
    mask = torch.ones_like(ids)
    return {
        "input_ids": ids,
        "attention_mask": mask,
        "targets": ids[:, -N_TARGET:].clone(),
        "position_ids": (mask.cumsum(-1) - 1).clamp(min=0),
    }


def _train(model, groups, batch, steps: int = 6) -> None:
    from genrec.sft.train import target_loss

    opt = torch.optim.AdamW(groups)
    model.train()
    for _ in range(steps):
        loss = target_loss(model, batch)
        loss.backward()
        opt.step()
        opt.zero_grad()


@pytest.fixture()
def tiny(tiny_lm):
    tokenizer, model, start = tiny_lm
    return tokenizer, copy.deepcopy(model), start


def test_sid_row_mask():
    m = sid_row_mask(1000, 100)
    assert m.shape == (1000, 1) and int(m.sum()) == NUM_SID_TOKENS
    assert m[100:870].all() and not m[:100].any() and not m[870:].any()
    with pytest.raises(ValueError):
        sid_row_mask(500, 100)


def test_sid_embeddings_mode_updates_only_sid_rows(tiny):
    _, model, start = tiny
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model, groups, handles = configure_trainable(
        model, "sid_embeddings", start, {"lr": 1e-2, "weight_decay": 0.1}
    )
    assert groups[0]["weight_decay"] == 0.0  # forced, whatever the stage asks for
    _train(model, groups, _batch(model.config.vocab_size, start))
    for h in handles:
        h.remove()
    after = model.state_dict()
    emb_key = "model.embed_tokens.weight"
    sid = slice(start, start + NUM_SID_TOKENS)
    assert not torch.equal(after[emb_key][sid], before[emb_key][sid])
    assert torch.equal(after[emb_key][:start], before[emb_key][:start])
    assert torch.equal(
        after[emb_key][start + NUM_SID_TOKENS :], before[emb_key][start + NUM_SID_TOKENS :]
    )
    for k in before:
        if k != emb_key and k != "lm_head.weight":
            assert torch.equal(after[k], before[k]), k
    assert torch.equal(after["lm_head.weight"], after[emb_key])  # still tied


def test_all_mode_changes_backbone_and_groups(tiny):
    _, model, start = tiny
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model, groups, handles = configure_trainable(
        model, "all", start, {"lr": 1e-2, "weight_decay": 0.01, "embedding_lr": 5e-3}
    )
    assert handles == []
    by_lr = {g["lr"]: g for g in groups}
    assert by_lr[5e-3]["weight_decay"] == 0.0 and len(by_lr[5e-3]["params"]) == 1  # tied embedding
    n_params = sum(len(g["params"]) for g in groups)
    assert n_params == len(list(model.parameters()))
    _train(model, groups, _batch(model.config.vocab_size, start))
    after = model.state_dict()
    assert not torch.equal(
        after["model.layers.0.self_attn.q_proj.weight"],
        before["model.layers.0.self_attn.q_proj.weight"],
    )
    assert not torch.equal(
        after["model.embed_tokens.weight"][:start], before["model.embed_tokens.weight"][:start]
    )


def test_lora_mode_freezes_base_and_merges_to_plain_model(tiny, tmp_path):
    tokenizer, model, start = tiny
    stage = {
        "lr": 1e-2,
        "weight_decay": 0.0,
        "lora": {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"]},
    }
    q_before = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    emb_before = model.get_input_embeddings().weight.detach().clone()
    peft_model, groups, _ = configure_trainable(model, "lora", start, stage)
    base_q = peft_model.base_model.model.model.layers[0].self_attn.q_proj.base_layer.weight
    assert not base_q.requires_grad
    _train(peft_model, groups, _batch(model.config.vocab_size, start))
    assert torch.equal(base_q, q_before)  # base weights untouched during training
    merged = finalize_stage(peft_model, "lora")
    assert not any("lora" in k for k in merged.state_dict())
    assert not torch.equal(merged.model.layers[0].self_attn.q_proj.weight, q_before)  # merged delta
    assert torch.equal(merged.get_input_embeddings().weight, emb_before)  # embeddings frozen
    save_model_and_tokenizer(merged, tokenizer, tmp_path / "m")
    _, reloaded, _ = load_model_and_tokenizer(tmp_path / "m", torch.device("cpu"), dtype="fp32")
    assert torch.equal(
        reloaded.model.layers[0].self_attn.q_proj.weight,
        merged.model.layers[0].self_attn.q_proj.weight,
    )


def test_configure_rejects_unknown_mode(tiny):
    _, model, start = tiny
    with pytest.raises(ValueError):
        configure_trainable(model, "bogus", start, {"lr": 1.0})


def test_sid_init_methods(tiny):
    _, model, start = tiny
    w = model.get_input_embeddings().weight.detach()
    # simulate the real checkpoint: the SID block starts out as near-identical filler rows
    with torch.no_grad():
        w[start : start + NUM_SID_TOKENS] = 0.001
    filler = w[start : start + NUM_SID_TOKENS].clone()
    old = w[:start].clone()
    mu, sigma = old.mean(0), old.std(0)

    init_sid_embeddings(model, start, "keep")
    assert torch.equal(w[start : start + NUM_SID_TOKENS], filler)

    init_sid_embeddings(model, start, "gaussian", torch.Generator().manual_seed(0))
    sid = w[start : start + NUM_SID_TOKENS]
    assert torch.equal(w[:start], old)
    assert not torch.allclose(sid, filler)
    assert (sid.std(dim=0) / sigma).mean() == pytest.approx(1.0, abs=0.15)
    assert (sid.mean(dim=0) - mu).abs().mean() < 0.3 * sigma.mean()
    assert torch.equal(model.lm_head.weight, w)  # tied: one write covers the head

    init_sid_embeddings(model, start, "mean", torch.Generator().manual_seed(0))
    assert (w[start : start + NUM_SID_TOKENS].std(dim=0) / sigma).mean() < 0.05
    with pytest.raises(ValueError):
        init_sid_embeddings(model, start, "bogus")


def test_init_model_and_tokenizer_tiny():
    cfg = OmegaConf.create(
        {
            "seed": 1,
            "model": {"tiny": True, "sid_init": "gaussian", "gradient_checkpointing": False},
        }
    )
    tokenizer, model, start = init_model_and_tokenizer(cfg)
    assert start == len(tokenizer) - NUM_SID_TOKENS
    assert model.get_input_embeddings().weight.shape[0] >= start + NUM_SID_TOKENS
    tokenizer2, model2, _ = init_model_and_tokenizer(cfg)
    assert torch.equal(model.get_input_embeddings().weight, model2.get_input_embeddings().weight)


def test_gaussian_init_rewrites_every_one_of_the_770_rows(tiny):
    _, model, start = tiny
    w = model.get_input_embeddings().weight.detach()
    with torch.no_grad():
        w[start : start + NUM_SID_TOKENS] = 0.001
    init_sid_embeddings(model, start, "gaussian", torch.Generator().manual_seed(3))
    rows = w[start : start + NUM_SID_TOKENS]
    assert (rows - 0.001).abs().amax(dim=1).gt(1e-4).all()  # no row left at the filler value
    assert len(torch.unique(rows, dim=0)) == NUM_SID_TOKENS  # and no two rows identical


def _untie(model):
    model.config.tie_word_embeddings = False
    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
    return model


def test_sid_embeddings_mode_masks_untied_head_too(tiny):
    _, model, start = tiny
    model = _untie(model)
    emb, head = model.get_input_embeddings().weight, model.lm_head.weight
    assert emb is not head
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model, groups, handles = configure_trainable(
        model, "sid_embeddings", start, {"lr": 1e-2, "weight_decay": 0.1}
    )
    assert len(handles) == 2 and len(groups[0]["params"]) == 2
    _train(model, groups, _batch(model.config.vocab_size, start))
    after = model.state_dict()
    sid = slice(start, start + NUM_SID_TOKENS)
    for key in ("model.embed_tokens.weight", "lm_head.weight"):
        assert not torch.equal(after[key][sid], before[key][sid]), key
        assert torch.equal(after[key][:start], before[key][:start]), key
        tail = slice(start + NUM_SID_TOKENS, None)
        assert torch.equal(after[key][tail], before[key][tail]), key
    assert not torch.equal(after["lm_head.weight"], after["model.embed_tokens.weight"])


def test_init_covers_untied_head_as_well(tiny):
    _, model, start = tiny
    model = _untie(model)
    head_old = model.lm_head.weight.detach()[:start].clone()
    init_sid_embeddings(model, start, "gaussian", torch.Generator().manual_seed(0))
    assert torch.equal(model.lm_head.weight[:start], head_old)
    assert not torch.equal(
        model.lm_head.weight[start : start + NUM_SID_TOKENS],
        model.get_input_embeddings().weight[start : start + NUM_SID_TOKENS],
    )


def test_lora_trains_with_activation_checkpointing(tiny):
    """Frozen embeddings + checkpointing must still give the LoRA weights gradients."""
    from genrec.sft.model_init import apply_model_options
    from genrec.sft.train import target_loss

    _, model, start = tiny
    apply_model_options(model, OmegaConf.create({"model": {"gradient_checkpointing": True}}))
    stage = {
        "lr": 1e-2,
        "lora": {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj"]},
    }
    peft_model, groups, _ = configure_trainable(model, "lora", start, stage)
    peft_model.train()
    target_loss(peft_model, _batch(model.config.vocab_size, start)).backward()
    grads = [p.grad for g in groups for p in g["params"]]
    assert grads and all(g is not None for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
