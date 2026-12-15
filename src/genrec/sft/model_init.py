"""Model / tokenizer initialisation and per-stage trainability for SID language models.

Stages (`mode`):
  sid_embeddings  everything frozen except the embedding matrix (and an untied output head);
                  a gradient hook zeroes every row except the 770 SID rows. Weight decay 0, so
                  rows with zero gradient receive exactly zero update.
  all             every parameter trainable, optional separate lr for embedding matrices.
  lora            PEFT LoRA adapters on the attention projections, embeddings frozen; the adapters
                  are merged into the base weights by `finalize_stage`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

from genrec.common.logging import get_logger
from genrec.sid.vocab import NUM_SID_TOKENS, register_sid_tokens

log = get_logger(__name__)

MODES = ("sid_embeddings", "all", "lora")
SID_INIT_METHODS = ("gaussian", "mean", "keep")


def embedding_weights(model) -> list[nn.Parameter]:
    """Input embedding weight, plus the output head weight when it is a separate parameter."""
    emb = model.get_input_embeddings().weight
    head = model.get_output_embeddings()
    weights = [emb]
    if head is not None and head.weight is not emb:
        weights.append(head.weight)
    return weights


@torch.no_grad()
def init_sid_embeddings(
    model, sid_token_start: int, method: str, generator: torch.Generator | None = None
) -> None:
    """Re-initialise the 770 SID rows [start, start + 770) of the embedding matrix (and head).

    gaussian: mu + sigma * eps, with per-dimension mu / sigma over the trained rows [0, start);
    mean:     mu + 0.01 * sigma * eps;
    keep:     leave the rows as loaded / resized.
    """
    if method not in SID_INIT_METHODS:
        raise ValueError(f"sid_init must be one of {SID_INIT_METHODS}, got {method!r}")
    if method == "keep":
        return
    end = sid_token_start + NUM_SID_TOKENS
    for weight in embedding_weights(model):
        if weight.shape[0] < end:
            raise ValueError(f"embedding matrix has {weight.shape[0]} rows, SID tokens need {end}")
        trained = weight[:sid_token_start].float()
        mu, sigma = trained.mean(dim=0), trained.std(dim=0)
        eps = torch.randn(
            (NUM_SID_TOKENS, weight.shape[1]), generator=generator, dtype=torch.float32
        ).to(weight.device)
        scale = sigma if method == "gaussian" else 0.01 * sigma
        weight[sid_token_start:end] = (mu + scale * eps).to(weight.dtype)
    log.info("re-initialised %d SID rows with method %s", NUM_SID_TOKENS, method)


def init_model_and_tokenizer(cfg) -> tuple[Any, Any, int]:
    """Tokenizer + causal LM with the 770 SID tokens registered and their rows initialised.

    cfg.model: name, tiny, sid_init, gradient_checkpointing. Weights are fp32 master weights.
    Returns (tokenizer, model, sid_token_start).
    """
    if cfg.model.tiny:
        from genrec.testing import build_tiny_lm

        arch = dict(cfg.model.get("tiny_arch") or {})  # e.g. a small from-scratch decoder
        tokenizer, model, start = build_tiny_lm(seed=int(cfg.seed), **arch)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
        start = register_sid_tokens(tokenizer)
        model = AutoModelForCausalLM.from_pretrained(cfg.model.name, dtype=torch.float32)
        if model.get_input_embeddings().weight.shape[0] < len(tokenizer):
            model.resize_token_embeddings(len(tokenizer))
    if tokenizer.pad_token_id is None:
        raise ValueError("tokenizer has no pad token; SFT batches need one")
    generator = torch.Generator().manual_seed(int(cfg.seed))
    init_sid_embeddings(model, start, str(cfg.model.sid_init), generator)
    apply_model_options(model, cfg)
    return tokenizer, model, start


def apply_model_options(model, cfg) -> None:
    """Options that are not stored in the checkpoint (gradient checkpointing)."""
    if cfg.model.get("gradient_checkpointing", False):
        model.activation_checkpointing_enable()  # non-reentrant by default (LoRA-safe)


def sid_row_mask(n_rows: int, sid_token_start: int, device=None) -> torch.Tensor:
    """[n_rows, 1] float32, 1 on the 770 SID rows and 0 elsewhere."""
    end = sid_token_start + NUM_SID_TOKENS
    if not 0 <= sid_token_start < end <= n_rows:
        raise ValueError(f"SID rows [{sid_token_start}, {end}) do not fit in {n_rows} rows")
    mask = torch.zeros((n_rows, 1), dtype=torch.float32, device=device)
    mask[sid_token_start:end] = 1.0
    return mask


def _install_row_hook(weight: nn.Parameter, mask: torch.Tensor) -> RemovableHandle:
    def hook(grad: torch.Tensor) -> torch.Tensor:
        return grad * mask.to(device=grad.device, dtype=grad.dtype)

    return weight.register_hook(hook)


def _stage_value(stage_cfg: Mapping | Any, key: str, default: Any = None) -> Any:
    value = stage_cfg.get(key, default)
    return default if value is None else value


def configure_trainable(model, mode: str, sid_token_start: int, stage_cfg):
    """Set requires_grad, install gradient-mask hooks, wrap with PEFT for "lora".

    Returns (possibly wrapped model, optimizer parameter groups with lr / weight_decay,
    hook handles to remove after the stage).
    """
    if mode not in MODES:
        raise ValueError(f"trainable must be one of {MODES}, got {mode!r}")
    lr = float(stage_cfg["lr"])
    weight_decay = float(_stage_value(stage_cfg, "weight_decay", 0.0))
    for p in model.parameters():
        p.requires_grad_(False)
    handles: list[RemovableHandle] = []

    if mode == "sid_embeddings":
        weights = embedding_weights(model)
        for w in weights:
            w.requires_grad_(True)
            mask = sid_row_mask(w.shape[0], sid_token_start, device=w.device)
            handles.append(_install_row_hook(w, mask))
        groups = [{"params": weights, "lr": lr, "weight_decay": 0.0}]
        return model, groups, handles

    if mode == "all":
        for p in model.parameters():
            p.requires_grad_(True)
        emb_ids = {id(w) for w in embedding_weights(model)}
        emb_lr = float(_stage_value(stage_cfg, "embedding_lr", lr))
        decay, no_decay, emb = [], [], []
        for _, p in model.named_parameters():
            if id(p) in emb_ids:
                emb.append(p)
            elif p.ndim >= 2:
                decay.append(p)
            else:
                no_decay.append(p)  # biases and normalisation weights
        groups = [
            {"params": decay, "lr": lr, "weight_decay": weight_decay},
            {"params": no_decay, "lr": lr, "weight_decay": 0.0},
            {"params": emb, "lr": emb_lr, "weight_decay": 0.0},
        ]
        return model, [g for g in groups if g["params"]], handles

    from peft import LoraConfig, get_peft_model

    lora = stage_cfg["lora"]
    peft_cfg = LoraConfig(
        r=int(lora["r"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),
        target_modules=list(lora["target_modules"]),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("LoRA produced no trainable parameters; check target_modules")
    return model, [{"params": params, "lr": lr, "weight_decay": weight_decay}], handles


def finalize_stage(model, mode: str):
    """Merge LoRA adapters into the base weights and return the plain model; identity otherwise."""
    if mode == "lora":
        return model.merge_and_unload()
    return model


@torch.no_grad()
def merged_lora_state_dict(peft_model) -> dict[str, torch.Tensor]:
    """The state dict `merge_and_unload()` would return right now, without touching `peft_model`.

    `merge_adapter()` followed by `unmerge_adapter()` is not an exact round trip in floating point
    (W + d - d != W), so a mid-training snapshot made that way would perturb the frozen base weights
    and change every later step. Here the merged weight `W + delta` is computed out of place with
    the same `get_delta_weight` PEFT uses for the real merge (bit-identical to `merge_and_unload`);
    every other tensor is the live one (no copy, so tied weights stay tied). Keys are those of the
    plain model. Tensors stay on their device.
    """
    from peft.tuners.lora import LoraLayer

    base = peft_model.get_base_model()
    layers = {n: m for n, m in base.named_modules() if isinstance(m, LoraLayer)}
    prefixes = tuple(f"{n}." for n in layers)
    state = {k: v for k, v in base.state_dict().items() if not k.startswith(prefixes)}
    for name, layer in layers.items():
        inner = layer.get_base_layer()
        if not isinstance(inner, nn.Linear) or layer.merged:
            raise NotImplementedError(f"{name}: only unmerged LoRA on nn.Linear is supported")
        if getattr(layer, "lora_variant", None) or any(layer.lora_bias.values()):
            raise NotImplementedError(f"{name}: DoRA / LoRA bias variants are not supported")
        weight = inner.weight.detach()
        for adapter in layer.active_adapters:
            weight = weight + layer.get_delta_weight(adapter).to(weight.dtype)
        state[f"{name}.weight"] = weight
        if inner.bias is not None:
            state[f"{name}.bias"] = inner.bias.detach()
    return state


class MergedLoraView:
    """Hands a PEFT model to `save_model_and_tokenizer` as the plain merged model it would become.

    Only `save_pretrained` is needed there; the weights come from `merged_lora_state_dict`, the
    config from the wrapped transformers model. The adapted model itself is never modified.
    """

    def __init__(self, peft_model) -> None:
        self.peft_model = peft_model

    def save_pretrained(self, out_dir, **kwargs) -> None:
        self.peft_model.get_base_model().save_pretrained(
            out_dir, state_dict=merged_lora_state_dict(self.peft_model), **kwargs
        )
