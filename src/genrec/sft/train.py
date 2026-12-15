"""Multi-stage SFT trainer (`python -m genrec.sft.train --config configs/sft_*.yaml`).

Stages run in the order of `cfg.stages` with `accelerate` (CPU, single GPU, DDP). Loss is the
cross-entropy of the 4 SID tokens + eos of the target only: batches are left-padded, so the model
is asked for the logits of the last 6 positions (`logits_to_keep`) and the loss is computed here.
"""

from __future__ import annotations

import functools
import json
import math
import os
import shutil
import time
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from genrec.common.config import config_to_dict, load_config
from genrec.common.io import load_json, save_json
from genrec.common.logging import get_logger
from genrec.common.seed import seed_everything
from genrec.sft.dataset import N_TARGET, NextItemDataset, collate_train, load_sft_table
from genrec.sft.loading import RUN_META_FILE, load_model_and_tokenizer, save_model_and_tokenizer
from genrec.sft.model_init import (
    MODES,
    SID_INIT_METHODS,
    MergedLoraView,
    apply_model_options,
    configure_trainable,
    finalize_stage,
    init_model_and_tokenizer,
)
from genrec.sft.prompts import build_prompt_builder
from genrec.sft.sampler import EpochBatchSampler
from genrec.sid.vocab import (
    LEVEL_OFFSETS,
    LEVEL_SIZES,
    NUM_LEVELS,
    sid_to_token_ids,
    validate_sid_table,
)

log = get_logger(__name__)

STAGE_METRICS_FILE = "stage_metrics.json"
TRAINER_STATE_FILE = "trainer_state.json"
OPTIMIZER_FILE = "optimizer.pt"
PROGRESS_FILE = "progress.json"

# Test hook: called on the main process after the checkpoint of an epoch has been written
# (stage name, 1-based epoch). Tests monkeypatch it to simulate a killed run.
_EPOCH_END_HOOK: Callable[[str, int], None] | None = None


def target_logits(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Logits that predict the 5 target tokens of a left-padded batch -> [B, 5, V] float32.

    The model only computes the last 6 positions (logits_to_keep=6); the 6th logit (after the
    final eos) is dropped.
    """
    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        position_ids=batch["position_ids"],
        logits_to_keep=N_TARGET + 1,
        use_cache=False,
    )
    return out.logits[:, :N_TARGET, :].float()


def target_loss(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Mean cross-entropy over the 5 target positions of every row (scalar)."""
    logits = target_logits(model, batch)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch["targets"].reshape(-1))


@torch.no_grad()
def teacher_forcing_eval(model, loader, sid_token_start: int, accelerator=None) -> dict:
    """Teacher-forced metrics over `loader` (batches from `collate_train`).

    Returns {"loss", "acc_a", "acc_b", "acc_c", "acc_d", "acc_all4", "n"}: loss = mean per-sample
    cross-entropy over the 5 target tokens (full vocabulary); acc_<level> = top-1 accuracy with
    the argmax restricted to that level's token-id slice and the gold prefix fed; acc_all4 = all
    four levels right. With an accelerator the loader must be prepared (samples are gathered
    across processes without duplicates).
    """
    was_training = model.training
    model.eval()
    device = accelerator.device if accelerator is not None else next(model.parameters()).device
    losses, hits = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = target_logits(model, batch)
        targets = batch["targets"]
        per_token = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
        ).view(targets.shape)
        loss = per_token.mean(dim=1)
        level_hits = []
        for level in range(NUM_LEVELS):
            lo = sid_token_start + LEVEL_OFFSETS[level]
            pred = logits[:, level, lo : lo + LEVEL_SIZES[level]].argmax(dim=-1) + lo
            level_hits.append(pred == targets[:, level])
        hit = torch.stack(level_hits, dim=1)
        if accelerator is not None:
            loss, hit = accelerator.gather_for_metrics((loss, hit))
        losses.append(loss.cpu())
        hits.append(hit.cpu())
    if was_training:
        model.train()
    loss = torch.cat(losses)
    hit = torch.cat(hits).float()
    out = {"loss": float(loss.mean()), "n": int(loss.numel())}
    for level, name in enumerate("abcd"):
        out[f"acc_{name}"] = float(hit[:, level].mean())
    out["acc_all4"] = float((hit.sum(dim=1) == NUM_LEVELS).float().mean())
    return out


def _lr_lambda(total_steps: int, warmup_steps: int, offset: int = 0, ramp: int | None = None):
    """Warm-up + cosine schedule of an optimizer step counter.

    After a restart the scheduler counts from 0 again: `offset` shifts it to the position of the
    original schedule. `ramp` (steps) additionally scales the value by min(1, (i + 1) / ramp), a
    short LR ramp used when the optimizer state could not be restored.
    """

    def fn(i: int) -> float:
        step = i + offset
        if step < warmup_steps:
            value = (step + 1) / warmup_steps
        else:
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            value = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return value if not ramp else value * min(1.0, (i + 1) / ramp)

    return fn


def _append_log(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def reset_accelerate_wrapping(model) -> None:
    """Make a model that went through `accelerator.prepare` preparable again (in place).

    accelerate marks a prepared model with `_is_accelerate_prepared` and returns a marked model
    untouched from the next `prepare`. `unwrap_model(keep_fp32_wrapper=False)` removes the
    mixed-precision forward wrapper but leaves the mark, so every stage after the first one in the
    same process silently ran WITHOUT autocast: full fp32, measured 27 instead of 112 samples/s for
    Qwen2.5-1.5B on an A100 (2026-11-26). The unwrap also leaves an instance-level `forward` bound
    to the innermost function, i.e. without the decorators transformers puts on `forward`; dropping
    it restores the class method.
    """
    model.__dict__.pop("forward", None)
    model.__dict__.pop("_original_forward", None)
    if getattr(model, "_is_accelerate_prepared", False):
        model._is_accelerate_prepared = False


def _stage_meta(cfg: DictConfig, stage: str) -> dict:
    return {
        "prompt_style": str(cfg.data.prompt_style),
        "max_history": int(cfg.data.max_history),
        "system_prompt": cfg.data.get("system_prompt"),
        "base_model": "tiny" if cfg.model.tiny else str(cfg.model.name),
        "sid_init": str(cfg.model.sid_init),
        "stage": stage,
    }


class ProgressWriter:
    """Machine-readable run state `<output_dir>/progress.json`, replaced atomically on every update.

    `update(**fields)` merges into the last state. Only the main process writes (`enabled`).
    """

    FIELDS = (
        "run", "state", "stage", "stage_index", "n_stages", "epoch", "epochs", "step",
        "total_steps", "loss", "lr", "elapsed_s", "eta_s", "samples_per_s", "tokens_per_s",
        "pad_fraction", "max_mem_gb", "num_processes", "updated_at",
    )

    def __init__(
        self, path: Path, run: str, n_stages: int, num_processes: int = 1, enabled: bool = True
    ) -> None:
        self.path = Path(path)
        self.enabled = enabled
        self.state: dict = dict.fromkeys(self.FIELDS)
        self.state.update(run=run, state="starting", n_stages=n_stages, num_processes=num_processes)

    def update(self, **fields) -> None:
        unknown = set(fields) - set(self.FIELDS)
        if unknown:
            raise KeyError(f"unknown progress fields {sorted(unknown)}")
        self.state.update(fields)
        self.state["updated_at"] = time.time()
        if not self.enabled:
            return
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.state) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)


def find_checkpoint(out_dir: Path, stage: str, repair: bool = True) -> Path | None:
    """The complete epoch checkpoint `ckpt_<stage>/` of a stage, or None.

    A checkpoint is complete when its `trainer_state.json` (written last) exists. A complete
    `.tmp` directory is always the newest write (it is finished before the old checkpoint is
    touched), so it wins over `ckpt_<stage>/`, which may be the older epoch or half-deleted by a
    crash inside `shutil.rmtree`: it is promoted. An incomplete `.tmp` is deleted. With
    `repair=False` nothing on disk is changed (non-main processes).
    """
    final = Path(out_dir) / f"ckpt_{stage}"
    tmp = final.with_name(final.name + ".tmp")
    if (tmp / TRAINER_STATE_FILE).is_file():
        if not repair:
            return tmp
        if final.exists():
            shutil.rmtree(final)
        os.replace(tmp, final)
        return final
    if (final / TRAINER_STATE_FILE).is_file():
        return final
    if repair and tmp.exists():
        shutil.rmtree(tmp)
    return None


def _remove_checkpoint(out_dir: Path, stage: str) -> None:
    for d in (Path(out_dir) / f"ckpt_{stage}", Path(out_dir) / f"ckpt_{stage}.tmp"):
        if d.exists():
            shutil.rmtree(d)


def _link_copy_dir(src: Path, dst: Path) -> None:
    """Copy a directory with hard links (instant, no extra disk); plain copy across file systems.

    Written to `<dst>.tmp` and renamed, so a killed copy never looks complete. `dst` must not exist.
    """
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        shutil.copytree(src, tmp, copy_function=os.link)
    except OSError:  # no hard links across file systems (or on this one)
        if tmp.exists():
            shutil.rmtree(tmp)
        shutil.copytree(src, tmp)
    os.replace(tmp, dst)


def _save_epoch_dir(model, tokenizer, dest: Path, mode: str, meta: dict) -> None:
    """Weights after one epoch as a plain model directory, written atomically.

    A complete `dest` (its `genrec_meta.json` is written last) is kept: a resumed run that redoes
    the epoch must not replace weights somebody may already have evaluated. An incomplete `dest`
    (older, non-atomic writer killed mid-write) and a stale `<dest>.tmp` are removed first.
    A LoRA stage is saved merged, through `MergedLoraView`, which leaves the adapted model as is.
    """
    if (dest / RUN_META_FILE).is_file():
        log.info("%s is complete already; kept", dest)
        return
    tmp = dest.with_name(dest.name + ".tmp")
    for stale in (tmp, dest):
        if stale.exists():
            shutil.rmtree(stale)
    to_save = MergedLoraView(model) if mode == "lora" else model
    save_model_and_tokenizer(to_save, tokenizer, tmp, meta)
    os.replace(tmp, dest)


def _remove_epoch_dirs(out_dir: Path, name: str, epochs: int) -> None:
    """Delete the epoch directories (and half-written ones) of a stage that starts from epoch 0.

    A stage without an epoch checkpoint to resume from (a LoRA stage, or a kill before the first
    checkpoint) trains from scratch, so directories a dead attempt left behind belong to another
    lineage and must not be mistaken for epochs of this run (`_save_epoch_dir` keeps complete ones).
    """
    for k in range(1, epochs + 1):
        for suffix in ("", ".tmp"):
            stale = out_dir / f"epoch_{name}_{k}{suffix}"
            if stale.exists():
                log.warning("stage %s starts from epoch 0: removing stale %s", name, stale)
                shutil.rmtree(stale)


def _link_final_epoch(out_dir: Path, name: str, epochs: int) -> None:
    """`epoch_<name>_<E>/` = hard links of the finished `stage_<name>/` (the same weights).

    The last epoch is not written inside the epoch loop: the stage directory is written right after
    it anyway, and a second 6 GB copy next to it (and `last/`) is wasted disk. Idempotent; it also
    replaces a full copy left by an older trainer.
    """
    stage_dir, dest = out_dir / f"stage_{name}", out_dir / f"epoch_{name}_{epochs}"
    meta = stage_dir / RUN_META_FILE
    if (dest / RUN_META_FILE).is_file() and os.path.samefile(dest / RUN_META_FILE, meta):
        return
    if dest.exists():
        shutil.rmtree(dest)
    _link_copy_dir(stage_dir, dest)


def _write_checkpoint(acc, model, tokenizer, optimizer, cfg, name: str, state: dict) -> None:
    """Atomically replace `ckpt_<stage>/`: weights (+ optimizer state), trainer state last."""
    out_dir = Path(cfg.output_dir)
    acc.wait_for_everyone()
    if acc.is_main_process:
        final = out_dir / f"ckpt_{name}"
        tmp = final.with_name(final.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        meta = _stage_meta(cfg, name)
        save_model_and_tokenizer(acc.unwrap_model(model), tokenizer, tmp, meta=meta)
        if state["has_optimizer"]:
            torch.save(optimizer.state_dict(), tmp / OPTIMIZER_FILE)
        save_json(state, tmp / (TRAINER_STATE_FILE + ".tmp"))
        os.replace(tmp / (TRAINER_STATE_FILE + ".tmp"), tmp / TRAINER_STATE_FILE)
        if final.exists():
            shutil.rmtree(final)
        os.replace(tmp, final)
    acc.wait_for_everyone()


def _check_resume_state(state: dict, ckpt: Path, expect: dict) -> None:
    """Raise unless the checkpoint continues exactly the schedule the config describes."""
    for key, now in expect.items():
        if state.get(key) != now:
            raise ValueError(
                f"checkpoint {ckpt} does not match the config: {key} is {state.get(key)!r} in the "
                f"checkpoint but {now!r} now; delete {ckpt} to restart the stage or restore the "
                "original config"
            )


def run_stage(
    accelerator: Accelerator,
    model,
    tokenizer,
    stage_cfg,
    cfg: DictConfig,
    train_ds: NextItemDataset,
    val_loader: DataLoader,
    sid_token_start: int,
    log_path: Path,
    progress: ProgressWriter | None = None,
    stage_index: int = 0,
    resume: dict | None = None,
):
    """Train one stage, evaluate, save `stage_<name>/` (and per-epoch dirs); return the model.

    `val_loader` is an unprepared DataLoader over the fixed validation subset.
    The returned model is unwrapped and finalized (LoRA merged), ready for the next stage.
    `resume` is the `trainer_state.json` of an epoch checkpoint whose weights `model` holds
    (see `main`); training then continues at the next epoch.
    """
    acc = accelerator
    name, mode = str(stage_cfg.name), str(stage_cfg.trainable)
    epochs = int(stage_cfg.epochs)
    accum = int(cfg.train.grad_accum_steps)
    out_dir = Path(cfg.output_dir)
    save_every_epoch = bool(stage_cfg.get("save_every_epoch", False))
    checkpoints = bool(cfg.train.get("checkpoint_every_epoch", False))
    if checkpoints and mode == "lora":
        log.warning("stage %s: epoch checkpoints are not written for a lora stage", name)
        checkpoints = False
    if progress is None:
        progress = ProgressWriter(out_dir / PROGRESS_FILE, out_dir.name, 1, enabled=False)
    t0 = time.time()

    model, groups, handles = configure_trainable(model, mode, sid_token_start, stage_cfg)
    params = [p for g in groups for p in g["params"]]
    n_trainable = sum(p.numel() for p in params)
    optimizer = torch.optim.AdamW(groups, lr=float(stage_cfg.lr))

    seed = (int(cfg.seed) + zlib.crc32(name.encode())) % (2**31)
    bucketing = bool(cfg.train.get("length_bucketing", False))
    sampler = EpochBatchSampler(
        train_ds.sample_lengths() if bucketing else np.zeros(len(train_ds), dtype=np.int32),
        int(cfg.train.per_device_batch_size),
        seed=seed,
        bucket=bucketing,
        chunk_batches=int(cfg.train.get("bucket_chunk_batches", 100)),
    )
    loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=int(cfg.data.num_workers),
        collate_fn=functools.partial(collate_train, pad_id=int(tokenizer.pad_token_id)),
    )
    # The LR scheduler is stepped by hand once per optimizer step (AcceleratedScheduler would step
    # it num_processes times), so its length is expressed in optimizer steps.
    model, optimizer, loader, val_loader = acc.prepare(model, optimizer, loader, val_loader)
    steps_per_epoch = math.ceil(len(loader) / accum)
    total_steps = epochs * steps_per_epoch
    warmup_steps = math.ceil(float(stage_cfg.warmup_ratio) * total_steps)

    start_epoch, step, seconds_before, ramp = 0, 0, 0.0, None
    ckpt, has_optimizer = out_dir / f"ckpt_{name}", False
    if resume is not None:
        _check_resume_state(
            resume,
            ckpt,
            {
                "stage": name,
                "epochs_total": epochs,
                "total_steps": total_steps,
                "warmup_steps": warmup_steps,
                "lr": float(stage_cfg.lr),
            },
        )
        for key, now in (
            ("per_device_batch_size", int(cfg.train.per_device_batch_size)),
            ("grad_accum_steps", accum),
            ("num_processes", acc.num_processes),
            ("length_bucketing", bucketing),
            ("sampler_seed", seed),
        ):
            if resume.get(key) != now:
                log.warning("resuming %s: %s was %r in the checkpoint, %r now", name, key,
                            resume.get(key), now)
        start_epoch, step = int(resume["epochs_done"]), int(resume["optimizer_steps"])
        seconds_before = float(resume.get("seconds", 0.0))
        if step != start_epoch * steps_per_epoch:
            raise ValueError(f"checkpoint {ckpt}: {step} steps after {start_epoch} epochs")
        has_optimizer = (ckpt / OPTIMIZER_FILE).is_file()
        if not has_optimizer:
            ramp_steps = int(cfg.train.get("resume_ramp_steps", 50))
            ramp = ramp_steps if ramp_steps > 0 else None
            log.warning(
                "resuming %s: %s is missing, AdamW restarts from zero with an LR ramp of %s steps",
                name,
                OPTIMIZER_FILE,
                ramp_steps,
            )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _lr_lambda(total_steps, warmup_steps, offset=step, ramp=ramp)
    )
    if resume is not None:
        if has_optimizer:  # after the scheduler was built: the loaded lr is the scheduled one
            # (torch.load rejects the device "cpu:0" that accelerate reports for CPU DDP)
            location = "cpu" if acc.device.type == "cpu" else acc.device
            optimizer.load_state_dict(
                torch.load(ckpt / OPTIMIZER_FILE, map_location=location, weights_only=True)
            )
        if acc.is_main_process:
            _append_log(
                log_path,
                {
                    "event": "resume",
                    "stage": name,
                    "epoch": start_epoch,
                    "step": step,
                    "optimizer_state": has_optimizer,
                },
            )
        log.info("stage %s: resumed after epoch %d (step %d)", name, start_epoch, step)
    log.info(
        "stage %s (%s): %d trainable params, %d samples, %d optimizer steps (warm-up %d)",
        name,
        mode,
        n_trainable,
        len(train_ds),
        total_steps,
        warmup_steps,
    )

    def max_mem_gb():
        return torch.cuda.max_memory_allocated() / 2**30 if acc.device.type == "cuda" else None

    progress.update(
        state="training",
        stage=name,
        stage_index=stage_index,
        epoch=start_epoch + 1,
        epochs=epochs,
        step=step,
        total_steps=total_steps,
        loss=None,
        lr=scheduler.get_last_lr()[0],
        elapsed_s=seconds_before,
        eta_s=None,
        samples_per_s=None,
        tokens_per_s=None,
        pad_fraction=None,
        max_mem_gb=max_mem_gb(),
    )

    if save_every_epoch and start_epoch == 0:
        if acc.is_main_process:
            _remove_epoch_dirs(out_dir, name, epochs)
        acc.wait_for_everyone()

    log_every, eval_every = int(cfg.train.log_every), int(cfg.train.eval_every)
    start_step = step
    run_loss, run_n = torch.zeros((), device=acc.device), 0
    run_tok = torch.zeros((), dtype=torch.long, device=acc.device)  # real (unpadded) tokens
    run_rows, run_pos = 0, 0  # rows / positions (incl. padding) of this process
    loop_t0 = win_t0 = time.time()
    paused, seg_paused = 0.0, 0.0  # seconds spent in eval / checkpoint writes (not training)
    model.train()
    for epoch in range(start_epoch, epochs):
        # accelerate calls set_epoch(its own iteration counter) when the loader starts, and that
        # counter restarts at 0 after a resume: keep both in step with the real epoch.
        sampler.set_epoch(epoch)
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(epoch)
        for batch in loader:
            with acc.accumulate(model):
                loss = target_loss(model, batch)
                acc.backward(loss)
                sync = acc.sync_gradients
                if sync:
                    acc.clip_grad_norm_(params, float(cfg.train.max_grad_norm))
                optimizer.step()
                optimizer.zero_grad()
            run_loss += loss.detach()
            run_n += 1
            run_tok += batch["attention_mask"].sum()
            run_rows += batch["input_ids"].shape[0]
            run_pos += batch["input_ids"].numel()
            if not sync:
                continue
            scheduler.step()
            step += 1
            if step % log_every == 0:
                mean_loss = acc.gather((run_loss / run_n).reshape(1)).mean().item()
                counts = torch.stack(
                    [
                        run_tok,
                        torch.tensor(run_rows, device=acc.device),
                        torch.tensor(run_pos, device=acc.device),
                    ]
                )
                tokens, rows, positions = acc.gather(counts.reshape(1, 3)).sum(dim=0).tolist()
                now = time.time()
                window = max(now - win_t0 - paused, 1e-9)
                seg_paused += paused
                win_t0, paused = now, 0.0
                run_loss, run_n = torch.zeros((), device=acc.device), 0
                run_tok = torch.zeros((), dtype=torch.long, device=acc.device)
                run_rows, run_pos = 0, 0
                per_step = (now - loop_t0 - seg_paused) / (step - start_step)
                stats = {
                    "elapsed_s": seconds_before + now - t0,  # wall seconds of the stage
                    "total_steps": total_steps,
                    "samples_per_s": rows / window,
                    "tokens_per_s": tokens / window,
                    "pad_fraction": 1.0 - tokens / max(positions, 1),
                }
                lr = scheduler.get_last_lr()[0]
                if acc.is_main_process:
                    _append_log(
                        log_path,
                        {
                            "stage": name,
                            "step": step,
                            "epoch": epoch + 1,
                            "loss": mean_loss,
                            "lr": lr,
                            **stats,
                        },
                    )
                    log.info(
                        "%s step %d/%d loss %.4f (%.0f samples/s, pad %.3f)",
                        name,
                        step,
                        total_steps,
                        mean_loss,
                        stats["samples_per_s"],
                        stats["pad_fraction"],
                    )
                    progress.update(
                        state="training",
                        epoch=epoch + 1,
                        step=step,
                        loss=mean_loss,
                        lr=lr,
                        eta_s=(total_steps - step) * per_step,
                        max_mem_gb=max_mem_gb(),
                        **{k: v for k, v in stats.items() if k != "total_steps"},
                    )
            if eval_every > 0 and step % eval_every == 0:
                t_eval = time.time()
                progress.update(state="evaluating")
                ev = teacher_forcing_eval(model, val_loader, sid_token_start, acc)
                if acc.is_main_process:
                    _append_log(log_path, {"stage": name, "step": step, "eval": ev})
                progress.update(state="training")
                model.train()
                paused += time.time() - t_eval
        # the last epoch of a stage becomes stage_<name>/; epoch_<name>_<E>/ links to it (see main)
        keep_epoch = save_every_epoch and epoch + 1 < epochs
        write_checkpoint = checkpoints and epoch + 1 < epochs
        if keep_epoch or write_checkpoint:
            t_save = time.time()
            progress.update(state="saving", epoch=epoch + 1, step=step)
            acc.wait_for_everyone()
            if keep_epoch and acc.is_main_process:
                _save_epoch_dir(
                    acc.unwrap_model(model),
                    tokenizer,
                    out_dir / f"epoch_{name}_{epoch + 1}",
                    mode,
                    _stage_meta(cfg, name),
                )
            if write_checkpoint:
                keep_optimizer = bool(cfg.train.get("checkpoint_optimizer", True))
                state = {
                    "stage": name,
                    "epochs_done": epoch + 1,
                    "epochs_total": epochs,
                    "optimizer_steps": step,
                    "steps_per_epoch": steps_per_epoch,
                    "total_steps": total_steps,
                    "warmup_steps": warmup_steps,
                    "lr": float(stage_cfg.lr),
                    "per_device_batch_size": int(cfg.train.per_device_batch_size),
                    "grad_accum_steps": accum,
                    "num_processes": acc.num_processes,
                    "length_bucketing": bucketing,
                    "sampler_seed": seed,
                    "has_optimizer": keep_optimizer,
                    "seconds": seconds_before + time.time() - t0,
                }
                _write_checkpoint(acc, model, tokenizer, optimizer, cfg, name, state)
                if _EPOCH_END_HOOK is not None and acc.is_main_process:
                    _EPOCH_END_HOOK(name, epoch + 1)
            progress.update(state="training")
            paused += time.time() - t_save

    progress.update(state="evaluating")
    final_eval = teacher_forcing_eval(model, val_loader, sid_token_start, acc)
    if acc.is_main_process:
        _append_log(log_path, {"stage": name, "step": step, "eval": final_eval, "final": True})
    for h in handles:
        h.remove()
    acc.wait_for_everyone()
    model = finalize_stage(acc.unwrap_model(model, keep_fp32_wrapper=False), mode)
    reset_accelerate_wrapping(model)  # the next stage must be prepared (autocast-wrapped) again
    progress.update(state="saving")
    stage_metrics = {
        "stage": name,
        "trainable": mode,
        "optimizer_steps": step,
        "n_train_samples": len(train_ds),
        "n_trainable_params": n_trainable,
        "seconds": seconds_before + time.time() - t0,
        "final_eval": final_eval,
    }
    if acc.is_main_process:
        stage_dir = out_dir / f"stage_{name}"
        save_json(stage_metrics, stage_dir / STAGE_METRICS_FILE)
        save_model_and_tokenizer(model, tokenizer, stage_dir, meta=_stage_meta(cfg, name))
        _remove_checkpoint(out_dir, name)  # the stage directory is complete now
    progress.update(state="stage_done", step=step, elapsed_s=stage_metrics["seconds"], eta_s=0.0)
    acc.wait_for_everyone()
    acc.free_memory()
    return model


def _stage_done(out_dir: Path, name: str) -> bool:
    """A stage directory counts as finished once its metadata file (written last) exists."""
    return (out_dir / f"stage_{name}" / RUN_META_FILE).is_file()


def _validate_cfg(cfg: DictConfig) -> None:
    if len(cfg.stages) == 0:
        raise ValueError("cfg.stages is empty")
    names = [str(s.name) for s in cfg.stages]
    if len(set(names)) != len(names):
        raise ValueError(f"stage names must be unique, got {names}")
    for key in ("per_device_batch_size", "grad_accum_steps", "log_every"):
        if int(cfg.train[key]) < 1:
            raise ValueError(f"train.{key} must be >= 1")
    if str(cfg.model.sid_init) not in SID_INIT_METHODS:
        raise ValueError(f"sid_init must be one of {SID_INIT_METHODS}, got {cfg.model.sid_init}")
    for s in cfg.stages:
        if str(s.trainable) not in MODES:
            raise ValueError(f"stage {s.name}: trainable must be one of {MODES}, got {s.trainable}")
        if int(s.epochs) < 1 or float(s.lr) <= 0 or not 0.0 <= float(s.warmup_ratio) < 1.0:
            raise ValueError(f"stage {s.name}: need epochs >= 1, lr > 0 and 0 <= warmup_ratio < 1")
        if str(s.trainable) == "lora" and s.get("lora") is None:
            raise ValueError(f"stage {s.name}: lora needs a `lora:` block")


def _build_data(cfg: DictConfig, tokenizer, sid_token_start: int):
    data_dir = Path(cfg.data_dir)
    sid = np.load(data_dir / "sid" / "sid.npy", allow_pickle=False)
    validate_sid_table(sid)
    builder = build_prompt_builder(
        tokenizer, sid_to_token_ids(sid, sid_token_start), _stage_meta(cfg, "init")
    )
    train = load_sft_table(data_dir, "train")
    max_train = cfg.data.get("max_train_samples")
    if max_train is not None and int(max_train) < len(train):
        train = train.sample(n=int(max_train), random_state=int(cfg.seed)).reset_index(drop=True)
    val = load_sft_table(data_dir, "val")
    n_eval = min(int(cfg.train.eval_samples), len(val))
    val = val.sample(n=n_eval, random_state=int(cfg.seed)).sort_index().reset_index(drop=True)
    val_loader = DataLoader(
        NextItemDataset(val, builder),
        batch_size=int(cfg.train.eval_batch_size),
        shuffle=False,
        collate_fn=functools.partial(collate_train, pad_id=int(tokenizer.pad_token_id)),
    )
    return NextItemDataset(train, builder), val_loader


def main(argv: Sequence[str] | None = None) -> None:
    cfg = load_config(argv, description="Multi-stage SFT of a causal LM on SID next-item samples")
    _validate_cfg(cfg)
    seed_everything(int(cfg.seed))
    acc = Accelerator(
        mixed_precision=str(cfg.train.mixed_precision),
        gradient_accumulation_steps=int(cfg.train.grad_accum_steps),
        cpu=bool(cfg.train.get("cpu", False)),
    )
    out_dir = Path(cfg.output_dir)
    log_path = out_dir / "train_log.jsonl"
    if acc.is_main_process:
        out_dir.mkdir(parents=True, exist_ok=True)

    stages = list(cfg.stages)
    progress = ProgressWriter(
        out_dir / PROGRESS_FILE,
        out_dir.name,
        len(stages),
        num_processes=acc.num_processes,
        enabled=acc.is_main_process,
    )
    progress.update(state="starting")
    n_done = 0
    if bool(cfg.get("resume", True)):
        while n_done < len(stages) and _stage_done(out_dir, str(stages[n_done].name)):
            n_done += 1
    resume_state, ckpt = None, None
    if n_done > 0 and acc.is_main_process:
        for s in stages[:n_done]:
            _remove_checkpoint(out_dir, str(s.name))  # left over from a kill after the stage dir
    if n_done < len(stages) and bool(cfg.get("resume", True)):
        stage = str(stages[n_done].name)
        if acc.is_main_process:
            find_checkpoint(out_dir, stage)  # repairs / cleans up (main process only)
        acc.wait_for_everyone()
        ckpt = find_checkpoint(out_dir, stage, repair=False)
        if ckpt is not None:
            resume_state = load_json(ckpt / TRAINER_STATE_FILE)
    if ckpt is not None:
        log.info("resuming stage %s from epoch checkpoint %s", stages[n_done].name, ckpt)
        tokenizer, model, sid_token_start = load_model_and_tokenizer(
            ckpt, torch.device("cpu"), dtype="fp32"
        )
        apply_model_options(model, cfg)
    elif n_done > 0:
        resume_dir = out_dir / f"stage_{stages[n_done - 1].name}"
        log.info(
            "resuming: stages %s already finished; loading %s",
            [str(s.name) for s in stages[:n_done]],
            resume_dir,
        )
        tokenizer, model, sid_token_start = load_model_and_tokenizer(
            resume_dir, torch.device("cpu"), dtype="fp32"
        )
        apply_model_options(model, cfg)
    else:
        tokenizer, model, sid_token_start = init_model_and_tokenizer(cfg)
    train_ds, val_loader = _build_data(cfg, tokenizer, sid_token_start)

    stage_metrics = [
        load_json(out_dir / f"stage_{s.name}" / STAGE_METRICS_FILE) for s in stages[:n_done]
    ]
    for index, stage_cfg in enumerate(stages[n_done:], start=n_done):
        model = run_stage(
            acc,
            model,
            tokenizer,
            stage_cfg,
            cfg,
            train_ds,
            val_loader,
            sid_token_start,
            log_path,
            progress,
            index,
            resume_state if index == n_done else None,
        )
        if acc.is_main_process:
            stage_metrics.append(
                load_json(out_dir / f"stage_{stage_cfg.name}" / STAGE_METRICS_FILE)
            )

    if acc.is_main_process:
        for stage_cfg in stages:
            if stage_cfg.get("save_every_epoch"):
                _link_final_epoch(out_dir, str(stage_cfg.name), int(stage_cfg.epochs))
        last = out_dir / "last"
        if last.exists():
            shutil.rmtree(last)
        _link_copy_dir(out_dir / f"stage_{stages[-1].name}", last)
        last_eval = stage_metrics[-1]["final_eval"]
        save_json(
            {
                "final_val_subset_eval": last_eval,
                "n_val_subset": last_eval["n"],
                "stages": stage_metrics,
                "seconds_total": sum(s["seconds"] for s in stage_metrics),
                "n_processes": acc.num_processes,
                "config": config_to_dict(cfg),
            },
            out_dir / "metrics.json",
        )
        log.info("final val-subset teacher-forcing eval: %s", last_eval)
    progress.update(state="done", eta_s=0.0)
    acc.wait_for_everyone()


if __name__ == "__main__":
    main()
