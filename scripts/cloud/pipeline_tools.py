"""Small helpers for `run_pipeline.sh`, `sweep_report.py` and `smoke_e2e.sh`.

The bash drivers stay thin; everything that needs to understand a config or a metrics file
lives here so it can be unit-tested.

Sub-commands
------------
materialize  write the effective SFT config (YAML + overrides, list indices like
             `stages.1.lr=5e-5` supported) to `<output_dir>/pipeline_config.yaml`, print its path;
             `--keep-epochs` sets `save_every_epoch: true` on the last stage
get          print one resolved key of a config (for example `output_dir`)
last-stage   print "<name> <epochs>" of the last stage of a config
check-sft    fail when data/sft/ was built with a different `data.max_history` than the config
reuse-stages copy finished leading stages (`stage_<name>/`) of another run whose training
             setup is identical, so the trainer skips them (`REUSE_STAGES_FROM` of run_pipeline.sh)
select-epoch pick the epoch of the last stage with the best validation metric, write
             `<run>/selection.json`, `<run>/selected/` and `<cand>/selected/val.*`
             (`SELECT_CHECKPOINT=epochs`)
link-copy    hard-link copy of a file or directory (plain copy across file systems), atomic
json-get     print one (dotted) key of a JSON file
summary      write `<run>/summary.json` from the files the pipeline produced
verify-run   assert that a finished run produced every expected artifact (used by the smoke test)
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from genrec.common.io import load_json, save_json

REPO = Path(__file__).resolve().parents[2]
EFFECTIVE_CONFIG = "pipeline_config.yaml"
REUSED_STAGES_FILE = "reused_stages.json"
SELECTION_FILE = "selection.json"
SPLITS = ("val", "test")
DEFAULT_SELECT_METRIC = "HR@50"


# ----------------------------------------------------------------------------- config handling
def _parse_value(text: str):
    """YAML-parse an override value the way OmegaConf dotlists do (5e-5 -> float, [1,2] -> list)."""
    return OmegaConf.from_dotlist([f"v={text}"]).v


def apply_overrides(cfg: DictConfig, overrides: Sequence[str]) -> DictConfig:
    """Apply `key=value` overrides to a copy of `cfg`.

    Dotted paths may contain list indices (`stages.1.lr=5e-5`), which `OmegaConf.from_dotlist`
    cannot merge into a list. A key must already exist (a typo must not silently create a new
    key); prefix it with `+` to add a new key on purpose.
    """
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ValueError(f"override {item!r} is not of the form key=value")
        add = key.startswith("+")
        key = key.lstrip("+")
        if not add and OmegaConf.select(cfg, key, default="__missing__") == "__missing__":
            raise ValueError(
                f"override {item!r}: key {key!r} does not exist in the config "
                f"(use +{key}=... to add a new key)"
            )
        OmegaConf.update(cfg, key, _parse_value(raw), merge=False, force_add=add)
    return cfg


def materialize(
    config: str | Path, overrides: Sequence[str], keep_epochs: bool = False
) -> Path:
    """Write the effective config next to the run outputs and return its path.

    `keep_epochs` sets `save_every_epoch: true` on the last stage (adding the key when the stage has
    none): the weights of every epoch are then kept, which checkpoint selection needs. An explicit
    override with the same effect gives the same config.
    """
    path = Path(config)
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    loaded = OmegaConf.load(path)
    if not isinstance(loaded, DictConfig):
        raise ValueError(f"{path}: top level must be a mapping")
    cfg = apply_overrides(loaded, overrides)
    if keep_epochs:
        if "stages" not in cfg or len(cfg.stages) == 0:
            raise ValueError(f"{path}: --keep-epochs needs at least one stage")
        key = f"stages.{len(cfg.stages) - 1}.save_every_epoch"
        OmegaConf.update(cfg, key, True, merge=False, force_add=True)
    missing = [k for k in ("seed", "data_dir", "output_dir") if k not in cfg]
    if missing:
        raise ValueError(f"{path}: missing required top-level keys {missing}")
    out_dir = Path(str(OmegaConf.to_container(cfg, resolve=True)["output_dir"]))  # type: ignore[index]
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / EFFECTIVE_CONFIG
    OmegaConf.save(cfg, target)  # interpolations such as ${output_dir}/last stay unresolved
    return target


def get_key(config: str | Path, key: str):
    """Resolved value of a (dotted) key of a config file."""
    value = OmegaConf.select(OmegaConf.load(config), key, throw_on_missing=True)
    if value is None:
        raise KeyError(f"{config}: key {key!r} not found")
    return value


def last_stage(config: str | Path) -> tuple[str, int]:
    """(name, epochs) of the last stage of a config."""
    stages = OmegaConf.to_container(OmegaConf.load(config), resolve=True)["stages"]  # type: ignore[index]
    return str(stages[-1]["name"]), int(stages[-1]["epochs"])


def check_sft_tables(config: str | Path) -> None:
    """Raise unless data/sft/stats.json was produced with the config's `data.max_history`."""
    cfg = OmegaConf.to_container(OmegaConf.load(config), resolve=True)
    stats_path = Path(cfg["data_dir"]) / "sft" / "stats.json"  # type: ignore[index]
    if not stats_path.is_file():
        raise FileNotFoundError(f"{stats_path} missing")
    built = int(load_json(stats_path)["max_history"])
    wanted = int(cfg["data"]["max_history"])  # type: ignore[index]
    if built != wanted:
        raise ValueError(
            f"{stats_path} was built with max_history={built} but {config} asks for {wanted}; "
            "rebuild the tables (python -m genrec.sft.build_dataset --config ...) or fix the config"
        )


# ------------------------------------------------------------------------------- stage reuse
_FINGERPRINT_TRAIN_KEYS = (
    "mixed_precision", "per_device_batch_size", "grad_accum_steps", "max_grad_norm",
    "length_bucketing", "bucket_chunk_batches",
)


@functools.lru_cache(maxsize=16)
def _file_digest(path: str, size: int, mtime_ns: int) -> str:  # size / mtime only key the cache
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def data_signature(cfg: dict) -> dict:
    """What the training data is: content digests of the SID table and the train SFT table.

    `data_dir` is a top-level key (not part of `data`) and may point at different data, so it is
    part of the fingerprint: by content when the files exist, by path when they do not (a source
    run whose data is no longer readable can then only be matched by an identical path).
    """
    root = Path(str(cfg.get("data_dir", "")))
    digests = {}
    for key, rel in (("sid", "sid/sid.npy"), ("train", "sft/train.parquet")):
        f = root / rel
        digests[key] = None
        if f.is_file():
            st = f.stat()
            digests[key] = _file_digest(str(f), st.st_size, st.st_mtime_ns)
    if None in digests.values():
        digests["data_dir"] = str(root)
    return digests


# stage keys that only decide which files are written, never the weights
_FINGERPRINT_IGNORED_STAGE_KEYS = ("save_every_epoch",)


def stage_fingerprint(cfg: dict, index: int) -> dict:
    """Everything that influences the weights after stage `index` (resolved config values).

    Memory / speed switches that do not change the maths (`model.gradient_checkpointing`,
    `data.num_workers`, `stages.<i>.save_every_epoch`) are left out; every other setting of the
    stages up to `index` and the training data (see `data_signature`) are included.
    """
    train = cfg.get("train") or {}
    return {
        "seed": cfg.get("seed"),
        "data_files": data_signature(cfg),
        "model": {
            k: v for k, v in (cfg.get("model") or {}).items() if k != "gradient_checkpointing"
        },
        "data": {k: v for k, v in (cfg.get("data") or {}).items() if k != "num_workers"},
        "train": {k: train.get(k) for k in _FINGERPRINT_TRAIN_KEYS},
        "stages": [
            {k: v for k, v in st.items() if k not in _FINGERPRINT_IGNORED_STAGE_KEYS}
            for st in cfg["stages"][: index + 1]
        ],
    }


def _link_copy(src: Path, dst: Path) -> None:
    """Copy a directory with hard links (instant, no extra disk); plain copy across file systems."""
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        shutil.copytree(src, tmp, copy_function=os.link)
    except OSError:
        if tmp.exists():
            shutil.rmtree(tmp)
        shutil.copytree(src, tmp)
    os.replace(tmp, dst)  # a killed copy never looks complete


def _link_file(src: Path, dst: Path) -> None:
    """Hard-link one file (plain copy when links are impossible); `dst` is replaced atomically."""
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.unlink(missing_ok=True)
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def link_copy(src: Path, dst: Path, names: Sequence[str] | None = None) -> None:
    """Hard-link copy of a file, a directory, or the files `names` of directory `src` into `dst`.

    Whatever sits at `dst` is replaced; a half-written copy never has its final name. Plain copy
    across file systems.
    """
    src, dst = Path(src), Path(dst)
    if names:
        dst.mkdir(parents=True, exist_ok=True)
        for name in names:
            _link_file(src / name, dst / name)
    elif src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        _link_copy(src, dst)
    elif src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        _link_file(src, dst)
    else:
        raise FileNotFoundError(f"link-copy: {src} does not exist")


def _source_num_processes(src_run: Path) -> int | None:
    """Processes the source run trained with (progress.json is written by every trainer run)."""
    for name, key in (("progress.json", "num_processes"), ("metrics.json", "n_processes")):
        f = src_run / name
        if f.is_file():
            value = load_json(f).get(key)
            if value is not None:
                return int(value)
    return None


def reuse_stages(src_run: Path, config: Path, num_processes: int | None = None) -> list[str]:
    """Copy the finished leading stages of `src_run` that the target config would train identically.

    Walks the target stages in order and stops at the first stage whose fingerprint differs from
    the source's (`<src_run>/pipeline_config.yaml`), whose source directory is unfinished, or that
    the target run already has. Writes `<target run>/reused_stages.json`; returns the stage names
    now reused (including those recorded by an earlier call with the same source).

    The global batch is `per_device_batch_size * processes * grad_accum_steps`, and the process
    count is not part of the config: pass `num_processes` (what the target run will launch with)
    and the source must have trained with the same count (read from its progress.json /
    metrics.json; unknown counts as different). `None` skips this check.
    """
    src_run = Path(src_run)
    src_cfg_path = src_run / EFFECTIVE_CONFIG
    if not src_cfg_path.is_file():
        print(f"reuse-stages: {src_cfg_path} missing; nothing reused", file=sys.stderr)
        return []
    if num_processes is not None:
        src_np = _source_num_processes(src_run)
        if src_np != num_processes:
            print(
                f"reuse-stages: {src_run} trained with {src_np} process(es), this run uses "
                f"{num_processes}; nothing reused",
                file=sys.stderr,
            )
            return []
    cfg = OmegaConf.to_container(OmegaConf.load(config), resolve=True)
    src_cfg = OmegaConf.to_container(OmegaConf.load(src_cfg_path), resolve=True)
    run = Path(cfg["output_dir"])  # type: ignore[index]
    if run.resolve() == src_run.resolve():
        raise ValueError(f"reuse-stages: source and target are the same run ({run})")
    record = run / REUSED_STAGES_FILE
    earlier: list[str] = []
    if record.is_file() and load_json(record).get("from_run") == str(src_run):
        earlier = list(load_json(record)["stages"])
    reused: list[str] = []
    stages = cfg["stages"]  # type: ignore[index]
    for i, stage in enumerate(stages):
        name = str(stage["name"])
        dst, src = run / f"stage_{name}", src_run / f"stage_{name}"
        if dst.exists():
            if name in earlier:  # copied by an earlier call; keep going
                reused.append(name)
                continue
            break
        if i >= len(src_cfg["stages"]):
            break
        if stage_fingerprint(cfg, i) != stage_fingerprint(src_cfg, i):
            break
        if not (src / "genrec_meta.json").is_file():
            break
        _link_copy(src, dst)
        reused.append(name)
        # recorded after every copy: a kill between two stages must not orphan the first one
        save_json({"from_run": str(src_run), "stages": reused}, record)
        print(f"reuse-stages: stage_{name} <- {src}")
    if reused:
        save_json({"from_run": str(src_run), "stages": reused}, record)
    else:
        print(f"reuse-stages: no stage of {src_run} can be reused", file=sys.stderr)
    return reused


# ------------------------------------------------------------------------- checkpoint selection
def _numeric_metrics(metrics: dict) -> dict:
    """The numbers of a `<split>.metrics.json` (HR@k, NDCG@k, coverage, n_samples, K)."""
    return {
        k: v for k, v in metrics.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }


def _val_rows(data_dir: Path) -> int:
    import pyarrow.parquet as pq  # the parquet footer holds the row count: no table is read

    return pq.ParquetFile(data_dir / "sft" / "val.parquet").metadata.num_rows


def _test_files(cand_dir: Path) -> list[Path]:
    """Every test candidate / metrics file below `cand_dir` (any checkpoint, shards included)."""
    return sorted(p for p in cand_dir.rglob("test.*") if p.is_file()) if cand_dir.is_dir() else []


_CONDITION_KEYS = ("num_beams", "batch_size", "mixed_precision", "renormalize", "device")


def _infer_conditions(metrics: dict) -> dict:
    """The decoding settings recorded in a metrics file's config snapshot (absent keys left out)."""
    snapshot = metrics.get("config") or {}
    return {k: snapshot[k] for k in _CONDITION_KEYS if k in snapshot}


def _check_candidate_provenance(metrics_file: Path, metrics: dict, expected: str) -> None:
    """The metrics must have been computed for the checkpoint they are filed under.

    `evaluate` records the model directory it was given; a file copied or regenerated for another
    checkpoint would silently put the wrong numbers into the ranking. Metrics without a snapshot
    (hand-made files) are accepted.
    """
    model_dir = (metrics.get("config") or {}).get("model_dir")
    if model_dir is not None and Path(str(model_dir)).name != expected:
        raise ValueError(
            f"select-epoch: {metrics_file} was computed for {model_dir}, but it is filed as the "
            f"candidate of {expected}"
        )


def _warn_on_mixed_conditions(conditions: dict[int, dict]) -> None:
    """Candidates decoded with different settings are not strictly comparable (batch size and
    precision move HR@50 by a few hundredths of a point): say so, the epochs may differ by less."""
    for key in _CONDITION_KEYS:
        values = {k: c[key] for k, c in conditions.items() if key in c}
        if len({json.dumps(v) for v in values.values()}) > 1:
            print(
                f"select-epoch: WARNING candidates were decoded with different {key}: {values}",
                file=sys.stderr,
            )


def select_epoch(
    run_dir: Path,
    cand_dir: Path,
    config: Path,
    metric: str = DEFAULT_SELECT_METRIC,
    truncated: bool = False,
) -> dict:
    """Select the epoch of the LAST stage with the best full-validation `metric`; write the result.

    Candidates are the epochs 1..E of the last stage: epoch E is `last/` (validation files
    `<cand>/val.*`), epoch k < E is `epoch_<stage>_<k>/` (validation files
    `<cand>/epochs/<k>/val.*`).
    Every one must have been evaluated on the same number of users, which must be the full
    validation split unless `truncated` (a rehearsal). Highest metric wins, a tie goes to the
    EARLIEST epoch. Writes `<run>/selected/` and `<cand>/selected/val.*` (hard links), then
    `<run>/selection.json` last (the marker that selection is complete).

    The rule is fixed before any test number exists. An existing `selection.json` that names the
    same winner from the same numbers is kept; a different one is rewritten while the run has no
    test file (the diagnostics of the old winner are discarded) and is an error afterwards. Without
    a `selection.json`, test files of `selected/` or of a non-last epoch are an error too: they
    belong to a decision that is lost. Metrics filed under the wrong checkpoint (their recorded
    `model_dir` names another one) are refused; candidates decoded with different settings are
    selected with a warning.
    """
    run_dir, cand_dir = Path(run_dir), Path(cand_dir)
    cfg = OmegaConf.to_container(OmegaConf.load(config), resolve=True)
    stage, epochs = last_stage(config)
    candidates = []
    conditions: dict[int, dict] = {}
    for k in range(1, epochs + 1):
        final = k == epochs
        metrics_file = (cand_dir if final else cand_dir / "epochs" / str(k)) / "val.metrics.json"
        if not metrics_file.is_file():
            raise FileNotFoundError(
                f"select-epoch: {metrics_file} missing: epoch {k} of {epochs} was not validated"
            )
        raw = load_json(metrics_file)
        _check_candidate_provenance(metrics_file, raw, "last" if final else f"epoch_{stage}_{k}")
        conditions[k] = _infer_conditions(raw)
        numbers = _numeric_metrics(raw)
        if metric not in numbers:
            raise ValueError(
                f"select-epoch: {metrics_file} has no {metric} (has {sorted(numbers)}); the rule "
                "ranks on the validation metric of K=50 candidates: rerun with num_beams >= 50, or "
                "pass another metric (rehearsals with a small K only)"
            )
        candidates.append(
            {
                "epoch": k,
                "model_dir": str(run_dir / "last" if final else run_dir / f"epoch_{stage}_{k}"),
                "metrics_file": str(metrics_file),
                **numbers,
            }
        )
    _warn_on_mixed_conditions(conditions)
    sizes = {c["n_samples"] for c in candidates}
    if len(sizes) != 1:
        raise ValueError(f"select-epoch: candidates cover different user counts {sorted(sizes)}")
    ks = {c.get("K") for c in candidates}
    if len(ks) != 1:
        raise ValueError(f"select-epoch: candidates hold different item counts K: {sorted(ks)}")
    n_samples = sizes.pop()
    if not truncated:
        full = _val_rows(Path(cfg["data_dir"]))  # type: ignore[index]
        if n_samples != full:
            raise ValueError(
                f"select-epoch: the candidates cover {n_samples} users but the validation split "
                f"has {full}; the selection must use the full split (a truncated rehearsal passes "
                "--truncated and is never a result)"
            )
    best = max(candidates, key=lambda c: (c[metric], -c["epoch"]))  # ties: earliest epoch
    is_fixed = best["epoch"] == epochs
    source = run_dir / "last" if is_fixed else run_dir / f"epoch_{stage}_{best['epoch']}"
    selection = {
        "rule": f"max {metric} on the validation split over the epochs of the last stage; "
        "ties: earliest epoch",
        "metric": metric,
        "split": "val",
        "n_samples": n_samples,
        "truncated": bool(truncated),
        "stage": stage,
        "candidates": candidates,
        "selected": {"epoch": best["epoch"], "source_dir": str(source)},
        "fixed": {"epoch": epochs, "model_dir": str(run_dir / "last")},
        "selected_is_fixed": is_fixed,
        "test_files_before_selection": [],
        "created_at": int(time.time()),
    }
    path = run_dir / SELECTION_FILE
    selected_run, selected_cand = run_dir / "selected", cand_dir / "selected"
    tests = _test_files(cand_dir)
    previous = load_json(path) if path.is_file() else None
    if previous is None:
        # test files of a selected or non-last checkpoint can only come from an earlier selection
        # whose selection.json is gone: its decision is unknown, so a new one cannot be frozen
        stray = [t for t in tests if t.relative_to(cand_dir).parts[0] in ("selected", "epochs")]
        if stray:
            raise RuntimeError(
                f"select-epoch: {path} is missing but test files of a selected / non-last "
                f"checkpoint exist ({stray[0]} ...): they were made for a selection that is not "
                "known any more, and the rule was fixed before test was looked at; restore "
                "selection.json or start a new run"
            )
        # provenance: test files that existed before the rule ran (an earlier run without selection)
        selection["test_files_before_selection"] = [str(t) for t in tests]
        if tests:
            print(
                f"select-epoch: WARNING {len(tests)} test file(s) existed before this selection "
                f"({tests[0]} ...); recorded in selection.json as test_files_before_selection",
                file=sys.stderr,
            )
    else:
        numbers = [(c["epoch"], c[metric], c["n_samples"]) for c in candidates]
        before = [
            (c["epoch"], c.get(metric), c["n_samples"]) for c in previous.get("candidates", [])
        ]
        same = (
            previous.get("metric") == metric
            and previous.get("selected", {}).get("epoch") == best["epoch"]
            and before == numbers
        )
        if not same and tests:
            raise RuntimeError(
                f"select-epoch: {path} was made from other validation numbers than the files now "
                f"hold (it names epoch {previous.get('selected', {}).get('epoch')}, the files give "
                f"epoch {best['epoch']}), and test files exist ({tests[0]} ...): the rule was "
                "fixed before test was looked at, so the selection cannot change; restore the "
                "validation files or start a new run"
            )
        if same:  # nothing to decide again: keep the file (and its time) as it is
            selection = previous
        else:
            selection["test_files_before_selection"] = previous.get(
                "test_files_before_selection", []
            )
    if previous is not None and selection is not previous:
        # a new decision replaces the old one: drop the marker BEFORE selected/ is relinked, so that
        # a kill in between leaves no selection.json naming an epoch whose weights selected/ no
        # longer holds (the next call simply selects again; no test file exists on this path)
        path.unlink()
    keep_run_dir = (
        previous is not None
        and selection is previous
        and (selected_run / "genrec_meta.json").is_file()
    )
    if not keep_run_dir:
        if not (source / "genrec_meta.json").is_file():
            raise FileNotFoundError(
                f"select-epoch: the weights of the selected epoch {best['epoch']} are missing or "
                f"incomplete: {source}"
            )
        if selected_run.exists():
            shutil.rmtree(selected_run)
        link_copy(source, selected_run)
    src_cand = cand_dir if is_fixed else cand_dir / "epochs" / str(best["epoch"])
    link_copy(src_cand, selected_cand, names=["val.parquet", "val.metrics.json"])
    if selection is not previous:
        # diagnostics of a selected checkpoint the new decision may not name any more
        shutil.rmtree(run_dir / "diagnostics_selected", ignore_errors=True)
        tmp = path.with_name(path.name + ".tmp")
        save_json(selection, tmp)
        os.replace(tmp, path)  # written last: the marker that the selection is complete
    return selection


# --------------------------------------------------------------------------------- summary
def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


def _read_timings(path: Path) -> dict[str, int]:
    """`<step>\\t<seconds>` lines (appended by run_pipeline.sh); the latest row of a step wins."""
    out: dict[str, int] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            name, _, secs = line.partition("\t")
            if name and secs.strip().isdigit():
                out[name] = int(secs)
    return out


def _split_metrics(cand_dir: Path, split: str) -> dict | None:
    path = cand_dir / f"{split}.metrics.json"
    if not path.is_file():
        return None
    m = load_json(path)
    return {k: v for k, v in m.items() if k != "config"}


def _diagnostics_summary(diag_dir: Path) -> dict | None:
    path = diag_dir / "diagnostics.json"
    if not path.is_file():
        return None
    d = load_json(path)
    levels = {
        name: {
            "acc_within_level": lv["acc_within_level"],
            "pred_effective_codes": lv["pred_concentration"]["effective_codes"],
            "target_effective_codes": lv["target_concentration"]["effective_codes"],
            "pred_top1_share": lv["pred_concentration"]["top1_share"],
            "kl_pred_to_target": lv["kl_pred_to_target"],
        }
        for name, lv in d["levels"].items()
    }
    return {
        "path": str(path),
        "split": d["split"],
        "n_samples": d["n_samples"],
        "acc_all4_teacher_forcing": d["acc_all4_teacher_forcing"],
        "popularity_hr50": d["popularity_hr50"],
        "levels": levels,
    }


def build_summary(
    run_dir: Path, config: Path, base_config: str, overrides: Sequence[str], cand_dir: Path
) -> dict:
    """Collect key metrics and paths of one finished (or partially finished) pipeline run."""
    cfg = OmegaConf.to_container(OmegaConf.load(config), resolve=True)
    diag_dir = Path(cfg["diagnose"]["out_dir"])  # type: ignore[index]
    metrics_path = run_dir / "metrics.json"
    train = None
    if metrics_path.is_file():
        m = load_json(metrics_path)
        train = {
            "metrics_path": str(metrics_path),
            "final_val_subset_eval": m["final_val_subset_eval"],
            "n_processes": m.get("n_processes"),
            "seconds_total": m.get("seconds_total"),
            "stages": [
                {k: s.get(k) for k in ("stage", "seconds", "optimizer_steps")}
                for s in m.get("stages", [])
            ],
        }
    return {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "base_config": base_config,
        "effective_config": str(config),
        "overrides": list(overrides),
        "git_commit": _git_commit(),
        "reused_stages": load_json(run_dir / REUSED_STAGES_FILE)
        if (run_dir / REUSED_STAGES_FILE).is_file()
        else None,
        "train": train,
        "diagnostics": _diagnostics_summary(diag_dir),
        "val": _split_metrics(cand_dir, "val"),
        "test": _split_metrics(cand_dir, "test"),
        # checkpoint selection (SELECT_CHECKPOINT=epochs); null otherwise. `diagnostics`, `val` and
        # `test` above always describe `last/`, the fixed recipe
        "selection": load_json(run_dir / SELECTION_FILE)
        if (run_dir / SELECTION_FILE).is_file()
        else None,
        "diagnostics_selected": _diagnostics_summary(run_dir / "diagnostics_selected"),
        "val_selected": _split_metrics(cand_dir / "selected", "val"),
        "test_selected": _split_metrics(cand_dir / "selected", "test"),
        "candidates": {
            s: str(cand_dir / f"{s}.parquet")
            for s in SPLITS
            if (cand_dir / f"{s}.parquet").is_file()
        },
        "step_seconds": _read_timings(run_dir / "logs" / "timings.tsv"),
    }


# ----------------------------------------------------------------------------- verification
def verify_run(
    run_dir: Path,
    cand_dir: Path,
    k: int,
    n_items: int,
    splits: Sequence[str],
    data_dir: Path | None = None,
    shards: int = 1,
    selection: bool = False,
) -> None:
    """Assert the artifacts of a finished run (raises AssertionError with the first problem).

    Checks that every pipeline step really ran: all training stages (not just the last one), the
    diagnostics, one generation (and, with `shards > 1`, one merge) plus one evaluation per split,
    and - when `data_dir` is given - that the candidates cover the FULL split in order.
    With `selection` (SELECT_CHECKPOINT=epochs) it also checks `verify_selection`.
    """
    import numpy as np  # imported here: every other sub-command stays fast to start
    import pandas as pd

    summary = run_dir / "summary.json"
    assert summary.is_file(), f"{summary} missing"
    s = load_json(summary)
    diag = Path(s["diagnostics"]["path"]) if s.get("diagnostics") else None
    assert diag is not None and diag.is_file(), "diagnostics.json missing from summary"
    assert s["diagnostics"]["n_samples"] > 0, "diagnostics ran on zero samples"
    for name in (EFFECTIVE_CONFIG, "metrics.json", "last/genrec_meta.json", "logs/timings.tsv"):
        assert (run_dir / name).is_file(), f"{run_dir / name} missing"
    stage_names = [st["name"] for st in OmegaConf.load(run_dir / EFFECTIVE_CONFIG).stages]
    trained = [st["stage"] for st in (s.get("train") or {}).get("stages", [])]
    assert trained == stage_names, f"summary lists stages {trained}, config has {stage_names}"
    for name in stage_names:
        assert (run_dir / f"stage_{name}" / "genrec_meta.json").is_file(), f"stage_{name} missing"
    timings = _read_timings(run_dir / "logs" / "timings.tsv")
    for step in ("train", "diagnose", "summary"):
        assert step in timings, f"timings.tsv has no row for step {step!r}"
    for split in splits:
        path = cand_dir / f"{split}.parquet"
        assert path.is_file(), f"{path} missing"
        assert s.get(split), f"summary.json has no {split} metrics"
        steps = [f"generate_{split}", f"evaluate_{split}"]
        for step in steps + ([f"merge_{split}"] if shards > 1 else []):
            assert step in timings, f"timings.tsv has no row for step {step!r}"
        df = pd.read_parquet(path)
        assert len(df) > 0, f"{path} is empty"
        assert s[split]["n_samples"] == len(df), f"{split}: metrics n_samples != rows of {path}"
        items = np.stack(df["cand_items"].to_numpy())
        assert items.shape[1] == k, f"{path}: K={items.shape[1]}, expected {k}"
        assert items.min() >= 0 and items.max() < n_items, f"{path}: item id out of range"
        assert all(len(set(r)) == k for r in items.tolist()), f"{path}: duplicate candidates"
        if data_dir is not None:
            ref = pd.read_parquet(Path(data_dir) / "sft" / f"{split}.parquet",
                                  columns=["user_idx", "target"])
            assert np.array_equal(df["user_idx"].to_numpy(), ref["user_idx"].to_numpy()), (
                f"{path}: user order differs from sft/{split}.parquet (shard merge broken?)"
            )
            assert np.array_equal(df["target"].to_numpy(), ref["target"].to_numpy())
    if selection:
        verify_selection(run_dir, cand_dir, s, splits, timings, shards)


def verify_selection(
    run_dir: Path, cand_dir: Path, summary: dict, splits: Sequence[str], timings: dict, shards: int
) -> None:
    """Artifacts of a run with `SELECT_CHECKPOINT=epochs`; AssertionError names the problem."""
    sel_path = run_dir / SELECTION_FILE
    assert sel_path.is_file(), f"{sel_path} missing"
    sel = load_json(sel_path)
    assert summary.get("selection") == sel, "summary.json does not carry selection.json"
    stage, epochs = last_stage(run_dir / EFFECTIVE_CONFIG)
    assert [c["epoch"] for c in sel["candidates"]] == list(range(1, epochs + 1)), sel["candidates"]
    chosen = sel["selected"]["epoch"]
    assert 1 <= chosen <= epochs and sel["selected_is_fixed"] == (chosen == epochs)
    assert sel["fixed"]["epoch"] == epochs
    metric = sel["metric"]
    best = max(sel["candidates"], key=lambda c: (c[metric], -c["epoch"]))["epoch"]
    assert chosen == best, f"selection.json names epoch {chosen}, the argmax is epoch {best}"
    for k in range(1, epochs):
        val_metrics = cand_dir / "epochs" / str(k) / "val.metrics.json"
        assert val_metrics.is_file(), f"epoch {k} was not validated ({val_metrics} missing)"
        for step in (f"generate_val_e{k}", f"evaluate_val_e{k}") + (
            (f"merge_val_e{k}",) if shards > 1 else ()
        ):
            assert step in timings, f"timings.tsv has no row for step {step!r}"
    for step in ("select", "diagnose_selected"):
        assert step in timings, f"timings.tsv has no row for step {step!r}"
    assert (run_dir / "selected" / "genrec_meta.json").is_file(), "selected/ missing"
    assert (cand_dir / "selected" / "val.parquet").is_file(), "selected/val.parquet missing"
    assert summary.get("val_selected"), "summary.json has no val_selected"
    diag = run_dir / "diagnostics_selected" / "diagnostics.json"
    assert diag.is_file() and summary.get("diagnostics_selected"), f"{diag} missing"
    tests = {p.relative_to(cand_dir).as_posix() for p in _test_files(cand_dir)}
    if "test" in splits:
        assert (cand_dir / "selected" / "test.metrics.json").is_file(), "selected/test missing"
        assert summary.get("test_selected"), "summary.json has no test_selected"
        generated = "generate_test_selected" in timings and "evaluate_test_selected" in timings
        assert generated or "link_test_selected" in timings, "no step produced selected/test"
    else:
        assert not tests, f"test files exist although only {list(splits)} were evaluated: {tests}"
    stray = sorted(t for t in tests if t.startswith("epochs/"))
    assert not stray, f"test candidates of a non-selected epoch: {stray}"
    assert not (not sel["selected_is_fixed"] and "test" in splits) or (
        cand_dir / "selected" / "test.parquet"
    ).is_file()


# ------------------------------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("materialize")
    p.add_argument("--config", required=True)
    p.add_argument(
        "--keep-epochs", action="store_true",
        help="set save_every_epoch: true on the last stage (checkpoint selection)",
    )
    p.add_argument("overrides", nargs="*")

    p = sub.add_parser("get")
    p.add_argument("--config", required=True)
    p.add_argument("key")

    p = sub.add_parser("last-stage")
    p.add_argument("--config", required=True)

    p = sub.add_parser("check-sft")
    p.add_argument("--config", required=True)

    p = sub.add_parser("reuse-stages")
    p.add_argument("--from-run", required=True, help="run directory to copy finished stages from")
    p.add_argument("--config", required=True, help="effective config of the target run")
    p.add_argument(
        "--num-processes", type=int, default=None,
        help="training processes of the target run; the source must have used the same number",
    )

    p = sub.add_parser("select-epoch")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--cand-dir", required=True)
    p.add_argument("--config", required=True, help="effective config written by materialize")
    p.add_argument("--metric", default=DEFAULT_SELECT_METRIC)
    p.add_argument(
        "--truncated", action="store_true",
        help="the candidates cover only part of the validation split (INFER_MAX_SAMPLES rehearsal)",
    )

    p = sub.add_parser("link-copy")
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--names", nargs="+", default=None, help="link only these files of src/")

    p = sub.add_parser("json-get")
    p.add_argument("--file", required=True)
    p.add_argument("key", help="dotted key, e.g. selected.epoch")

    p = sub.add_parser("summary")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--config", required=True, help="effective config written by materialize")
    p.add_argument("--base-config", required=True)
    p.add_argument("--cand-dir", required=True)
    p.add_argument("overrides", nargs="*")

    p = sub.add_parser("verify-run")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--cand-dir", required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--n-items", type=int, required=True)
    p.add_argument("--splits", nargs="+", default=list(SPLITS))
    p.add_argument("--data-dir", default=None, help="check candidates cover sft/<split>")
    p.add_argument("--shards", type=int, default=1, help="generation shards used by the run")
    p.add_argument(
        "--selection", action="store_true",
        help="the run used SELECT_CHECKPOINT=epochs: check its artifacts too",
    )

    args = parser.parse_args(None if argv is None else list(argv))
    if args.cmd == "materialize":
        print(materialize(args.config, args.overrides, args.keep_epochs))
    elif args.cmd == "get":
        print(get_key(args.config, args.key))
    elif args.cmd == "last-stage":
        print(*last_stage(args.config))
    elif args.cmd == "select-epoch":
        selection = select_epoch(
            Path(args.run_dir), Path(args.cand_dir), Path(args.config), args.metric, args.truncated
        )
        print(json.dumps({
            "selected_epoch": selection["selected"]["epoch"],
            "fixed_epoch": selection["fixed"]["epoch"],
            "selected_is_fixed": selection["selected_is_fixed"],
            args.metric: {c["epoch"]: c[args.metric] for c in selection["candidates"]},
        }, sort_keys=True))
    elif args.cmd == "link-copy":
        link_copy(Path(args.src), Path(args.dst), args.names)
    elif args.cmd == "json-get":
        value = load_json(args.file)
        for part in args.key.split("."):
            value = value[part]
        print(value if isinstance(value, str) else json.dumps(value))
    elif args.cmd == "check-sft":
        check_sft_tables(args.config)
    elif args.cmd == "reuse-stages":
        reuse_stages(Path(args.from_run), Path(args.config), args.num_processes)
    elif args.cmd == "summary":
        run_dir = Path(args.run_dir)
        summary = build_summary(
            run_dir, Path(args.config), args.base_config, args.overrides, Path(args.cand_dir)
        )
        save_json(summary, run_dir / "summary.json")
        print(json.dumps({k: summary[k] for k in ("run_name", "val", "test")}, sort_keys=True))
    elif args.cmd == "verify-run":
        verify_run(
            Path(args.run_dir), Path(args.cand_dir), args.k, args.n_items, args.splits,
            Path(args.data_dir) if args.data_dir else None, args.shards, args.selection,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
