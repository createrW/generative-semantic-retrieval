"""Stage reuse between runs and the REUSE_STAGES_FROM / INFER_MAX_SAMPLES / current_step flags."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from genrec.common.io import load_json
from genrec.sft.build_dataset import main as build_main
from genrec.sft.loading import load_model_and_tokenizer
from genrec.sft.train import main as train_main

REPO = Path(__file__).resolve().parents[2]
CLOUD = REPO / "scripts" / "cloud"
SMOKE_CONFIG = str(REPO / "configs" / "sft_smoke.yaml")

_spec = importlib.util.spec_from_file_location("pipeline_tools_reuse", CLOUD / "pipeline_tools.py")
tools = importlib.util.module_from_spec(_spec)
sys.modules["pipeline_tools_reuse"] = tools
_spec.loader.exec_module(tools)  # type: ignore[union-attr]


def _make_run(tmp_path: Path, name: str, overrides=(), stages=("emb_warmup", "full_sft")) -> Path:
    """A fake finished run: effective config + `stage_<name>/genrec_meta.json` for `stages`."""
    run = tmp_path / name
    eff = tools.materialize(SMOKE_CONFIG, [f"output_dir={run}", *overrides])
    run.mkdir(exist_ok=True)
    (run / "progress.json").write_text(json.dumps({"num_processes": 1}))  # written by the trainer
    for st in stages:
        d = run / f"stage_{st}"
        d.mkdir(parents=True)
        (d / "genrec_meta.json").write_text("{}")
        (d / "model.safetensors").write_bytes(f"weights of {st}".encode())
    assert eff == run / "pipeline_config.yaml"
    return run


def _target(tmp_path: Path, overrides=()) -> tuple[Path, Path]:
    run = tmp_path / "target"
    return run, tools.materialize(SMOKE_CONFIG, [f"output_dir={run}", *overrides])


def test_identical_stages_are_copied_with_hard_links(tmp_path):
    src = _make_run(tmp_path, "src")
    run, eff = _target(tmp_path)
    assert tools.reuse_stages(src, eff) == ["emb_warmup", "full_sft"]
    for st in ("emb_warmup", "full_sft"):
        a = src / f"stage_{st}" / "model.safetensors"
        b = run / f"stage_{st}" / "model.safetensors"
        assert a.read_bytes() == b.read_bytes() and os.path.samefile(a, b)
    assert load_json(run / "reused_stages.json") == {
        "from_run": str(src),
        "stages": ["emb_warmup", "full_sft"],
    }
    assert not list(run.glob("*.tmp"))
    assert tools.reuse_stages(src, eff) == ["emb_warmup", "full_sft"]  # idempotent


def test_copy_falls_back_when_hard_links_are_impossible(tmp_path, monkeypatch):
    src = _make_run(tmp_path, "src")
    run, eff = _target(tmp_path)

    def no_link(*args, **kwargs):
        raise OSError("cross-device link")

    monkeypatch.setattr(tools.os, "link", no_link)
    assert tools.reuse_stages(src, eff) == ["emb_warmup", "full_sft"]
    a = src / "stage_full_sft" / "model.safetensors"
    b = run / "stage_full_sft" / "model.safetensors"
    assert a.read_bytes() == b.read_bytes() and not os.path.samefile(a, b)


@pytest.mark.parametrize(
    "override, reused",
    [
        ("stages.1.lr=0.123", ["emb_warmup"]),
        ("stages.1.epochs=3", ["emb_warmup"]),
        ("stages.0.lr=0.5", []),  # the first stage differs: nothing after it can be reused
        ("seed=7", []),
        ("model.sid_init=mean", []),
        ("data.max_history=3", []),
        ("data.max_train_samples=128", []),
        ("train.per_device_batch_size=8", []),
        ("train.grad_accum_steps=2", []),
        ("train.length_bucketing=false", []),
        ("train.max_grad_norm=0.5", []),
        ("train.mixed_precision=bf16", []),
        ("model.gradient_checkpointing=true", ["emb_warmup", "full_sft"]),  # speed switches only
        ("data.num_workers=2", ["emb_warmup", "full_sft"]),
        ("train.log_every=1", ["emb_warmup", "full_sft"]),
        ("train.checkpoint_every_epoch=false", ["emb_warmup", "full_sft"]),
    ],
)
def test_a_differing_setting_blocks_reuse_from_its_stage_on(tmp_path, override, reused):
    src = _make_run(tmp_path, "src")
    run, eff = _target(tmp_path, [override])
    assert tools.reuse_stages(src, eff) == reused
    assert sorted(p.name for p in run.glob("stage_*")) == sorted(f"stage_{s}" for s in reused)
    assert (run / "reused_stages.json").is_file() == bool(reused)


def _data(root: Path, sid: bytes = b"sid", train: bytes = b"train") -> Path:
    (root / "sid").mkdir(parents=True)
    (root / "sft").mkdir()
    (root / "sid" / "sid.npy").write_bytes(sid)
    (root / "sft" / "train.parquet").write_bytes(train)
    return root


@pytest.mark.parametrize(
    "other_sid, other_train, reused",
    [
        (b"sid", b"train", ["emb_warmup", "full_sft"]),  # other path, same content
        (b"other", b"train", []),  # different SID table
        (b"sid", b"other", []),  # different training table
    ],
)
def test_training_data_content_blocks_reuse_even_with_other_data_dir_path(
    tmp_path, other_sid, other_train, reused
):
    a = _data(tmp_path / "data_a")
    b = _data(tmp_path / "data_b", other_sid, other_train)
    src = _make_run(tmp_path, "src", [f"data_dir={a}"])
    _, eff = _target(tmp_path, [f"data_dir={b}"])
    assert tools.reuse_stages(src, eff) == reused


def test_unreadable_data_blocks_reuse_unless_the_path_is_the_same(tmp_path):
    src = _make_run(tmp_path, "src", [f"data_dir={tmp_path / 'gone_a'}"])
    _, eff = _target(tmp_path, [f"data_dir={tmp_path / 'gone_b'}"])
    assert tools.reuse_stages(src, eff) == []
    src2 = _make_run(tmp_path, "src2", [f"data_dir={tmp_path / 'gone_b'}"])
    assert tools.reuse_stages(src2, eff) == ["emb_warmup", "full_sft"]


def test_process_count_of_the_source_must_match(tmp_path, capsys):
    src = _make_run(tmp_path, "src")
    run, eff = _target(tmp_path)
    assert tools.reuse_stages(src, eff, num_processes=2) == []  # global batch would differ
    assert "1 process(es), this run uses 2" in capsys.readouterr().err
    assert not (run / "stage_emb_warmup").exists()
    (src / "progress.json").unlink()
    assert tools.reuse_stages(src, eff, num_processes=1) == []  # unknown count: refuse
    (src / "progress.json").write_text(json.dumps({"num_processes": 2}))
    assert tools.reuse_stages(src, eff, num_processes=2) == ["emb_warmup", "full_sft"]


def test_model_name_blocks_reuse(tmp_path):
    src = _make_run(tmp_path, "src")
    _, eff = _target(tmp_path, ["model.name=other"])
    assert tools.reuse_stages(src, eff) == []


def test_unfinished_source_missing_config_and_existing_target_stage(tmp_path, capsys):
    src = _make_run(tmp_path, "src", stages=("emb_warmup",))  # full_sft not finished
    run, eff = _target(tmp_path)
    assert tools.reuse_stages(src, eff) == ["emb_warmup"]
    assert tools.reuse_stages(tmp_path / "nowhere", eff) == []
    assert "nothing reused" in capsys.readouterr().err

    other = tmp_path / "other"
    other_eff = tools.materialize(SMOKE_CONFIG, [f"output_dir={other}"])
    (other / "stage_emb_warmup").mkdir()  # trained here: nothing may be copied over it or after it
    (other / "stage_emb_warmup" / "genrec_meta.json").write_text("{}")
    assert tools.reuse_stages(_make_run(tmp_path, "src2"), other_eff) == []
    assert not (other / "stage_full_sft").exists()


def test_leftover_tmp_copy_is_replaced(tmp_path):
    src = _make_run(tmp_path, "src")
    run, eff = _target(tmp_path)
    (run / "stage_emb_warmup.tmp").mkdir()
    (run / "stage_emb_warmup.tmp" / "junk").write_text("half a copy")
    assert tools.reuse_stages(src, eff) == ["emb_warmup", "full_sft"]
    assert not (run / "stage_emb_warmup" / "junk").exists()


def test_cli_and_summary_record_reused_stages(tmp_path):
    src = _make_run(tmp_path, "src")
    run, eff = _target(tmp_path, ["stages.1.lr=0.2"])
    proc = subprocess.run(
        [sys.executable, str(CLOUD / "pipeline_tools.py"), "reuse-stages", "--from-run", str(src),
         "--config", str(eff)],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0 and "stage_emb_warmup" in proc.stdout, proc.stderr
    summary = tools.build_summary(run, eff, SMOKE_CONFIG, [], tmp_path / "cand")
    assert summary["reused_stages"] == {"from_run": str(src), "stages": ["emb_warmup"]}
    plain = tools.build_summary(src, src / "pipeline_config.yaml", SMOKE_CONFIG, [], tmp_path)
    assert plain["reused_stages"] is None


# --------------------------------------------------------------- the real trainer skips them
@pytest.fixture(scope="module")
def data_dir(synthetic_data_dir, tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("reuse_data")
    shutil.copytree(synthetic_data_dir, d, dirs_exist_ok=True)
    build_main(["--config", SMOKE_CONFIG, f"data_dir={d}"])
    return d


def test_trainer_skips_reused_stages_and_trains_the_rest(data_dir, tmp_path):
    src = tmp_path / "src"
    src_eff = tools.materialize(SMOKE_CONFIG, [f"output_dir={src}", f"data_dir={data_dir}"])
    train_main(["--config", str(src_eff)])
    run = tmp_path / "target"
    eff = tools.materialize(
        SMOKE_CONFIG, [f"output_dir={run}", f"data_dir={data_dir}", "stages.1.lr=0.002"]
    )
    assert tools.reuse_stages(src, eff) == ["emb_warmup"]
    train_main(["--config", str(eff)])
    rows = [json.loads(x) for x in (run / "train_log.jsonl").read_text().splitlines()]
    assert {r["stage"] for r in rows if "stage" in r} == {"full_sft"}  # warm-up was not trained
    metrics = load_json(run / "metrics.json")
    assert [s["stage"] for s in metrics["stages"]] == ["emb_warmup", "full_sft"]
    cpu = torch.device("cpu")
    a = load_model_and_tokenizer(src / "stage_emb_warmup", cpu, dtype="fp32")[1].state_dict()
    b = load_model_and_tokenizer(run / "stage_emb_warmup", cpu, dtype="fp32")[1].state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    full_src = load_model_and_tokenizer(src / "last", cpu, dtype="fp32")[1].state_dict()
    full_run = load_model_and_tokenizer(run / "last", cpu, dtype="fp32")[1].state_dict()
    assert not all(torch.equal(full_src[k], full_run[k]) for k in full_src)  # other lr


# ----------------------------------------------------------------------- run_pipeline.sh flags
FAKE_PYTHON = """#!{python}
import json, os, runpy, sys
from pathlib import Path

args = sys.argv[1:]
mods = [i for i, a in enumerate(args[:-1]) if a == "-m" and args[i + 1].startswith("genrec.")]
if not mods:
    sys.argv = args
    runpy.run_path(args[0], run_name="__main__")
    sys.exit(0)
module, rest = args[mods[-1] + 1], args[mods[-1] + 2:]
kv = dict(a.split("=", 1) for a in rest if "=" in a and not a.startswith("--"))
cfg_path = rest[rest.index("--config") + 1]
from omegaconf import OmegaConf
cfg = OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True)
out = Path(cfg["output_dir"])
step_file = out / "logs" / "current_step"
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({{"module": module, "kv": kv,
        "current_step": step_file.read_text() if step_file.exists() else None}}) + "\\n")
if os.environ.get("FAKE_FAIL") == module:
    sys.exit(3)
if module == "genrec.sft.train":
    trained = []
    for st in cfg["stages"]:
        d = out / f"stage_{{st['name']}}"
        if not (d / "genrec_meta.json").exists():
            d.mkdir(parents=True, exist_ok=True)
            (d / "genrec_meta.json").write_text("{{}}")
            trained.append(st["name"])
    (out / "last").mkdir(exist_ok=True)
    (out / "last" / "genrec_meta.json").write_text("{{}}")
    (out / "metrics.json").write_text(json.dumps({{
        "final_val_subset_eval": {{}}, "stages": [], "trained": trained}}))
"""


def _pipeline(tmp_path: Path, run: Path, extra_env: dict, overrides=()):
    fake = tmp_path / "fakepython"
    if not fake.exists():
        fake.write_text(FAKE_PYTHON.format(python=sys.executable))
        fake.chmod(0o755)
    log = tmp_path / "calls.jsonl"
    log.unlink(missing_ok=True)
    data = tmp_path / "data"
    (data / "sft").mkdir(parents=True, exist_ok=True)
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "PYTHON": str(fake), "FAKE_LOG": str(log),
           "DATA_DIR": str(data), "CAND_ROOT": str(tmp_path / "cand"), "NUM_GPUS": "1",
           "NUM_BEAMS": "5", "EVAL_SPLITS": "val", "HOME": str(tmp_path), **extra_env}
    proc = subprocess.run(
        ["bash", str(CLOUD / "run_pipeline.sh"), SMOKE_CONFIG, f"output_dir={run}", *overrides],
        capture_output=True, text=True, env=env,
    )
    calls = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    return proc, calls


def test_pipeline_reuses_stages_and_marks_the_current_step(tmp_path):
    src = _make_run(tmp_path, "src", [f"data_dir={tmp_path / 'data'}"])
    run = tmp_path / "target"
    proc, calls = _pipeline(
        tmp_path, run, {"REUSE_STAGES_FROM": str(src)}, overrides=["stages.1.lr=0.3"]
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "stage_emb_warmup <-" in proc.stdout
    assert load_json(run / "metrics.json")["trained"] == ["full_sft"]  # the warm-up was reused
    assert load_json(run / "reused_stages.json")["stages"] == ["emb_warmup"]
    assert load_json(run / "summary.json")["reused_stages"]["stages"] == ["emb_warmup"]
    train = next(c for c in calls if c["module"] == "genrec.sft.train")
    marker = train["current_step"].split()
    assert marker[0] == "train" and marker[1].isdigit()
    assert not (run / "logs" / "current_step").exists()  # removed after a successful pipeline
    # a finished run does not copy anything again
    again, calls = _pipeline(
        tmp_path, run, {"REUSE_STAGES_FROM": str(src)}, overrides=["stages.1.lr=0.3"]
    )
    assert again.returncode == 0 and ">>> reuse-stages" not in again.stdout
    assert "genrec.sft.train" not in [c["module"] for c in calls]  # training was skipped


def test_current_step_names_the_failed_step(tmp_path):
    run = tmp_path / "target"
    proc, _ = _pipeline(tmp_path, run, {"FAKE_FAIL": "genrec.sft.diagnose"})
    assert proc.returncode == 1 and "step 'diagnose' FAILED" in proc.stderr
    assert (run / "logs" / "current_step").read_text().split()[0] == "diagnose"


def test_infer_max_samples_limits_generation_and_evaluation_and_warns(tmp_path):
    run = tmp_path / "target"
    proc, calls = _pipeline(tmp_path, run, {"INFER_MAX_SAMPLES": "7"})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "INFER_MAX_SAMPLES=7" in proc.stderr and "TRUNCATED" in proc.stderr
    for module in ("genrec.infer.generate", "genrec.infer.evaluate"):
        assert [c["kv"].get("max_samples") for c in calls if c["module"] == module] == ["7"]
    diag = next(c for c in calls if c["module"] == "genrec.sft.diagnose")
    assert "max_samples" not in diag["kv"] and "diagnose.max_samples" in diag["kv"]
    bad, _ = _pipeline(tmp_path, tmp_path / "t2", {"INFER_MAX_SAMPLES": "ten"})
    assert bad.returncode == 2 and "INFER_MAX_SAMPLES" in bad.stderr
    plain, calls = _pipeline(tmp_path, tmp_path / "t3", {})
    assert plain.returncode == 0 and "TRUNCATED" not in plain.stderr
    assert all("max_samples" not in c["kv"] for c in calls)
