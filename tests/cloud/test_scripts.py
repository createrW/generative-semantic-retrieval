"""Cloud packaging: shell syntax, sweep matrix, config overrides, bundle contents, notebook."""

from __future__ import annotations

import importlib.util
import itertools
import json
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from genrec.common.io import save_json
from genrec.sft.build_dataset import main as build_main
from genrec.sft.train import _validate_cfg

REPO = Path(__file__).resolve().parents[2]
CLOUD = REPO / "scripts" / "cloud"
SHELL_SCRIPTS = sorted(
    [*REPO.glob("scripts/*.sh"), *CLOUD.glob("*.sh"), *(REPO / "scripts/slurm").glob("*.sh"),
     *(REPO / "scripts/slurm").glob("*.sbatch")]
)
SMOKE_CONFIG = str(REPO / "configs" / "sft_smoke.yaml")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


tools = _load("pipeline_tools", CLOUD / "pipeline_tools.py")
MATRIX = REPO / "scripts" / "carc" / "matrix.txt"


# ------------------------------------------------------------------------------ shell scripts
@pytest.mark.parametrize("script", SHELL_SCRIPTS, ids=lambda p: str(p.relative_to(REPO)))
def test_shell_syntax(script):
    result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_expected_scripts_exist_and_are_executable():
    for rel in (
        "scripts/smoke_e2e.sh", "scripts/cloud/run_pipeline.sh", "scripts/cloud/pack_bundle.sh",
        "scripts/cloud/collect_results.sh", "scripts/cloud/sweep_report.py",
        "scripts/cloud/pipeline_tools.py",
        "scripts/slurm/setup_env.sh", "scripts/slurm/sft_run.sbatch",
        "scripts/slurm/sft_sweep.sbatch", "scripts/slurm/sft_ddp.sbatch",
    ):
        assert (REPO / rel).is_file(), rel


def test_no_hard_coded_user_paths_and_placeholders_marked():
    pattern = re.compile(r"/home/\w+|/Users/\w+|/scratch\d*/\w+|/project\d*/\w+")
    for script in [*SHELL_SCRIPTS, MATRIX]:
        text = script.read_text()
        assert not pattern.search(text), f"{script}: hard-coded path {pattern.search(text)}"
    for sbatch in (REPO / "scripts/slurm").glob("*.sbatch"):
        text = sbatch.read_text()
        assert "#SBATCH --account=<project_id>" in text and "#SBATCH --partition=gpu" in text
        assert "PLACEHOLDER" in text, f"{sbatch} must say which lines are placeholders"
        assert "source" in text and "scripts/cloud/run_pipeline.sh" in text


def test_run_pipeline_rejects_bad_usage():
    script = str(CLOUD / "run_pipeline.sh")
    no_args = subprocess.run(["bash", script], capture_output=True, text=True)
    assert no_args.returncode == 2 and "Usage" in no_args.stdout
    bad = subprocess.run(
        ["bash", script, SMOKE_CONFIG], capture_output=True, text=True, env={
            "PATH": "/usr/bin:/bin", "EVAL_SPLITS": "val train"},
    )
    assert bad.returncode == 2 and "EVAL_SPLITS" in bad.stderr


# ------------------------------------------------------------------------------------ overrides
def test_apply_overrides_supports_list_indices_and_types():
    cfg = OmegaConf.load(REPO / "configs" / "sft_warmup_full.yaml")
    overrides = ["stages.1.lr=5.0e-5", "train.grad_accum_steps=8", "resume=false"]
    out = tools.apply_overrides(cfg, overrides)
    assert out.stages[1].lr == 5.0e-5 and out.stages[0].lr == 1.0e-3
    assert out.train.grad_accum_steps == 8 and out.resume is False
    assert cfg.stages[1].lr == 1.0e-4, "the input config must not be mutated"


def test_apply_overrides_rejects_typos_but_allows_explicit_additions():
    cfg = OmegaConf.load(REPO / "configs" / "sft_smoke.yaml")
    with pytest.raises(ValueError, match="does not exist"):
        tools.apply_overrides(cfg, ["train.per_device_batchsize=4"])
    with pytest.raises(ValueError, match="key=value"):
        tools.apply_overrides(cfg, ["oops"])
    with pytest.raises(ValueError, match="does not exist"):
        tools.apply_overrides(cfg, ["stages.9.lr=1"])  # list index out of range
    assert tools.apply_overrides(cfg, ["+extra=3"]).extra == 3


def test_materialize_keeps_interpolations_and_get_resolves_them(tmp_path):
    out = tmp_path / "run"
    path = tools.materialize(SMOKE_CONFIG, [f"output_dir={out}", "stages.1.lr=0.5"])
    assert path == out / "pipeline_config.yaml"
    assert "${output_dir}/last" in path.read_text()
    assert tools.get_key(path, "diagnose.out_dir") == f"{out}/diagnostics"
    assert OmegaConf.load(path).stages[1].lr == 0.5


# ------------------------------------------------------------------------------ sweep matrix
def matrix_rows() -> list[dict]:
    """`<run> <splits> <effective batch> <config> [overrides]` rows of scripts/carc/matrix.txt."""
    rows = []
    for line in MATRIX.read_text().splitlines():
        tokens = shlex.split(line, comments=True)
        if tokens:
            run, splits, effective, config, *overrides = tokens
            rows.append({"run": run, "splits": splits, "effective": int(effective),
                         "config": config, "overrides": overrides})
    return rows


def test_slurm_sweep_reads_the_shared_matrix_and_every_row_resolves():
    """scripts/slurm/sft_sweep.sbatch is the generic fallback of scripts/carc/sweep.sbatch: one
    matrix, one row format. Every row names an existing config and overrides that apply to it."""
    rows = matrix_rows()
    sbatch = (REPO / "scripts/slurm/sft_sweep.sbatch").read_text()
    assert "scripts/carc/matrix.txt" in sbatch and "sweep_matrix" not in sbatch
    assert f"#SBATCH --array=0-{len(rows) - 1}\n" in sbatch
    assert not (REPO / "scripts/slurm/sweep_matrix.txt").exists()
    assert not (CLOUD / "select_best.py").exists()
    names = [r["run"] for r in rows]
    assert len(set(names)) == len(names), f"run names must be unique: {names}"
    for row in rows:
        assert (REPO / row["config"]).is_file(), row["config"]
        assert row["splits"] in ("val", "val,test"), row
        cfg = tools.apply_overrides(OmegaConf.load(REPO / row["config"]), row["overrides"])
        _validate_cfg(cfg)
        assert cfg.stages[-1].save_every_epoch is True, f"{row['run']}: epochs not kept"
        if "stages.1.lr" in " ".join(row["overrides"]):
            assert row["splits"] == "val", f"{row['run']}: a learning-rate row never touches test"


def test_slurm_sweep_derives_accumulation_and_forwards_the_row(tmp_path):
    """Run the real sbatch body with `run_pipeline.sh` replaced by a recorder (no cluster)."""
    root = tmp_path / "repo"
    (root / "scripts" / "slurm").mkdir(parents=True)
    (root / "scripts" / "cloud").mkdir()
    (root / "scripts" / "carc").mkdir()
    (root / "configs").mkdir()
    shutil.copy(REPO / "scripts/slurm/sft_sweep.sbatch", root / "scripts/slurm/sft_sweep.sbatch")
    shutil.copy(MATRIX, root / "scripts/carc/matrix.txt")
    for config in {r["config"] for r in matrix_rows()}:
        (root / config).write_text("")
    (root / "scripts/slurm/common.sh").write_text("# stub\n")
    (root / "scripts/cloud/run_pipeline.sh").write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$RECORD"\n'
        'echo "EVAL_SPLITS=$EVAL_SPLITS NUM_GPUS=$NUM_GPUS SELECT=$SELECT_CHECKPOINT"'
        ' >> "$RECORD"\n'
    )
    rows = matrix_rows()

    calls = itertools.count()

    def submit(index: int, **env):
        record = tmp_path / f"record{next(calls)}"
        full_env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "SLURM_ARRAY_TASK_ID": str(index),
                    "GENREC_DIR": str(root), "RECORD": str(record), **env}
        proc = subprocess.run(
            ["bash", str(root / "scripts/slurm/sft_sweep.sbatch")], capture_output=True, text=True,
            cwd=root, env=full_env,
        )
        return proc, record.read_text().splitlines() if record.exists() else []

    final = next(i for i, r in enumerate(rows) if r["run"] == "warmup_full")
    proc, got = submit(final)
    assert proc.returncode == 0, proc.stderr
    assert got[0] == "configs/sft_warmup_full.yaml"
    assert got[1] == "output_dir=outputs/sft/warmup_full"
    assert "train.per_device_batch_size=16" in got and "train.grad_accum_steps=16" in got
    assert "stages.1.save_every_epoch=true" in got
    assert got[-1] == "EVAL_SPLITS=val test NUM_GPUS=1 SELECT=epochs"

    big = next(i for i, r in enumerate(rows) if r["effective"] == 512)  # effective batch 512
    _, got = submit(big)
    assert "train.grad_accum_steps=32" in got
    assert got[1] == f"output_dir=outputs/sft/{rows[big]['run']}"
    _, got = submit(big, PER_DEVICE_BATCH="64")
    assert "train.per_device_batch_size=64" in got and "train.grad_accum_steps=8" in got
    sensitivity = next(i for i, r in enumerate(rows) if r["splits"] == "val")
    _, got = submit(sensitivity)
    assert got[-1].startswith("EVAL_SPLITS=val NUM_GPUS=1")
    _, got = submit(final, EVAL_SPLITS_OVERRIDE="val", SELECT_CHECKPOINT="none")
    assert got[-1] == "EVAL_SPLITS=val NUM_GPUS=1 SELECT=none"
    for bad, needle in (
        ({"PER_DEVICE_BATCH": "48"}, "not divisible"),
        ({"PER_DEVICE_BATCH": "x"}, "integer"),
    ):
        proc, got = submit(final, **bad)
        assert proc.returncode == 1 and needle in proc.stderr and got == []
    proc, _ = submit(len(rows))
    assert proc.returncode == 1 and f"no row {len(rows)}" in proc.stderr


def test_sbatch_row_extraction_matches_the_python_parser():
    """The sbatch picks array index i with sed/grep; it must agree with the python reading."""
    for i, row in enumerate(matrix_rows()):
        cmd = f"sed -e 's/#.*$//' {MATRIX} | grep -v -E '^[[:space:]]*$' | sed -n '{i + 1}p'"
        line = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout
        assert line.split() == [row["run"], row["splits"], str(row["effective"]), row["config"],
                                *row["overrides"]]


def test_ddp_sbatch_no_longer_asks_for_an_eight_gpu_node():
    text = (REPO / "scripts/slurm/sft_ddp.sbatch").read_text()
    assert "gpu:a100:8" not in text and 'NGPU="${NGPU:-2}"' in text
    assert "#SBATCH --gres=gpu:a100:2" in text and "no 8-GPU node" in text


# ------------------------------------------------------------- run_pipeline.sh orchestration
FAKE_PYTHON = """#!{python}
\"\"\"Stand-in for `python`: records every genrec module call and fakes its output files.\"\"\"
import json, os, runpy, sys
from pathlib import Path

args = sys.argv[1:]
mods = [i for i, a in enumerate(args[:-1]) if a == "-m" and args[i + 1].startswith("genrec.")]
if not mods:  # `python scripts/cloud/pipeline_tools.py ...` runs for real
    sys.argv = args
    runpy.run_path(args[0], run_name="__main__")
    sys.exit(0)
module, rest = args[mods[-1] + 1], args[mods[-1] + 2:]
launcher = " ".join(args[: mods[-1]])
kv = dict(a.split("=", 1) for a in rest if "=" in a and not a.startswith("--"))
cfg_path = rest[rest.index("--config") + 1]
from omegaconf import OmegaConf
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({{"module": module, "launcher": launcher, "kv": kv, "config": cfg_path,
                        "cuda": os.environ.get("CUDA_VISIBLE_DEVICES")}}) + "\\n")
if os.environ.get("FAKE_FAIL") == module:
    print("injected failure", file=sys.stderr)
    sys.exit(3)
if module == "genrec.sft.train":
    cfg = OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True)
    out = Path(cfg["output_dir"])
    stages = []
    for st in cfg["stages"]:
        (out / f"stage_{{st['name']}}").mkdir(parents=True, exist_ok=True)
        (out / f"stage_{{st['name']}}" / "genrec_meta.json").write_text("{{}}")
        stages.append({{"stage": st["name"], "seconds": 1.0, "optimizer_steps": 2}})
    (out / "last").mkdir(exist_ok=True)
    (out / "last" / "genrec_meta.json").write_text("{{}}")
    (out / "metrics.json").write_text(json.dumps({{
        "final_val_subset_eval": {{"acc_all4": 0.1}}, "stages": stages, "n_processes": 1,
        "seconds_total": 2.0, "lr_seen": [st["lr"] for st in cfg["stages"]]}}))
elif module == "genrec.sft.diagnose":
    cfg = OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True)
    out = Path(cfg["diagnose"]["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    conc = {{"effective_codes": 3.0, "top1_share": 0.5}}
    lv = {{"acc_within_level": 0.5, "pred_concentration": conc, "target_concentration": conc,
           "kl_pred_to_target": 0.1}}
    (out / "diagnostics.json").write_text(json.dumps({{
        "split": "val", "n_samples": 5, "acc_all4_teacher_forcing": 0.1, "popularity_hr50": 0.01,
        "levels": {{"a": lv}}}}))
elif module == "genrec.infer.generate":
    out = Path(kv["output_dir"]); out.mkdir(parents=True, exist_ok=True)
    n, i = int(kv.get("num_shards", 1)), int(kv.get("shard_id", 0))
    name = kv["split"] + (".parquet" if n == 1 or kv.get("merge") == "true"
                          else f".shard{{i}}of{{n}}.parquet")
    import numpy as np
    import pandas as pd
    ref = pd.read_parquet(Path(kv["data_dir"]) / "sft" / (kv["split"] + ".parquet"),
                          columns=["user_idx", "target"])
    if name.endswith(".parquet") and ".shard" in name:
        ref = ref.iloc[i::n]
    k = int(kv["num_beams"])
    ref["cand_items"] = [np.arange(k, dtype=np.int32) + u for u in ref["user_idx"]]
    ref.to_parquet(out / name)
elif module == "genrec.infer.evaluate":
    import pandas as pd
    out = Path(kv["output_dir"])
    n = len(pd.read_parquet(out / (kv["split"] + ".parquet")))
    (out / f"{{kv['split']}}.metrics.json").write_text(json.dumps({{"HR@50": 0.2, "n_samples": n}}))
"""


def _fake_pipeline(tmp_path: Path, data_dir: Path, **extra_env):
    """Run run_pipeline.sh with the fake interpreter -> (process, calls, run_dir, cand_dir)."""
    fake = tmp_path / "fakepython"
    if not fake.exists():
        fake.write_text(FAKE_PYTHON.format(python=sys.executable))
        fake.chmod(0o755)
    log = tmp_path / "calls.jsonl"
    log.unlink(missing_ok=True)
    run, cand = tmp_path / "outputs" / "sft" / "fake", tmp_path / "cand"
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "PYTHON": str(fake), "FAKE_LOG": str(log),
           "DATA_DIR": str(data_dir), "CAND_ROOT": str(cand), "NUM_GPUS": "2", "NUM_BEAMS": "5",
           "HOME": str(tmp_path)}
    env.update(extra_env)
    proc = subprocess.run(
        ["bash", str(CLOUD / "run_pipeline.sh"), SMOKE_CONFIG, f"output_dir={run}",
         "stages.1.lr=0.5"],
        capture_output=True, text=True, env=env,
    )
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return proc, calls, run, cand / "fake"


def test_run_pipeline_shards_over_visible_gpus_and_evaluates_only_requested_splits(
    bundle_data, tmp_path
):
    proc, calls, run, cand = _fake_pipeline(
        tmp_path, bundle_data, EVAL_SPLITS="val", CUDA_VISIBLE_DEVICES="4,7"
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    def by(module):
        return [c for c in calls if c["module"] == module]

    assert len(by("genrec.sft.train")) == 1 and len(by("genrec.sft.diagnose")) == 1
    gen = by("genrec.infer.generate")
    shards = sorted((c for c in gen if "shard_id" in c["kv"]), key=lambda c: c["kv"]["shard_id"])
    assert [(c["kv"]["shard_id"], c["kv"]["num_shards"], c["cuda"]) for c in shards] == [
        ("0", "2", "4"), ("1", "2", "7")], "one shard per visible GPU, honouring the id list"
    merge = [c for c in gen if c["kv"].get("merge") == "true"]
    assert len(merge) == 1 and gen.index(merge[0]) == len(gen) - 1, "merge runs after the shards"
    assert all(c["kv"]["split"] == "val" for c in gen), "test must not be generated"
    assert [c["kv"]["split"] for c in by("genrec.infer.evaluate")] == ["val"]
    assert by("genrec.sft.train")[0]["kv"] == {}, "overrides travel in the effective config"
    assert json.loads((run / "metrics.json").read_text())["lr_seen"] == [0.01, 0.5]
    summary = json.loads((run / "summary.json").read_text())
    assert summary["val"]["n_samples"] == 200 and summary["test"] is None
    assert summary["overrides"] == [f"output_dir={run}", "stages.1.lr=0.5"]
    assert not (cand / "test.parquet").exists()


def test_run_pipeline_is_resumable_and_test_can_be_added_later(bundle_data, tmp_path):
    first, calls, run, cand = _fake_pipeline(tmp_path, bundle_data, EVAL_SPLITS="val")
    assert first.returncode == 0, first.stdout + first.stderr
    again, calls, _, _ = _fake_pipeline(tmp_path, bundle_data, EVAL_SPLITS="val")
    assert again.returncode == 0 and calls == [], "a finished run must not call any step again"
    assert again.stdout.count("skipped") == 4  # build_dataset, train, diagnose, val
    test_only, calls, _, _ = _fake_pipeline(tmp_path, bundle_data, EVAL_SPLITS="test")
    assert test_only.returncode == 0, test_only.stdout + test_only.stderr
    mods = {c["module"] for c in calls}
    assert mods == {"genrec.infer.generate", "genrec.infer.evaluate"}, mods
    assert {c["kv"]["split"] for c in calls} == {"test"}
    assert json.loads((run / "summary.json").read_text())["test"] is not None


def test_run_pipeline_resumes_training_stagewise_only_when_metrics_missing(bundle_data, tmp_path):
    ok, _, run, _ = _fake_pipeline(tmp_path, bundle_data, EVAL_SPLITS="val")
    assert ok.returncode == 0
    (run / "metrics.json").unlink()  # a killed run has no metrics.json: training is called again
    _, calls, _, _ = _fake_pipeline(tmp_path, bundle_data, EVAL_SPLITS="val")
    assert [c["module"] for c in calls] == ["genrec.sft.train"]


def test_run_pipeline_stops_at_the_failing_step_with_a_clear_message(bundle_data, tmp_path):
    proc, calls, run, _ = _fake_pipeline(tmp_path, bundle_data, FAKE_FAIL="genrec.sft.train")
    assert proc.returncode == 1
    assert "step 'train' FAILED" in proc.stderr and "train.log" in proc.stderr
    assert [c["module"] for c in calls] == ["genrec.sft.train"], "nothing may run after a failure"
    assert not (run / "summary.json").exists()


def test_run_pipeline_failing_generation_shard_aborts_before_the_merge(bundle_data, tmp_path):
    proc, calls, _, _ = _fake_pipeline(
        tmp_path, bundle_data, FAKE_FAIL="genrec.infer.generate", EVAL_SPLITS="val"
    )
    assert proc.returncode == 1 and "generation shard" in proc.stderr
    assert not [c for c in calls if c["kv"].get("merge") == "true"]
    assert not [c for c in calls if c["module"] == "genrec.infer.evaluate"]


def test_verify_run_catches_every_skipped_or_broken_step(bundle_data, tmp_path):
    """verify-run is what smoke_e2e.sh relies on: it must fail when any step did not happen."""
    proc, _, run, cand = _fake_pipeline(tmp_path, bundle_data, EVAL_SPLITS="val test")
    assert proc.returncode == 0, proc.stdout + proc.stderr

    def verify(**kw):
        tools.verify_run(run, cand, 5, 1000, ["val", "test"], bundle_data, shards=2, **kw)

    verify()  # the complete run passes
    timings = run / "logs" / "timings.tsv"
    good_timings = timings.read_text()
    timings.write_text("".join(
        ln for ln in good_timings.splitlines(keepends=True) if not ln.startswith("merge_test")))
    with pytest.raises(AssertionError, match="merge_test"):
        verify()
    timings.write_text(good_timings)
    shutil.rmtree(run / "stage_emb_warmup")
    with pytest.raises(AssertionError, match="stage_emb_warmup"):
        verify()
    (run / "stage_emb_warmup").mkdir()
    (run / "stage_emb_warmup" / "genrec_meta.json").write_text("{}")
    diag = json.loads((run / "summary.json").read_text())["diagnostics"]["path"]
    Path(diag).unlink()
    with pytest.raises(AssertionError, match="diagnostics"):
        verify()
    Path(diag).write_text("{}")
    import pandas as pd

    df = pd.read_parquet(cand / "val.parquet")
    df.iloc[:-1].to_parquet(cand / "val.parquet")  # a truncated (not full-split) candidate file
    with pytest.raises(AssertionError, match="n_samples"):
        verify()
    df.iloc[::-1].reset_index(drop=True).to_parquet(cand / "val.parquet")  # wrong order
    with pytest.raises(AssertionError, match="user order"):
        verify()


def test_run_pipeline_accelerate_launcher_passes_gpu_count(bundle_data, tmp_path):
    proc, calls, _, _ = _fake_pipeline(
        tmp_path, bundle_data, LAUNCHER="accelerate", NUM_GPUS="2", EVAL_SPLITS="val"
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    train = [c for c in calls if c["module"] == "genrec.sft.train"][0]
    assert "accelerate.commands.launch" in train["launcher"]
    assert "--num_processes 2" in train["launcher"] and "--multi_gpu" in train["launcher"]


# ----------------------------------------------------------------------------- sft table check
def test_check_sft_tables_detects_stale_max_history(tmp_path):
    cfg = tools.materialize(SMOKE_CONFIG, [f"output_dir={tmp_path}/run", f"data_dir={tmp_path}/d"])
    (tmp_path / "d" / "sft").mkdir(parents=True)
    save_json({"max_history": 4}, tmp_path / "d" / "sft" / "stats.json")
    tools.check_sft_tables(cfg)  # smoke config uses max_history 4
    save_json({"max_history": 20}, tmp_path / "d" / "sft" / "stats.json")
    with pytest.raises(ValueError, match="max_history=20"):
        tools.check_sft_tables(cfg)


def test_summary_of_an_unfinished_run_has_null_sections(tmp_path):
    cfg = tools.materialize(SMOKE_CONFIG, [f"output_dir={tmp_path}/run"])
    s = tools.build_summary(tmp_path / "run", cfg, "configs/sft_smoke.yaml", [], tmp_path / "c")
    assert s["run_name"] == "run" and s["train"] is None and s["diagnostics"] is None
    assert s["val"] is None and s["test"] is None and s["candidates"] == {}


# --------------------------------------------------------------------------------- bundle
@pytest.fixture(scope="module")
def bundle_data(synthetic_data_dir, tmp_path_factory) -> Path:
    """Synthetic data dir with everything pack_bundle.sh requires."""
    d = tmp_path_factory.mktemp("bundle_data")
    shutil.copytree(synthetic_data_dir, d, dirs_exist_ok=True)
    build_main(["--config", SMOKE_CONFIG, f"data_dir={d}"])
    save_json({"note": "synthetic"}, d / "sid" / "stats.json")
    return d


def _pack(data_dir: Path, out: Path):
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "DATA_DIR": str(data_dir), "OUT": str(out)}
    return subprocess.run(
        ["bash", str(CLOUD / "pack_bundle.sh")], capture_output=True, text=True, env=env
    )


def test_pack_bundle_contents_size_and_checksum(bundle_data, tmp_path):
    out = tmp_path / "b.tar.gz"
    result = _pack(bundle_data, out)
    assert result.returncode == 0, result.stderr
    assert "sha256:" in result.stdout and "size:" in result.stdout
    digest = (tmp_path / "b.tar.gz.sha256").read_text().split()[0]
    assert digest in result.stdout
    with tarfile.open(out) as tar:
        names = set(tar.getnames())
    top = "genrec_cloud/"
    required = [
        "src/genrec/sft/train.py", "src/genrec/infer/generate.py", "src/genrec/testing.py",
        "configs/sft_warmup_full.yaml", "configs/infer.yaml", "scripts/cloud/run_pipeline.sh",
        "scripts/smoke_e2e.sh", "scripts/slurm/sft_sweep.sbatch", "tests/conftest.py",
        "pyproject.toml", "requirements.txt", "requirements.lock", "BUNDLE_MANIFEST.txt",
        "data/processed/sequences.parquet", "data/processed/users.parquet",
        "data/processed/items.parquet", "data/processed/stats.json", "data/sid/sid.npy",
        "data/sid/stats.json", "data/sft/train.parquet", "data/sft/val.parquet",
        "data/sft/test.parquet", "data/sft/stats.json",
    ]
    for rel in required:
        assert top + rel in names, rel
    assert not [n for n in names if "__pycache__" in n or n.endswith(".pyc")]
    assert not [n for n in names if "/images/" in n or n.endswith("text_emb.npy")]
    assert out.stat().st_size < 100 * 1024 * 1024


def test_pack_bundle_is_reproducible(bundle_data, tmp_path):
    a, b = tmp_path / "a.tar.gz", tmp_path / "b.tar.gz"
    assert _pack(bundle_data, a).returncode == 0 and _pack(bundle_data, b).returncode == 0
    assert a.read_bytes() == b.read_bytes()


def test_pack_bundle_fails_clearly_when_data_is_missing(bundle_data, tmp_path):
    broken = tmp_path / "broken"
    shutil.copytree(bundle_data, broken)
    (broken / "sid" / "sid.npy").unlink()
    (broken / "sft" / "val.parquet").unlink()
    out = tmp_path / "x.tar.gz"
    result = _pack(broken, out)
    assert result.returncode == 1 and not out.exists()
    assert "MISSING" in result.stderr and "sid/sid.npy" in result.stderr
    assert "sft/val.parquet" in result.stderr and "refusing" in result.stderr


def test_pack_bundle_fails_above_size_limit(bundle_data, tmp_path):
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "DATA_DIR": str(bundle_data),
           "OUT": str(tmp_path / "s.tar.gz"), "BUNDLE_MAX_MB": "0"}
    result = subprocess.run(
        ["bash", str(CLOUD / "pack_bundle.sh")], capture_output=True, text=True, env=env
    )
    assert result.returncode == 1 and "larger than" in result.stderr


@pytest.mark.slow
def test_fresh_extraction_passes_sft_and_infer_tests(bundle_data, tmp_path):
    """Acceptance check: extract the bundle elsewhere and run its own tests against its own src."""
    out = tmp_path / "b.tar.gz"
    assert _pack(bundle_data, out).returncode == 0
    with tarfile.open(out) as tar:
        tar.extractall(tmp_path / "x", filter="data")
    root = tmp_path / "x" / "genrec_cloud"
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "PYTHONPATH": str(root / "src"),
           "HOME": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/sft", "tests/infer", "-p", "no:cacheprovider"],
        cwd=root, capture_output=True, text=True, env=env,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-2000:]
    where = subprocess.run(
        [sys.executable, "-c", "import genrec; print(genrec.__file__)"],
        cwd=root, capture_output=True, text=True, env=env,
    ).stdout
    assert str(root / "src") in where, "extracted tests must import the extracted src"


@pytest.mark.slow
def test_smoke_e2e_script_runs_on_cpu():
    result = subprocess.run(
        ["bash", str(REPO / "scripts/smoke_e2e.sh")],
        capture_output=True, text=True, env={"PATH": "/usr/bin:/bin:/usr/local/bin",
                                             "PYTHON": sys.executable, "HOME": str(Path.home())},
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-2000:]
    assert "SMOKE OK" in result.stdout


# ------------------------------------------------------------------------------- notebook
def test_notebook_is_valid_nbformat4_and_calls_the_shared_scripts():
    nb = json.loads((REPO / "notebooks" / "colab_sft.ipynb").read_text())
    assert nb["nbformat"] == 4 and isinstance(nb["cells"], list) and nb["cells"]
    for cell in nb["cells"]:
        assert cell["cell_type"] in ("markdown", "code")
        assert isinstance(cell["source"], list) and cell["metadata"] == {}
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for needle in (
        "scripts/smoke_e2e.sh",
        "scripts/cloud/run_pipeline.sh configs/sft_warmup_full.yaml",
        "requirements.lock",
        "scripts/cloud/collect_results.sh",
        "nvidia-smi",
    ):
        assert needle in code, needle
    # no duplicated training logic: the notebook never imports genrec itself
    assert "import genrec" not in code and "from genrec" not in code
    try:
        import nbformat
    except ImportError:
        return
    nbformat.validate(nbformat.reads(json.dumps(nb), as_version=4))
