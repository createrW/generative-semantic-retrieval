"""Job files, the shared reader rules, shell syntax and the RUN_NAMES filter of collect_results.sh."""

from __future__ import annotations

import ast
import importlib.util
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
COLAB = ROOT / "scripts" / "colab"
JOBS = sorted((COLAB / "jobs").glob("*.job"))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


colabctl = _load("colabctl", COLAB / "colabctl.py")
INVALID_JOBS = _load("jobcases", Path(__file__).with_name("jobcases.py")).INVALID_JOBS
parse_job = colabctl.parse_job


def test_there_are_jobs_and_they_parse():
    assert len(JOBS) >= 9
    for path in JOBS:
        job = parse_job(path)
        assert job["RUN"] and (ROOT / job["CONFIG"]).is_file(), path.name


def test_names_are_unique_and_ordered():
    runs = [parse_job(p)["RUN"] for p in JOBS]
    assert len(set(runs)) == len(runs)
    assert [p.name for p in JOBS] == sorted(p.name for p in JOBS)


def test_overrides_exist_in_their_configs():
    for path in JOBS:
        job = parse_job(path)
        cfg = OmegaConf.load(ROOT / job["CONFIG"])
        for token in job.get("OVERRIDES", "").split():
            key = token.lstrip("+").split("=", 1)[0]
            assert OmegaConf.select(cfg, key, default="__missing__") != "__missing__", (path.name, key)


def test_test_set_discipline():
    by_run = {parse_job(p)["RUN"]: parse_job(p) for p in JOBS}
    # the pre-registered final recipe evaluates test once
    assert by_run["warmup_full"]["EVAL_SPLITS"] == "val test"
    # every other candidate for the final recipe (the learning-rate variants) is validation only
    for run, job in by_run.items():
        if run.startswith("warmup_full_"):
            assert job["EVAL_SPLITS"] == "val", run
    # baselines and ablations are never selected among
    for run in ("warmup_only", "naive_keep_init", "ablation_no_warmup", "baseline_lora"):
        assert by_run[run]["EVAL_SPLITS"] == "val test"
    # the rehearsal never touches test and never produces a result
    assert by_run["rehearsal"]["EVAL_SPLITS"] == "val"
    assert "INFER_MAX_SAMPLES" in by_run["rehearsal"]


def test_reused_runs_are_produced_by_an_earlier_job_that_keeps_its_stages():
    by_run = {parse_job(p)["RUN"]: (i, parse_job(p)) for i, p in enumerate(JOBS)}
    for run, (index, job) in by_run.items():
        source = job.get("REUSE_STAGES_FROM")
        if not source:
            continue
        src_run = source.rsplit("/", 1)[-1]
        assert src_run in by_run and by_run[src_run][0] < index, run
        assert "stages" in by_run[src_run][1]["KEEP"].split(), run


def test_accumulation_override():
    for per_device, expected in ((16, {"warmup_full": 16, "warmup_full_lr3e-4_bs512": 32}),
                                 (64, {"warmup_full": 4, "warmup_full_lr3e-4_bs512": 8})):
        for path in JOBS:
            job = parse_job(path)
            if job["RUN"] in expected:
                assert colabctl.accumulation(job, per_device) == expected[job["RUN"]]
    with pytest.raises(colabctl.JobError):
        colabctl.accumulation({"EFFECTIVE_BATCH": "256"}, 48)


@pytest.fixture
def tmp_repo(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "a.yaml").write_text("seed: 1\n")
    return tmp_path


@pytest.mark.parametrize("case_id,text", INVALID_JOBS, ids=[c[0] for c in INVALID_JOBS])
def test_python_reader_rejects_what_the_vm_reader_rejects(tmp_repo, case_id, text):
    path = tmp_repo / "10_x.job"
    path.write_text(text)
    with pytest.raises(colabctl.JobError):
        parse_job(path, tmp_repo)


def test_python_reader_accepts_a_full_valid_file(tmp_repo):
    path = tmp_repo / "10_x.job"
    path.write_text("# comment\n\nRUN=x\nCONFIG=configs/a.yaml\nOVERRIDES=stages.1.lr=3.0e-4  +a.b=c\n"
                    "EFFECTIVE_BATCH=512\nEVAL_SPLITS=val\nREUSE_STAGES_FROM=outputs/sft/base\n"
                    "KEEP=last stages\nINFER_MAX_SAMPLES=64\nDIAG_SAMPLES=64\nNUM_BEAMS=10")  # no final newline
    job = parse_job(path, tmp_repo)
    assert job["RUN"] == "x" and job["OVERRIDES"] == "stages.1.lr=3.0e-4  +a.b=c"
    assert job["NUM_BEAMS"] == "10"


def test_bad_job_file_names_are_rejected(tmp_repo):
    for name in ("x.txt", "a b.job", ".hidden.job", "../x.job"):
        path = tmp_repo / name.replace("/", "_")
        path.write_text("RUN=x\nCONFIG=configs/a.yaml\n")
        with pytest.raises(colabctl.JobError):
            parse_job(path, tmp_repo)


def test_the_vm_reader_accepts_every_shipped_job(vm):
    """Run the real queue on the real job files with a stub pipeline: every job must be accepted."""
    shutil.rmtree(vm.repo / "configs")
    shutil.copytree(ROOT / "configs", vm.repo / "configs")
    vm.session("ON_FAIL=continue\nPER_DEVICE_BATCH=16\n")
    for path in JOBS:
        shutil.copy(path, vm.ctl / "queue" / path.name)
    res = vm.run_queue(timeout=120)
    assert res.returncode == 0, res.stderr
    assert len(vm.stub_lines()) == len(JOBS)
    for path in JOBS:
        assert vm.marker(path.name, "done") is not None, path.name


# ------------------------------------------------------------------------------- shell scripts
@pytest.mark.parametrize("script", sorted(COLAB.glob("*.sh")) + [ROOT / "scripts/cloud/collect_results.sh"],
                         ids=lambda p: p.name)
def test_shell_syntax(script):
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_colab_dir_is_ignored_and_scripts_exist():
    assert "/.colab/" in (ROOT / ".gitignore").read_text().splitlines()
    for name in ("colabctl.py", "vm_setup.sh", "vm_queue.sh", "kernel_launcher.py", "vm_status.py",
                 "capture_env.py", "release_assignment.py"):
        assert (COLAB / name).is_file(), name


def test_scripts_import_only_the_standard_library_at_module_level():
    """The VM scripts run on the system Python before any environment exists."""
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    for name in ("colabctl.py", "kernel_launcher.py", "vm_status.py", "capture_env.py",
                 "release_assignment.py"):
        tree = ast.parse((COLAB / name).read_text(), name)
        for node in tree.body:  # module level only: google.colab / colab_cli are imported lazily
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mods = [node.module.split(".")[0]]
            else:
                continue
            for mod in mods:
                assert mod in stdlib, (name, mod)


def test_no_secret_material_is_referenced_by_the_tooling():
    for path in COLAB.glob("*"):
        if path.is_file():
            text = path.read_text()
            assert "python_keyring" not in text.replace("keyring file", ""), path.name
            assert "sessions.json" not in text, path.name


# --------------------------------------------------------------------- collect_results RUN_NAMES
@pytest.fixture
def results_repo(tmp_path):
    (tmp_path / "scripts" / "cloud").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/cloud/collect_results.sh", tmp_path / "scripts/cloud/collect_results.sh")
    for run in ("a", "b.v2"):
        d = tmp_path / "outputs" / "sft" / run
        for rel in ("summary.json", "metrics.json", "train_log.jsonl", "pipeline_config.yaml",
                    "logs/train.log", "diagnostics/diagnostics.json", "last/model.safetensors",
                    "stage_x/weights.bin"):
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            (d / rel).write_text(run)
        cand = tmp_path / "outputs" / "candidates" / run
        cand.mkdir(parents=True)
        (cand / "val.parquet").write_text("p")
        (cand / "val.metrics.json").write_text("{}")
    return tmp_path


def _collect(repo: Path, **env) -> tuple[subprocess.CompletedProcess, list[str]]:
    out = repo / "out.tar.gz"
    res = subprocess.run(["bash", str(repo / "scripts/cloud/collect_results.sh")],
                         env={**os.environ, "OUT": str(out), **env}, capture_output=True, text=True,
                         timeout=60, stdin=subprocess.DEVNULL)
    names = []
    if out.exists():
        with tarfile.open(out) as tar:
            names = sorted(tar.getnames())
    return res, names


def test_collect_results_default_packs_every_run(results_repo):
    res, names = _collect(results_repo)
    assert res.returncode == 0, res.stderr
    assert "outputs/sft/a/summary.json" in names and "outputs/sft/b.v2/logs/train.log" in names
    assert "outputs/candidates/b.v2/val.parquet" in names
    assert not any("last/" in n or "stage_x" in n for n in names)


def test_collect_results_run_names_filter(results_repo):
    res, names = _collect(results_repo, RUN_NAMES="a")
    assert res.returncode == 0, res.stderr
    assert sorted(names) == sorted([
        "outputs/sft/a/summary.json", "outputs/sft/a/metrics.json", "outputs/sft/a/train_log.jsonl",
        "outputs/sft/a/pipeline_config.yaml", "outputs/sft/a/logs/train.log",
        "outputs/sft/a/diagnostics/diagnostics.json", "outputs/candidates/a/val.parquet",
        "outputs/candidates/a/val.metrics.json"])
    res, names = _collect(results_repo, RUN_NAMES="a,b.v2 missing")
    assert res.returncode == 0 and any("b.v2" in n for n in names) and any("/a/" in n for n in names)


def test_collect_results_filter_errors(results_repo):
    res, _ = _collect(results_repo, RUN_NAMES="../etc")
    assert res.returncode == 2 and "bad run name" in res.stderr
    res, names = _collect(results_repo, RUN_NAMES="nothing_here")
    assert res.returncode == 1 and names == []
    res, names = _collect(results_repo, RUN_NAMES="a", INCLUDE_MODEL="a")
    assert "outputs/sft/a/last/model.safetensors" in names


def test_selection_keys_are_read_and_checked_like_the_vm(tmp_repo):
    path = tmp_repo / "10_x.job"
    path.write_text("RUN=x\nCONFIG=configs/a.yaml\nSELECT_CHECKPOINT=epochs\nSELECT_METRIC=HR@10\n"
                    "KEEP=last stages selected\n")
    job = parse_job(path, tmp_repo)
    assert job["SELECT_CHECKPOINT"] == "epochs" and job["SELECT_METRIC"] == "HR@10"
    path.write_text("RUN=x\nCONFIG=configs/a.yaml\nSELECT_CHECKPOINT=none\n")
    assert parse_job(path, tmp_repo)["SELECT_CHECKPOINT"] == "none"
    for text, message in (("SELECT_CHECKPOINT=epochs\nEVAL_SPLITS=test\n", "needs val in EVAL_SPLITS"),
                          ("SELECT_METRIC=HR@10\n", "needs SELECT_CHECKPOINT=epochs"),
                          ("KEEP=selected\n", "KEEP=selected needs SELECT_CHECKPOINT=epochs")):
        path.write_text("RUN=x\nCONFIG=configs/a.yaml\n" + text)
        with pytest.raises(colabctl.JobError, match=message):
            parse_job(path, tmp_repo)


def test_experiment_jobs_select_checkpoints_and_the_rehearsal_is_validation_only():
    by_run = {parse_job(p)["RUN"]: parse_job(p) for p in JOBS}
    experiments = [r for r in by_run if not r.startswith("rehearsal")]
    assert len(experiments) == 10  # 8 matrix experiments + the 6/8-epoch naive runs (c14)
    for run in experiments:
        assert by_run[run]["SELECT_CHECKPOINT"] == "epochs", run
    assert set(by_run["warmup_full"]["KEEP"].split()) == {"last", "stages", "selected"}
    job = by_run["rehearsal_select"]
    assert job["CONFIG"] == "configs/sft_warmup_only.yaml" and job["SELECT_CHECKPOINT"] == "epochs"
    assert job["EVAL_SPLITS"] == "val" and job["INFER_MAX_SAMPLES"] == "64"
    assert job["OVERRIDES"] == "data.max_train_samples=2048 train.eval_samples=64 stages.0.epochs=2"
    assert job["EFFECTIVE_BATCH"] == "64" and job["DIAG_SAMPLES"] == "64"
    assert "SELECT_CHECKPOINT" not in by_run["rehearsal"]  # the T4 rehearsal stays as it was
