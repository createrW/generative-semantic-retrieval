"""scripts/colab/vm_queue.sh against a stub pipeline in temporary directories."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import tarfile
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("jobcases", Path(__file__).with_name("jobcases.py"))
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)
INVALID_JOBS = _cases.INVALID_JOBS


def test_runs_jobs_in_order_with_accumulation_override(vm):
    vm.session("PER_DEVICE_BATCH=16\nINFER_BATCH=8\n")
    vm.job("20_second.job", EFFECTIVE_BATCH=512, OVERRIDES="stages.1.lr=3.0e-4")
    vm.job("10_first.job")
    res = vm.run_queue()
    assert res.returncode == 0, res.stderr
    lines = vm.stub_lines()
    assert [ln.split()[0] for ln in lines] == ["RUN=first", "RUN=second"]
    assert "output_dir=outputs/sft/first train.per_device_batch_size=16 train.grad_accum_steps=16" in lines[0]
    assert "train.per_device_batch_size=16 train.grad_accum_steps=32 stages.1.lr=3.0e-4" in lines[1]
    env = vm.env_lines()[0]
    assert f"PYTHON={vm.env_dir}/bin/python" in env and "EVAL_SPLITS=val test" in env
    assert "INFER_BATCH=8" in env and "REUSE=unset" in env and "MAXS=unset" in env
    for name in ("10_first", "20_second"):
        assert vm.marker(f"{name}.job", "done").split()[1] == "0"
        assert vm.marker(f"{name}.job", "running") is None
    assert (vm.ctl / "results" / "first.tar.gz").read_text().startswith("packed first")
    for run in ("first", "second"):  # the checksum file is the puller's "archive is complete" signal
        archive = vm.ctl / "results" / f"{run}.tar.gz"
        digest, name = (vm.ctl / "results" / f"{run}.tar.gz.sha256").read_text().split()
        assert digest == hashlib.sha256(archive.read_bytes()).hexdigest() and name == f"{run}.tar.gz"
        assert not (vm.ctl / "results" / f"{run}.tar.gz.sha256.tmp").exists()
    exit_doc = json.loads((vm.ctl / "queue.exit").read_text())
    assert exit_doc["reason"] == "empty" and exit_doc["code"] == 0
    assert not (vm.ctl / "queue.pid").exists()


def test_default_per_device_batch_and_other_micro_batch(vm):
    vm.job("10_a.job")
    vm.run_queue()
    assert "grad_accum_steps=16" in vm.stub_lines()[0]
    # a session with micro-batch 64 gives accumulation 4 for the default effective batch
    for p in (vm.ctl / "queue").iterdir():
        p.unlink()
    vm.session("PER_DEVICE_BATCH=64\n")
    vm.job("10_b.job")
    vm.run_queue()
    assert "train.per_device_batch_size=64 train.grad_accum_steps=4" in vm.stub_lines()[1]


def test_indivisible_effective_batch_fails_before_training(vm):
    vm.session("PER_DEVICE_BATCH=48\n")
    vm.job("10_a.job", EFFECTIVE_BATCH=256)
    res = vm.run_queue()
    assert res.returncode == 1
    assert vm.stub_lines() == []
    assert vm.marker("10_a.job", "failed").split()[1] == "2"
    assert "not divisible" in (vm.ctl / "queue.log").read_text()


def test_weights_are_cleaned_unless_kept(vm):
    vm.job("10_drop.job")
    vm.job("20_keep.job", KEEP="last stages")
    vm.job("30_keeplast.job", KEEP="last")
    vm.run_queue()
    out = vm.repo / "outputs" / "sft"
    assert not (out / "drop" / "last").exists() and not (out / "drop" / "stage_a").exists()
    assert not (out / "drop" / "ckpt_a").exists() and not (out / "drop" / "epoch_1").exists()
    assert (out / "drop" / "summary.json").exists()
    assert (out / "keep" / "last").is_dir() and (out / "keep" / "stage_a").is_dir()
    assert not (out / "keep" / "ckpt_a").exists()
    assert (out / "keeplast" / "last").is_dir() and not (out / "keeplast" / "stage_a").exists()


def test_failure_stops_the_queue_and_is_reported(vm):
    vm.behave("bad", "fail 3")
    vm.job("10_bad.job")
    vm.job("20_next.job")
    res = vm.run_queue()
    assert res.returncode == 1
    assert [ln.split()[0] for ln in vm.stub_lines()] == ["RUN=bad"]
    assert vm.marker("10_bad.job", "failed").split()[1] == "3"
    assert vm.marker("20_next.job", "done") is None and vm.marker("20_next.job", "running") is None
    assert (vm.ctl / "results" / "bad.tar.gz").exists()  # results are packed for diagnosis
    doc = json.loads((vm.ctl / "queue.exit").read_text())
    assert doc["reason"] == "failed" and doc["code"] == 3
    assert (vm.repo / "outputs" / "sft" / "bad" / "last").exists()  # nothing deleted after a failure


def test_on_fail_continue_runs_the_next_job(vm):
    vm.session("ON_FAIL=continue\n")
    vm.behave("bad", "fail 1")
    vm.job("10_bad.job")
    vm.job("20_next.job")
    vm.run_queue()
    assert [ln.split()[0] for ln in vm.stub_lines()] == ["RUN=bad", "RUN=next"]
    assert vm.marker("20_next.job", "done") is not None


def test_retry_after_deleting_the_failed_marker(vm):
    vm.behave("flaky", "fail 1")
    vm.job("10_flaky.job")
    vm.run_queue()
    assert vm.marker("10_flaky.job", "failed") is not None
    vm.behave("flaky", "ok")
    (vm.ctl / "queue" / "10_flaky.job.failed").unlink()
    res = vm.run_queue()
    assert res.returncode == 0 and vm.marker("10_flaky.job", "done") is not None


def test_stop_sentinel_before_start_runs_nothing(vm):
    vm.job("10_a.job")
    (vm.ctl / "STOP").write_text("1")
    res = vm.run_queue()
    assert res.returncode == 0 and vm.stub_lines() == []
    assert json.loads((vm.ctl / "queue.exit").read_text())["reason"] == "stop"


def test_job_added_while_the_queue_runs_is_executed(vm):
    vm.behave("slow", "sleep 1")
    vm.job("10_slow.job")
    proc = vm.start_queue()
    vm.wait_for(lambda: vm.marker("10_slow.job", "running") is not None, what="first job running")
    vm.job("20_late.job")
    proc.wait(timeout=30)
    assert [ln.split()[0] for ln in vm.stub_lines()] == ["RUN=slow", "RUN=late"]
    assert vm.marker("20_late.job", "done") is not None


def test_second_instance_refuses_while_the_first_runs(vm):
    vm.behave("slow", "sleep 2")
    vm.job("10_slow.job")
    proc = vm.start_queue()
    vm.wait_for(lambda: (vm.ctl / "queue.pid").exists(), what="pid file")
    second = vm.run_queue()
    assert second.returncode == 4 and "already running" in second.stderr
    proc.wait(timeout=30)
    assert [ln.split()[0] for ln in vm.stub_lines()] == ["RUN=slow"]


def test_stale_running_marker_and_pid_file_are_recovered(vm):
    vm.job("10_a.job")
    (vm.ctl / "queue" / "10_a.job.running").write_text("1 - a\n")
    (vm.ctl / "queue.pid").write_text("999999\n")
    res = vm.run_queue()
    assert res.returncode == 0
    assert [ln.split()[0] for ln in vm.stub_lines()] == ["RUN=a"]
    assert vm.marker("10_a.job", "done") is not None


def test_optional_keys_reach_the_pipeline_environment(vm):
    vm.job("10_a.job", EVAL_SPLITS="val", REUSE_STAGES_FROM="outputs/sft/base", INFER_MAX_SAMPLES=64,
           DIAG_SAMPLES=32, NUM_BEAMS=10)
    vm.run_queue()
    env = vm.env_lines()[0]
    for expected in ("EVAL_SPLITS=val ", "REUSE=outputs/sft/base", "MAXS=64", "DIAG=32", "BEAMS=10"):
        assert expected in env


def test_pipeline_runs_inside_the_repository(vm):
    vm.job("10_a.job")
    vm.run_queue()
    assert (vm.repo / "outputs" / "sft" / "a" / "summary.json").exists()


@pytest.mark.parametrize("case_id,text", INVALID_JOBS, ids=[c[0] for c in INVALID_JOBS])
def test_invalid_job_files_are_rejected_without_running(vm, case_id, text):
    vm.job("10_x.job", text)
    res = vm.run_queue()
    assert vm.stub_lines() == [], case_id
    assert res.returncode == 1
    assert vm.marker("10_x.job", "failed").split()[1] == "2"


def test_invalid_session_file_is_rejected(vm):
    vm.session("PER_DEVICE_BATCH=16\nEVIL=1\n")
    vm.job("10_a.job")
    vm.run_queue()
    assert vm.stub_lines() == []
    assert vm.marker("10_a.job", "failed") is not None


def test_job_files_are_never_sourced(vm):
    canary = vm.root / "canary"
    vm.job("10_a.job", "RUN=a\nCONFIG=configs/a.yaml\nOVERRIDES=x=$(touch " + str(canary) + ")\n")
    vm.run_queue()
    assert not canary.exists()


def test_queue_log_collects_the_output(vm):
    vm.job("10_a.job")
    vm.run_queue()
    log = (vm.ctl / "queue.log").read_text()
    assert "=== job 10_a.job" in log and "finished: empty" in log


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (ProcessLookupError, FileNotFoundError):
        return False
    return stat.rsplit(")", 1)[-1].split()[0] != "Z"


def _orphaned_group(vm, command: str) -> subprocess.Popen:
    """A process group whose leader (the 'queue') is killed with SIGKILL while its member keeps running."""
    leader = subprocess.Popen(["bash", "-c", command], env=vm.env, start_new_session=True,
                              cwd=vm.repo,  # a relative output_dir must land in the fake VM, not here
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    vm.procs.append(leader)
    return leader


def test_restart_after_the_queue_was_killed_ends_the_orphaned_job_first(vm):
    """kill -9 of the queue script alone must not leave a second copy of the job running."""
    vm.behave("orph", "sleep 120")
    vm.job("10_orph.job")
    pipeline = vm.repo / "scripts/cloud/run_pipeline.sh"
    leader = _orphaned_group(vm, f"bash {pipeline} configs/a.yaml output_dir=outputs/sft/orph & wait")
    vm.wait_for(lambda: (vm.stub_dir / "child_orph").exists(), what="orphan pipeline running")
    child = int((vm.stub_dir / "child_orph").read_text())
    pipeline_pid = int((vm.stub_dir / "pipeline_orph").read_text())
    os.kill(leader.pid, signal.SIGKILL)
    leader.wait()
    assert _alive(child) and _alive(pipeline_pid)  # the job outlived its queue
    (vm.ctl / "queue.pid").write_text(f"{leader.pid}\n")
    (vm.ctl / "queue" / "10_orph.job.running").write_text("1 - orph\n")
    vm.behave("orph", "ok")
    res = vm.run_queue()
    assert res.returncode == 0, res.stderr
    vm.wait_for(lambda: not _alive(child) and not _alive(pipeline_pid), what="orphan to be terminated")
    assert "terminating its process group" in (vm.ctl / "queue.log").read_text()
    assert vm.marker("10_orph.job", "done") is not None  # and the job was run again, once
    assert [ln.split()[0] for ln in vm.stub_lines()].count("RUN=orph") == 2  # the orphan's start + the rerun


def test_restart_leaves_an_unrelated_stale_group_alone(vm):
    """A dead queue pid whose group runs something else (pid reuse) is not killed."""
    leader = _orphaned_group(vm, "sleep 120 & wait")
    vm.wait_for(lambda: _alive(leader.pid), what="group")
    pids: list[str] = []

    def child_forked() -> bool:  # `bash -c 'sleep 120 & wait'` forks its child a moment after it starts
        found = subprocess.run(["pgrep", "-g", str(leader.pid), "-x", "sleep"], capture_output=True, text=True)
        pids[:] = found.stdout.split()
        return bool(pids)

    vm.wait_for(child_forked, what="the sleeping child of the group")
    child = int(pids[0])
    os.kill(leader.pid, signal.SIGKILL)
    leader.wait()
    (vm.ctl / "queue.pid").write_text(f"{leader.pid}\n")
    vm.job("10_a.job")
    assert vm.run_queue().returncode == 0
    try:
        assert _alive(child)
        assert "terminating" not in (vm.ctl / "queue.log").read_text()
    finally:
        os.kill(child, signal.SIGKILL)


def test_a_rerun_replaces_the_checksum_and_a_failed_pack_leaves_none(vm):
    vm.job("10_a.job")
    vm.run_queue()
    first = (vm.ctl / "results" / "a.tar.gz.sha256").read_text()
    for p in (vm.ctl / "queue").iterdir():
        p.unlink()
    vm.job("10_a.job")
    (vm.repo / "scripts/cloud/collect_results.sh").write_text('#!/usr/bin/env bash\necho "packed again $RUN_NAMES" >"$OUT"\n')
    vm.run_queue()
    second = (vm.ctl / "results" / "a.tar.gz.sha256").read_text()
    assert second != first and second.split()[0] == hashlib.sha256(
        (vm.ctl / "results" / "a.tar.gz").read_bytes()).hexdigest()
    # the pack step fails: the stale checksum must not be left next to an archive it does not describe
    for p in (vm.ctl / "queue").iterdir():
        p.unlink()
    vm.job("10_a.job")
    (vm.repo / "scripts/cloud/collect_results.sh").write_text("#!/usr/bin/env bash\nexit 1\n")
    vm.run_queue()
    assert not (vm.ctl / "results" / "a.tar.gz.sha256").exists()
    assert not (vm.ctl / "results" / "a.tar.gz").exists()


# ------------------------------------------------- result archives and their checksum files (addendum)
def _shim(vm, name: str, body: str) -> None:
    """A command that shadows the real one inside the queue (vm_queue.sh sources $GENREC_CTL/env.sh after
    it has set its PATH, which is where the VM's own PATH additions live)."""
    shim = vm.root / "shim"
    shim.mkdir(exist_ok=True)
    path = shim / name
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(0o755)
    (vm.ctl / "env.sh").write_text(f'export PATH="{shim}:$PATH"\n')


def _results(vm, run: str) -> tuple[Path, Path]:
    arch = vm.ctl / "results" / f"{run}.tar.gz"
    return arch, arch.with_name(arch.name + ".sha256")


def test_a_failed_job_still_has_a_checksummed_archive(vm):
    """The archive of a failed job (its logs) is the one the operator needs: it must be pullable."""
    vm.behave("bad", "fail 3")
    vm.job("10_bad.job")
    assert vm.run_queue().returncode == 1
    assert vm.marker("10_bad.job", "failed").split()[1] == "3"
    arch, sha = _results(vm, "bad")
    assert sha.read_text().split()[0] == hashlib.sha256(arch.read_bytes()).hexdigest()


def test_a_failing_pack_fails_the_job_stops_the_queue_and_leaves_no_archive(vm):
    vm.job("10_a.job")
    vm.job("20_b.job")
    (vm.repo / "scripts/cloud/collect_results.sh").write_text('#!/usr/bin/env bash\necho partial >"$OUT"\nexit 1\n')
    res = vm.run_queue()
    assert res.returncode == 1
    assert vm.marker("10_a.job", "failed").split()[1] == "1" and vm.marker("10_a.job", "done") is None
    assert vm.marker("20_b.job", "done") is None and vm.marker("20_b.job", "running") is None  # the queue stopped
    assert [ln.split()[0] for ln in vm.stub_lines()] == ["RUN=a"]
    assert json.loads((vm.ctl / "queue.exit").read_text())["reason"] == "failed"
    arch, sha = _results(vm, "a")  # a partial archive nobody could pull would only hold the runtime back
    assert not arch.exists() and not sha.exists()


def test_a_failing_checksum_fails_the_job_instead_of_leaving_an_unpullable_archive(vm):
    _shim(vm, "sha256sum", "exit 1\n")
    vm.job("10_a.job")
    assert vm.run_queue().returncode == 1
    assert vm.marker("10_a.job", "failed") is not None and vm.marker("10_a.job", "done") is None
    arch, sha = _results(vm, "a")
    assert not arch.exists() and not sha.exists() and not sha.with_name(sha.name + ".tmp").exists()
    assert "could not checksum" in (vm.ctl / "queue.log").read_text()


def test_the_checksum_is_renamed_into_place_once_the_archive_is_complete(vm):
    """A puller that sees the checksum file may trust the archive: it appears by rename, never in place."""
    moves = vm.root / "mv.log"
    _shim(vm, "mv", f'echo "$@" >>{moves}\nexec /bin/mv "$@"\n')
    vm.job("10_a.job")
    assert vm.run_queue().returncode == 0
    arch, sha = _results(vm, "a")
    assert [ln for ln in moves.read_text().splitlines() if ".sha256" in ln] == [f"-f {sha}.tmp {sha}"]
    assert sha.read_text().split()[0] == hashlib.sha256(arch.read_bytes()).hexdigest()


def test_a_collect_script_that_succeeds_without_an_archive_is_a_failed_pack(vm):
    vm.job("10_a.job")
    (vm.repo / "scripts/cloud/collect_results.sh").write_text("#!/usr/bin/env bash\nexit 0\n")
    assert vm.run_queue().returncode == 1
    assert vm.marker("10_a.job", "failed") is not None


# ---------------------------------------------------------------------- checkpoint selection (c13)
def _env_of(vm, run):
    (line,) = [ln for ln in vm.env_lines() if f"ENV RUN={run} " in ln]
    return line


def test_the_job_decides_about_selection_and_the_queue_environment_is_not_inherited(vm, monkeypatch):
    monkeypatch.setenv("SELECT_CHECKPOINT", "epochs")  # the queue's own environment must not leak
    monkeypatch.setenv("SELECT_METRIC", "HR@5")
    vm.job("10_plain.job")
    vm.job("20_sel.job", SELECT_CHECKPOINT="epochs", SELECT_METRIC="HR@10")
    vm.job("30_none.job", SELECT_CHECKPOINT="none")
    res = vm.run_queue()
    assert res.returncode == 0, res.stderr
    assert "SELECT=unset SMETRIC=unset" in _env_of(vm, "plain")
    assert "SELECT=epochs SMETRIC=HR@10" in _env_of(vm, "sel")
    assert "SELECT=none SMETRIC=unset" in _env_of(vm, "none")
    log = (vm.ctl / "queue.log").read_text()
    assert "selection none" in log and "selection epochs (HR@10)" in log
    # a plain job leaves no selection files even though the queue environment asked for them
    assert not (vm.repo / "outputs" / "sft" / "plain" / "selection.json").exists()


def test_selected_is_deleted_after_success_unless_kept(vm):
    vm.job("10_drop.job", SELECT_CHECKPOINT="epochs")
    vm.job("20_keep.job", SELECT_CHECKPOINT="epochs", KEEP="selected")
    vm.job("30_all.job", SELECT_CHECKPOINT="epochs", KEEP="last stages selected")
    vm.run_queue()
    out = vm.repo / "outputs" / "sft"
    assert not (out / "drop" / "selected").exists()
    assert (out / "drop" / "selection.json").exists()  # small files stay
    assert (out / "keep" / "selected" / "model.safetensors").exists()
    assert not (out / "keep" / "last").exists() and not (out / "keep" / "stage_a").exists()
    assert (out / "all" / "selected").is_dir() and (out / "all" / "last").is_dir()


def test_kept_selected_weights_are_intact_after_the_cleanup(vm):
    vm.job("10_k.job", SELECT_CHECKPOINT="epochs", KEEP="selected")
    vm.run_queue()
    assert (vm.repo / "outputs" / "sft" / "k" / "selected" / "model.safetensors").read_text() == "w\n"


def test_a_failed_selection_job_keeps_everything(vm):
    vm.behave("bad", "fail 3")
    vm.job("10_bad.job", SELECT_CHECKPOINT="epochs")
    vm.run_queue()
    assert (vm.repo / "outputs" / "sft" / "bad" / "selected").is_dir()
    assert (vm.repo / "outputs" / "sft" / "bad" / "last").is_dir()


@pytest.mark.parametrize("text,message", [
    ("SELECT_CHECKPOINT=epochs\nEVAL_SPLITS=test\n", "needs val in EVAL_SPLITS"),
    ("SELECT_METRIC=HR@10\n", "SELECT_METRIC needs SELECT_CHECKPOINT=epochs"),
    ("SELECT_CHECKPOINT=none\nSELECT_METRIC=HR@10\n", "SELECT_METRIC needs SELECT_CHECKPOINT=epochs"),
    ("KEEP=selected\n", "KEEP=selected needs SELECT_CHECKPOINT=epochs"),
    ("SELECT_CHECKPOINT=best\n", "SELECT_CHECKPOINT may only be none or epochs"),
    ("SELECT_CHECKPOINT=epochs\nSELECT_METRIC=HR@\n", "is not a metric name"),
])
def test_selection_misuse_is_rejected_before_training_with_a_message(vm, text, message):
    vm.job("10_x.job", "RUN=x\nCONFIG=configs/a.yaml\n" + text)
    res = vm.run_queue()
    assert res.returncode == 1 and vm.stub_lines() == []
    assert message in (vm.ctl / "queue.log").read_text()


def test_the_result_archive_of_a_selection_job_has_the_selection_files(vm):
    vm.use_real_collect()
    vm.job("10_s.job", SELECT_CHECKPOINT="epochs", SELECT_METRIC="HR@10")
    res = vm.run_queue()
    assert res.returncode == 0, res.stderr
    with tarfile.open(vm.ctl / "results" / "s.tar.gz") as tar:
        names = set(tar.getnames())
    assert "outputs/sft/s/selection.json" in names
    assert "outputs/sft/s/diagnostics_selected/diagnostics.json" in names
    assert "outputs/candidates/s/epochs/1/val.metrics.json" in names
    assert "outputs/candidates/s/val.metrics.json" in names
    assert "outputs/candidates/s/selected/val.metrics.json" in names
    assert not any("model.safetensors" in n for n in names)  # weights are never in the archive
    assert (vm.ctl / "results" / "s.tar.gz.sha256").exists()
