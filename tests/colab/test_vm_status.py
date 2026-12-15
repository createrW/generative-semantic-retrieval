"""scripts/colab/vm_status.py: valid JSON in every state, never raises on missing/half-written files."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("vm_status", ROOT / "scripts/colab/vm_status.py")
vm_status = importlib.util.module_from_spec(_spec)
sys.modules["vm_status"] = vm_status
_spec.loader.exec_module(vm_status)

SECTIONS = {"now", "setup", "queue", "pipeline", "progress", "progress_age_s", "selection", "generate", "log", "tail",
            "gpu", "disk_free_gb", "results", "pulled", "sentinels"}


def run_cli(ctl: Path, repo: Path) -> dict:
    env = dict(os.environ, GENREC_CTL=str(ctl), GENREC_REPO=str(repo))
    res = subprocess.run([sys.executable, str(ROOT / "scripts/colab/vm_status.py")], env=env,
                         capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)  # exactly one valid JSON document


def make_run(repo: Path, run: str = "r1") -> Path:
    d = repo / "outputs" / "sft" / run
    (d / "logs").mkdir(parents=True)
    return d


def test_no_queue_yet(tmp_path):
    doc = run_cli(tmp_path / "missing_ctl", tmp_path / "missing_repo")
    assert SECTIONS <= set(doc)
    assert doc["setup"] is None and doc["pipeline"] is None and doc["progress"] is None
    assert doc["queue"]["alive"] is False and doc["queue"]["pending"] == []
    assert doc["queue"]["current"] is None and doc["queue"]["exit"] is None
    assert doc["generate"] is None and doc["tail"] is None
    assert doc["results"] is None and doc["pulled"] is None
    assert doc["sentinels"] == {"STOP": False, "HOLD": False}


def test_running_state_with_progress_and_generation(tmp_path):
    ctl, repo = tmp_path / "ctl", tmp_path / "repo"
    (ctl / "queue").mkdir(parents=True)
    (ctl / "results").mkdir()
    (ctl / "setup.ok").write_text(json.dumps({"gpu": "A100", "vram_gb": 40.0}))
    (ctl / "queue" / "10_a.job").write_text("RUN=r1\nCONFIG=configs/a.yaml\n")
    (ctl / "queue" / "10_a.job.running").write_text("1795000000 - r1\n")
    (ctl / "queue" / "20_b.job").write_text("RUN=r2\nCONFIG=configs/a.yaml\n")
    (ctl / "queue" / "05_z.job").write_text("RUN=z\nCONFIG=configs/a.yaml\n")
    (ctl / "queue" / "05_z.job.done").write_text("1794990000 0 z\n")
    (ctl / "queue.pid").write_text(f"{os.getpid()}\n")  # this process is alive
    (ctl / "results" / "z.tar.gz").write_text("x")
    (ctl / "results" / "z.tar.gz.sha256").write_text("a" * 64 + "  z.tar.gz\n")
    (ctl / "PULLED_z").write_text("a" * 64 + "\n")
    (ctl / "HOLD").write_text("1")
    run = make_run(repo)
    now = time.time()
    (run / "progress.json").write_text(json.dumps(
        {"run": "r1", "state": "training", "stage": "full_sft", "step": 12, "total_steps": 100,
         "loss": 2.5, "updated_at": now - 5}))
    (run / "logs" / "current_step").write_text(f"train {int(now) - 60}\n")
    (run / "logs" / "timings.tsv").write_text("build_dataset\t12\ndiagnose\t30\n")
    (run / "logs" / "train.log").write_text("\n".join(f"line {i}" for i in range(20)))
    doc = vm_status.collect(ctl, repo, now=now)
    json.dumps(doc)
    assert doc["setup"]["gpu"] == "A100"
    q = doc["queue"]
    assert q["alive"] is True and q["pid"] == os.getpid()
    assert q["current"] == {"job": "10_a.job", "run": "r1", "started_at": 1795000000.0}
    assert q["done"] == ["05_z.job"] and q["pending"] == ["20_b.job"] and q["failed"] == []
    assert doc["pipeline"]["step"] == "train" and doc["pipeline"]["timings"] == {
        "build_dataset": 12.0, "diagnose": 30.0}
    assert doc["progress"]["step"] == 12 and 4 < doc["progress_age_s"] < 6
    assert doc["tail"] == [f"line {i}" for i in range(15, 20)] and doc["log"] == "train.log"
    assert doc["results"] == [{"run": "z", "bytes": 1, "sha256": "a" * 64, "pulled": True}]
    assert doc["pulled"] == ["z"]  # names, kept for older readers
    assert doc["sentinels"]["HOLD"] is True and doc["disk_free_gb"] > 0


def test_generation_progress_is_parsed_from_the_last_line(tmp_path):
    ctl, repo = tmp_path / "ctl", tmp_path / "repo"
    (ctl / "queue").mkdir(parents=True)
    (ctl / "queue" / "10_a.job").write_text("RUN=r1\nCONFIG=c\n")
    (ctl / "queue" / "10_a.job.running").write_text("1 - r1\n")
    (ctl / "queue.pid").write_text(str(os.getpid()))
    run = make_run(repo)
    (run / "logs" / "generate_val.log").write_text(
        "2026 INFO genrec.infer.generate: generated 160/50985 samples (31.5 samples/s)\n"
        "2026 INFO genrec.infer.generate: generated 320/50985 samples (35.2 samples/s)\n"
        "2026 INFO half-written generated 4")
    doc = vm_status.collect(ctl, repo)
    assert doc["generate"] == {"split": "val", "done": 320, "total": 50985, "rate": 35.2}
    # sharded logs are found too
    (run / "logs" / "generate_test_shard0.log").write_text("generated 10/20 samples (1.5 samples/s)\n")
    doc = vm_status.collect(ctl, repo)
    assert doc["generate"]["split"] == "test" and doc["generate"]["done"] == 10


def test_failed_state_reports_the_failed_run(tmp_path):
    ctl, repo = tmp_path / "ctl", tmp_path / "repo"
    (ctl / "queue").mkdir(parents=True)
    (ctl / "queue" / "10_a.job").write_text("RUN=r1\nCONFIG=c\n")
    (ctl / "queue" / "10_a.job.failed").write_text("1795000100 3 r1\n")
    (ctl / "queue.exit").write_text('{"code": 3, "reason": "failed", "at": 1795000100}')
    run = make_run(repo)
    (run / "logs" / "current_step").write_text("train 1795000000\n")
    (run / "logs" / "train.log").write_text("Traceback\nRuntimeError: CUDA out of memory\n")
    doc = run_cli(ctl, repo)
    assert doc["queue"]["failed"] == ["10_a.job"] and doc["queue"]["exit"]["reason"] == "failed"
    assert doc["queue"]["alive"] is False and doc["queue"]["current"] is None
    assert doc["pipeline"]["run"] == "r1" and doc["pipeline"]["step"] == "train"
    assert doc["tail"][-1] == "RuntimeError: CUDA out of memory"


def test_finished_state(tmp_path):
    ctl, repo = tmp_path / "ctl", tmp_path / "repo"
    (ctl / "queue").mkdir(parents=True)
    (ctl / "queue" / "10_a.job").write_text("RUN=r1\nCONFIG=c\n")
    (ctl / "queue" / "10_a.job.done").write_text("1795000100 0 r1\n")
    (ctl / "queue.exit").write_text('{"code": 0, "reason": "empty", "at": 1795000100}')
    doc = run_cli(ctl, repo)
    assert doc["queue"]["done"] == ["10_a.job"] and doc["queue"]["exit"]["reason"] == "empty"
    assert doc["queue"]["pending"] == [] and doc["pipeline"] is None


def test_stale_running_marker_without_a_live_queue_counts_as_pending(tmp_path):
    ctl = tmp_path / "ctl"
    (ctl / "queue").mkdir(parents=True)
    (ctl / "queue" / "10_a.job").write_text("RUN=r1\nCONFIG=c\n")
    (ctl / "queue" / "10_a.job.running").write_text("1 - r1\n")
    (ctl / "queue.pid").write_text("999999\n")
    doc = vm_status.collect(ctl, tmp_path / "repo")
    assert doc["queue"]["alive"] is False and doc["queue"]["current"] is None
    assert doc["queue"]["pending"] == ["10_a.job"]


def test_half_written_and_garbage_files_never_raise(tmp_path):
    ctl, repo = tmp_path / "ctl", tmp_path / "repo"
    (ctl / "queue").mkdir(parents=True)
    (ctl / "results").mkdir()
    (ctl / "setup.ok").write_text('{"gpu": "A1')
    (ctl / "queue.pid").write_text("not-a-pid")
    (ctl / "queue.exit").write_text("{")
    (ctl / "queue" / "10_a.job").write_text("RUN=r1\nCONFIG=c\n")
    (ctl / "queue" / "10_a.job.running").write_text("garbage here too\n")
    (ctl / "queue" / "20_b.job").write_bytes(b"\xff\xfe\x00 binary")
    (ctl / "queue" / "20_b.job.failed").write_bytes(b"1 2 r1")
    run = make_run(repo)
    (run / "progress.json").write_text('{"run": "r1", "sta')
    (run / "logs" / "current_step").write_text("")
    (run / "logs" / "timings.tsv").write_text("train\tnot-a-number\n\n\tx\nok\t4\n")
    (run / "logs" / "generate_val.log").write_bytes(b"\xff\xfegenerated 1/")
    doc = run_cli(ctl, repo)
    assert doc["setup"] is None and doc["queue"]["exit"] is None and doc["progress"] is None
    assert SECTIONS <= set(doc)
    # progress.json that is valid JSON but not an object, or has a bad timestamp
    (run / "progress.json").write_text("[1, 2]")
    assert run_cli(ctl, repo)["progress"] is None
    (run / "progress.json").write_text(json.dumps({"updated_at": "yesterday"}))
    doc = run_cli(ctl, repo)
    assert doc["progress"] == {"updated_at": "yesterday"} and doc["progress_age_s"] is None


def test_main_prints_json_even_when_collect_blows_up(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("GENREC_CTL", str(tmp_path))
    monkeypatch.setattr(vm_status, "collect", lambda *a, **k: 1 / 0)
    assert vm_status.main() == 0
    assert "ZeroDivisionError" in json.loads(capsys.readouterr().out)["error"]


def test_status_of_a_real_queue_run(vm):
    vm.behave("slow", "sleep 1.5")
    vm.job("10_slow.job")
    proc = vm.start_queue()
    vm.wait_for(lambda: vm.marker("10_slow.job", "running") is not None, what="job running")
    doc = vm_status.collect(vm.ctl, vm.repo)
    assert doc["queue"]["alive"] is True and doc["queue"]["current"]["run"] == "slow"
    proc.wait(timeout=30)
    doc = vm_status.collect(vm.ctl, vm.repo)
    assert doc["queue"]["alive"] is False and doc["queue"]["done"] == ["10_slow.job"]
    assert doc["queue"]["exit"]["reason"] == "empty"
    (entry,) = doc["results"]
    assert entry["run"] == "slow" and entry["pulled"] is False and len(entry["sha256"]) == 64
    archive = vm.ctl / "results" / "slow.tar.gz"
    assert entry["bytes"] == archive.stat().st_size
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == entry["sha256"]  # written by vm_queue.sh


def test_nvidia_smi_is_looked_up_with_the_colab_directories_on_the_path(monkeypatch):
    seen = {}

    def fake_run(argv, **kwargs):
        seen["argv"], seen["env"] = argv, kwargs["env"]
        return subprocess.CompletedProcess(argv, 0, "NVIDIA A100, 98, 100, 40960\n", "")

    monkeypatch.setattr(vm_status.subprocess, "run", fake_run)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")  # what a minimal ssh session has
    assert vm_status.gpu_section() == {"name": "NVIDIA A100", "util": 98, "mem_used_mb": 100,
                                       "mem_total_mb": 40960}
    assert seen["argv"][0] == "nvidia-smi"
    assert "/opt/bin" in seen["env"]["PATH"].split(":") and "/usr/local/nvidia/bin" in seen["env"]["PATH"].split(":")


def test_results_section_states(tmp_path):
    ctl = tmp_path / "ctl"
    (ctl / "results").mkdir(parents=True)
    res = ctl / "results"
    sha = "b" * 64
    for run in ("a_marked", "b_wrong_marker", "c_no_marker", "d_no_checksum", "e_garbage_checksum"):
        (res / f"{run}.tar.gz").write_bytes(b"12345")
    (res / "a_marked.tar.gz.sha256").write_text(f"{sha}  a_marked.tar.gz\n")
    (ctl / "PULLED_a_marked").write_text(sha + "\n")
    (res / "b_wrong_marker.tar.gz.sha256").write_text(f"{sha}  x\n")
    (ctl / "PULLED_b_wrong_marker").write_text("c" * 64 + "\n")
    (res / "c_no_marker.tar.gz.sha256").write_text(f"{sha}  x\n")
    (res / "e_garbage_checksum.tar.gz.sha256").write_text("not a checksum\n")
    (res / "stray.txt").write_text("ignored")
    (res / "f.tar.gz.sha256").write_text(f"{sha}\n")  # a checksum without an archive is not a result
    got = {e["run"]: e for e in vm_status.collect(ctl, tmp_path / "repo")["results"]}
    assert set(got) == {"a_marked", "b_wrong_marker", "c_no_marker", "d_no_checksum", "e_garbage_checksum"}
    assert (got["a_marked"]["pulled"], got["a_marked"]["sha256"]) == (True, sha)
    assert got["b_wrong_marker"]["pulled"] is False and got["c_no_marker"]["pulled"] is False
    assert got["d_no_checksum"]["sha256"] is None and got["d_no_checksum"]["pulled"] is False
    assert got["e_garbage_checksum"]["sha256"] is None and got["c_no_marker"]["bytes"] == 5
    # the checksum file is still missing, but a marker exists (older queue): treated as pulled
    (ctl / "PULLED_d_no_checksum").write_text("whatever")
    again = {e["run"]: e for e in vm_status.collect(ctl, tmp_path / "repo")["results"]}
    assert again["d_no_checksum"]["pulled"] is True
    json.dumps(again)


def test_results_section_odd_checksum_and_marker_files(tmp_path):
    ctl = tmp_path / "ctl"
    res = ctl / "results"
    res.mkdir(parents=True)
    sha = "b" * 64
    for run in ("a_empty_sum", "b_padded_sum", "c_dir_sum", "d_empty_marker", "e_marker_no_sum"):
        (res / f"{run}.tar.gz").write_bytes(b"1")
    (res / "a_empty_sum.tar.gz.sha256").write_text("")
    (res / "b_padded_sum.tar.gz.sha256").write_text(f"\n  {sha}   b.tar.gz  \n\n")
    (res / "c_dir_sum.tar.gz.sha256").mkdir()
    (res / "d_empty_marker.tar.gz.sha256").write_text(f"{sha}  x\n")
    (ctl / "PULLED_d_empty_marker").write_text("")
    (ctl / "PULLED_b_padded_sum").write_text(f" {sha}\r\n")
    (res / "e_marker_no_sum.tar.gz.sha256").write_text("garbage")
    (ctl / "PULLED_e_marker_no_sum").write_text("")  # an empty marker proves nothing
    got = {e["run"]: e for e in vm_status.collect(ctl, tmp_path / "repo")["results"]}
    assert got["a_empty_sum"]["sha256"] is None and got["c_dir_sum"]["sha256"] is None
    assert got["b_padded_sum"]["sha256"] == sha and got["b_padded_sum"]["pulled"] is True
    assert got["d_empty_marker"]["pulled"] is False and got["e_marker_no_sum"]["pulled"] is False


def test_the_launcher_and_the_status_agree_on_which_results_are_unpulled(tmp_path):
    """Two readers decide "unpulled": the supervisor (to hold the runtime) and vm_status (what the puller
    sees).  They must never disagree, whatever odd file is on the disk."""
    spec = importlib.util.spec_from_file_location("kernel_launcher_agree", ROOT / "scripts/colab/kernel_launcher.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    sha = "c" * 64
    sums = {"none": None, "valid": f"{sha}  r.tar.gz\n", "empty": "", "short": "abc\n", "upper": sha.upper() + "\n",
            "nonhex": "g" * 64 + "\n", "crlf": f"{sha}  r.tar.gz\r\n", "binary": b"\xff\xfe\x00" + sha.encode()}
    markers = {"none": None, "empty": "", "same": sha + "\n", "same_crlf": sha + "\r\n", "other": "d" * 64 + "\n",
               "upper": sha.upper(), "text": "pulled by hand", "binary": b"\xff\xfe\n"}
    ctl = tmp_path / "ctl"
    res = ctl / "results"
    res.mkdir(parents=True)
    expected_unpulled = 0
    for sum_name, sum_body in sums.items():
        for marker_name, marker_body in markers.items():
            run = f"{sum_name}_{marker_name}"
            (res / f"{run}.tar.gz").write_bytes(b"x")
            for path, body in ((res / f"{run}.tar.gz.sha256", sum_body), (ctl / f"PULLED_{run}", marker_body)):
                if isinstance(body, bytes):
                    path.write_bytes(body)
                elif body is not None:
                    path.write_text(body)
    status = {e["run"]: e["pulled"] for e in vm_status.collect(ctl, tmp_path / "repo")["results"]}
    unpulled = set(launcher.unpulled_results(ctl))  # must not raise on the binary files either
    assert len(status) == len(sums) * len(markers)
    for run, pulled in status.items():
        assert (run not in unpulled) == pulled, f"{run}: status says pulled={pulled}, launcher unpulled={run in unpulled}"
        expected_unpulled += not pulled
    assert expected_unpulled == len(unpulled) and 0 < len(unpulled) < len(status)


def _selection_files(repo: Path, run: str = "r1") -> tuple[Path, Path]:
    cand = repo / "outputs" / "candidates" / run
    for k in (1, 2):
        (cand / "epochs" / str(k)).mkdir(parents=True)
    return cand, make_run(repo, run)


def test_selection_section_lists_validated_epochs_and_the_selection(tmp_path):
    repo = tmp_path / "repo"
    cand, run = _selection_files(repo)
    (cand / "epochs" / "1" / "val.metrics.json").write_text('{"HR@50": 0.05}')
    (cand / "epochs" / "2" / "val.metrics.json").write_text('{"HR@50": 0.07}')
    (cand / "epochs" / "3").mkdir()  # no metrics yet: not validated
    sec = vm_status.selection_section(repo, "r1")
    assert sec["epochs_validated"] == [1, 2] and sec["last_validated"] is False and sec["selected_epoch"] is None
    (cand / "val.metrics.json").write_text('{"HR@50": 0.06}')
    (run / "selection.json").write_text(json.dumps({
        "metric": "HR@50", "truncated": True, "selected": {"epoch": 2},
        "candidates": [{"epoch": 1, "HR@50": 0.05}, {"epoch": 2, "HR@50": 0.07}, {"epoch": 3, "HR@50": 0.06}]}))
    sec = vm_status.selection_section(repo, "r1")
    assert sec == {"epochs_validated": [1, 2], "last_validated": True, "selected_epoch": 2,
                   "metric": "HR@50", "value": 0.07, "truncated": True}
    assert vm_status.selection_section(repo, None) is None and vm_status.selection_section(repo, "none") is None


def test_selection_section_never_raises_on_broken_files(tmp_path):
    repo = tmp_path / "repo"
    cand, run = _selection_files(repo)
    (cand / "epochs" / "1" / "val.metrics.json").write_text('{"HR@')
    (cand / "epochs" / "2" / "val.metrics.json").write_text("")
    (cand / "val.metrics.json").write_bytes(b"\xff\xfe")
    (run / "selection.json").write_text('{"metric": "HR@50", "sel')
    assert vm_status.selection_section(repo, "r1") is None
    (run / "selection.json").write_text("[1]")
    assert vm_status.selection_section(repo, "r1") is None
    (run / "selection.json").write_text(json.dumps({"metric": 5, "selected": "x", "candidates": "y"}))
    sec = vm_status.selection_section(repo, "r1")
    assert sec["selected_epoch"] is None and sec["value"] is None and sec["metric"] is None
    (run / "selection.json").write_text(json.dumps({"metric": "HR@50", "selected": {"epoch": 1},
                                                    "candidates": [None, {"epoch": 1, "HR@50": "high"}]}))
    assert vm_status.selection_section(repo, "r1")["value"] is None
    (run / "selection.json").write_text('{"metric": "HR@50", "selected": {"epoch": 1}, '
                                        '"candidates": [{"epoch": 1, "HR@50": true}]}')
    assert vm_status.selection_section(repo, "r1")["value"] is None  # a boolean is not a metric value


def test_the_status_document_carries_the_selection_of_the_current_run(vm):
    vm.behave("slow", "sleep 1.5")
    vm.job("10_slow.job", SELECT_CHECKPOINT="epochs")
    proc = vm.start_queue()
    vm.wait_for(lambda: vm.marker("10_slow.job", "running") is not None
                and (vm.repo / "outputs/sft/slow/selection.json").exists(), what="stub wrote the selection")
    doc = vm_status.collect(vm.ctl, vm.repo)
    assert doc["selection"]["selected_epoch"] == 1 and doc["selection"]["epochs_validated"] == [1]
    assert doc["selection"]["last_validated"] is True
    proc.wait(timeout=30)
