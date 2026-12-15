"""scripts/colab/kernel_launcher.py: queue supervision, STOP, HOLD and the idle-grace release."""

from __future__ import annotations

import importlib.util
import inspect
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("kernel_launcher", ROOT / "scripts/colab/kernel_launcher.py")
launcher = importlib.util.module_from_spec(_spec)
sys.modules["kernel_launcher"] = launcher
_spec.loader.exec_module(launcher)


def _alive(pid: int) -> bool:
    return launcher._pid_alive(pid)


class Run:
    """supervise() in a thread with a recording release hook."""

    def __init__(self, vm, monkeypatch, *, grace=0.4, poll=0.05, heartbeat=100.0, release="record",
                 max_iterations=None, unpulled_grace=None):
        for key in ("GENREC_ENV", "HF_HOME", "STUB_LOG", "STUB_DIR"):
            monkeypatch.setenv(key, vm.env[key])
        self.vm = vm
        self.released: list[float] = []
        self.lines: list[str] = []
        self.result: str | None = None
        self.error: BaseException | None = None
        self.t0 = time.time()
        if release == "record":
            hook = lambda: self.released.append(time.time())  # noqa: E731
        elif release == "raise":
            def hook():
                self.released.append(time.time())
                raise RuntimeError("boom")
        else:
            hook = None
        self._kwargs = dict(idle_grace_s=grace, poll_s=poll, heartbeat_s=heartbeat, release=hook,
                            out=self.lines.append, max_iterations=max_iterations,
                            unpulled_grace_s=grace if unpulled_grace is None else unpulled_grace)
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        try:
            self.result = launcher.supervise(self.vm.ctl, self.vm.repo, **self._kwargs)
        except BaseException as exc:  # noqa: BLE001 - surfaced by join()
            self.error = exc

    def start(self):
        self.thread.start()
        return self

    def join(self, timeout=30):
        self.thread.join(timeout)
        assert not self.thread.is_alive(), "supervise did not return"
        if self.error:
            raise self.error
        return self.result


def test_idle_clock_with_a_fake_clock(vm):
    clock = [0.0]
    released = []
    result = launcher.supervise(
        vm.ctl, vm.repo, idle_grace_s=100, poll_s=10, heartbeat_s=50, release=lambda: released.append(clock[0]),
        out=lambda _m: None, sleep=lambda s: clock.__setitem__(0, clock[0] + s), now=lambda: clock[0])
    assert result == "released" and released == [100.0]


def test_release_is_called_exactly_once_after_the_queue_drained(vm, monkeypatch):
    vm.job("10_a.job")
    run = Run(vm, monkeypatch).start()
    assert run.join() == "released"
    assert len(run.released) == 1
    assert vm.marker("10_a.job", "done") is not None
    assert run.released[0] - run.t0 >= 0.4  # at least the grace period


def test_never_released_while_a_job_runs(vm, monkeypatch):
    vm.behave("slow", "sleep 1.5")
    vm.job("10_slow.job")
    run = Run(vm, monkeypatch, grace=0.3).start()
    assert run.join() == "released"
    done_at = float(vm.marker("10_slow.job", "done").split()[0])
    assert len(run.released) == 1
    assert run.released[0] >= done_at  # the release happened after the job finished
    assert run.released[0] - done_at >= 0.25


def test_hold_sentinel_suspends_the_release(vm, monkeypatch):
    (vm.ctl / "HOLD").write_text("1")
    run = Run(vm, monkeypatch, grace=0.3).start()
    time.sleep(1.0)
    assert run.released == [] and run.thread.is_alive()
    (vm.ctl / "HOLD").unlink()
    t_removed = time.time()
    assert run.join() == "released"
    assert len(run.released) == 1 and run.released[0] - t_removed >= 0.25


def test_job_added_while_idle_resets_the_clock_and_restarts_the_queue(vm, monkeypatch):
    run = Run(vm, monkeypatch, grace=1.0).start()
    time.sleep(0.6)
    vm.job("10_late.job")
    assert run.join() == "released"
    assert vm.marker("10_late.job", "done") is not None
    assert run.released[0] - run.t0 >= 1.6  # idle clock restarted after the job was picked up
    assert any("starting the queue" in ln for ln in run.lines)


def test_stop_sentinel_kills_the_whole_process_group_and_does_not_release(vm, monkeypatch):
    vm.behave("slow", "sleep 60")
    vm.job("10_slow.job")
    run = Run(vm, monkeypatch, grace=100).start()
    vm.wait_for(lambda: (vm.stub_dir / "child_slow").exists() and (vm.ctl / "queue.pid").exists(),
                what="job running")
    queue_pid = int((vm.ctl / "queue.pid").read_text())
    child = int((vm.stub_dir / "child_slow").read_text())
    pipeline = int((vm.stub_dir / "pipeline_slow").read_text())
    pgrp = [ln for ln in vm.env_lines() if "RUN=slow" in ln][0].split("PGRP=")[1]
    assert int(pgrp) == queue_pid  # the queue leads its own process group
    (vm.ctl / "STOP").write_text("1")
    assert run.join() == "stopped"
    assert run.released == []
    vm.wait_for(lambda: not _alive(child) and not _alive(pipeline) and not _alive(queue_pid),
                what="processes gone")
    assert vm.marker("10_slow.job", "running") is None  # an interrupted job is not finished
    assert vm.marker("10_slow.job", "done") is None and vm.marker("10_slow.job", "failed") is None
    assert not (vm.ctl / "queue.pid").exists()
    assert json.loads((vm.ctl / "queue.exit").read_text())["reason"] == "stop"


def test_stop_also_kills_a_job_process_that_ignores_sigterm(vm, monkeypatch):
    vm.behave("stuck", "stubborn")
    vm.job("10_stuck.job")
    run = Run(vm, monkeypatch, grace=100).start()
    vm.wait_for(lambda: (vm.stub_dir / "child_stuck").exists() and (vm.ctl / "queue.pid").exists(),
                what="job running")
    child = int((vm.stub_dir / "child_stuck").read_text())
    assert _alive(child)
    (vm.ctl / "STOP").write_text("1")
    assert run.join() == "stopped"
    vm.wait_for(lambda: not _alive(child), timeout=10, what="the SIGTERM-proof child to be killed")


def test_stale_pid_file_does_not_hide_a_pending_job(vm, monkeypatch):
    (vm.ctl / "queue.pid").write_text("999999\n")
    (vm.ctl / "queue.exit").write_text("{")  # half-written
    vm.job("10_a.job")
    run = Run(vm, monkeypatch, grace=0.3).start()
    assert run.join() == "released"
    assert vm.marker("10_a.job", "done") is not None and len(run.released) == 1


def test_failed_job_blocks_respawn_and_counts_as_idle(vm, monkeypatch):
    vm.behave("bad", "fail 2")
    vm.job("10_bad.job")
    vm.job("20_next.job")
    run = Run(vm, monkeypatch, grace=0.4).start()
    assert run.join() == "released"
    assert [ln.split()[0] for ln in vm.stub_lines()] == ["RUN=bad"]  # started once, never again
    assert vm.marker("20_next.job", "done") is None
    assert len(run.released) == 1
    assert any("blocked by a failed job" in ln for ln in run.lines)


def test_deleting_the_failed_marker_retries_the_job(vm, monkeypatch):
    vm.behave("bad", "fail 2")
    vm.job("10_bad.job")
    run = Run(vm, monkeypatch, grace=2.0).start()
    vm.wait_for(lambda: vm.marker("10_bad.job", "failed") is not None, what="failure")
    vm.behave("bad", "ok")
    (vm.ctl / "queue" / "10_bad.job.failed").unlink()
    assert run.join() == "released"
    assert vm.marker("10_bad.job", "done") is not None


def test_release_disabled_returns_held(vm, monkeypatch):
    run = Run(vm, monkeypatch, grace=0.2, release=None).start()
    assert run.join() == "held"
    assert any("release disabled" in ln for ln in run.lines)


def test_failing_release_hook_is_reported_and_not_retried(vm, monkeypatch):
    run = Run(vm, monkeypatch, grace=0.2, release="raise").start()
    assert run.join() == "held"
    assert len(run.released) == 1
    assert any("release FAILED" in ln for ln in run.lines)


# ---------------------------------------------------------- unpulled results (addendum, R12 / AC10)
SHA = "d" * 64


def put_result(vm, run="r", *, sha=SHA, marker=None):
    """A packed result archive (with its checksum file) and, optionally, the PULLED_<run> marker."""
    (vm.ctl / "results").mkdir(exist_ok=True)
    (vm.ctl / "results" / f"{run}.tar.gz").write_text("x")
    if sha:
        (vm.ctl / "results" / f"{run}.tar.gz.sha256").write_text(f"{sha}  {run}.tar.gz\n")
    if marker is not None:
        (vm.ctl / f"PULLED_{run}").write_text(marker)


def fake_clock_run(vm, monkeypatch, *, idle, unpulled, on_tick=None, snaps=None, **kw):
    """supervise() on a fake clock (10 s per poll); `snaps` collects the `supervisor` part of every snapshot."""
    def record(ctl, repo, timeout_s=60.0, supervisor=None):
        if snaps is not None:
            snaps.append(supervisor)
        return True

    monkeypatch.setattr(launcher, "write_status", record)
    clock = [0.0]
    released: list[float] = []
    lines: list[str] = []

    def sleep(s):
        clock[0] += s
        if on_tick:
            on_tick(clock[0])

    result = launcher.supervise(vm.ctl, vm.repo, idle_grace_s=idle, unpulled_grace_s=unpulled, poll_s=10,
                                heartbeat_s=50, release=lambda: released.append(clock[0]), out=lines.append,
                                sleep=sleep, now=lambda: clock[0], **kw)
    return result, released, lines


def test_unpulled_result_delays_the_release_to_the_unpulled_grace(vm, monkeypatch):
    put_result(vm)
    result, released, lines = fake_clock_run(vm, monkeypatch, idle=100, unpulled=1000)
    assert result == "released" and released == [1000.0]
    assert sum("not pulled yet" in ln and "1000s" in ln for ln in lines) == 1  # announced once, with the reason


def test_a_pulled_marker_means_the_normal_idle_grace(vm, monkeypatch):
    put_result(vm, marker=SHA + "\n")
    result, released, lines = fake_clock_run(vm, monkeypatch, idle=100, unpulled=1000)
    assert result == "released" and released == [100.0]
    assert not any("not pulled yet" in ln for ln in lines)


def test_a_marker_for_another_checksum_does_not_count(vm, monkeypatch):
    put_result(vm, marker="0" * 64 + "\n")  # a re-run produced a new archive
    _, released, _ = fake_clock_run(vm, monkeypatch, idle=100, unpulled=1000)
    assert released == [1000.0]


def test_marking_during_the_wait_falls_back_to_the_idle_grace(vm, monkeypatch):
    put_result(vm)

    def tick(t):
        if t >= 50:
            (vm.ctl / "PULLED_r").write_text(SHA)

    result, released, lines = fake_clock_run(vm, monkeypatch, idle=100, unpulled=1000, on_tick=tick)
    assert result == "released" and released == [100.0]  # counted from the start of the idle period
    assert any("no unpulled results" in ln for ln in lines)  # the change of the applicable grace is announced


def test_a_legacy_archive_without_a_checksum_file_counts_as_pulled_once_marked(vm):
    put_result(vm, sha=None)
    assert launcher.unpulled_results(vm.ctl) == ["r"]
    (vm.ctl / "PULLED_r").write_text("whatever\n")
    assert launcher.unpulled_results(vm.ctl) == []


def test_unpulled_grace_never_shortens_the_idle_grace(vm, monkeypatch):
    put_result(vm)
    _, released, _ = fake_clock_run(vm, monkeypatch, idle=100, unpulled=10)
    assert released == [100.0]


def test_hold_still_suspends_the_release_with_unpulled_results(vm, monkeypatch):
    put_result(vm)
    (vm.ctl / "HOLD").write_text("1")

    def tick(t):
        if t >= 300:
            (vm.ctl / "HOLD").unlink(missing_ok=True)

    result, released, _ = fake_clock_run(vm, monkeypatch, idle=100, unpulled=1000, on_tick=tick)
    # HOLD kept resetting the idle clock until it was removed: the unpulled grace counts from then on
    # (the clock was last reset in the poll before the removal), not from the start
    assert result == "released" and released == [290.0 + 1000.0]


def test_the_defaults_are_90_minutes_idle_and_an_hour_for_unpulled_results(monkeypatch):
    params = inspect.signature(launcher.supervise).parameters
    assert params["unpulled_grace_s"].default == 3600.0
    seen = {}
    monkeypatch.setattr(launcher, "supervise", lambda ctl, repo, **kw: seen.update(kw) or "held")
    for name in ("GENREC_IDLE_GRACE_S", "GENREC_UNPULLED_GRACE_S", "GENREC_POLL_S", "GENREC_HEARTBEAT_S",
                 "GENREC_RELEASE"):
        monkeypatch.delenv(name, raising=False)
    launcher.main()
    assert seen["idle_grace_s"] == 5400 and seen["unpulled_grace_s"] == 3600
    assert seen["poll_s"] == 20 and seen["heartbeat_s"] == 300 and seen["release"] is launcher._unassign
    monkeypatch.setenv("GENREC_UNPULLED_GRACE_S", "not a number")  # a typo must not stop the supervisor
    launcher.main()
    assert seen["unpulled_grace_s"] == 3600


def test_a_marker_that_appears_after_the_idle_grace_has_passed_releases_at_the_next_poll(vm, monkeypatch):
    put_result(vm)

    def tick(t):
        if t >= 250:
            (vm.ctl / "PULLED_r").write_text(SHA)

    _, released, _ = fake_clock_run(vm, monkeypatch, idle=100, unpulled=1000, on_tick=tick)
    assert released == [250.0]  # the idle grace counted from the start of the idle period is long over


def test_a_result_that_appears_while_idle_extends_the_grace_from_the_idle_start(vm, monkeypatch):
    def tick(t):
        if t == 40:
            put_result(vm)

    _, released, lines = fake_clock_run(vm, monkeypatch, idle=100, unpulled=1000, on_tick=tick)
    assert released == [1000.0]
    assert sum("not pulled yet" in ln for ln in lines) == 1 and sum("no unpulled results" in ln for ln in lines) == 1


def test_a_blocked_queue_with_unpulled_results_of_the_failed_job_holds_the_runtime(vm, monkeypatch):
    vm.job("10_a.job")
    (vm.ctl / "queue" / "10_a.job.failed").write_text("1 3 a\n")
    (vm.ctl / "queue.exit").write_text(json.dumps({"code": 3, "reason": "failed", "at": 1}))
    vm.job("20_b.job")  # pending behind the failure: the queue is blocked, the runtime counts as idle
    put_result(vm, "a")
    result, released, lines = fake_clock_run(vm, monkeypatch, idle=100, unpulled=1000)
    assert result == "released" and released == [1000.0] and any("blocked" in ln for ln in lines)


def test_a_binary_marker_does_not_stop_the_supervisor(vm, monkeypatch):
    """An undecodable file must not raise out of the cell: the runtime would never be released."""
    put_result(vm)
    (vm.ctl / "PULLED_r").write_bytes(b"\xff\xfe\n")  # not the checksum: still unpulled
    result, released, _ = fake_clock_run(vm, monkeypatch, idle=100, unpulled=1000)
    assert result == "released" and released == [1000.0]


def test_a_failure_while_reading_the_results_is_the_conservative_reading(vm, monkeypatch):
    def broken(ctl):
        raise RuntimeError("boom")

    monkeypatch.setattr(launcher, "unpulled_results", broken)
    result, released, lines = fake_clock_run(vm, monkeypatch, idle=100, unpulled=1000)
    assert result == "released" and released == [1000.0] and any("not pulled yet (?)" in ln for ln in lines)


def test_the_snapshot_counts_down_to_the_release(vm, monkeypatch):
    put_result(vm)
    snaps: list[dict] = []
    fake_clock_run(vm, monkeypatch, idle=100, unpulled=1000, snaps=snaps)
    first, second = snaps[0], snaps[1]
    assert first == {"idle_since": None, "grace_s": 1000, "unpulled": ["r"], "release_in_s": None}  # one poll behind
    assert second == {"idle_since": 0.0, "grace_s": 1000, "unpulled": ["r"], "release_in_s": 980.0}


def test_the_last_snapshot_after_stop_says_so(vm, monkeypatch):
    (vm.ctl / "STOP").write_text("1")
    put_result(vm)
    snaps: list[dict] = []
    result, released, _ = fake_clock_run(vm, monkeypatch, idle=100, unpulled=1000, snaps=snaps)
    assert result == "stopped" and released == []
    assert snaps[-1]["stopped"] is True and snaps[-1]["unpulled"] == ["r"] and snaps[-1]["release_in_s"] is None


def test_never_released_while_a_job_runs_even_with_an_unpulled_result(vm, monkeypatch):
    vm.behave("slow", "sleep 1.0")
    put_result(vm, "older")
    vm.job("10_slow.job")
    run = Run(vm, monkeypatch, grace=0.2, unpulled_grace=0.7).start()
    assert run.join() == "released"
    done_at = float(vm.marker("10_slow.job", "done").split()[0])
    assert len(run.released) == 1 and run.released[0] >= done_at
    assert run.released[0] - run.t0 >= 1.0 + 0.6  # job time plus (about) the unpulled grace, not the idle grace


def test_unpulled_results_of_a_finished_job_hold_the_runtime_for_the_longer_grace(vm, monkeypatch):
    vm.job("10_a.job")  # the stub packs results/a.tar.gz; nobody pulls it
    run = Run(vm, monkeypatch, grace=0.2, unpulled_grace=1.0).start()
    assert run.join() == "released"
    assert len(run.released) == 1 and run.released[0] - run.t0 >= 1.0
    assert any("not pulled yet (a)" in ln for ln in run.lines)


def test_snapshot_carries_the_supervisor_state(vm, monkeypatch):
    put_result(vm)
    run = Run(vm, monkeypatch, grace=5, unpulled_grace=50, max_iterations=3).start()
    assert run.join() == "held"
    doc = json.loads((vm.ctl / "status.json").read_text())
    assert doc["supervisor"]["unpulled"] == ["r"] and doc["supervisor"]["grace_s"] == 50
    assert doc["results"][0]["run"] == "r" and doc["results"][0]["pulled"] is False


def test_cell_mode_reads_the_unpulled_grace_from_the_environment(vm):
    put_result(vm)
    env = dict(vm.env, GENREC_RELEASE="none", GENREC_IDLE_GRACE_S="0.2", GENREC_UNPULLED_GRACE_S="1.0",
               GENREC_POLL_S="0.1")
    t0 = time.time()
    res = subprocess.run([sys.executable, str(vm.repo / "scripts/colab/kernel_launcher.py")], env=env,
                         capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
    assert res.returncode == 0 and "supervisor result: held" in res.stdout
    assert time.time() - t0 >= 1.0 and "1 result archive(s) not pulled yet" in res.stdout


def test_write_status_snapshot_is_atomic_json(vm):
    assert launcher.write_status(vm.ctl, vm.repo) is True
    doc = json.loads((vm.ctl / "status.json").read_text())
    assert "queue" in doc and isinstance(doc["now"], (int, float))
    assert not (vm.ctl / "status.json.tmp").exists()


def test_write_status_never_raises_and_keeps_the_last_good_snapshot(vm):
    assert launcher.write_status(vm.ctl, vm.repo) is True
    good = (vm.ctl / "status.json").read_text()
    script = vm.repo / "scripts" / "colab" / "vm_status.py"
    script.write_text("print('not json')\n")
    assert launcher.write_status(vm.ctl, vm.repo) is False
    script.write_text("import time\ntime.sleep(30)\n")
    assert launcher.write_status(vm.ctl, vm.repo, timeout_s=0.5) is False
    script.unlink()
    assert launcher.write_status(vm.ctl, vm.repo) is False
    assert (vm.ctl / "status.json").read_text() == good


def test_supervisor_writes_the_status_snapshot(vm, monkeypatch):
    run = Run(vm, monkeypatch, grace=100, max_iterations=2).start()
    assert run.join() == "held"
    doc = json.loads((vm.ctl / "status.json").read_text())
    assert doc["queue"]["pending"] == [] and doc["sentinels"] == {"STOP": False, "HOLD": False}


def test_max_iterations_is_a_test_hook(vm, monkeypatch):
    run = Run(vm, monkeypatch, grace=100, max_iterations=3).start()
    assert run.join() == "held" and run.released == []


def test_heartbeat_is_printed_while_the_queue_runs(vm, monkeypatch):
    vm.behave("slow", "sleep 1")
    vm.job("10_slow.job")
    run = Run(vm, monkeypatch, grace=0.2, heartbeat=0.2).start()
    run.join()
    assert any("queue alive" in ln and "10_slow.job" in ln for ln in run.lines)


def test_attaches_to_a_queue_started_elsewhere(vm, monkeypatch):
    vm.behave("slow", "sleep 1")
    vm.job("10_slow.job")
    proc = vm.start_queue()
    vm.wait_for(lambda: vm.marker("10_slow.job", "running") is not None, what="job running")
    run = Run(vm, monkeypatch, grace=0.3).start()
    assert run.join() == "released"
    assert proc.wait(timeout=5) == 0
    assert [ln.split()[0] for ln in vm.stub_lines()] == ["RUN=slow"]  # not started twice


def test_cell_mode_never_raises_and_prints_the_result(vm):
    env = dict(vm.env, GENREC_RELEASE="none", GENREC_IDLE_GRACE_S="0.3", GENREC_POLL_S="0.1")
    res = subprocess.run([sys.executable, str(vm.repo / "scripts/colab/kernel_launcher.py")], env=env,
                         capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
    assert res.returncode == 0, res.stderr
    assert "supervisor result: held" in res.stdout


def test_cell_mode_tolerates_a_bad_number(vm):
    env = dict(vm.env, GENREC_RELEASE="none", GENREC_IDLE_GRACE_S="0.2", GENREC_POLL_S="0.1",
               GENREC_HEARTBEAT_S="not-a-number")
    res = subprocess.run([sys.executable, str(vm.repo / "scripts/colab/kernel_launcher.py")], env=env,
                         capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert res.returncode == 0 and "supervisor result: held" in res.stdout


# ------------------------------------------------------------ cells sent through `colab exec -f`
PRELUDE = "import os\nos.environ['GENREC_IDLE_GRACE_S'] = '5'\n"  # what `colab exec --env` prepends


@pytest.mark.parametrize("name", ["kernel_launcher.py", "capture_env.py"])
def test_cell_files_compile_after_the_env_prelude(name):
    """`colab exec --env` prepends Python lines: a `from __future__` import would then be a SyntaxError."""
    text = (ROOT / "scripts/colab" / name).read_text()
    assert "from __future__" not in text
    compile(PRELUDE + text, name, "exec")


def test_capture_env_cell_writes_a_private_export_file(tmp_path):
    ctl_dir = tmp_path / "ctl"
    code = PRELUDE + (ROOT / "scripts/colab/capture_env.py").read_text()
    env = {"PATH": "/usr/bin:/odd path", "LD_LIBRARY_PATH": "/usr/lib64-nvidia", "CUDA_HOME": "/usr/local/cuda",
           "COLAB_GPU": "1", "HF_TOKEN": "hf_secret_should_not_be_captured", "GENREC_CTL": str(ctl_dir),
           "SECRET_KEY": "nope"}
    res = subprocess.run([sys.executable, "-c", f"__name__ = '__main__'\n{code}"], env=env,
                         capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert res.returncode == 0, res.stderr
    path = ctl_dir / "kernel_env.sh"
    text = path.read_text()
    assert (path.stat().st_mode & 0o777) == 0o600
    assert "export PATH='/usr/bin:/odd path'" in text and "export CUDA_HOME=/usr/local/cuda" in text
    assert "LD_LIBRARY_PATH" in text and "COLAB_GPU" in text
    assert "HF_TOKEN" not in text and "SECRET_KEY" not in text and "hf_secret" not in text
    sourced = subprocess.run(["bash", "-c", f". {path}; echo \"$PATH|$CUDA_HOME\""], capture_output=True,
                             text=True, timeout=30, stdin=subprocess.DEVNULL)
    assert sourced.stdout.strip() == "/usr/bin:/odd path|/usr/local/cuda"


def test_a_stale_running_marker_without_a_live_queue_restarts_the_queue(vm, monkeypatch):
    """A job still marked .running while no queue is alive (the queue was killed): it must run again, and the
    runtime must not be released over it."""
    vm.job("10_a.job")
    (vm.ctl / "queue" / "10_a.job.running").write_text("1 - a\n")
    run = Run(vm, monkeypatch, grace=0.3).start()
    assert run.join() == "released"
    assert any("starting the queue" in ln for ln in run.lines)
    assert vm.marker("10_a.job", "done") is not None and len(vm.stub_lines()) == 1


def test_hold_blocks_the_release_even_with_a_zero_grace(vm, monkeypatch):
    """HOLD resets the idle clock to `now` on every poll, so with grace 0 the elapsed time is 0 >= 0: only the
    explicit HOLD check in the release condition keeps the runtime."""
    (vm.ctl / "HOLD").write_text("1")
    result, released, _ = fake_clock_run(vm, monkeypatch, idle=0, unpulled=0, max_iterations=8)
    assert result == "held" and released == []
