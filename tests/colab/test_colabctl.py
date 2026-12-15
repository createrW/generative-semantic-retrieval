"""scripts/colab/colabctl.py against a fake `colab` executable (no account, no network)."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import inspect
import io
import json
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


autopull_processes = _load("colab_conftest_helpers", HERE / "conftest.py").autopull_processes
ctl = _load("colabctl_under_test", ROOT / "scripts/colab/colabctl.py")
launcher = _load("kernel_launcher_for_colabctl_tests", ROOT / "scripts/colab/kernel_launcher.py")

MAX_CALLS_BETWEEN_SLEEPS = 40
MAX_SLEEPS_PER_TEST = 5000  # a loop that lost its timeout would otherwise sleep (instantly) for ever
VERSION = "Version: 0.8.0"
NO_SESSIONS = "[colab] No active sessions found on server.\n"
MINE = "[genrec] ep-abc123 | Hardware: A100 | Shape: Standard | Variant: GPU\n"
ORPHAN = "[?] ep-orphan9 | Hardware: A100 | Shape: Standard | Variant: GPU\n"
OLD_ORPHAN = "[?] ep-old1 | Hardware: T4 | Shape: Standard | Variant: GPU\n"
USAGE = "Current balance: 300.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"
NEED_AUTH = {"rc": 1, "err": "\nTo authorize colab-cli, visit this URL in any browser:\n\n  https://x\n"}
PROBE_OUT = ("gpu=NVIDIA A100-SXM4-40GB, 40960 MiB, 550.54\npython=Python 3.12.3\ntorch=2.14.1 13.0\n"
             "disk_free=60G\ncores=12\nram_gb=83\nuv=no\nrsync=yes\n")
STATUS_IDLE = {"queue": {"alive": False, "pending": [], "done": [], "failed": [], "current": None,
                         "exit": None}}


def status_doc(**queue) -> str:
    base = {"alive": False, "pending": [], "done": [], "failed": [], "current": None, "exit": None}
    base.update(queue)
    return json.dumps({"now": 1, "queue": base})


class Fake:
    """Scenario builder and call log reader for the fake executables."""

    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.rules: list[dict] = []

    def rule(self, match: str, *responses, prog: str = "colab") -> Fake:
        self.rules.append({"match": match, "prog": prog, "responses": list(responses)})
        self.save()
        return self

    def save(self) -> None:
        (self.dir / "scenario.json").write_text(json.dumps({"rules": self.rules}))

    def calls(self, prog: str = "colab") -> list[dict]:
        path = self.dir / "calls.jsonl"
        if not path.exists():
            return []
        out = [json.loads(line) for line in path.read_text().splitlines()]
        return [c for c in out if c["prog"] == prog]

    def argvs(self, command: str, prog: str = "colab") -> list[list[str]]:
        return [c["argv"] for c in self.calls(prog) if c["argv"] and c["argv"][0] == command]

    def commands(self) -> list[str]:
        return [c["argv"][0] for c in self.calls() if c["argv"]]

    def upload(self, remote: str) -> str:
        return (self.dir / "uploads" / remote.strip("/").replace("/", "__")).read_text()


def _autopulls_under(root: Path, wait: bool = False) -> list[int]:
    """Live `colabctl.py autopull` processes whose environment points into `root` (wait: give a killed
    one a moment to disappear)."""
    deadline = time.time() + (5 if wait else 0)
    while True:
        found = [pid for pid, _ in autopull_processes(str(root))]
        if not found or time.time() >= deadline:
            return found
        time.sleep(0.05)


@pytest.fixture
def env(tmp_path, monkeypatch, capsys):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("colab", "rsync"):
        target = bindir / name
        shutil.copy(HERE / "fake_colab.py", target)
        target.chmod(target.stat().st_mode | stat.S_IXUSR)
    fake_dir = tmp_path / "fake"
    fake_dir.mkdir()
    key = tmp_path / "id_test"
    key.write_text("private")
    (tmp_path / "id_test.pub").write_text("ssh-ed25519 AAAA test")
    work = tmp_path / "work"
    out_root = tmp_path / "out"
    monkeypatch.setenv("COLAB_BIN", str(bindir / "colab"))
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    monkeypatch.setenv("COLABCTL_DIR", str(work))
    monkeypatch.setenv("COLABCTL_OUTPUT_ROOT", str(out_root))
    monkeypatch.setenv("COLAB_SSH_KEY", str(key))
    monkeypatch.setenv("FAKE_COLAB_DIR", str(fake_dir))
    monkeypatch.delenv("COLAB_SESSION", raising=False)
    monkeypatch.delenv("COLAB_CLI_REQUEST_TIMEOUT", raising=False)
    sleeps: list[float] = []
    clock = [1_000_000.0]  # the poll loops' clock: every sleep advances it by at least a second
    since_sleep = [0]  # CLI calls since the last sleep
    runaway: list[str] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) > MAX_SLEEPS_PER_TEST:
            runaway.append("too many sleeps")
            raise AssertionError(f"more than {MAX_SLEEPS_PER_TEST} sleeps in one test: a poll loop "
                                 "lost its timeout")
        since_sleep[0] = 0
        clock[0] += max(float(seconds), 1.0)

    real_run_proc = ctl.run_proc

    def guarded_run_proc(argv, **kw):
        """The fake clock moves only in `fake_sleep`: a poll loop that lost its sleep would never reach
        --max-seconds.  No loop makes this many CLI calls between two sleeps, so fail fast instead."""
        since_sleep[0] += 1
        if since_sleep[0] > MAX_CALLS_BETWEEN_SLEEPS:
            runaway.append(" ".join(argv[:3]))
            raise AssertionError(f"more than {MAX_CALLS_BETWEEN_SLEEPS} CLI calls without a sleep: a poll "
                                 "loop is spinning")
        return real_run_proc(argv, **kw)

    monkeypatch.setattr(ctl, "_sleep", fake_sleep)
    monkeypatch.setattr(ctl, "_now", lambda: clock[0])
    monkeypatch.setattr(ctl, "run_proc", guarded_run_proc)
    monkeypatch.setattr(ctl, "REPO", tmp_path / "repo")  # bundle location for preflight/push
    (tmp_path / "repo" / "dist").mkdir(parents=True)
    (tmp_path / "repo" / "configs").mkdir()
    (tmp_path / "repo" / "configs" / "a.yaml").write_text("seed: 1\n")

    class Env:
        pass

    e = Env()
    e.tmp, e.fake, e.work, e.out_root, e.key, e.sleeps = tmp_path, Fake(fake_dir), work, out_root, key, sleeps
    e.clock = clock
    e.runaway = runaway
    e.repo = tmp_path / "repo"
    e.cap = capsys

    def run(*args: str):
        rc = ctl.main(list(args))
        captured = capsys.readouterr()
        return rc, captured.out, captured.err

    def run_json(*args: str):
        rc, out, err = run(*args)
        lines = [ln for ln in out.strip().splitlines() if ln.strip()]
        doc = json.loads(lines[-1]) if lines else None
        return rc, doc, err

    e.run, e.run_json = run, run_json
    e.state = lambda: json.loads((work / "state.json").read_text())
    e.set_state = lambda **kw: ctl.save_state(ctl.load_cfg(), kw)
    created: list[int] = []
    e.created = created
    yield e
    pid = pid2 = None
    try:
        saved = json.loads((work / "state.json").read_text())
        pid, pid2 = saved.get("launcher_pid"), saved.get("autopull_pid")
    except (OSError, ValueError):
        pass
    for p in [pid, pid2, *created, *_autopulls_under(tmp_path)]:
        if p:
            try:
                os.killpg(p, signal.SIGKILL)
            except OSError:
                pass
    for p in _autopulls_under(tmp_path, wait=True):  # nothing detached may outlive the test
        raise AssertionError(f"an autopull (pid {p}) of this test survived its teardown")
    assert not runaway, f"a poll loop spun without sleeping (the assertion may have been swallowed): {runaway[:3]}"


def make_bundle(e) -> tuple[Path, str]:
    bundle = e.repo / "dist" / "genrec_cloud_bundle.tar.gz"
    bundle.write_bytes(b"bundle bytes")
    sha = hashlib.sha256(b"bundle bytes").hexdigest()
    (e.repo / "dist" / "genrec_cloud_bundle.tar.gz.sha256").write_text(f"{sha}  genrec_cloud_bundle.tar.gz\n")
    return bundle, sha


# ------------------------------------------------------------------------------------ parsers
def test_parse_usage():
    assert ctl.parse_usage(USAGE) == {"balance": 300.0, "rate_per_hour": 0.0, "assignments": 0}
    text = "[colab] hi\nCurrent balance: 12.50 compute units\nUsage rate: 9.13/hr\nActive assignments: 2"
    assert ctl.parse_usage(text) == {"balance": 12.5, "rate_per_hour": 9.13, "assignments": 2}
    assert ctl.parse_usage("Current balance: 1 compute units") is None
    assert ctl.parse_usage("") is None


def test_parse_sessions():
    text = MINE + ORPHAN + "[colab] Pruned 1 stale local session(s).\n"
    sessions = ctl.parse_sessions(text)
    assert [s["name"] for s in sessions] == ["genrec", "?"]
    assert sessions[0]["endpoint"] == "ep-abc123" and sessions[0]["hardware"] == "A100"
    assert ctl.parse_sessions(NO_SESSIONS) == []


def test_redact_masks_tokens():
    text = ("wss://h/colab/ssh?colab-runtime-proxy-token=SECRET123&x=1 Authorization: Bearer abc.def-ghi "
            "access_token=ya29.AAAAAAAA1234 refresh_token: \"1//0gABCDEFGHIJKLMNOPQRSTUVWX\" "
            "hf_" + "a" * 30)
    red = ctl.redact(text)
    for secret in ("SECRET123", "abc.def-ghi", "ya29.AAAAAAAA1234", "0gABCDEFGHIJKLMNOPQRSTUVWX", "a" * 30):
        assert secret not in red
    assert "x=1" in red


def test_run_proc_kills_the_process_group_on_timeout(tmp_path):
    marker = tmp_path / "child.pid"
    code = ("import os,subprocess,sys,time;"
            f"p=subprocess.Popen(['sleep','60']);open({str(marker)!r},'w').write(str(p.pid));time.sleep(60)")
    t0 = time.time()
    res = ctl.run_proc([sys.executable, "-c", code], timeout=1.0, env=dict(os.environ))
    assert res.timed_out and res.rc == 124 and time.time() - t0 < 10
    child = int(marker.read_text())
    deadline = time.time() + 5
    while time.time() < deadline:
        try:
            os.kill(child, 0)
            stat_txt = Path(f"/proc/{child}/stat").read_text()
            if stat_txt.rsplit(")", 1)[-1].split()[0] == "Z":
                break
        except (ProcessLookupError, FileNotFoundError):
            break
        time.sleep(0.05)
    else:
        raise AssertionError("child of the timed-out command is still alive")


def test_a_test_without_its_own_fake_cannot_reach_the_real_colab_cli():
    """conftest.py points COLAB_BIN at nothing before every test; colabctl would otherwise use `colab` from PATH,
    which on a developer machine is signed in to a real account.  (Resolved only: nothing is executed.)"""
    cfg = ctl.load_cfg()
    assert not Path(cfg.colab_bin).exists() and shutil.which(cfg.colab_bin) is None


def test_the_poll_guard_stops_a_loop_that_lost_its_sleep(env, monkeypatch):
    """The fake clock moves only in the fake sleep: without the guard this loop would never reach --max-seconds."""
    env.fake.rule(r"status\.json", wdoc()).rule(r"^usage$", USAGE)
    ticks = []

    def no_clock(seconds):  # the regression: a sleep that does not move the clock
        ticks.append(seconds)
        assert len(ticks) < 200, "the guard did not stop the loop"

    monkeypatch.setattr(ctl, "_sleep", no_clock)
    with pytest.raises(AssertionError, match="without a sleep"):
        env.run("wait", "--poll", "0", "--max-seconds", "1000")
    assert env.runaway
    env.runaway.clear()  # reported; the fixture's own teardown check must not fail this test


def test_missing_colab_binary_is_a_clean_failure(env, monkeypatch):
    monkeypatch.setenv("COLAB_BIN", str(env.tmp / "nope"))
    rc, _, err = env.run("usage")
    assert rc == 1 and "usage" in err


def _not_executable(directory: Path) -> Path:
    broken = directory / "colab-not-executable"
    broken.write_text("#!/bin/sh\necho never\n")
    broken.chmod(0o644)
    return broken


def test_run_proc_reports_a_binary_that_cannot_be_executed(tmp_path):
    res = ctl.run_proc([str(_not_executable(tmp_path))], timeout=5, env=dict(os.environ))
    assert res.rc == 126 and not res.ok and "cannot execute" in res.err and "PermissionError" in res.err


def test_a_binary_that_cannot_be_executed_is_a_clean_failure_everywhere(env, monkeypatch):
    """A misconfigured COLAB_BIN (exists, not executable) must not end `wait`, `pull` or `status` in a traceback:
    `wait` exits non-zero only for vm_lost / vm_unreachable, which is what an unusable CLI is."""
    monkeypatch.setenv("COLAB_BIN", str(_not_executable(env.tmp)))
    rc, out, err = env.run("usage")
    assert rc == 1 and "cannot execute" in err and "Traceback" not in err
    rc, out, err = env.run("status")
    assert rc == 1 and "Traceback" not in err and "cannot execute" in json.loads(out)["error"]
    rc, out, err = env.run("pull")
    assert rc == 1 and "Traceback" not in err and "cannot list" in err
    rc, out, err = env.run("wait", "--poll", "0", "--max-seconds", "40")
    assert rc == 1 and out.startswith("EXIT vm_unreachable |") and "Traceback" not in err and len(out.splitlines()) == 1


# ------------------------------------------------------------------------------------- usage
def test_usage_parses_and_logs(env):
    env.fake.rule(r"^usage$", USAGE)
    rc, doc, _ = env.run_json("usage")
    assert rc == 0 and doc == {"balance": 300.0, "rate_per_hour": 0.0, "assignments": 0}
    log = (env.work / "usage_log.tsv").read_text().splitlines()
    assert log[0] == "time\tbalance\trate_per_hour\tassignments" and log[1].endswith("\t300.0\t0.0\t0")
    env.run("usage")
    assert len((env.work / "usage_log.tsv").read_text().splitlines()) == 3


def test_every_call_closes_stdin_sets_timeout_and_no_color(env, monkeypatch):
    env.fake.rule(r"^usage$", USAGE)
    env.run("usage")
    call = env.fake.calls()[0]
    assert call["stdin_devnull"] is True and call["timeout_env"] == "600" and call["no_color"] == "1"
    monkeypatch.setenv("COLAB_CLI_REQUEST_TIMEOUT", "42")
    env.run("usage")
    assert env.fake.calls()[1]["timeout_env"] == "42"


def test_usage_failure_modes(env):
    env.fake.rule(r"^usage$", {"out": "garbage"}, NEED_AUTH, {"rc": 1, "err": "boom"})
    assert env.run("usage")[0] == 1
    assert env.run("usage")[0] == 3
    assert env.run("usage")[0] == 1


# --------------------------------------------------------------------------------- preflight
def test_preflight_ok(env):
    make_bundle(env)
    (env.tmp / "id_test.pub").write_text("ssh-ed25519 AAAA")
    env.fake.rule(r"^version$", VERSION).rule(r"^sessions$", NO_SESSIONS).rule(r"^usage$", USAGE)
    rc, doc, _ = env.run_json("preflight")
    assert rc == 0 and doc["ok"] is True and doc["warnings"] == []
    assert doc["checks"]["usage"]["balance"] == 300.0 and doc["checks"]["bundle"]["ok"] is True
    assert env.fake.commands() == ["version", "sessions", "usage"]  # nothing is allocated


def test_preflight_not_signed_in_needs_the_operator(env):
    make_bundle(env)
    env.fake.rule(r"^version$", VERSION).rule(r"^sessions$", NEED_AUTH)
    rc, doc, err = env.run_json("preflight")
    assert rc == 3 and doc["checks"]["auth"]["ok"] is False and "colab sessions" in doc["checks"]["auth"]["help"]
    assert "https://x" not in json.dumps(doc)  # the consent URL is not echoed
    assert "usage" not in env.fake.commands()


def test_preflight_warnings_and_failures(env):
    make_bundle(env)
    env.fake.rule(r"^version$", "Version: 0.9.1").rule(r"^sessions$", ORPHAN).rule(r"^usage$", USAGE)
    rc, doc, _ = env.run_json("preflight")
    assert rc == 0 and len(doc["warnings"]) == 2
    (env.repo / "dist" / "genrec_cloud_bundle.tar.gz").write_bytes(b"tampered")
    rc, doc, _ = env.run_json("preflight")
    assert rc == 1 and doc["checks"]["bundle"]["ok"] is False
    make_bundle(env)
    env.key.unlink()
    rc, doc, _ = env.run_json("preflight")
    assert rc == 1 and doc["checks"]["ssh_key"]["ok"] is False


# ---------------------------------------------------------------------------------------- up
def up_rules(env, new, sessions_after=MINE, *, before=NO_SESSIONS):
    env.fake.rule(r"^sessions$", before, sessions_after)
    env.fake.rule(r"^new ", *new)
    env.fake.rule(r"^usage$", USAGE)
    env.fake.rule(r"^ssh .* -- .*nvidia-smi", PROBE_OUT)


def test_up_success(env):
    up_rules(env, ["[colab] Creating session 'genrec'...\n[colab] Session READY.\n"])
    rc, doc, _ = env.run_json("up")
    assert rc == 0 and doc["up"] is True and doc["endpoint"] == "ep-abc123"
    assert doc["probe"]["gpu"].startswith("NVIDIA A100") and doc["probe"]["rsync"] == "yes"
    assert env.fake.argvs("new") == [["new", "-s", "genrec", "--gpu", "A100"]]
    state = env.state()
    assert state["session"] == "genrec" and state["endpoint"] == "ep-abc123" and state["accelerator"] == "A100"
    assert stat.S_IMODE((env.work / "state.json").stat().st_mode) == 0o600
    ssh_argv = env.fake.argvs("ssh")[0]
    assert ssh_argv[:5] == ["ssh", "-s", "genrec", "-i", str(env.key)] and ssh_argv[5] == "--"
    assert env.fake.calls()[1]["timeout_env"] == "600"
    assert "token" not in (env.work / "state.json").read_text().lower()


def test_up_high_mem_and_gpu_flags(env):
    up_rules(env, ["[colab] Session READY."])
    env.run("up", "--gpu", "L4", "--high-mem")
    assert env.fake.argvs("new") == [["new", "-s", "genrec", "--gpu", "L4", "--high-mem"]]


def test_up_session_name_comes_from_the_environment(env, monkeypatch):
    monkeypatch.setenv("COLAB_SESSION", "other")
    env.fake.rule(r"^sessions$", NO_SESSIONS, MINE.replace("genrec", "other"))
    env.fake.rule(r"^new ", "READY").rule(r"^usage$", USAGE).rule(r"^ssh ", PROBE_OUT)
    assert env.run("up")[0] == 0
    assert env.fake.argvs("new")[0][:3] == ["new", "-s", "other"]
    assert env.fake.argvs("ssh")[0][:3] == ["ssh", "-s", "other"]


def test_up_refuses_when_a_session_is_recorded_or_listed(env):
    env.set_state(session="genrec", endpoint="ep-abc123")
    env.fake.rule(r"^sessions$", MINE)
    rc, _, err = env.run("up")
    assert rc == 1 and "still listed" in err and "down" in err and "new" not in env.fake.commands()
    assert (env.work / "state.json").exists()
    (env.work / "state.json").unlink()
    rc, _, err = env.run("up")
    assert rc == 1 and "already listed" in err and "new" not in env.fake.commands()


def test_up_forgets_a_recorded_session_that_the_server_no_longer_lists(env):
    """After the idle watchdog released the runtime the stale local record must not block `up`."""
    env.set_state(session="genrec", endpoint="ep-gone", launcher_pid=None)
    up_rules(env, ["[colab] Creating session 'genrec'...\n[colab] Session READY.\n"])
    rc, doc, err = env.run_json("up")
    assert rc == 0 and "no longer lists" in err and doc["endpoint"] == "ep-abc123"
    assert env.state()["endpoint"] == "ep-abc123"
    assert env.fake.argvs("new") == [["new", "-s", "genrec", "--gpu", "A100"]]


def test_up_retries_with_linear_backoff(env):
    refused = {"rc": 1, "err": "[colab] Allocation refused (precondition failed). busy\n"}
    env.fake.rule(r"^sessions$", NO_SESSIONS, NO_SESSIONS, NO_SESSIONS, MINE)
    env.fake.rule(r"^new ", refused, refused, "[colab] Session READY.")
    env.fake.rule(r"^usage$", USAGE).rule(r"^ssh ", PROBE_OUT)
    rc, doc, _ = env.run_json("up", "--backoff", "60")
    assert rc == 0 and len(env.fake.argvs("new")) == 3
    assert env.sleeps[:2] == [60.0, 120.0]  # linear back-off, and no sleeping at the very end
    assert env.state()["session"] == "genrec"


def test_up_gives_up_after_the_retries(env):
    refused = {"rc": 1, "err": "[colab] Allocation refused (precondition failed).\n"}
    env.fake.rule(r"^sessions$", NO_SESSIONS).rule(r"^new ", refused)
    rc, _, err = env.run("up", "--retries", "3", "--backoff", "5")
    assert rc == 1 and len(env.fake.argvs("new")) == 3 and env.sleeps == [5.0, 10.0]
    assert not (env.work / "state.json").exists() and "3 attempts" in err


def test_up_does_not_retry_a_rejected_accelerator(env):
    rejected = {"rc": 1, "err": "[colab] Backend rejected accelerator 'A100'. You may not have quota\n"}
    env.fake.rule(r"^sessions$", NO_SESSIONS).rule(r"^new ", rejected)
    rc, _, err = env.run("up")
    assert rc == 1 and len(env.fake.argvs("new")) == 1 and "cannot use A100" in err and env.sleeps == []


def test_up_detects_an_orphan_and_stops_creating_runtimes(env):
    timeout = {"rc": 1, "err": "ReadTimeout: HTTPSConnectionPool read timed out\n"}
    env.fake.rule(r"^sessions$", OLD_ORPHAN, OLD_ORPHAN + ORPHAN)
    env.fake.rule(r"^new ", timeout, "[colab] Session READY.")
    rc, _, err = env.run("up", "--allow-unnamed")
    assert rc == 3
    assert "ep-orphan9" in err and "release_assignment.py" in err and "ep-old1" not in err
    assert len(env.fake.argvs("new")) == 1  # never a second runtime on top of the orphan
    assert not (env.work / "state.json").exists() and env.sleeps == []


def test_up_refuses_to_create_a_runtime_on_top_of_an_existing_unnamed_assignment(env):
    """A second `up` after an orphan was reported must not allocate again (credit safety)."""
    env.fake.rule(r"^sessions$", ORPHAN).rule(r"^new ", "[colab] Session READY.")
    rc, doc, err = env.run_json("up")
    assert rc == 3 and env.fake.argvs("new") == []
    assert "ep-orphan9" in err and "release_assignment.py release" in err and "--allow-unnamed" in err
    assert not (env.work / "state.json").exists()
    rc, _, err = env.run("up")  # and again: still refused
    assert rc == 3 and env.fake.argvs("new") == []


def test_up_preexisting_orphans_are_not_blamed(env):
    refused = {"rc": 1, "err": "[colab] Allocation refused (precondition failed).\n"}
    env.fake.rule(r"^sessions$", OLD_ORPHAN, OLD_ORPHAN, OLD_ORPHAN + MINE)
    env.fake.rule(r"^new ", refused, "[colab] Session READY.")
    env.fake.rule(r"^usage$", USAGE).rule(r"^ssh ", PROBE_OUT)
    rc, doc, _ = env.run_json("up", "--backoff", "0", "--allow-unnamed")
    assert rc == 0 and len(env.fake.argvs("new")) == 2 and doc["unnamed_assignments"] == ["ep-old1"]


def test_up_failed_new_but_session_listed_continues(env):
    env.fake.rule(r"^sessions$", NO_SESSIONS, MINE)
    env.fake.rule(r"^new ", {"rc": 1, "err": "[colab] weird failure\n"})
    env.fake.rule(r"^usage$", USAGE).rule(r"^ssh ", PROBE_OUT)
    rc, doc, _ = env.run_json("up")
    assert rc == 0 and len(env.fake.argvs("new")) == 1 and doc["endpoint"] == "ep-abc123"


def test_up_sessions_unavailable_after_a_failure_needs_the_operator(env):
    env.fake.rule(r"^sessions$", NO_SESSIONS, {"rc": 1, "err": "network down"})
    env.fake.rule(r"^new ", {"rc": 1, "err": "[colab] boom\n"})
    rc, _, err = env.run("up")
    assert rc == 3 and "leaked" in err and len(env.fake.argvs("new")) == 1


def test_up_success_but_not_listed_is_an_orphan_alarm(env):
    env.fake.rule(r"^sessions$", NO_SESSIONS, ORPHAN).rule(r"^new ", "[colab] Session READY.")
    rc, _, err = env.run("up")
    assert rc == 3 and "ep-orphan9" in err and not (env.work / "state.json").exists()


def test_up_not_signed_in(env):
    env.fake.rule(r"^sessions$", NEED_AUTH)
    rc, _, err = env.run("up")
    assert rc == 3 and "colab sessions" in err and "new" not in env.fake.commands()


def test_up_probe_failure_keeps_the_state_and_warns(env):
    env.fake.rule(r"^sessions$", NO_SESSIONS, MINE).rule(r"^new ", "READY").rule(r"^usage$", USAGE)
    env.fake.rule(r"^ssh ", {"rc": 1, "err": "[colab] SSH session limit reached (HTTP 429)\n"})
    rc, _, err = env.run("up")
    assert rc == 1 and "down" in err and env.state()["session"] == "genrec"
    assert len(env.fake.argvs("ssh")) == 3  # three attempts


# --------------------------------------------------------------------------------------- push
def test_push_uploads_and_extracts(env):
    bundle, sha = make_bundle(env)
    env.fake.rule(r"^upload ", "[colab] Uploaded").rule(r"^ssh .*sha256sum -c", "PUSH_OK\n")
    rc, doc, _ = env.run_json("push")
    assert rc == 0 and doc["push"] is True and doc["sha256"] == sha
    ups = env.fake.argvs("upload")
    assert ups[0] == ["upload", "-s", "genrec", str(bundle), "/content/genrec_cloud_bundle.tar.gz"]
    assert ups[1][-1] == "/content/genrec_cloud_bundle.tar.gz.sha256"
    cmd = env.fake.argvs("ssh")[0][-1]
    assert "sha256sum -c genrec_cloud_bundle.tar.gz.sha256" in cmd and "tar xzf" in cmd
    assert "/content/genrec_ctl/queue" in cmd and "rm -rf /content/genrec_cloud;" not in cmd  # outputs survive


def test_push_refuses_to_overwrite_the_code_of_a_running_queue(env):
    make_bundle(env)
    env.fake.rule(r"^upload ", "ok").rule(r"^ssh .*sha256sum -c", {"rc": 3, "out": "QUEUE_RUNNING\n"})
    rc, _, err = env.run("push")
    assert rc == 1 and "queue is running" in err
    cmd = env.fake.argvs("ssh")[0][-1]
    # the guard comes before the extraction and checks the live queue pid
    assert cmd.index("queue.pid") < cmd.index("tar xzf") and "kill -0" in cmd


def test_a_bad_request_timeout_is_a_usage_error(env, monkeypatch):
    monkeypatch.setenv("COLAB_CLI_REQUEST_TIMEOUT", "soon")
    assert env.run("usage")[0] == 2 and env.fake.calls() == []


def test_push_failure_modes(env):
    bundle, sha = make_bundle(env)
    rc, _, err = env.run("push", "--bundle", str(env.tmp / "missing.tar.gz"))
    assert rc == 1 and env.fake.calls() == []
    bundle.write_bytes(b"tampered")
    rc, _, err = env.run("push")
    assert rc == 1 and "does not match" in err and env.fake.calls() == []
    make_bundle(env)
    env.fake.rule(r"^upload ", {"rc": 1, "out": "[colab] Error: 413"})
    rc, _, err = env.run("push")
    assert rc == 1 and "upload" in err
    env.fake.rules.clear()
    env.fake.rule(r"^upload ", "ok").rule(r"^ssh ", {"rc": 1, "out": "sha256sum: WARNING: FAILED"})
    assert env.run("push")[0] == 1


# -------------------------------------------------------------------------------------- setup
def test_setup_runs_capture_then_vm_setup(env):
    env.fake.rule(r"^exec ", "wrote /content/genrec_ctl/kernel_env.sh")
    env.fake.rule(r"vm_setup\.sh", "== probe\nsetup complete\n")
    env.fake.rule(r"cat /content/genrec_ctl/setup.ok", json.dumps({"gpu": "A100", "torch": "2.14"}))
    rc, doc, _ = env.run_json("setup", "--env", "BASE_MODEL=Qwen/Qwen2.5-1.5B", "--env", "SKIP_MODEL=1")
    assert rc == 0 and doc["info"]["gpu"] == "A100"
    ex = env.fake.argvs("exec")[0]
    assert ex[:5] == ["exec", "-s", "genrec", "--timeout", "120"] and ex[5] == "-f"
    assert ex[6].endswith("scripts/colab/capture_env.py")
    cmd = [a for a in env.fake.argvs("ssh") if "vm_setup.sh" in a[-1]][0][-1]
    assert cmd == "BASE_MODEL=Qwen/Qwen2.5-1.5B SKIP_MODEL=1 bash /content/genrec_cloud/scripts/colab/vm_setup.sh"
    assert Path(doc["log"]).read_text().startswith("== probe")


def test_setup_failure_and_bad_env(env):
    env.fake.rule(r"^exec ", "ok").rule(r"vm_setup\.sh", {"rc": 1, "out": "SETUP FAILED: transformers 5.23.0\n"})
    env.fake.rule(r"cat /content/genrec_ctl/setup.ok", {"rc": 1, "err": "No such file"})
    rc, out, err = env.run("setup")
    assert rc == 1 and "vm_setup.sh failed" in err and "SETUP FAILED" in err


def test_setup_rejects_env_names_outside_the_whitelist_before_any_call(env):
    for bad in ("EVIL=1", "FOO", "PATH=/x"):
        rc, _, err = env.run("setup", "--env", bad)
        assert rc == 2 and "--env takes KEY=VALUE" in err
    assert env.fake.calls() == []


def test_setup_stops_when_the_kernel_capture_fails(env):
    env.fake.rule(r"^exec ", {"rc": 1, "out": "kernel died"})
    rc, _, err = env.run("setup")
    assert rc == 1 and "kernel environment" in err and env.fake.argvs("ssh") == []


# ---------------------------------------------------------------------------------------- smoke
def test_smoke(env):
    env.fake.rule(r"smoke_e2e\.sh", "SMOKE OK\n")
    rc, doc, _ = env.run_json("smoke")
    assert rc == 0 and doc["smoke"] is True and "SMOKE OK" in doc["tail"]
    assert env.fake.argvs("ssh")[0][-1] == ("cd /content/genrec_cloud && "
                                            "PYTHON=/content/genrec_env/bin/python bash scripts/smoke_e2e.sh")
    env.fake.rules.clear()
    env.fake.rule(r"smoke_e2e\.sh", {"rc": 3, "out": "SMOKE FAILED"})
    rc, doc, _ = env.run_json("smoke")
    assert rc == 1 and doc["smoke"] is False and doc["rc"] == 3


# ------------------------------------------------------------------------------------- enqueue
def write_job(e, name="10_a.job", text="RUN=a\nCONFIG=configs/a.yaml\n") -> Path:
    path = e.tmp / name
    path.write_text(text)
    return path


def test_enqueue_validates_then_uploads(env):
    job = write_job(env)
    env.fake.rule(r"ls -1 /content/genrec_ctl/queue", "20_x.job\n20_x.job.done\n").rule(r"^upload ", "ok")
    rc, doc, _ = env.run_json("enqueue", str(job))
    assert rc == 0 and doc == {"enqueued": [{"job": "10_a.job", "run": "a"}]}
    assert env.fake.argvs("upload")[0] == ["upload", "-s", "genrec", str(job), "/content/genrec_ctl/queue/10_a.job"]
    assert env.fake.upload("/content/genrec_ctl/queue/10_a.job") == job.read_text()


def test_enqueue_rejects_invalid_files_before_any_call(env):
    bad = write_job(env, "10_bad.job", "RUN=a\nCONFIG=configs/a.yaml\nOVERRIDES=train.grad_accum_steps=2\n")
    good = write_job(env, "20_good.job", "RUN=g\nCONFIG=configs/a.yaml\n")
    rc, _, err = env.run("enqueue", str(good), str(bad))
    assert rc == 1 and "grad_accum_steps" in err and env.fake.calls() == []
    rc, _, err = env.run("enqueue", str(env.tmp / "missing.job"))
    assert rc == 1 and env.fake.calls() == []


def test_enqueue_refuses_a_job_that_already_has_a_marker(env):
    job = write_job(env, "20_x.job", "RUN=x\nCONFIG=configs/a.yaml\n")
    env.fake.rule(r"ls -1 /content/genrec_ctl/queue", "20_x.job\n20_x.job.done\n")
    rc, _, err = env.run("enqueue", str(job))
    assert rc == 1 and "done" in err and env.fake.argvs("upload") == []


def test_enqueue_without_ssh_uploads_with_a_warning(env):
    job = write_job(env)
    env.fake.rule(r"ls -1", {"rc": 1, "err": "429"}).rule(r"^upload ", "ok")
    rc, _, err = env.run("enqueue", str(job))
    assert rc == 0 and "duplicate check" in err and len(env.fake.argvs("upload")) == 1


# --------------------------------------------------------------------------------------- start
def start_rules(env, *, setup="SETUP_OK\n", first=None, later=None):
    env.fake.rule(r"test -f /content/genrec_ctl/setup.ok", setup)
    env.fake.rule(r"vm_status\.py", first or status_doc(pending=["10_a.job"]),
                  later or status_doc(alive=True, pid=1, current={"job": "10_a.job"}, pending=[]))
    env.fake.rule(r"^upload ", "ok").rule(r"rm -f /content/genrec_ctl/STOP", "")
    env.fake.rule(r"^exec ", {"sleep": 30})


def test_start_uploads_the_session_and_spawns_the_launcher(env):
    start_rules(env)
    rc, doc, _ = env.run_json("start", "--per-device-batch", "32", "--grace", "600", "--on-fail", "continue",
                              "--poll", "0", "--no-autopull")
    assert rc == 0 and doc["started"] is True and doc["queue"]["alive"] is True
    assert doc["autopull_pid"] is None and "autopull_pid" not in env.state()
    assert env.fake.upload("/content/genrec_ctl/session.env") == (
        "PER_DEVICE_BATCH=32\nINFER_BATCH=16\nON_FAIL=continue\n")
    deadline = time.time() + 10
    while not env.fake.argvs("exec") and time.time() < deadline:
        time.sleep(0.05)
    ex = env.fake.argvs("exec")[0]
    assert ex[:5] == ["exec", "-s", "genrec", "--timeout", "0"]  # no output timeout: the cell runs for hours
    assert "GENREC_IDLE_GRACE_S=600" in ex and ex[-2] == "-f" and ex[-1].endswith("scripts/colab/kernel_launcher.py")
    pid = env.state()["launcher_pid"]
    assert doc["launcher_pid"] == pid and ctl.pid_alive(pid)
    exec_call = [c for c in env.fake.calls() if c["argv"][0] == "exec"][0]
    assert exec_call["stdin_devnull"] is True and exec_call["timeout_env"] == "600"
    assert list(env.work.glob("exec_launcher_*.log"))


def test_start_waits_between_its_polls_of_the_queue(env):
    start_rules(env)
    env.fake.rules[1]["responses"] = [  # the check before the launch, a poll that sees nothing yet, the queue
        status_doc(pending=["10_a.job"]), status_doc(pending=["10_a.job"]),
        status_doc(alive=True, pid=1, current={"job": "10_a.job"})]
    env.fake.save()
    rc, doc, _ = env.run_json("start", "--poll", "7", "--no-autopull")
    assert rc == 0 and doc["queue"]["alive"] is True
    assert env.sleeps == [7.0, 7.0]  # one pause before every poll, not a busy loop over ssh
    assert len([a for a in env.fake.argvs("ssh") if "vm_status.py" in a[-1]]) == 3  # before the launch + 2 polls


def test_start_preconditions(env):
    start_rules(env, setup="")
    rc, _, err = env.run("start", "--poll", "0")
    assert rc == 1 and "setup" in err and env.fake.argvs("exec") == []
    env.fake.rules.clear()
    start_rules(env, first=status_doc(pending=[]))
    rc, _, err = env.run("start", "--poll", "0")
    assert rc == 1 and "no pending jobs" in err and env.fake.argvs("exec") == []
    env.fake.rules.clear()
    start_rules(env, first=status_doc(alive=True, pending=["10_a.job"]))
    rc, _, err = env.run("start", "--poll", "0")
    assert rc == 1 and "already running" in err and env.fake.argvs("exec") == []


@pytest.mark.parametrize("args", [["--per-device-batch", "0"], ["--per-device-batch", "-4"],
                                  ["--infer-batch", "0"], ["--grace", "-1"]])
def test_start_rejects_nonsense_numbers_before_any_call(env, args):
    rc, _, err = env.run("start", *args)
    assert rc == 2 and env.fake.calls() == []


def test_start_refuses_when_a_launcher_client_is_alive(env):
    start_rules(env)
    env.set_state(session="genrec", launcher_pid=os.getpid())
    rc, _, err = env.run("start", "--poll", "0")
    assert rc == 1 and "already running" in err and env.fake.calls() == []


def test_start_reports_a_launcher_that_died(env):
    start_rules(env)
    env.fake.rules[-1] = {"match": r"^exec ", "prog": "colab", "responses": [{"rc": 1, "out": "boom wss://h/x?colab-runtime-proxy-token=SECRET9"}]}
    env.fake.save()
    env.fake.rules[1]["responses"] = [status_doc(pending=["10_a.job"])]  # the queue never comes up
    env.fake.save()
    rc, _, err = env.run("start", "--poll", "0.2")
    assert rc == 1 and "exited early" in err
    assert "boom" in err and "SECRET9" not in err  # the log tail is shown, tokens masked


# --------------------------------------------------------------------------------------- attach
def test_attach_spawns_a_noop_exec_only_when_no_client_runs(env):
    env.fake.rule(r"^exec ", {"sleep": 30})
    rc, doc, _ = env.run_json("attach", "--no-autopull")
    assert rc == 0 and doc["new"] is True and doc["autopull_pid"] is None
    deadline = time.time() + 10
    while not env.fake.argvs("exec") and time.time() < deadline:
        time.sleep(0.05)
    ex = env.fake.argvs("exec")[0]
    assert ex[:5] == ["exec", "-s", "genrec", "--timeout", "0"] and ex[-1].endswith("noop.py")
    rc, doc, _ = env.run_json("attach", "--no-autopull")
    assert rc == 0 and doc["new"] is False and len(env.fake.argvs("exec")) == 1


# --------------------------------------------------------------------------------------- status
FULL = json.dumps({
    "now": 2, "queue": {"alive": True, "pid": 5, "current": {"job": "10_a.job", "run": "a", "started_at": 1},
                        "done": [], "failed": [], "pending": ["20_b.job"], "exit": None},
    "pipeline": {"run": "a", "step": "train", "step_started_at": 1, "timings": {}},
    "progress": {"state": "training", "stage": "full_sft", "stage_index": 1, "n_stages": 2, "epoch": 2,
                 "epochs": 4, "step": 1234, "total_steps": 4064, "loss": 2.31, "samples_per_s": 150.2,
                 "eta_s": 3905},
    "progress_age_s": 12.0, "generate": {"split": "val", "done": 100, "total": 200, "rate": 33.0},
    "gpu": {"name": "NVIDIA A100", "util": 98, "mem_used_mb": 33012, "mem_total_mb": 40960},
    "disk_free_gb": 120.5, "sentinels": {"STOP": False, "HOLD": False}})


def test_status_summary_and_json(env):
    env.fake.rule(r"vm_status\.py", FULL).rule(r"^usage$", "Current balance: 250.30 compute units\n"
                                              "Usage rate: 9.10/hr\nActive assignments: 1\n")
    rc, out, _ = env.run("status")
    assert rc == 0
    for expected in ("10_a.job", "step 1234/4064", "loss 2.31", "ETA 1:05:05", "150.2 samples/s", "33012/40960",
                     "balance 250.3 units", "rate 9.1/hr", "client not running", "generate: val 100/200"):
        assert expected in out
    rc, doc, _ = env.run_json("status", "--json")
    assert rc == 0 and doc["vm"] == "ok" and doc["status"]["progress"]["step"] == 1234
    assert doc["usage"]["balance"] == 250.3 and doc["client_alive"] is False
    env.set_state(session="genrec", launcher_pid=os.getpid())
    assert env.run_json("status", "--json")[1]["client_alive"] is True


def test_status_reports_a_lost_vm(env):
    env.fake.rule(r"vm_status\.py", {"rc": 2, "err": "[colab] session 'genrec' not found. Run `colab sessions`\n"})
    rc, doc, _ = env.run_json("status")
    assert rc == 1 and doc == {"vm": "lost"}
    env.fake.rules.clear()
    env.fake.rule(r"vm_status\.py", {"rc": 1, "err": "[colab] Endpoint not found (HTTP 404): this runtime\n"})
    assert env.run_json("status")[1] == {"vm": "lost"}


def test_status_unreachable_and_garbled(env):
    env.fake.rule(r"vm_status\.py", {"rc": 1, "err": "[colab] SSH session limit reached (HTTP 429)"})
    rc, doc, _ = env.run_json("status")
    assert rc == 1 and doc["vm"] == "unreachable" and "429" in doc["error"]
    env.fake.rules.clear()
    env.fake.rule(r"vm_status\.py", "not json at all")
    assert env.run_json("status")[0] == 1


SSH_BUSY = {"rc": 255, "err": "[colab] Already-active SSH session (HTTP 429): another `colab ssh` is "
                              "connected to this runtime. Disconnect it and retry.\n"}


def test_status_falls_back_to_the_supervisor_snapshot_when_ssh_is_busy(env):
    """One ssh connection per runtime: while an rsync holds it, status comes from status.json."""
    env.fake.rule(r"vm_status\.py", SSH_BUSY).rule(r"^download ", {"write_file": FULL}).rule(r"^usage$", USAGE)
    rc, doc, _ = env.run_json("status", "--json")
    assert rc == 0 and doc["vm"] == "ok" and doc["status"]["via"] == "snapshot"
    assert doc["status"]["progress"]["step"] == 1234
    assert isinstance(doc["status"]["snapshot_age_s"], float)
    argv = env.fake.argvs("download")[0]
    assert argv[:4] == ["download", "-s", "genrec", "/content/genrec_ctl/status.json"]
    rc, out, _ = env.run("status")
    assert rc == 0 and "supervisor snapshot" in out and "step 1234/4064" in out


def test_status_snapshot_fallback_needs_a_valid_document(env):
    env.fake.rule(r"vm_status\.py", SSH_BUSY).rule(r"^download ", {"write_file": "{not json"})
    rc, doc, _ = env.run_json("status")
    assert rc == 1 and doc["vm"] == "unreachable" and "429" in doc["error"]
    env.fake.rules.clear()
    env.fake.rule(r"vm_status\.py", SSH_BUSY).rule(r"^download ", {"rc": 1, "out": "[colab] Download failed: 404\n"})
    assert env.run_json("status")[1]["vm"] == "unreachable"


def _with_results(entries, **extra) -> dict:
    doc = json.loads(FULL)
    doc["results"] = entries
    doc.update(extra)
    return doc


def test_status_names_the_unpulled_results_from_the_live_document(env):
    """The live (ssh) document has no supervisor section: the results themselves say what is unpulled."""
    doc = _with_results([entry("a", "a" * 64, pulled=False), entry("b", "b" * 64, pulled=True),
                         entry("c", None, pulled=False)])
    env.fake.rule(r"vm_status\.py", json.dumps(doc)).rule(r"^usage$", USAGE)
    rc, out, _ = env.run("status")
    assert rc == 0 and "unpulled results: a, c" in out and "idle grace" not in out


def test_status_says_nothing_about_results_when_there_are_none_or_all_are_pulled(env):
    env.fake.rule(r"vm_status\.py", json.dumps(_with_results([entry("b", "b" * 64, pulled=True)])))
    env.fake.rule(r"^usage$", USAGE)
    assert "unpulled" not in env.run("status")[1]
    env.fake.rules.clear()
    env.fake.rule(r"vm_status\.py", json.dumps(_with_results(None))).rule(r"^usage$", USAGE)
    assert "unpulled" not in env.run("status")[1]


def test_status_shows_the_grace_in_force_when_the_snapshot_carries_it(env):
    doc = _with_results([entry("a", pulled=False)],
                        supervisor={"idle_since": None, "grace_s": 3600, "unpulled": ["a"], "release_in_s": None})
    env.fake.rule(r"vm_status\.py", SSH_BUSY).rule(r"^download ", {"write_file": json.dumps(doc)})
    env.fake.rule(r"^usage$", USAGE)
    out = env.run("status")[1]
    assert "unpulled results: a | idle grace 3600s, release in - if idle" in out  # a queue that runs: no countdown
    doc["supervisor"].update(idle_since=5.0, release_in_s=1234.5)
    env.fake.rules.clear()
    env.fake.rule(r"vm_status\.py", SSH_BUSY).rule(r"^download ", {"write_file": json.dumps(doc)})
    env.fake.rule(r"^usage$", USAGE)
    assert "release in 1234.5s if idle" in env.run("status")[1]


def test_summarize_with_an_older_bundle_falls_back_to_the_supervisors_list():
    doc = {"queue": {}, "results": ["a"], "supervisor": {"unpulled": ["a"], "grace_s": 600, "release_in_s": 5}}
    assert "unpulled results: a | idle grace 600s, release in 5s if idle" in ctl.summarize(doc, None, False)


def test_status_via_snapshot_only_never_uses_ssh(env, monkeypatch):
    """A background poller must not take the runtime's single ssh connection."""
    monkeypatch.setenv("COLABCTL_STATUS_VIA", "snapshot")
    env.fake.rule(r"^download ", {"write_file": FULL}).rule(r"^usage$", USAGE)
    rc, doc, _ = env.run_json("status", "--json")
    assert rc == 0 and doc["status"]["via"] == "snapshot" and env.fake.argvs("ssh") == []
    env.fake.rules.clear()
    env.fake.rule(r"^download ", {"rc": 1, "out": "[colab] Session 'genrec' not found.\n"})
    assert env.run_json("status")[1] == {"vm": "lost"} and env.fake.argvs("ssh") == []
    env.fake.rules.clear()
    env.fake.rule(r"^download ", {"rc": 1, "out": "[colab] Download failed: 500 Server Error\n"})
    assert env.run_json("status")[1]["vm"] == "unreachable"


def test_status_does_not_read_a_snapshot_of_a_lost_vm(env):
    env.fake.rule(r"vm_status\.py", {"rc": 2, "err": "[colab] session 'genrec' not found.\n"})
    env.fake.rule(r"^download ", {"write_file": FULL})
    assert env.run_json("status")[1] == {"vm": "lost"} and env.fake.argvs("download") == []


def test_status_survives_an_unavailable_balance(env):
    env.fake.rule(r"vm_status\.py", FULL).rule(r"^usage$", {"rc": 1, "err": "boom"})
    rc, out, _ = env.run("status")
    assert rc == 0 and "balance unknown" in out


# ---------------------------------------------------------------------------------------- logs
def test_logs(env):
    env.fake.rule(r"tail -n 7", "== queue.log\nhello\n")
    rc, out, _ = env.run("logs", "-n", "7")
    assert rc == 0 and "hello" in out
    assert "tail -n 7 /content/genrec_ctl/queue.log" in env.fake.argvs("ssh")[0][-1]


# ----------------------------------------------------------------------------------------- pull
def results_archive(tmp: Path, name="r1", extra=None) -> tuple[Path, str]:
    path = tmp / f"{name}.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for rel, data in {f"outputs/sft/{name}/summary.json": b"{}",
                          f"outputs/candidates/{name}/val.parquet": b"PAR1"}.items():
            info = tarfile.TarInfo(rel)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for info, data in extra or []:
            tar.addfile(info, io.BytesIO(data) if data is not None else None)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def status_with_results(entries, **queue) -> str:
    doc = json.loads(status_doc(**queue))
    doc["results"] = entries
    return json.dumps(doc)


def entry(run="r1", sha="a" * 64, pulled=False, size=10) -> dict:
    return {"run": run, "bytes": size, "sha256": sha, "pulled": pulled}


def pull_rules(env, archive: Path, sha: str, run="r1", listed_sha: str | None = None):
    env.fake.rule(r"vm_status\.py", status_with_results([entry(run, listed_sha or sha)]))
    env.fake.rule(r"^download ", {"copy_file": str(archive)})
    env.fake.rule(r"^upload ", "[colab] Uploaded")


def test_pull_downloads_extracts_and_marks(env):
    archive, sha = results_archive(env.tmp)
    pull_rules(env, archive, sha)
    rc, doc, _ = env.run_json("pull")
    assert rc == 0 and doc["pulled"][0]["run"] == "r1" and doc["pulled"][0]["files"] >= 2 and not doc["failed"]
    assert doc["pulled"][0]["marked_on_vm"] is True and doc["via"] == "ssh"
    assert doc["remarked"] == [] and len(env.fake.argvs("upload")) == 1  # one marker upload, not two
    assert (env.out_root / "outputs/sft/r1/summary.json").read_text() == "{}"
    assert (env.out_root / "outputs/candidates/r1/val.parquet").exists()
    dl = env.fake.argvs("download")[0]
    assert dl[:3] == ["download", "-s", "genrec"] and dl[3] == "/content/genrec_ctl/results/r1.tar.gz"
    assert (env.work / "pulled" / "r1").read_text().strip() == sha
    # the marker goes through the contents API (colab upload), not ssh
    assert env.fake.upload("/content/genrec_ctl/PULLED_r1") == sha + "\n"
    assert not any("sha256sum" in a[-1] or "PULLED_" in a[-1] for a in env.fake.argvs("ssh"))
    rc, doc, _ = env.run_json("pull")  # nothing new
    assert rc == 0 and doc["pulled"] == [] and len(env.fake.argvs("download")) == 1


def test_pull_with_ssh_answering_429_uses_the_snapshot_and_the_contents_api(env):
    """AC8: every ssh call is refused (the single connection is busy): pull still works."""
    archive, sha = results_archive(env.tmp)
    env.fake.rule(r"^ssh ", SSH_BUSY)
    env.fake.rule(r"status\.json", {"write_file": status_with_results([entry("r1", sha)])})
    env.fake.rule(r"results/r1\.tar\.gz", {"copy_file": str(archive)})
    env.fake.rule(r"^upload ", "[colab] Uploaded")
    rc, doc, _ = env.run_json("pull")
    assert rc == 0 and doc["pulled"][0]["run"] == "r1" and doc["pulled"][0]["marked_on_vm"] is True
    assert doc["via"] == "snapshot" and doc["remarked"] == [] and isinstance(doc["snapshot_age_s"], float)
    assert (env.out_root / "outputs/sft/r1/summary.json").read_text() == "{}"
    assert (env.work / "pulled" / "r1").read_text().strip() == sha
    assert env.fake.upload("/content/genrec_ctl/PULLED_r1") == sha + "\n" and len(env.fake.argvs("upload")) == 1
    assert all("vm_status.py" in a[-1] for a in env.fake.argvs("ssh"))  # only the (refused) status attempt


def test_pull_with_ssh_429_rejects_a_checksum_mismatch(env):
    archive, sha = results_archive(env.tmp)
    env.fake.rule(r"^ssh ", SSH_BUSY)
    env.fake.rule(r"status\.json", {"write_file": status_with_results([entry("r1", "f" * 64)])})
    env.fake.rule(r"results/r1\.tar\.gz", {"copy_file": str(archive)})
    env.fake.rule(r"^upload ", "[colab] Uploaded")
    rc, doc, _ = env.run_json("pull")
    assert rc == 1 and doc["failed"] == [{"run": "r1", "error": "checksum mismatch"}] and doc["pulled"] == []
    assert not (env.out_root / "outputs").exists()  # nothing extracted
    assert not (env.work / "pulled" / "r1").exists() and env.fake.argvs("upload") == []


def test_pull_reports_a_failed_marker_upload_without_failing(env):
    archive, sha = results_archive(env.tmp)
    pull_rules(env, archive, sha)
    env.fake.rules[-1] = {"match": r"^upload ", "prog": "colab", "responses": [{"rc": 1, "out": "Error: 500"}]}
    env.fake.save()
    rc, doc, _ = env.run_json("pull")
    assert rc == 0 and doc["pulled"][0]["marked_on_vm"] is False and doc["remarked"] == []
    assert (env.work / "pulled" / "r1").exists()


def test_pull_marks_a_result_that_was_pulled_but_not_marked(env):
    archive, sha = results_archive(env.tmp)
    (env.work / "pulled").mkdir(parents=True)
    (env.work / "pulled" / "r1").write_text(sha + "\n")
    pull_rules(env, archive, sha)  # the VM lists r1 with pulled=false
    rc, doc, _ = env.run_json("pull")
    assert rc == 0 and doc["pulled"] == [] and doc["remarked"] == ["r1"]
    assert env.fake.argvs("download") == [] and env.fake.upload("/content/genrec_ctl/PULLED_r1") == sha + "\n"


def test_pull_falls_back_to_sha256sum_for_a_status_without_checksums(env):
    """An older bundle on the VM lists result names only: the ssh checksum listing is used."""
    archive, sha = results_archive(env.tmp)
    legacy = json.loads(status_doc())
    legacy["results"] = ["r1"]
    env.fake.rule(r"vm_status\.py", json.dumps(legacy))
    env.fake.rule(r"sha256sum results", f"{sha}  results/r1.tar.gz\n")
    env.fake.rule(r"^download ", {"copy_file": str(archive)}).rule(r"^upload ", "ok")
    rc, doc, _ = env.run_json("pull")
    assert rc == 0 and doc["pulled"][0]["run"] == "r1"


def test_pull_skips_an_archive_whose_checksum_file_is_not_there_yet(env):
    env.fake.rule(r"vm_status\.py", status_with_results([entry("r1", None)]))
    rc, doc, _ = env.run_json("pull")
    assert rc == 0 and doc["pulled"] == [] and doc["available"] == [] and env.fake.argvs("download") == []


def test_pull_names_the_archives_that_wait_for_a_checksum(env):
    env.fake.rule(r"vm_status\.py", status_with_results([entry("r1", None), entry("r2", None, pulled=True)],
                                                        alive=True, current={"job": "10_a.job"}))
    rc, doc, err = env.run_json("pull")
    # r2 has a marker (an older queue pulled it): only r1 is unaccounted for
    assert rc == 0 and doc["waiting"] == ["r1"] and "r1" in err and "r2" not in err


def test_pull_asks_ssh_for_the_checksum_of_an_archive_nothing_is_writing(env):
    """Packed by a queue that wrote no checksum files, and the bundle was replaced afterwards."""
    archive, sha = results_archive(env.tmp)
    env.fake.rule(r"vm_status\.py", status_with_results([entry("r1", None)]))  # the queue is not alive
    env.fake.rule(r"sha256sum results", f"{sha}  results/r1.tar.gz\n")
    env.fake.rule(r"^download ", {"copy_file": str(archive)}).rule(r"^upload ", "ok")
    rc, doc, _ = env.run_json("pull")
    assert rc == 0 and doc["pulled"][0]["run"] == "r1" and doc["waiting"] == []


def test_pull_does_not_trust_a_checksum_while_the_queue_is_writing(env):
    env.fake.rule(r"vm_status\.py", status_with_results([entry("r1", None)], alive=True,
                                                        current={"job": "10_a.job"}))
    env.fake.rule(r"sha256sum results", f"{'a' * 64}  results/r1.tar.gz\n")
    rc, doc, _ = env.run_json("pull")
    assert rc == 0 and doc["pulled"] == [] and doc["waiting"] == ["r1"] and env.fake.argvs("download") == []
    assert not any("sha256sum" in a[-1] for a in env.fake.argvs("ssh"))


def test_pull_never_uses_a_stale_download(env):
    """A file left by an earlier attempt must not stand in for a download that failed."""
    archive, sha = results_archive(env.tmp)
    pull_rules(env, archive, sha)
    env.fake.rules[-2] = {"match": r"^download ", "prog": "colab", "responses": [{"rc": 1, "out": "Error: 500"}]}
    env.fake.save()
    (env.work / "results").mkdir(parents=True)
    (env.work / "results" / "r1.tar.gz").write_bytes(archive.read_bytes())  # even a valid one
    rc, doc, _ = env.run_json("pull")
    assert rc == 1 and doc["failed"][0]["run"] == "r1" and not (env.out_root / "outputs").exists()
    assert not (env.work / "results" / "r1.tar.gz").exists() and not (env.work / "pulled" / "r1").exists()
    # the same when the CLI claims success but wrote nothing: the old file must not stand in for it
    (env.work / "results" / "r1.tar.gz").write_bytes(archive.read_bytes())
    env.fake.rules[-2] = {"match": r"^download ", "prog": "colab", "responses": [{"out": "[colab] Downloaded"}]}
    env.fake.save()
    rc, doc, _ = env.run_json("pull")
    assert rc == 1 and doc["failed"] == [{"run": "r1", "error": "the download reported success but wrote no file"}]
    assert not (env.out_root / "outputs").exists() and not (env.work / "pulled" / "r1").exists()


def test_pull_leaves_no_corrupt_archive_behind(env):
    archive, sha = results_archive(env.tmp)
    pull_rules(env, archive, sha, listed_sha="0" * 64)
    assert env.run_json("pull")[0] == 1
    assert not (env.work / "results" / "r1.tar.gz").exists()


def test_pull_says_when_the_download_timed_out(env, monkeypatch):
    archive, sha = results_archive(env.tmp)
    pull_rules(env, archive, sha)
    env.fake.rules[-2] = {"match": r"^download ", "prog": "colab", "responses": [{"sleep": 5}]}
    env.fake.save()
    monkeypatch.setattr(ctl, "DOWNLOAD_TIMEOUT_S", 0.5)
    rc, doc, _ = env.run_json("pull")
    assert rc == 1 and doc["failed"] == [{"run": "r1", "error": "download timed out after 0.5 s"}]


def test_pull_one_waits_for_the_pull_lock_and_then_finds_the_work_done(env):
    """`pull` and `autopull` may run side by side: one download per archive, never two at once."""
    archive, sha = results_archive(env.tmp)
    env.fake.rule(r"^download ", {"copy_file": str(archive)}).rule(r"^upload ", "ok")
    cfg = ctl.load_cfg()
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    results = []
    with open(cfg.workdir / "pull.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # another process is pulling
        worker = threading.Thread(target=lambda: results.append(ctl.pull_one(cfg, "r1", sha)))
        worker.start()
        time.sleep(0.3)
        assert worker.is_alive() and env.fake.argvs("download") == []
    worker.join(timeout=15)
    assert results[0][0]["run"] == "r1" and len(env.fake.argvs("download")) == 1
    assert ctl.pull_one(cfg, "r1", sha) == (None, None) and len(env.fake.argvs("download")) == 1


def test_pull_repulls_a_changed_archive(env):
    archive, sha = results_archive(env.tmp)
    pull_rules(env, archive, sha)
    env.run("pull")
    archive2, sha2 = results_archive(env.tmp, extra=[(tarfile.TarInfo("outputs/sft/r1/extra.txt"), None)])
    env.fake.rules.clear()
    pull_rules(env, archive2, sha2)
    rc, doc, _ = env.run_json("pull")
    assert rc == 0 and len(doc["pulled"]) == 1


def test_pull_rejects_a_corrupt_download(env):
    archive, sha = results_archive(env.tmp)
    pull_rules(env, archive, sha, listed_sha="0" * 64)
    rc, doc, _ = env.run_json("pull")
    assert rc == 1 and doc["failed"][0]["run"] == "r1" and not (env.work / "pulled" / "r1").exists()
    assert not (env.out_root / "outputs").exists()


def _member(kind: str) -> tuple[tarfile.TarInfo, bytes | None]:
    name = {"dotdot": "../evil.txt", "absolute": "/etc/evil.txt", "inner-dotdot": "outputs/../../evil.txt",
            "elsewhere": "other/evil.txt"}.get(kind, f"outputs/{kind}")
    info = tarfile.TarInfo(name)
    if kind in ("dotdot", "absolute", "inner-dotdot", "elsewhere"):
        info.size = 4
        return info, b"evil"
    info.type = {"symlink": tarfile.SYMTYPE, "hardlink": tarfile.LNKTYPE, "fifo": tarfile.FIFOTYPE,
                 "device": tarfile.CHRTYPE}[kind]
    info.linkname = {"symlink": "/etc/passwd", "hardlink": "outputs/sft/r1/summary.json"}.get(kind, "")
    return info, None


@pytest.mark.parametrize("kind", ["dotdot", "absolute", "inner-dotdot", "elsewhere", "symlink", "hardlink",
                                  "fifo", "device"])
def test_pull_rejects_unsafe_archives(env, kind):
    archive, sha = results_archive(env.tmp, extra=[_member(kind)])
    pull_rules(env, archive, sha)
    rc, doc, _ = env.run_json("pull")
    assert rc == 1 and doc["failed"] and doc["pulled"] == []
    assert not (env.out_root / "outputs").exists()  # nothing was extracted
    assert not (env.tmp / "evil.txt").exists() and not (env.out_root.parent / "evil.txt").exists()
    assert not (env.work / "pulled" / "r1").exists()


def test_pull_ignores_result_names_that_are_not_plain_run_names(env):
    archive, sha = results_archive(env.tmp)
    env.fake.rule(r"vm_status\.py", status_with_results(
        [entry("r1", sha), entry("a;b", sha), entry("..", sha), entry("-x", sha)]))
    env.fake.rule(r"^download ", {"copy_file": str(archive)}).rule(r"^upload ", "ok")
    rc, doc, _ = env.run_json("pull")
    assert rc == 0 and doc["available"] == ["r1"] and len(env.fake.argvs("download")) == 1


def test_pull_needs_some_channel(env):
    env.fake.rule(r"^ssh ", {"rc": 1, "err": "no"})
    rc, _, err = env.run("pull")
    assert rc == 1 and "cannot list" in err


# ------------------------------------------------------------------------------------ ckpt sync
def proxy_of(rsync_argv: list[str]) -> tuple[list[str], list[str]]:
    ssh_parts = shlex.split(rsync_argv[rsync_argv.index("-e") + 1])
    proxy = [p for p in ssh_parts if p.startswith("ProxyCommand=")][0].split("=", 1)[1]
    return ssh_parts, shlex.split(proxy)


def test_pull_ckpt(env):
    env.fake.rule(r"^sessions$", MINE)
    env.fake.rule(r"cp -al", "SNAPSHOT 3\n").rule(r"rm -rf /content/ckpt_snap_r1", "")
    env.fake.rule(r".", "", prog="rsync")
    rc, doc, _ = env.run_json("pull-ckpt", "r1")
    assert rc == 0 and doc["pull_ckpt"] is True and doc["with_optimizer"] is False
    argv = env.fake.calls("rsync")[0]["argv"]
    assert argv[:4] == ["-a", "--partial", "--inplace", "-e"] and "--exclude" in argv
    assert argv[argv.index("--exclude") + 1] == "optimizer.pt"
    assert argv[-2] == "root@colab-runtime:/content/ckpt_snap_r1/"
    assert argv[-1] == f"{env.out_root}/outputs/colab_ckpt/r1/"
    ssh_parts, proxy = proxy_of(argv)
    assert proxy == [str(env.tmp / "bin" / "colab"), "ssh", "--proxy-mode", "-s", "genrec", "-i", str(env.key)]
    assert "StrictHostKeyChecking=no" in ssh_parts
    snapshot = [a for a in env.fake.argvs("ssh") if "cp -al" in a[-1]][0][-1]
    assert "ckpt_* stage_*" in snapshot and "/content/genrec_cloud/outputs/sft/r1" in snapshot
    assert env.fake.argvs("ssh")[-1][-1] == "rm -rf /content/ckpt_snap_r1"  # snapshot removed afterwards


def test_pull_ckpt_with_optimizer_has_no_exclude(env):
    env.fake.rule(r"^sessions$", MINE).rule(r"cp -al", "SNAPSHOT 1\n").rule(r"rm -rf", "")
    env.fake.rule(r".", "", prog="rsync")
    env.run("pull-ckpt", "r1", "--with-optimizer")
    assert "--exclude" not in env.fake.calls("rsync")[0]["argv"]


def test_pull_ckpt_refuses_without_a_listed_session_or_checkpoints(env):
    env.fake.rule(r"^sessions$", NO_SESSIONS)
    rc, _, err = env.run("pull-ckpt", "r1")
    assert rc == 1 and "not listed" in err and env.fake.calls("rsync") == []  # no proxy-mode auto-create
    env.fake.rules.clear()
    env.fake.rule(r"^sessions$", MINE).rule(r"cp -al", "SNAPSHOT 0\n").rule(r"rm -rf", "")
    rc, _, err = env.run("pull-ckpt", "r1")
    assert rc == 1 and "nothing to pull" in err and env.fake.calls("rsync") == []
    assert env.run("pull-ckpt", "bad/run")[0] == 2


def test_pull_ckpt_selected_copies_only_the_selected_directory(env):
    env.fake.rule(r"^sessions$", MINE).rule(r"cp -al selected", "SNAPSHOT 1\n").rule(r"rm -rf", "")
    env.fake.rule(r".", "", prog="rsync")
    rc, doc, _ = env.run_json("pull-ckpt", "r1", "--selected")
    assert rc == 0 and doc["selected"] is True
    snapshot = [a for a in env.fake.argvs("ssh") if "cp -al" in a[-1]][0][-1]
    assert "cp -al selected /content/ckpt_snap_r1/" in snapshot and "stage_*" not in snapshot
    assert "/content/genrec_cloud/outputs/sft/r1" in snapshot
    argv = env.fake.calls("rsync")[0]["argv"]
    assert argv[-2] == "root@colab-runtime:/content/ckpt_snap_r1/"
    assert argv[-1] == f"{env.out_root}/outputs/colab_ckpt/r1/"  # the snapshot holds selected/, so it lands in .../selected/
    assert env.fake.argvs("ssh")[-1][-1] == "rm -rf /content/ckpt_snap_r1"


def test_pull_ckpt_selected_without_the_directory_is_a_clear_error(env):
    env.fake.rule(r"^sessions$", MINE).rule(r"cp -al selected", "SNAPSHOT 0\n").rule(r"rm -rf", "")
    rc, _, err = env.run("pull-ckpt", "r1", "--selected")
    assert rc == 1 and "no selected/ directory" in err and env.fake.calls("rsync") == []


def test_pull_ckpt_selected_snapshot_command_runs_in_a_real_shell(env, tmp_path):
    """The snapshot command itself (not only the fake's answer): SNAPSHOT 1 with a selected/ directory
    (hard-linked, nothing else copied), SNAPSHOT 0 without one."""
    env.fake.rule(r"^sessions$", MINE).rule(r"cp -al selected", "SNAPSHOT 0\n").rule(r"rm -rf", "")
    env.run("pull-ckpt", "r1", "--selected")
    cmd = [a for a in env.fake.argvs("ssh") if "cp -al" in a[-1]][0][-1]
    run_dir, snap = tmp_path / "run", tmp_path / "snap"
    cmd = cmd.replace("/content/genrec_cloud/outputs/sft/r1", str(run_dir)).replace("/content/ckpt_snap_r1", str(snap))
    assert str(run_dir) in cmd and str(snap) in cmd
    run_dir.mkdir()
    (run_dir / "stage_a").mkdir()
    (run_dir / "ckpt_1").mkdir()
    out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    assert out.returncode == 0 and "SNAPSHOT 0" in out.stdout  # no selected/: a clean 0, not a failure
    (run_dir / "selected").mkdir()
    (run_dir / "selected" / "model.safetensors").write_bytes(b"w")
    out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    assert "SNAPSHOT 1" in out.stdout and sorted(p.name for p in snap.iterdir()) == ["selected"]
    assert (run_dir / "selected" / "model.safetensors").stat().st_ino == (
        snap / "selected" / "model.safetensors").stat().st_ino  # a hard link, no 6 GB copy


def test_pull_ckpt_default_is_unchanged_by_the_selected_option(env):
    env.fake.rule(r"^sessions$", MINE).rule(r"cp -al", "SNAPSHOT 3\n").rule(r"rm -rf", "")
    env.fake.rule(r".", "", prog="rsync")
    rc, doc, _ = env.run_json("pull-ckpt", "r1")
    assert doc["selected"] is False
    snapshot = [a for a in env.fake.argvs("ssh") if "cp -al" in a[-1]][0][-1]
    assert "ckpt_* stage_*" in snapshot and "selected" not in snapshot


def test_enqueue_validates_the_selection_keys_locally(env):
    for name, text, message in (
            ("10_a.job", "RUN=a\nCONFIG=configs/a.yaml\nSELECT_CHECKPOINT=epochs\nEVAL_SPLITS=test\n", "needs val"),
            ("20_b.job", "RUN=b\nCONFIG=configs/a.yaml\nSELECT_METRIC=HR@10\n", "needs SELECT_CHECKPOINT=epochs"),
            ("30_c.job", "RUN=c\nCONFIG=configs/a.yaml\nKEEP=selected\n", "KEEP=selected needs")):
        job = write_job(env, name, text)
        rc, _, err = env.run("enqueue", str(job))
        assert rc == 1 and message in err and env.fake.calls() == []
    ok = write_job(env, "40_d.job", "RUN=d\nCONFIG=configs/a.yaml\nSELECT_CHECKPOINT=epochs\nKEEP=selected\n")
    env.fake.rule(r"ls -1", "").rule(r"^upload ", "ok")
    assert env.run("enqueue", str(ok))[0] == 0


def test_summarize_shows_the_selection_state():
    base = {"queue": {}, "selection": {"epochs_validated": [1, 2], "last_validated": False,
                                       "selected_epoch": None, "metric": None, "value": None,
                                       "truncated": None}}
    assert "selection: epochs validated 1,2" in ctl.summarize(base, None, False)
    base["selection"].update(last_validated=True, selected_epoch=3, metric="HR@50", value=0.0812, truncated=True)
    text = ctl.summarize(base, None, False)
    assert "epochs validated 1,2 + last" in text and "selected epoch 3 by HR@50 = 0.0812" in text
    assert "TRUNCATED" in text
    assert "selection:" not in ctl.summarize({"queue": {}, "selection": None}, None, False)


def test_pull_ckpt_rsync_failure(env):
    env.fake.rule(r"^sessions$", MINE).rule(r"cp -al", "SNAPSHOT 1\n").rule(r"rm -rf", "")
    env.fake.rule(r".", {"rc": 12, "err": "connection lost"}, prog="rsync")
    rc, doc, _ = env.run_json("pull-ckpt", "r1")
    assert rc == 1 and doc["pull_ckpt"] is False and doc["rc"] == 12
    assert env.fake.argvs("ssh")[-1][-1] == "rm -rf /content/ckpt_snap_r1"


def test_push_ckpt(env):
    (env.out_root / "outputs/colab_ckpt/r1").mkdir(parents=True)
    env.fake.rule(r"^sessions$", MINE).rule(r"mkdir -p /content/genrec_cloud/outputs/sft/r1", "")
    env.fake.rule(r".", "", prog="rsync")
    rc, doc, _ = env.run_json("push-ckpt", "r1")
    assert rc == 0 and doc["push_ckpt"] is True
    argv = env.fake.calls("rsync")[0]["argv"]
    assert argv[-2] == f"{env.out_root}/outputs/colab_ckpt/r1/"
    assert argv[-1] == "root@colab-runtime:/content/genrec_cloud/outputs/sft/r1/"
    assert env.run("push-ckpt", "missing")[0] == 1


# ------------------------------------------------------------------------------ queue sentinels
def test_stop_queue_hold_and_unhold(env):
    env.fake.rule(r"^upload ", "ok").rule(r"^rm ", "[colab] Deleted")
    assert env.run_json("stop-queue")[1] == {"sentinel": "STOP", "set": True}
    assert env.fake.argvs("upload")[0][:3] == ["upload", "-s", "genrec"]
    assert env.fake.argvs("upload")[0][-1] == "/content/genrec_ctl/STOP"
    env.run("hold")
    assert env.fake.argvs("upload")[1][-1] == "/content/genrec_ctl/HOLD"
    assert env.run_json("unhold")[1] == {"sentinel": "HOLD", "set": False}
    assert env.fake.argvs("rm") == [["rm", "-s", "genrec", "/content/genrec_ctl/HOLD"]]
    env.fake.rules.clear()
    env.fake.rule(r"^rm ", {"rc": 1, "out": "[colab] Error: 404"})
    assert env.run("unhold")[0] == 1


# --------------------------------------------------------------------------------------- down
def down_rules(env, *, queue_alive=False, results="", after=NO_SESSIONS, stop=None):
    env.fake.rule(r"vm_status\.py", status_doc(alive=queue_alive))
    env.fake.rule(r"sha256sum results", results)
    env.fake.rule(r"^stop ", stop or "[colab] Session terminated.\n")
    env.fake.rule(r"^sessions$", after)
    env.fake.rule(r"^usage$", USAGE)


def test_down_releases_and_verifies(env):
    env.set_state(session="genrec", endpoint="ep-abc123")
    down_rules(env)
    rc, doc, _ = env.run_json("down")
    assert rc == 0 and doc["down"] is True and doc["usage"]["assignments"] == 0
    assert env.fake.argvs("stop") == [["stop", "-s", "genrec"]]
    order = env.fake.commands()
    assert order.index("stop") < order.index("sessions") < order.index("usage")
    assert not (env.work / "state.json").exists()


def test_down_refuses_while_the_queue_runs(env):
    env.set_state(session="genrec", endpoint="ep-abc123")
    down_rules(env, queue_alive=True)
    rc, _, err = env.run("down")
    assert rc == 1 and "queue is running" in err and env.fake.argvs("stop") == []
    assert (env.work / "state.json").exists()
    rc, doc, _ = env.run_json("down", "--force")
    assert rc == 0 and env.fake.argvs("stop") == [["stop", "-s", "genrec"]]


def test_down_refuses_with_unpulled_results(env):
    env.set_state(session="genrec", endpoint="ep-abc123")
    down_rules(env, results=f"{'a' * 64}  results/r1.tar.gz\n")
    rc, _, err = env.run("down")
    assert rc == 1 and "r1" in err and "pull" in err and env.fake.argvs("stop") == []
    (env.work / "pulled").mkdir()
    (env.work / "pulled" / "r1").write_text("a" * 64)
    rc, doc, _ = env.run_json("down")
    assert rc == 0 and doc["warnings"] == []


def test_down_refuses_when_the_results_cannot_be_listed(env):
    """ssh busy with a transfer: unpulled results cannot be ruled out, so nothing is released."""
    env.set_state(session="genrec", endpoint="ep-abc123")
    env.fake.rule(r"vm_status\.py", status_doc()).rule(r"sha256sum results", SSH_BUSY)
    env.fake.rule(r"^stop ", "[colab] Session terminated.\n").rule(r"^sessions$", NO_SESSIONS).rule(r"^usage$", USAGE)
    rc, _, err = env.run("down")
    assert rc == 1 and "cannot list the results" in err and env.fake.argvs("stop") == []
    assert (env.work / "state.json").exists()
    rc, doc, _ = env.run_json("down", "--force")
    assert rc == 0 and env.fake.argvs("stop") == [["stop", "-s", "genrec"]]


def test_down_force_discards_unpulled_results_with_a_warning(env):
    env.set_state(session="genrec", endpoint="ep-abc123")
    down_rules(env, results=f"{'b' * 64}  results/r2.tar.gz\n")
    rc, doc, _ = env.run_json("down", "--force")
    assert rc == 0 and "r2" in doc["warnings"][0]


def test_down_unreleasable_assignment_needs_the_operator(env):
    env.set_state(session="genrec", endpoint="ep-abc123")
    down_rules(env, after=MINE, stop={"rc": 1, "out": "[colab] Session 'genrec' not found.\n"})
    rc, _, err = env.run("down")
    assert rc == 3 and "release_assignment.py release ep-abc123" in err
    assert (env.work / "state.json").exists()  # kept so that a retry knows the endpoint


def test_down_unverifiable_release_needs_the_operator(env):
    env.set_state(session="genrec", endpoint="ep-abc123")
    down_rules(env, after={"rc": 1, "err": "network"})
    rc, _, err = env.run("down")
    assert rc == 3 and "cannot be verified" in err


def test_down_with_a_lost_vm_still_stops_by_name(env):
    env.set_state(session="genrec", endpoint="ep-abc123")
    env.fake.rule(r"vm_status\.py", {"rc": 2, "err": "[colab] session 'genrec' not found.\n"})
    env.fake.rule(r"^stop ", "[colab] Session 'genrec' not found.\n").rule(r"^sessions$", NO_SESSIONS)
    env.fake.rule(r"^usage$", USAGE)
    rc, doc, _ = env.run_json("down")
    assert rc == 0 and "session lost" in doc["warnings"][0]


def test_down_does_not_trust_an_unparsed_sessions_listing(env):
    """`colab sessions` in a format we cannot read must not turn into 'released'."""
    env.set_state(session="genrec", endpoint="ep-abc123")
    env.fake.rule(r"vm_status\.py", status_doc()).rule(r"sha256sum results", "")
    env.fake.rule(r"^stop ", {"rc": 1, "err": "[colab] boom"})
    env.fake.rule(r"^sessions$", "ep-abc123 (A100) running since 12:00\n")
    env.fake.rule(r"^usage$", "Current balance: 100.0 compute units\nUsage rate: 9.0/hr\nActive assignments: 1\n")
    rc, _, err = env.run("down")
    assert rc == 3 and "cannot confirm the release" in err
    assert (env.work / "state.json").exists()


def test_down_without_state_uses_the_session_name(env):
    down_rules(env, after=MINE)
    rc, _, err = env.run("down")
    assert rc == 3 and "ep-abc123" in err  # still listed under the name, so it is reported
    env.fake.rules.clear()
    down_rules(env, after=ORPHAN)  # somebody else's orphan is none of our business
    assert env.run("down")[0] == 0


def test_stop_is_only_ever_called_for_the_named_session(env, monkeypatch):
    monkeypatch.setenv("COLAB_SESSION", "mine")
    env.set_state(session="mine", endpoint="ep-m")
    down_rules(env, after=ORPHAN + OLD_ORPHAN)
    env.run("down")
    assert env.fake.argvs("stop") == [["stop", "-s", "mine"]]


# ----------------------------------------------------------------------------------------- ssh
def test_ssh_passthrough_output_and_exit_code(env):
    env.fake.rule(r"nvidia-smi", {"rc": 7, "out": "GPU 0: A100\n", "err": "warn\n"})
    rc, out, err = env.run("ssh", "--timeout", "20", "--", "nvidia-smi", "-L")
    assert rc == 7 and "GPU 0: A100" in out and "warn" in err
    assert env.fake.argvs("ssh")[0] == ["ssh", "-s", "genrec", "-i", str(env.key), "--", "nvidia-smi", "-L"]
    rc, _, err = env.run("ssh", "--")
    assert rc == 2 and "usage" in err


def test_ssh_output_is_redacted(env):
    env.fake.rule(r"^ssh", "wss://h/colab/ssh?colab-runtime-proxy-token=SECRET123&a=1\nBearer abcdef.ghij\n")
    rc, out, _ = env.run("ssh", "--", "echo", "x")
    assert "SECRET123" not in out and "abcdef.ghij" not in out and rc == 0


def test_errors_never_leak_tokens(env):
    env.fake.rule(r"^usage$", {"rc": 1, "err": "failed: access_token=ya29.LEAKLEAKLEAK token expired"})
    rc, out, err = env.run("usage")
    assert rc == 1 and "ya29.LEAKLEAKLEAK" not in out + err


# ----------------------------------------------------------------------------------- autopull
NOT_FOUND = {"rc": 1, "out": "[colab] Download failed: File or directory not found: "
                             "/content/genrec_ctl/status.json\n"}  # what the CLI prints for a 404 of the file


def fresh(doc) -> dict:
    """A status.json answer whose own clock advances with every call (the supervisor keeps rewriting it)."""
    return {"write_file": doc if isinstance(doc, str) else json.dumps(doc), "stamp_now": True}


def drained(entries=(), **kw) -> str:
    return status_with_results(list(entries), done=["10_a.job"], **kw)


def autopull_rules(env, statuses: list, archive: Path | None = None, *, downloads=None, uploads=None):
    """status.json answers `statuses` in turn (the last one repeats; a string is a snapshot the supervisor
    keeps rewriting); `archive` answers the results download, `uploads` the marker uploads."""
    env.fake.rule(r"status\.json", *[s if isinstance(s, dict) else fresh(s) for s in statuses])
    if archive is not None or downloads:
        env.fake.rule(r"results/r1\.tar\.gz", *(downloads or [{"copy_file": str(archive)}]))
    env.fake.rule(r"^upload ", *(uploads or ["[colab] Uploaded"]))


def run_events(env, *args):
    """autopull in-process (the fake clock moves at least a second per poll): a loop that would run away
    ends in `timeout` and fails the assertions instead of hanging the suite."""
    if "--max-seconds" not in args:
        args += ("--max-seconds", "60")
    rc, out, err = env.run("autopull", "--interval", "0", *args)
    assert "Traceback" not in err
    return rc, [json.loads(line) for line in out.splitlines() if line.strip()]


def archive_downloads(env) -> list:
    return [a for a in env.fake.argvs("download") if "/results/" in a[3]]


def test_autopull_pulls_a_result_that_appears_and_finishes_when_drained(env):
    """AC9: a result appears while it runs; the loop ends once the queue has drained; never ssh."""
    archive, sha = results_archive(env.tmp)
    running = status_with_results([], alive=True, current={"job": "10_a.job"}, pending=[])
    autopull_rules(env, [running, drained([entry("r1", sha)]), drained([entry("r1", sha, pulled=True)])], archive)
    rc, events = run_events(env)
    assert rc == 0 and events[-1] == {"autopull": "done"}
    pulled = [e["pulled"] for e in events if "pulled" in e]
    assert len(pulled) == 1 and pulled[0]["run"] == "r1" and pulled[0]["marked_on_vm"] is True
    assert not any("marked" in e for e in events)  # the marker of a fresh pull is uploaded once, not twice
    assert (env.out_root / "outputs/sft/r1/summary.json").exists()
    assert env.fake.upload("/content/genrec_ctl/PULLED_r1") == sha + "\n" and len(env.fake.argvs("upload")) == 1
    assert env.fake.argvs("ssh") == [] and len(env.fake.argvs("download")) == 4  # 3 status polls + 1 archive


def test_autopull_needs_two_drained_polls(env):
    """The first snapshot can predate the queue start: one drained-looking poll is not the end."""
    again = status_with_results([], alive=True, current={"job": "10_a.job"})
    autopull_rules(env, [drained(), again, drained(), drained()])
    rc, events = run_events(env)
    assert rc == 0 and events[-1] == {"autopull": "done"}
    assert len(env.fake.argvs("download")) == 4  # drained, alive (resets the count), drained, drained


def test_autopull_counts_only_snapshots_the_supervisor_has_rewritten(env):
    """The same drained document read twice is one observation, and a frozen one is reported once."""
    autopull_rules(env, [{"write_file": drained()}])  # its own clock (`now`) never moves
    rc, events = run_events(env, "--interval", "30", "--max-seconds", "400")
    assert rc == 1 and events[-1] == {"autopull": "timeout"}
    assert len([e for e in events if "unchanged" in e.get("error", "")]) == 1


def test_autopull_survives_transient_failures_and_retries(env):
    archive, sha = results_archive(env.tmp)
    fail = {"rc": 1, "out": "[colab] Download failed: 500 Server Error\n"}
    autopull_rules(env, [fail, drained([entry("r1", sha)])], downloads=[fail, {"copy_file": str(archive)}])
    rc, events = run_events(env)
    assert rc == 0 and events[-1] == {"autopull": "done"}
    errors = [e for e in events if "error" in e]
    assert len(errors) == 2 and errors[1]["run"] == "r1"  # status failure, then the archive download
    assert any("pulled" in e for e in events) and env.fake.argvs("ssh") == []


def test_autopull_does_not_finish_while_a_result_cannot_be_pulled(env):
    archive, sha = results_archive(env.tmp)
    autopull_rules(env, [drained([entry("r1", "e" * 64)])], archive)  # always a checksum mismatch
    rc, events = run_events(env, "--max-seconds", "10")
    assert rc == 1 and events[-1] == {"autopull": "timeout"}  # drained for many polls, still not "done"
    assert any(e.get("error") == "checksum mismatch" for e in events)
    assert not (env.out_root / "outputs").exists()


def test_autopull_a_bad_result_does_not_block_a_good_one(env):
    bad, _ = results_archive(env.tmp, "r1")
    good, good_sha = results_archive(env.tmp, "r2")
    env.fake.rule(r"status\.json", fresh(drained([entry("r1", "e" * 64), entry("r2", good_sha)])))
    env.fake.rule(r"results/r1\.tar\.gz", {"copy_file": str(bad)})
    env.fake.rule(r"results/r2\.tar\.gz", {"copy_file": str(good)}).rule(r"^upload ", "ok")
    rc, events = run_events(env, "--max-seconds", "6")
    assert rc == 1 and events[-1] == {"autopull": "timeout"}
    assert [e["pulled"]["run"] for e in events if "pulled" in e] == ["r2"]
    assert (env.out_root / "outputs/sft/r2/summary.json").exists()
    assert not (env.out_root / "outputs/sft/r1").exists() and not (env.work / "pulled" / "r1").exists()
    assert len([e for e in events if e.get("run") == "r1"]) >= 2  # r1 is retried on every poll


def test_autopull_backs_off_from_an_archive_that_keeps_failing(env):
    """A result that fails for good is not downloaded again every poll for a day."""
    archive, _ = results_archive(env.tmp)
    autopull_rules(env, [drained([entry("r1", "e" * 64)])], archive)  # the checksum never matches
    rc, events = run_events(env, "--interval", "30", "--max-seconds", "1000")
    errors = [e for e in events if e.get("error") == "checksum mismatch"]
    assert [e["retry_in_s"] for e in errors] == [30, 60, 120, 240, 480, 600]  # doubles, capped at 10 minutes
    assert len(archive_downloads(env)) == 6  # 33 polls, 6 downloads


def test_autopull_a_new_checksum_ends_the_back_off(env):
    archive, sha = results_archive(env.tmp)
    autopull_rules(env, [drained([entry("r1", "e" * 64)]), drained([entry("r1", "e" * 64)]),
                         drained([entry("r1", sha)])], archive)
    rc, events = run_events(env, "--interval", "30")
    assert rc == 0 and events[-1] == {"autopull": "done"}
    assert [e["pulled"]["run"] for e in events if "pulled" in e] == ["r1"]
    assert len(archive_downloads(env)) == 3  # the third poll (30 s into a 60 s pause) did not wait


def test_autopull_exits_1_when_the_vm_is_lost(env):
    autopull_rules(env, [status_with_results([], alive=True),
                         {"rc": 1, "out": "[colab] Session 'genrec' not found.\n"}])
    rc, events = run_events(env)
    assert rc == 1 and events == [{"autopull": "lost"}] and env.fake.argvs("ssh") == []


def test_autopull_confirms_a_lost_vm_with_the_session_list(env):
    """The CLI does not always say "session not found" for a released runtime: three failures in a row
    are checked against `colab sessions` (account level, no runtime endpoint)."""
    autopull_rules(env, [status_with_results([], alive=True), NOT_FOUND])
    env.fake.rule(r"^sessions$", NO_SESSIONS)
    rc, events = run_events(env)
    assert rc == 1 and events[-1] == {"autopull": "lost"}
    assert len([e for e in events if "error" in e]) == 2  # failures 1 and 2 are only logged
    assert len(env.fake.argvs("sessions")) == 1 and env.fake.argvs("ssh") == []


@pytest.mark.parametrize("sessions", [MINE, {"rc": 1, "err": "boom"}, "no idea what this prints\n"])
def test_autopull_does_not_call_a_vm_lost_on_an_inconclusive_session_list(env, sessions):
    autopull_rules(env, [NOT_FOUND])
    env.fake.rule(r"^sessions$", sessions)
    rc, events = run_events(env, "--max-seconds", "8")
    assert rc == 1 and events[-1] == {"autopull": "timeout"}


@pytest.mark.parametrize("exit_doc", [None, {"reason": "failed", "code": 3, "at": 1},
                                      {"reason": "stop", "code": 143, "at": 1}, 143])
def test_autopull_does_not_end_while_jobs_are_still_pending(env, exit_doc):
    """A failed job or STOP blocks the queue, but the supervisor lives on and a retried job needs the
    puller: with jobs pending the loop goes on (until the VM is released or --max-seconds)."""
    autopull_rules(env, [status_with_results([], pending=["20_b.job"], failed=["10_a.job"], exit=exit_doc)])
    rc, events = run_events(env, "--max-seconds", "10")
    assert rc == 1 and events[-1] == {"autopull": "timeout"} and len(env.fake.argvs("download")) >= 8


def test_autopull_ends_after_a_failed_last_job(env):
    autopull_rules(env, [status_with_results([], failed=["10_a.job"],
                                              exit={"reason": "failed", "code": 3, "at": 1})])
    rc, events = run_events(env)
    assert rc == 0 and events[-1] == {"autopull": "done"}


def test_autopull_a_document_without_a_queue_is_no_evidence_of_a_drained_queue(env):
    autopull_rules(env, [json.dumps({"now": 1, "error": "ValueError: boom"})])  # vm_status.py's failure document
    rc, events = run_events(env, "--max-seconds", "6")
    assert rc == 1 and events[-1] == {"autopull": "timeout"}


def test_autopull_with_an_old_bundle_never_declares_victory(env):
    legacy = json.loads(drained())
    legacy["results"] = ["r1"]  # names only: no checksums
    autopull_rules(env, [json.dumps(legacy)])
    rc, events = run_events(env, "--max-seconds", "6")
    assert rc == 1 and events[-1] == {"autopull": "timeout"} and "pull" in events[0]["error"]
    assert env.fake.argvs("ssh") == []


def test_autopull_does_not_end_over_an_archive_without_a_checksum(env):
    """The archive of a failed pack has no checksum: nothing can pull it, so "done" would be a lie."""
    autopull_rules(env, [drained([entry("r1", None)])])
    rc, events = run_events(env, "--max-seconds", "8")
    assert rc == 1 and events[-1] == {"autopull": "timeout"}
    reports = [e for e in events if e.get("run") == "r1"]
    assert len(reports) == 1 and "without a checksum" in reports[0]["error"]  # said once, not on every poll
    assert archive_downloads(env) == [] and env.fake.argvs("ssh") == []


def test_autopull_is_quiet_about_an_archive_that_is_still_being_packed(env):
    autopull_rules(env, [status_with_results([entry("r1", None)], alive=True, current={"job": "10_a.job"})])
    rc, events = run_events(env, "--max-seconds", "4")
    assert events[-1] == {"autopull": "timeout"} and not any("error" in e for e in events)


def test_autopull_remarks_a_result_that_the_vm_does_not_know_as_pulled(env):
    archive, sha = results_archive(env.tmp)
    (env.work / "pulled").mkdir(parents=True)
    (env.work / "pulled" / "r1").write_text(sha + "\n")
    autopull_rules(env, [drained([entry("r1", sha)]), drained([entry("r1", sha, pulled=True)])], archive)
    rc, events = run_events(env)
    assert rc == 0 and {"marked": "r1"} in events and len(env.fake.argvs("upload")) == 1
    assert archive_downloads(env) == []


def test_autopull_keeps_going_until_the_marker_is_on_the_vm(env):
    """The VM waits for the marker (the unpulled grace): a failed marker upload is reported and retried."""
    archive, sha = results_archive(env.tmp)
    # the queue has been drained for a poll already when the result shows up: that poll must not be the end
    autopull_rules(env, [drained(), drained([entry("r1", sha)])], archive,
                   uploads=[{"rc": 1, "out": "Error: 500"}, "[colab] Uploaded"])
    rc, events = run_events(env)
    kinds = [next(iter(e)) for e in events]
    assert kinds == ["pulled", "error", "marked", "autopull"] and rc == 0
    assert events[0]["pulled"]["marked_on_vm"] is False and "marker" in events[1]["error"]
    assert len(env.fake.argvs("upload")) == 2 and len(archive_downloads(env)) == 1


def test_autopull_never_ends_while_every_marker_upload_fails(env):
    archive, sha = results_archive(env.tmp)
    autopull_rules(env, [drained([entry("r1", sha)])], archive, uploads=[{"rc": 1, "out": "Error: 500"}])
    rc, events = run_events(env, "--max-seconds", "6")
    assert rc == 1 and events[-1] == {"autopull": "timeout"}
    assert len([e for e in events if "marker upload failed" in e.get("error", "")]) >= 3


def test_autopull_never_ends_while_the_marker_of_an_earlier_pull_cannot_be_uploaded(env):
    """The other marker path: the archive was pulled by an earlier run, only the VM does not know yet."""
    archive, sha = results_archive(env.tmp)
    (env.work / "pulled").mkdir(parents=True)
    (env.work / "pulled" / "r1").write_text(sha + "\n")
    autopull_rules(env, [drained([entry("r1", sha)])], archive, uploads=[{"rc": 1, "out": "Error: 500"}])
    rc, events = run_events(env, "--max-seconds", "6")
    assert rc == 1 and events[-1] == {"autopull": "timeout"}
    assert len([e for e in events if "marker upload failed" in e.get("error", "")]) >= 3
    assert archive_downloads(env) == []  # nothing is downloaded again


def test_autopull_survives_an_unexpected_exception(env, monkeypatch):
    archive, sha = results_archive(env.tmp)
    autopull_rules(env, [drained([entry("r1", sha)])], archive)
    real, calls = ctl.pull_one, []

    def flaky(cfg, run, listed):
        calls.append(run)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return real(cfg, run, listed)

    monkeypatch.setattr(ctl, "pull_one", flaky)
    rc, events = run_events(env)
    assert rc == 0 and events[-1] == {"autopull": "done"}
    assert {"error": "RuntimeError: boom"} in events and any("pulled" in e for e in events)


def test_autopull_gives_up_with_a_final_line_after_repeated_unexpected_failures(env, monkeypatch):
    def refused(cfg):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(ctl, "_status_snapshot", refused)  # e.g. the colab binary is not executable
    rc, events = run_events(env)
    assert rc == 1 and events[-1] == {"autopull": "error"}  # a final line, not a traceback
    assert len([e for e in events if "error" in e]) == ctl.MAX_POLL_CRASHES


def test_autopull_copes_with_an_odd_queue_document(env):
    autopull_rules(env, [status_with_results([], exit=143)])
    rc, events = run_events(env)
    assert rc == 0 and events[-1] == {"autopull": "done"}


def test_pollers_do_not_share_a_snapshot_file(env):
    """autopull, wait and a manual pull poll side by side: each download goes to its own file."""
    env.fake.rule(r"status\.json", {"write_file": status_doc()})
    seen = []
    for _ in range(2):
        ctl._status_snapshot(ctl.load_cfg())
        seen.append(env.fake.argvs("download")[-1][-1])
    assert seen[0] == seen[1] and str(os.getpid()) in seen[0]  # per process ...
    assert not list(env.work.glob("status_snapshot*"))  # ... and removed after the read


def fake_autopull(env) -> subprocess.Popen:
    """A live process that looks like a running autopull of this tool (its command line says so)."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "colabctl.py", "autopull"],
                            start_new_session=True, stdin=subprocess.DEVNULL)
    env.created.append(proc.pid)
    wait_for_cmdline(proc.pid)
    return proc


def wait_for_cmdline(pid: int, timeout: float = 5.0) -> None:
    """/proc/<pid>/cmdline is empty for a moment after the exec: autopull_alive() would say False."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if Path(f"/proc/{pid}/cmdline").read_bytes():
            return
        time.sleep(0.005)
    raise AssertionError(f"/proc/{pid}/cmdline stayed empty")


def sleeper(env) -> subprocess.Popen:
    """A live process that is NOT an autopull (what a recycled pid would be)."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True,
                            stdin=subprocess.DEVNULL)
    env.created.append(proc.pid)
    return proc


def test_start_launches_autopull_and_status_and_down_know_about_it(env):
    start_rules(env)
    env.fake.rule(r"status\.json", {"rc": 1, "out": "[colab] Session 'genrec' not found.\n"})
    rc, doc, _ = env.run_json("start", "--poll", "0")
    assert rc == 0 and doc["autopull_pid"] == env.state()["autopull_pid"]
    pid = doc["autopull_pid"]
    env.created.append(pid)
    deadline = time.time() + 15
    logs = []
    while time.time() < deadline:  # the detached loop finds the VM lost and ends
        logs = list(env.work.glob("autopull_*.log"))
        if logs and '"autopull":"lost"' in logs[0].read_text():
            break
        time.sleep(0.05)
    assert logs and '"autopull":"lost"' in logs[0].read_text()
    assert stat.S_IMODE(logs[0].stat().st_mode) == 0o600
    env.set_state(session="genrec", launcher_pid=None, autopull_pid=fake_autopull(env).pid)
    env.fake.rules.clear()
    env.fake.rule(r"vm_status\.py", FULL).rule(r"^usage$", USAGE)
    rc, out, _ = env.run("status")
    assert rc == 0 and "autopull alive" in out
    assert env.run_json("status", "--json")[1]["autopull_alive"] is True


def test_start_detaches_the_autopull_and_keeps_it_off_ssh(env):
    start_rules(env)
    rc, doc, _ = env.run_json("start", "--poll", "0")  # the child polls a fake that answers rc 99 (no rule)
    pid = doc["autopull_pid"]
    env.created.append(pid)
    assert os.getsid(pid) == pid and os.getpgid(pid) == pid  # own session: the terminal closing does not reach it
    assert os.readlink(f"/proc/{pid}/fd/0") == "/dev/null"
    log = Path(os.readlink(f"/proc/{pid}/fd/1"))
    assert log.parent == env.work and log.name.startswith("autopull_") and os.readlink(f"/proc/{pid}/fd/2") == str(log)
    environ = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    assert b"COLABCTL_STATUS_VIA=snapshot" in environ and f"COLAB_BIN={env.tmp / 'bin' / 'colab'}".encode() in environ
    assert f"COLABCTL_DIR={env.work}".encode() in environ
    state = env.state()
    assert state["autopull_pid"] == pid and state["autopull_start"] == ctl.proc_start_ticks(pid)
    wait_for_cmdline(pid)
    assert ctl.autopull_alive(state)


def test_a_recycled_pid_is_not_taken_for_the_autopull(env):
    """After a reboot the recorded pid can belong to any process: start spawns the puller, status says so."""
    start_rules(env)
    other = sleeper(env)
    env.set_state(session="genrec", launcher_pid=None, autopull_pid=other.pid)
    assert not ctl.autopull_alive(env.state())
    rc, doc, _ = env.run_json("start", "--poll", "0")
    assert rc == 0 and doc["autopull_pid"] not in (None, other.pid) and list(env.work.glob("autopull_*.log"))
    env.created.append(doc["autopull_pid"])
    env.set_state(session="genrec", launcher_pid=None, autopull_pid=other.pid)
    env.fake.rules.clear()
    env.fake.rule(r"vm_status\.py", FULL).rule(r"^usage$", USAGE)
    rc, out, _ = env.run("status")
    assert rc == 0 and "autopull not running" in out
    assert env.run_json("status", "--json")[1]["autopull_alive"] is False


def test_the_recorded_start_time_must_match(env):
    proc = fake_autopull(env)
    started = ctl.proc_start_ticks(proc.pid)
    assert started and ctl.autopull_alive({"autopull_pid": proc.pid, "autopull_start": started})
    assert not ctl.autopull_alive({"autopull_pid": proc.pid, "autopull_start": started + 1})
    assert ctl.autopull_alive({"autopull_pid": proc.pid})  # a state without the token: the command line decides
    assert not ctl.autopull_alive({"autopull_pid": None}) and not ctl.autopull_alive({})


def test_start_does_not_start_a_second_autopull(env):
    start_rules(env)
    other = fake_autopull(env)
    env.set_state(session="genrec", launcher_pid=None, autopull_pid=other.pid)
    rc, doc, _ = env.run_json("start", "--poll", "0")
    assert rc == 0 and doc["autopull_pid"] == other.pid and not list(env.work.glob("autopull_*.log"))


def test_attach_restarts_the_autopull_when_it_is_not_running(env):
    """After a reboot of the laptop `attach` brings both back; with `--no-autopull` only the client."""
    env.fake.rule(r"^exec ", {"sleep": 30})
    rc, doc, _ = env.run_json("attach")
    assert rc == 0 and doc["new"] is True and doc["autopull_started"] is True
    env.created.append(doc["autopull_pid"])
    wait_for_cmdline(doc["autopull_pid"])
    assert ctl.autopull_alive(env.state()) and env.state()["autopull_pid"] == doc["autopull_pid"]
    rc, doc2, _ = env.run_json("attach")  # both alive: nothing new
    assert doc2["new"] is False and doc2["autopull_started"] is False and doc2["autopull_pid"] == doc["autopull_pid"]
    os.killpg(doc["autopull_pid"], signal.SIGKILL)
    deadline = time.time() + 10
    while ctl.pid_alive(doc["autopull_pid"]) and time.time() < deadline:
        time.sleep(0.05)
    rc, doc3, _ = env.run_json("attach", "--no-autopull")
    assert doc3["autopull_pid"] is None and doc3["autopull_started"] is False and doc3["new"] is False
    rc, doc4, _ = env.run_json("attach")
    env.created.append(doc4["autopull_pid"])
    wait_for_cmdline(doc4["autopull_pid"])
    assert doc4["autopull_started"] is True and doc4["autopull_pid"] != doc["autopull_pid"]


def test_start_forwards_the_unpulled_grace_to_the_supervisor(env):
    start_rules(env)
    rc, doc, _ = env.run_json("start", "--poll", "0", "--no-autopull", "--grace", "600", "--unpulled-grace", "1800")
    assert rc == 0 and doc["unpulled_grace_s"] == 1800
    deadline = time.time() + 10
    while not env.fake.argvs("exec") and time.time() < deadline:
        time.sleep(0.05)
    ex = env.fake.argvs("exec")[0]
    assert "GENREC_IDLE_GRACE_S=600" in ex and "GENREC_UNPULLED_GRACE_S=1800" in ex
    assert env.run("start", "--unpulled-grace", "-1")[0] == 2


def test_the_start_defaults_are_the_supervisors_defaults(env):
    """`start` always passes both graces to the VM: its defaults are what the runbook promises."""
    sub = ctl.build_parser()._subparsers._group_actions[0].choices["start"]
    defaults = {a.dest: a.default for a in sub._actions}
    supervise = inspect.signature(launcher.supervise).parameters
    assert defaults["unpulled_grace"] == supervise["unpulled_grace_s"].default == 3600
    assert defaults["grace"] == 5400


def test_down_stops_the_autopull_of_this_state_only(env):
    down_rules(env)
    proc = fake_autopull(env)
    env.set_state(session="genrec", endpoint="ep-abc123", autopull_pid=proc.pid)
    rc, doc, _ = env.run_json("down")
    assert rc == 0 and doc["autopull_stopped"] is True
    assert proc.wait(timeout=10) == -signal.SIGTERM
    # a pid that is not an autopull process (recycled) is left alone
    bystander = sleeper(env)
    env.set_state(session="genrec", endpoint="ep-abc123", autopull_pid=bystander.pid)
    env.fake.rules.clear()
    down_rules(env)
    rc, doc, _ = env.run_json("down")
    assert rc == 0 and doc["autopull_stopped"] is False and bystander.poll() is None
    # nor is an autopull that this state did not start (its start time differs)
    other = fake_autopull(env)
    env.set_state(session="genrec", endpoint="ep-abc123", autopull_pid=other.pid,
                  autopull_start=ctl.proc_start_ticks(other.pid) + 1)
    env.fake.rules.clear()
    down_rules(env)
    rc, doc, _ = env.run_json("down")
    assert rc == 0 and doc["autopull_stopped"] is False and other.poll() is None


def test_down_reads_the_results_from_the_status_document(env):
    env.set_state(session="genrec", endpoint="ep-abc123")
    env.fake.rule(r"vm_status\.py", status_with_results([entry("r1", "c" * 64)]))
    env.fake.rule(r"^stop ", "[colab] Session terminated.\n").rule(r"^sessions$", NO_SESSIONS).rule(r"^usage$", USAGE)
    rc, _, err = env.run("down")
    assert rc == 1 and "r1" in err and env.fake.argvs("stop") == []
    assert not any("sha256sum" in a[-1] for a in env.fake.argvs("ssh"))
    (env.work / "pulled").mkdir()
    (env.work / "pulled" / "r1").write_text("c" * 64)
    assert env.run("down")[0] == 0


def test_down_refuses_while_an_archive_has_no_checksum_and_no_marker(env):
    """It cannot be shown to be pulled (a failed pack, or an older queue): only --force releases."""
    env.set_state(session="genrec", endpoint="ep-abc123")
    env.fake.rule(r"vm_status\.py", status_with_results([entry("r1", None, pulled=False)]))
    env.fake.rule(r"^stop ", "[colab] Session terminated.\n").rule(r"^sessions$", NO_SESSIONS).rule(r"^usage$", USAGE)
    rc, _, err = env.run("down")
    assert rc == 1 and "r1" in err and env.fake.argvs("stop") == []
    rc, doc, _ = env.run_json("down", "--force")
    assert rc == 0 and "r1" in doc["warnings"][0]


# ---------------------------------------------------------------------------------------- wait
def wdoc(*, alive=True, done=0, failed=0, step="train", stage="s0", epoch=1, sps=100.0, state="training",
         pending=0, mem=None, stamp=True, **extra) -> dict:
    doc = {"now": time.time(), "queue": {"alive": alive, "pending": ["p"] * pending,
                                         "done": ["d"] * done, "failed": ["f"] * failed,
                                         "current": {"job": "10_a.job", "run": "a"} if alive else None,
                                         "exit": None},
           "pipeline": {"run": "a", "step": step}, "progress": {"state": state, "stage": stage, "epoch": epoch,
                                                                "epochs": 4, "samples_per_s": sps,
                                                                "max_mem_gb": mem}}
    doc.update(extra)
    return {"write_file": json.dumps(doc), **({"stamp_now": True} if stamp else {})}


def usage_text(balance=300.0, assignments=1) -> str:
    return f"Current balance: {balance} compute units\nUsage rate: 9.0/hr\nActive assignments: {assignments}\n"


def run_wait(env, *args, usage=None):
    env.fake.rule(r"^usage$", *(usage or [usage_text()]))
    if "--max-seconds" not in args:  # the fake clock moves a second per poll: a regression ends in `timeout`
        args += ("--max-seconds", "40")
    rc, out, _ = env.run("wait", "--poll", "0", *args)
    assert env.fake.argvs("ssh") == []  # the snapshot channel only
    lines = out.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("EXIT ")  # one summary line
    return rc, lines[0]


def reason_of(line: str) -> str:
    return line.split()[1]


def test_wait_job_done(env):
    env.fake.rule(r"status\.json", wdoc(done=0), wdoc(done=0), wdoc(done=1))
    rc, line = run_wait(env)
    assert rc == 0 and reason_of(line) == "job_done" and "run=a" in line and "bal=300.0" in line
    assert len(env.fake.argvs("download")) == 3


def test_wait_job_failed(env):
    env.fake.rule(r"status\.json", wdoc(), wdoc(failed=1, alive=False))
    rc, line = run_wait(env)
    assert rc == 0 and reason_of(line) == "job_failed"


def test_wait_the_line_names_the_jobs_and_the_memory(env):
    env.fake.rule(r"status\.json", wdoc(mem=12.5), wdoc(done=1, failed=1, mem=12.5))
    rc, line = run_wait(env)
    assert reason_of(line) == "job_failed" and "done_jobs=d" in line and "failed_jobs=f" in line
    assert "mem_gb=12.5" in line and "usage_fail=0" in line


def test_wait_needs_two_idle_polls_before_reporting_a_stopped_queue(env):
    env.fake.rule(r"status\.json", wdoc(alive=False, pending=1), wdoc(alive=False, pending=1))
    rc, line = run_wait(env)
    assert rc == 0 and reason_of(line) == "queue_not_alive"
    assert len(env.fake.argvs("download")) == 2  # the first idle snapshot alone does not end the wait


def test_wait_an_early_idle_snapshot_does_not_end_the_wait(env):
    env.fake.rule(r"status\.json", wdoc(alive=False, pending=1), wdoc(), wdoc(done=1))
    rc, line = run_wait(env)
    assert rc == 0 and reason_of(line) == "job_done" and len(env.fake.argvs("download")) == 3


def test_wait_idle_polls_must_be_consecutive(env):
    env.fake.rule(r"status\.json", wdoc(alive=False), wdoc(), wdoc(alive=False), wdoc(), wdoc(done=1))
    rc, line = run_wait(env)
    assert reason_of(line) == "job_done" and len(env.fake.argvs("download")) == 5


def test_wait_a_frozen_snapshot_of_an_idle_queue_still_reports_the_queue(env):
    """After STOP the supervisor ends and status.json stops changing: that is a stopped queue, not a loss."""
    env.fake.rule(r"status\.json", wdoc(alive=False, stamp=False))
    rc, line = run_wait(env, "--poll", "30")
    assert rc == 0 and reason_of(line) == "queue_not_alive"


def test_wait_a_long_poll_does_not_make_an_idle_frozen_snapshot_a_dead_supervisor(env):
    """The frozen-clock check is only for a queue that says it runs.  With a poll longer than the
    staleness limit (120 s) the second poll of a stopped queue sees a clock that has stood still for more
    than that: it must still be `queue_not_alive`, not `vm_unreachable`."""
    env.fake.rule(r"status\.json", wdoc(alive=False, stamp=False))
    rc, line = run_wait(env, "--poll", "130", "--max-seconds", "1000")
    assert rc == 0 and reason_of(line) == "queue_not_alive" and len(env.fake.argvs("download")) == 2


@pytest.mark.parametrize("field,first,second", [("step", "build_dataset", "train"), ("stage", "s0", "s1"),
                                                ("epoch", 1, 2)])
def test_wait_reports_a_changed_step_stage_or_epoch(env, field, first, second):
    env.fake.rule(r"status\.json", wdoc(**{field: first}), wdoc(**{field: first}), wdoc(**{field: second}))
    rc, line = run_wait(env)
    assert rc == 0 and reason_of(line) == "changed" and len(env.fake.argvs("download")) == 3


def test_wait_slow_throughput_needs_two_consecutive_polls(env):
    env.fake.rule(r"status\.json", wdoc(sps=10.0), wdoc(sps=100.0), wdoc(sps=10.0), wdoc(sps=10.0))
    rc, line = run_wait(env, "--min-sps", "50")
    assert rc == 0 and reason_of(line) == "slow" and len(env.fake.argvs("download")) == 4
    # no floor, no alarm
    env.fake.rules.clear()
    env.fake.rule(r"status\.json", wdoc(sps=1.0))
    rc, line = run_wait(env, "--max-seconds", "6")
    assert reason_of(line) == "timeout" and len(env.fake.argvs("download")) > 4


def test_wait_slow_ignores_a_run_that_is_not_training(env):
    env.fake.rule(r"status\.json", wdoc(sps=1.0, state="evaluating"))
    rc, line = run_wait(env, "--min-sps", "50", "--max-seconds", "6")
    assert reason_of(line) == "timeout" and len(env.fake.argvs("download")) >= 5  # several polls, none slow


def test_wait_balance_floor(env):
    env.fake.rule(r"status\.json", wdoc())
    rc, line = run_wait(env, "--balance-floor", "30", usage=[usage_text(balance=12.5)])
    assert rc == 0 and reason_of(line) == "balance_floor" and "detail=12.5<30" in line


def test_wait_assignments_changed(env):
    env.fake.rule(r"status\.json", wdoc())
    rc, line = run_wait(env, usage=[usage_text(assignments=1), usage_text(assignments=1),
                                    usage_text(assignments=2)])
    assert rc == 0 and reason_of(line) == "assignments_changed" and "detail=1->2" in line


@pytest.mark.parametrize("docs,usage,extra,expected", [
    # a failure beats a completion and a progress change in the same poll
    ([wdoc(), wdoc(done=1, failed=1, step="eval")], None, (), "job_failed"),
    # a finished job beats a balance that dropped meanwhile
    ([wdoc(), wdoc(done=1)], [usage_text(300.0), usage_text(12.0)], (), "job_done"),
    # a stopped queue beats the balance
    ([wdoc(alive=False), wdoc(alive=False)], [usage_text(300.0), usage_text(12.0)], (), "queue_not_alive"),
    # the balance floor beats a progress change
    ([wdoc(step="a"), wdoc(step="b")], [usage_text(300.0), usage_text(12.0)], (), "balance_floor"),
    # a new assignment beats a slow poll and a progress change
    ([wdoc(sps=10.0), wdoc(sps=10.0, step="b")], [usage_text(assignments=1), usage_text(assignments=2)],
     ("--min-sps", "50"), "assignments_changed"),
    # slow beats a progress change
    ([wdoc(sps=100.0), wdoc(sps=10.0), wdoc(sps=10.0, step="b")], None, ("--min-sps", "50"), "slow"),
])
def test_wait_the_order_in_which_simultaneous_reasons_are_reported(env, docs, usage, extra, expected):
    env.fake.rule(r"status\.json", *docs)
    rc, line = run_wait(env, *extra, usage=usage)
    assert reason_of(line) == expected


def test_wait_a_deleted_failed_marker_is_not_a_new_failure(env):
    """The documented retry deletes the .failed marker: the count drops, which is not a failure."""
    env.fake.rule(r"status\.json", wdoc(failed=1), wdoc(failed=0), wdoc(failed=0, done=1))
    rc, line = run_wait(env)
    assert reason_of(line) == "job_done" and len(env.fake.argvs("download")) == 3


def test_wait_a_retried_job_that_fails_again_is_reported(env):
    """The retry lowers the failure count; the next failure must count from the lower baseline."""
    env.fake.rule(r"status\.json", wdoc(failed=1), wdoc(failed=0), wdoc(failed=0), wdoc(failed=1, alive=False))
    rc, line = run_wait(env)
    assert reason_of(line) == "job_failed" and len(env.fake.argvs("download")) == 4


def test_wait_vm_lost_exits_1(env):
    env.fake.rule(r"status\.json", wdoc(), {"rc": 1, "out": "[colab] Session 'genrec' not found.\n"})
    rc, line = run_wait(env)
    assert rc == 1 and reason_of(line) == "vm_lost" and "run=a" in line  # the last good observation is kept


def test_wait_vm_lost_is_confirmed_by_the_session_list(env):
    """A released runtime does not always make the CLI say "session not found" (it says "file not found")."""
    env.fake.rule(r"status\.json", wdoc(), NOT_FOUND)
    env.fake.rule(r"^sessions$", NO_SESSIONS)
    rc, line = run_wait(env)
    assert rc == 1 and reason_of(line) == "vm_lost" and "colab sessions" in line and "run=a" in line
    assert len(env.fake.argvs("download")) == 4  # one good poll, then three failures


def test_wait_vm_unreachable_after_three_failures_in_a_row(env):
    boom = {"rc": 1, "out": "[colab] Download failed: 500 Server Error\n"}
    env.fake.rule(r"status\.json", boom, boom, wdoc(), boom)
    env.fake.rule(r"^sessions$", MINE)  # the session is still listed: unreachable, not lost
    rc, line = run_wait(env)
    assert rc == 1 and reason_of(line) == "vm_unreachable"
    assert len(env.fake.argvs("download")) == 6  # a success in between resets the count


def test_wait_a_frozen_snapshot_of_a_running_queue_is_unreachable(env):
    """The supervisor in the VM died: status.json says "running" for ever. Its own clock gives it away."""
    env.fake.rule(r"status\.json", wdoc(stamp=False))
    env.fake.rule(r"^sessions$", MINE)
    rc, line = run_wait(env, "--poll", "30", "--max-seconds", "1000")
    assert rc == 1 and reason_of(line) == "vm_unreachable" and "frozen" in line


def test_wait_prints_exactly_one_line_whatever_the_cli_said(env):
    boom = {"rc": 1, "out": "[colab] Download failed: 500 Server Error\nTraceback (most recent call last):\n  File x\n"}
    env.fake.rule(r"status\.json", boom)
    env.fake.rule(r"^sessions$", MINE)
    rc, line = run_wait(env)  # asserts a single line
    assert reason_of(line) == "vm_unreachable" and "Traceback" in line


def test_wait_prints_one_line_when_the_vm_supplied_text_has_line_breaks(env):
    """Fields of the status document come from the VM (a step name, a run name): a line break in one of
    them must not turn the summary into several lines."""
    env.fake.rule(r"status\.json", wdoc(step="train\nINJECTED\r\x0bmore"),
                  wdoc(step="train\nINJECTED\r\x0bmore", done=1))
    rc, line = run_wait(env)  # asserts a single output line
    assert reason_of(line) == "job_done" and "step=train INJECTED more" in line


def test_wait_timeout_exits_0(env):
    env.fake.rule(r"status\.json", wdoc())
    rc, line = run_wait(env, "--max-seconds", "0")
    assert rc == 0 and reason_of(line) == "timeout" and len(env.fake.argvs("download")) == 1


def test_wait_survives_an_unavailable_balance(env):
    env.fake.rule(r"status\.json", wdoc(done=0), wdoc(done=1))
    env.fake.rule(r"^usage$", {"rc": 1, "err": "boom"})
    rc, out, _ = env.run("wait", "--poll", "0", "--max-seconds", "40")
    assert rc == 0 and out.startswith("EXIT job_done | ") and "bal=None" in out and "usage_fail=2" in out


def test_wait_says_when_the_balance_guard_has_been_off_all_along(env):
    env.fake.rule(r"status\.json", wdoc())
    env.fake.rule(r"^usage$", {"rc": 1, "err": "boom"})
    rc, out, _ = env.run("wait", "--poll", "0", "--max-seconds", "10")
    assert rc == 0 and out.startswith("EXIT timeout | detail=balance guard off")


# ------------------------------------------------------------------------------- entry point
def test_script_entry_point_exit_codes(env):
    env.fake.rule(r"^usage$", USAGE)
    full = dict(os.environ)
    script = str(ROOT / "scripts/colab/colabctl.py")
    res = subprocess.run([sys.executable, script, "usage"], env=full, capture_output=True, text=True,
                         timeout=60, stdin=subprocess.DEVNULL)
    assert res.returncode == 0 and json.loads(res.stdout)["balance"] == 300.0
    res = subprocess.run([sys.executable, script], env=full, capture_output=True, text=True, timeout=60,
                         stdin=subprocess.DEVNULL)
    assert res.returncode == 2
    res = subprocess.run([sys.executable, script, "pull-ckpt", "bad/run"], env=full, capture_output=True,
                         text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert res.returncode == 2


def test_every_documented_subcommand_exists():
    parser = ctl.build_parser()
    choices = parser._subparsers._group_actions[0].choices
    expected = {"preflight", "usage", "up", "push", "setup", "smoke", "enqueue", "start", "status", "logs",
                "pull", "pull-ckpt", "push-ckpt", "stop-queue", "down", "ssh", "attach", "hold", "unhold",
                "autopull", "wait"}
    assert expected <= set(choices)


def test_tooling_cannot_release_foreign_assignments():
    source = (ROOT / "scripts/colab/colabctl.py").read_text()
    assert "unassign" not in source and "release_assignment" in source  # only mentioned in help text
    assert "import release_assignment" not in source
    stop_calls = [ln for ln in source.splitlines() if '["stop",' in ln]
    assert len(stop_calls) == 1 and "cfg.session" in stop_calls[0]


# ----------------------------------------------------------------------- the runbook matches the tool
RUNBOOK = ROOT / "docs" / "CLOUD_RUNBOOK.md"


def colab_section() -> str:
    text = RUNBOOK.read_text()
    return text[text.index("\n## 6. Google Colab"):text.index("\n## 7.")]


def _default(sub: str, flag: str) -> str:
    action = ctl.build_parser()._subparsers._group_actions[0].choices[sub]._option_string_actions[flag]
    value = action.default
    return str(int(value)) if isinstance(value, float) and value == int(value) else str(value)


def test_the_runbook_only_uses_sub_commands_and_flags_that_exist():
    choices = ctl.build_parser()._subparsers._group_actions[0].choices
    checked = 0
    for line in colab_section().splitlines():
        m = re.search(r"\$P\s+([a-z][a-z-]*)([^`]*)", line)
        if not m:
            continue
        sub, rest = m.group(1), re.split(r"\s#|\s--\s", m.group(2))[0]
        assert sub in choices, f"the runbook runs `{sub}`, which colabctl does not have: {line.strip()}"
        for flag in re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", rest):
            assert flag in choices[sub]._option_string_actions, f"`{sub} {flag}` is not a flag: {line.strip()}"
            checked += 1
    assert checked >= 8


def test_the_runbook_says_what_happens_to_the_puller_after_a_drain_and_after_stop():
    """Two statements that were wrong or missing: a job enqueued after `autopull` has ended is not pulled
    (`attach` restarts the puller); after STOP the supervisor has ended, so nobody is "still there"."""
    section = colab_section()
    line = next(ln for ln in section.splitlines() if ln.startswith("- 运行中追加作业"))
    assert "autopull" in line and "$P attach" in line and "不会" in line
    assert "STOP 之后，监督单元还在" not in section and "STOP 之后监督单元已经结束" in section


def test_the_runbook_states_the_defaults_of_wait_autopull_and_start():
    section = colab_section()
    for sub, flag in [("wait", "--max-seconds"), ("wait", "--poll"), ("wait", "--min-sps"),
                      ("wait", "--balance-floor"), ("autopull", "--interval"), ("autopull", "--max-seconds"),
                      ("start", "--grace"), ("start", "--unpulled-grace")]:
        assert f"{flag} {_default(sub, flag)}" in section, f"the runbook does not state `{sub} {flag}` default"
    assert "GENREC_UNPULLED_GRACE_S" in section and "--no-autopull" in section
    for rule in ("先布置下一个 `wait`", "max(--grace"):
        assert rule in section


# ------------------------------------------------------------------------- review round 3 additions
def test_autopull_pulls_while_the_queue_is_still_alive(env):
    """R11 'as soon as it appears': a result of a finished job is pulled and marked while the next job
    runs (a puller that waited for the queue to end would fail this)."""
    archive, sha = results_archive(env.tmp)
    busy = dict(alive=True, current={"job": "20_b.job"}, done=["10_a.job"], pending=[])
    autopull_rules(env, [status_with_results([entry("r1", sha)], **busy),
                         status_with_results([entry("r1", sha, pulled=True)], **busy)], archive)
    rc, events = run_events(env, "--max-seconds", "8")
    assert rc == 1 and events[-1] == {"autopull": "timeout"}  # the queue never drained
    assert len([e for e in events if "pulled" in e]) == 1
    assert (env.out_root / "outputs/sft/r1/summary.json").exists()
    assert env.fake.upload("/content/genrec_ctl/PULLED_r1") == sha + "\n" and len(env.fake.argvs("upload")) == 1
    assert len(archive_downloads(env)) == 1


@pytest.mark.parametrize("queue", [{"alive": True, "done": 5}, {"alive": True, "done": "x", "failed": {"a": 1},
                                                              "pending": 3}])
def test_wait_and_status_survive_a_malformed_queue_document(env, queue):
    doc = {"now": time.time(), "queue": queue}
    env.fake.rule(r"status\.json", {"write_file": json.dumps(doc), "stamp_now": True})
    rc, line = run_wait(env, "--max-seconds", "3")
    assert reason_of(line) == "timeout" and "done=0" in line
    assert "done 0 failed 0 pending 0" in ctl.summarize(doc, None, False)


def test_a_missing_executable_is_an_error_message_not_a_traceback(env, monkeypatch):
    monkeypatch.setenv("COLAB_BIN", "/nonexistent/x")
    env.set_state(session="genrec", launcher_pid=None)
    rc, out, err = env.run("attach", "--no-autopull")
    assert rc == 1 and "Traceback" not in err and "/nonexistent/x" in err and "command not found" in err
    monkeypatch.setattr(ctl.sys, "executable", "/nonexistent/py")
    with pytest.raises(ctl.CtlError, match="/nonexistent/py"):
        ctl.spawn_autopull(ctl.load_cfg())


AUTH_ANSWER = {"rc": 1, "err": "\nTo authorize colab-cli, visit this URL in any browser:\n\n  https://x\n"}


def test_autopull_ends_with_exit_3_on_a_persistent_sign_in_failure(env):
    env.fake.rule(r"status\.json", AUTH_ANSWER).rule(r"^sessions$", AUTH_ANSWER)
    rc, events = run_events(env, "--max-seconds", "600")
    assert rc == 3 and events[-1]["autopull"] == "auth" and "colab sessions" in events[-1]["instruction"]
    assert len([e for e in events if "error" in e]) == ctl.AUTH_POLLS - 1  # not one per poll for ever


def test_autopull_a_sign_in_failure_that_clears_does_not_end_it(env):
    env.fake.rule(r"status\.json", *[AUTH_ANSWER] * (ctl.AUTH_POLLS - 1), fresh(drained()))
    rc, events = run_events(env)
    assert rc == 0 and events[-1] == {"autopull": "done"}


@pytest.mark.parametrize("grace, unpulled, effective", [(5400, 3600, 5400), (600, 1800, 1800)])
def test_start_shows_the_grace_in_force(env, grace, unpulled, effective):
    """3600 < 5400 gives no extra protection to an unpulled result: the operator sees it."""
    start_rules(env)
    rc, doc, _ = env.run_json("start", "--poll", "0", "--no-autopull", "--grace", str(grace),
                              "--unpulled-grace", str(unpulled))
    assert rc == 0 and doc["idle_grace_s"] == grace and doc["unpulled_grace_s"] == unpulled
    assert doc["effective_grace_with_unpulled_s"] == effective


def test_a_runaway_sleep_loop_fails_the_test_instead_of_hanging(env):
    for _ in range(ctl_sleeps_cap()):
        ctl._sleep(0)
    with pytest.raises(AssertionError, match="sleeps in one test"):
        ctl._sleep(0)
    env.runaway.clear()  # the failure was the point of this test


def ctl_sleeps_cap() -> int:
    return MAX_SLEEPS_PER_TEST
