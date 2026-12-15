"""Kernel supervisor for the Colab VM (standard library only).

Run it as a notebook cell through the Colab CLI:

    colab exec -s NAME --timeout 0 --env GENREC_IDLE_GRACE_S=5400 -f scripts/colab/kernel_launcher.py

The cell keeps the kernel busy (which keeps the VM alive), starts or attaches to the job queue
(scripts/colab/vm_queue.sh), honours the STOP sentinel, and releases the runtime itself after the
queue has been idle for a grace period (credit safety when the local side is gone).  Units are
consumed while a VM is assigned, idle or not, so an idle VM must not stay up unattended.

A runtime that still holds result archives nobody has pulled (no matching PULLED_<RUN> marker) is
released only after the longer GENREC_UNPULLED_GRACE_S: the local puller normally marks a result
within a minute; the extra time bounds the loss when the local side is gone.

Environment (cell mode): GENREC_CTL [/content/genrec_ctl], GENREC_REPO [/content/genrec_cloud],
GENREC_IDLE_GRACE_S [5400], GENREC_UNPULLED_GRACE_S [3600], GENREC_POLL_S [20],
GENREC_HEARTBEAT_S [300], GENREC_RELEASE [unassign | none].  Sentinels in the control directory: STOP (kill the queue and
return, no release), HOLD (suspend the release decision).

Contract: the VM is never released while a job runs; release() is called at most once.
"""

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

MARKERS = (".running", ".done", ".failed")
SHA_RE = re.compile(r"[0-9a-f]{64}")
KILL_WAIT_S = 30.0
MAX_CRASH_RESPAWNS = 3
STATUS_EVERY_S = 15.0  # status.json snapshot period (the poll is 20 s in production)


def _read(path: Path) -> str | None:
    """Text of a file (undecodable bytes replaced: an odd file must not stop the supervisor), or None."""
    try:
        return path.read_text(errors="replace")
    except OSError:
        return None


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    stat = _read(Path(f"/proc/{pid}/stat"))
    if stat and stat.rsplit(")", 1)[-1].split()[:1] == ["Z"]:
        return False
    return True


def _read_pid(path: Path) -> int | None:
    text = _read(path)
    try:
        return int(text.split()[0]) if text else None
    except (ValueError, IndexError):
        return None


def _jobs(ctl: Path) -> list[Path]:
    qdir = ctl / "queue"
    try:
        return sorted(qdir.glob("*.job"))
    except OSError:
        return []


def _state(job: Path) -> str:
    """pending | running | done | failed (markers are checked in this priority)."""
    for suffix in (".failed", ".done", ".running"):
        if job.with_name(job.name + suffix).exists():
            return suffix[1:]
    return "pending"


def pending_jobs(ctl: Path) -> list[Path]:
    """Jobs the queue still has to run (a stale `.running` marker counts: the queue clears it)."""
    return [j for j in _jobs(ctl) if _state(j) in ("pending", "running")]


def running_job(ctl: Path) -> str | None:
    for job in _jobs(ctl):
        if _state(job) == "running":
            return job.name
    return None


def failed_markers(ctl: Path) -> list[Path]:
    return [j for j in _jobs(ctl) if _state(j) == "failed"]


def queue_exit(ctl: Path) -> dict:
    try:
        data = json.loads(_read(ctl / "queue.exit") or "")
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _kill_group(pid: int, out, sleep, now, wait_s: float = KILL_WAIT_S) -> None:
    """SIGTERM the process group of `pid` (SIGKILL after `wait_s`, and for any leftover member)."""
    try:
        pgid = os.getpgid(pid)
    except OSError:
        return
    # only signal a whole group when the queue leads it (it was started with start_new_session)
    leader = pgid == pid
    target = (lambda sig: os.killpg(pgid, sig)) if leader else (lambda sig: os.kill(pid, sig))
    try:
        target(signal.SIGTERM)
    except OSError:
        return
    deadline = now() + wait_s
    while _pid_alive(pid) and now() < deadline:
        sleep(0.2)
    if _pid_alive(pid):
        out(f"queue did not exit after {wait_s:.0f}s, sending SIGKILL")
    elif not leader:
        return
    try:
        # the queue is gone or about to be: nothing in its group may outlive it (a job process that
        # ignores SIGTERM would otherwise keep the GPU busy and race the next start)
        target(signal.SIGKILL)
    except OSError:
        pass


def _sha_of(path: Path) -> str | None:
    parts = (_read(path) or "").split()
    return parts[0] if parts and SHA_RE.fullmatch(parts[0]) else None


def is_pulled(marker: str | None, sha: str | None) -> bool:
    """Whether a PULLED_<run> marker (its text, None when missing) covers the archive with checksum `sha`.

    The marker holds the archive's sha256 (written by the local puller).  An archive without a usable
    checksum file (packed by an older queue) counts as pulled once any non-empty marker exists.  The
    same rule is in scripts/colab/vm_status.py (results_section): keep them equal.
    """
    if marker is None:
        return False
    return marker.split()[:1] == [sha] if sha else bool(marker.split())


def unpulled_results(ctl: Path) -> list[str]:
    """Runs whose result archive has no matching PULLED_<run> marker (see is_pulled)."""
    out = []
    try:
        archives = sorted((ctl / "results").glob("*.tar.gz"))
    except OSError:
        return out
    for archive in archives:
        run = archive.name[: -len(".tar.gz")]
        marker = _read(ctl / f"PULLED_{run}")
        sha = _sha_of(archive.with_name(archive.name + ".sha256"))
        if not is_pulled(marker, sha):
            out.append(run)
    return out


def write_status(ctl: Path, repo: Path, timeout_s: float = 60.0, supervisor: dict | None = None) -> bool:
    """Snapshot of vm_status.py in <ctl>/status.json (atomic); True when it was written.

    Colab allows a single ssh connection per runtime on some plans (measured on Pro, 2026-11-26:
    a second `colab ssh` gets HTTP 429).  While a checkpoint rsync holds that connection the local
    driver reads this file through the Jupyter contents API instead.  `supervisor` (idle clock, grace
    in force, unpulled results) is added under that key.  Never raises.
    """
    script = repo / "scripts" / "colab" / "vm_status.py"
    try:
        if not script.is_file():
            return False
        env = dict(os.environ)
        env["GENREC_CTL"] = str(ctl)
        env["GENREC_REPO"] = str(repo)
        res = subprocess.run([sys.executable, str(script)], stdin=subprocess.DEVNULL,
                             capture_output=True, text=True, timeout=timeout_s, env=env)
        lines = res.stdout.strip().splitlines()
        doc = json.loads(lines[-1]) if lines else None
        if not isinstance(doc, dict):
            return False
        if supervisor is not None:
            doc["supervisor"] = supervisor
        tmp = ctl / "status.json.tmp"
        tmp.write_text(json.dumps(doc) + "\n")
        os.replace(tmp, ctl / "status.json")
        return True
    except Exception:  # a status snapshot must never disturb the supervisor
        return False


def _spawn_queue(ctl: Path, repo: Path) -> subprocess.Popen:
    env = dict(os.environ)
    env["GENREC_CTL"] = str(ctl)
    env["GENREC_REPO"] = str(repo)
    log = open(ctl / "queue.log", "ab")
    try:
        return subprocess.Popen(
            ["bash", str(repo / "scripts" / "colab" / "vm_queue.sh")],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, env=env,
        )
    finally:
        log.close()


def supervise(ctl: Path, repo: Path, *, idle_grace_s: float, poll_s: float, heartbeat_s: float,
              release=None, out=print, sleep=time.sleep, now=time.time,
              max_iterations: int | None = None, unpulled_grace_s: float = 3600.0) -> str:
    """Supervise the queue; returns "released", "stopped" or "held".

    release: callable that gives the runtime back (None: never release, return "held" when the
    grace period has elapsed).  max_iterations: test hook, returns "held" when reached.
    unpulled_grace_s: while a result archive has no PULLED_<run> marker the idle grace is
    max(idle_grace_s, unpulled_grace_s).
    """
    ctl, repo = Path(ctl), Path(repo)
    ctl.mkdir(parents=True, exist_ok=True)
    (ctl / "queue").mkdir(exist_ok=True)
    proc: subprocess.Popen | None = None
    idle_since: float | None = None
    last_beat = now() - heartbeat_s
    crashes = 0
    iteration = 0
    announced_blocked = False
    last_status: float | None = None
    announced_grace: tuple | None = None

    def queue_pid() -> int | None:
        if proc is not None and proc.poll() is None:
            return proc.pid
        pid = _read_pid(ctl / "queue.pid")
        return pid if _pid_alive(pid) else None

    out(f"supervisor started: ctl={ctl} idle_grace={idle_grace_s:.0f}s poll={poll_s:.0f}s")
    while max_iterations is None or iteration < max_iterations:
        iteration += 1
        t = now()
        try:
            unpulled = unpulled_results(ctl)
        except Exception:  # an odd file must not end the supervision: the conservative reading
            unpulled = ["?"]
        grace = max(idle_grace_s, unpulled_grace_s) if unpulled else idle_grace_s
        if last_status is None or t - last_status >= STATUS_EVERY_S:
            last_status = t
            # (idle_since and release_in_s lag the decisions below by one poll)
            write_status(ctl, repo, supervisor={
                "idle_since": idle_since, "grace_s": grace, "unpulled": unpulled,
                "release_in_s": None if idle_since is None else round(max(0.0, idle_since + grace - t), 1)})

        if (ctl / "STOP").exists():
            pid = queue_pid()
            if pid is not None:
                out("STOP sentinel: terminating the queue and its job")
                _kill_group(pid, out, sleep, now)
            if proc is not None:
                proc.poll()
            (ctl / "queue.pid").unlink(missing_ok=True)
            for job in _jobs(ctl):  # an interrupted job is not finished: it runs again after a restart
                job.with_name(job.name + ".running").unlink(missing_ok=True)
            (ctl / "queue.exit").write_text(json.dumps({"code": 143, "reason": "stop", "at": int(t)}))
            out("stopped (the runtime is NOT released; run `colabctl down` when done)")
            write_status(ctl, repo, supervisor={  # the last snapshot says that nobody will release now
                "idle_since": None, "grace_s": grace, "unpulled": unpulled, "release_in_s": None,
                "stopped": True})
            return "stopped"

        pid = queue_pid()
        if pid is not None:
            idle_since = None
            announced_blocked = False
            announced_grace = None
            if t - last_beat >= heartbeat_s:
                last_beat = t
                out(f"[{time.strftime('%H:%M:%S')}] queue alive (pid {pid}), "
                    f"job {running_job(ctl) or '-'}, pending {len(pending_jobs(ctl))}")
            sleep(poll_s)
            continue

        if proc is not None:  # our queue just ended
            reason = queue_exit(ctl).get("reason")
            out(f"queue ended: {reason or 'unknown'}")
            crashes = crashes + 1 if reason in (None, "error", "killed") else 0
            proc = None

        exit_reason = queue_exit(ctl).get("reason")
        blocked = (exit_reason == "failed" and bool(failed_markers(ctl))) or crashes >= MAX_CRASH_RESPAWNS
        pending = pending_jobs(ctl)
        if pending and not blocked:
            out(f"starting the queue ({len(pending)} pending job(s))")
            proc = _spawn_queue(ctl, repo)
            idle_since = None
            last_beat = t - heartbeat_s  # heartbeat on the next poll
            announced_blocked = False
            announced_grace = None
            sleep(poll_s)
            continue

        if pending and blocked and not announced_blocked:
            announced_blocked = True
            out("queue is blocked by a failed job (delete its .failed marker to retry); counting as idle")

        # idle: nothing is running and nothing will start
        if (ctl / "HOLD").exists():
            idle_since = t
        elif idle_since is None:
            idle_since = t
        if not (ctl / "HOLD").exists() and announced_grace != (grace, tuple(unpulled)):
            announced_grace = (grace, tuple(unpulled))
            why = (f"{len(unpulled)} result archive(s) not pulled yet ({', '.join(unpulled)}): "
                   f"unpulled grace {unpulled_grace_s:.0f}s applies" if unpulled else "no unpulled results")
            out(f"idle; the runtime will be released in {max(0.0, idle_since + grace - t):.0f}s (grace "
                f"{grace:.0f}s counted from the start of the idle period; {why}) unless a job is added "
                "or a HOLD sentinel is set")
        if t - idle_since >= grace and not (ctl / "HOLD").exists():
            if release is None:
                out("idle grace period elapsed; release disabled (GENREC_RELEASE=none)")
                return "held"
            out("idle grace period elapsed: releasing the runtime")
            try:
                release()
            except Exception as exc:  # never raise out of the cell; the operator must act
                out(f"release FAILED ({type(exc).__name__}: {exc}); stop the session from the terminal")
                return "held"
            return "released"
        sleep(poll_s)
    return "held"


def _unassign() -> None:
    from google.colab import runtime  # only exists on a Colab VM

    runtime.unassign()


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def main() -> str:
    ctl = Path(os.environ.get("GENREC_CTL", "/content/genrec_ctl"))
    repo = Path(os.environ.get("GENREC_REPO", "/content/genrec_cloud"))
    mode = os.environ.get("GENREC_RELEASE", "unassign")

    def emit(msg: str) -> None:
        print(msg, flush=True)

    try:
        result = supervise(
            ctl, repo,
            idle_grace_s=_env_float("GENREC_IDLE_GRACE_S", 5400),
            poll_s=_env_float("GENREC_POLL_S", 20),
            heartbeat_s=_env_float("GENREC_HEARTBEAT_S", 300),
            unpulled_grace_s=_env_float("GENREC_UNPULLED_GRACE_S", 3600),
            release=_unassign if mode == "unassign" else None,
            out=emit,
        )
    except Exception as exc:  # an expected condition must not raise out of the cell
        emit(f"supervisor error: {type(exc).__name__}: {exc}")
        result = "held"
    emit(f"supervisor result: {result}")
    return result


if __name__ == "__main__":
    main()
