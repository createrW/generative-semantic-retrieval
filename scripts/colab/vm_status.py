#!/usr/bin/env python3
"""One JSON document describing the state of the Colab run (runs on the VM, standard library only).

    python3 scripts/colab/vm_status.py            # prints one JSON document on stdout, always exit 0

Environment: GENREC_REPO (default /content/genrec_cloud), GENREC_CTL (default /content/genrec_ctl).
Every section is null when its source is missing or half-written; the script never raises.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

MARKERS = (".running", ".done", ".failed")
GENERATE_RE = re.compile(r"generated (\d+)/(\d+) samples \(([0-9.]+) samples/s\)")
SHA_RE = re.compile(r"[0-9a-f]{64}")
TAIL_BYTES = 64 * 1024


def read_text(path: Path, limit: int | None = None) -> str | None:
    """Text of a file, or None when it is missing/unreadable. `limit` keeps only the last bytes."""
    try:
        with open(path, "rb") as fh:
            if limit is not None:
                fh.seek(0, os.SEEK_END)
                fh.seek(max(0, fh.tell() - limit))
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return None


def read_json(path: Path):
    """Parsed JSON of a file, or None when it is missing, empty or half-written."""
    text = read_text(path)
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def pid_alive(pid: int | None) -> bool:
    """True when `pid` is a live (non-zombie) process."""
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
    stat = read_text(Path(f"/proc/{pid}/stat"))
    if stat:
        # "<pid> (<comm>) <state> ..."; comm may contain spaces/parentheses
        state = stat.rsplit(")", 1)[-1].split()[:1]
        if state == ["Z"]:
            return False
    return True


def read_pid(path: Path) -> int | None:
    text = read_text(path)
    if not text:
        return None
    try:
        return int(text.strip().split()[0])
    except (ValueError, IndexError):
        return None


def job_marker(job: Path) -> tuple[str, Path] | None:
    """(state, marker path) for a job file, or None when it is pending."""
    for suffix in MARKERS:
        marker = job.with_name(job.name + suffix)
        if marker.exists():
            return suffix[1:], marker
    return None


def parse_marker(marker: Path) -> dict:
    """Marker content `<unix> <exit|-> <run>` (fields after the first are optional)."""
    parts = (read_text(marker) or "").split()
    info: dict = {"at": None, "code": None, "run": None}
    if parts:
        try:
            info["at"] = float(parts[0])
        except ValueError:
            pass
    if len(parts) > 1 and parts[1] != "-":
        try:
            info["code"] = int(parts[1])
        except ValueError:
            pass
    if len(parts) > 2:
        info["run"] = parts[2]
    return info


def job_run_name(job: Path) -> str | None:
    text = read_text(job, limit=TAIL_BYTES) or ""
    for line in text.splitlines():
        m = re.match(r"\s*RUN=([A-Za-z0-9_.-]+)\s*$", line)
        if m:
            return m.group(1)
    return None


def queue_section(ctl: Path) -> dict:
    qdir = ctl / "queue"
    jobs = sorted(p for p in qdir.glob("*.job")) if qdir.is_dir() else []
    done, failed, pending = [], [], []
    current = None
    for job in jobs:
        mk = job_marker(job)
        if mk is None:
            pending.append(job.name)
            continue
        state, marker = mk
        if state == "done":
            done.append(job.name)
        elif state == "failed":
            failed.append(job.name)
        else:
            info = parse_marker(marker)
            current = {
                "job": job.name,
                "run": info["run"] or job_run_name(job),
                "started_at": info["at"],
            }
    pid = read_pid(ctl / "queue.pid")
    alive = pid_alive(pid)
    if not alive:
        # a stale `.running` marker without a live queue is not a running job
        if current is not None:
            pending.insert(0, current["job"])
        current = None
    return {
        "alive": alive,
        "pid": pid if alive else None,
        "current": current,
        "done": done,
        "failed": failed,
        "pending": pending,
        "exit": read_json(ctl / "queue.exit"),
    }


def pipeline_section(repo: Path, run: str | None) -> tuple[dict | None, Path | None]:
    if not run:
        return None, None
    run_dir = repo / "outputs" / "sft" / run
    if not run_dir.is_dir():
        return None, run_dir
    logs = run_dir / "logs"
    step = step_started = None
    text = read_text(logs / "current_step")
    if text:
        parts = text.split()
        if parts:
            step = parts[0]
        if len(parts) > 1:
            try:
                step_started = float(parts[1])
            except ValueError:
                pass
    timings = None
    text = read_text(logs / "timings.tsv")
    if text is not None:
        timings = {}
        for line in text.splitlines():
            name, _, secs = line.partition("\t")
            try:
                timings[name] = float(secs)
            except ValueError:
                continue
    return {"run": run, "step": step, "step_started_at": step_started, "timings": timings}, run_dir


def generate_section(run_dir: Path | None, now: float) -> tuple[dict | None, str | None, list | None]:
    """(generation progress, path of the newest step log, its last 5 lines)."""
    if run_dir is None:
        return None, None, None
    logs = run_dir / "logs"
    candidates = []
    try:
        for p in logs.glob("*.log"):
            candidates.append((p.stat().st_mtime, p))
    except OSError:
        return None, None, None
    if not candidates:
        return None, None, None
    candidates.sort(key=lambda t: t[0])
    newest = candidates[-1][1]
    tail = (read_text(newest, limit=TAIL_BYTES) or "").splitlines()[-5:]
    gen_logs = [p for _, p in candidates if p.name.startswith("generate_")]
    generate = None
    if gen_logs:
        log = gen_logs[-1]
        matches = GENERATE_RE.findall(read_text(log, limit=TAIL_BYTES) or "")
        if matches:
            done, total, rate = matches[-1]
            m = re.match(r"generate_(val|test)", log.name)
            generate = {
                "split": m.group(1) if m else None,
                "done": int(done),
                "total": int(total),
                "rate": float(rate),
            }
    return generate, newest.name, tail


def _number(value) -> float | int | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def selection_section(repo: Path, run: str | None) -> dict | None:
    """Checkpoint-selection state of `run`: the epochs that have validation metrics (candidates/<run>/
    epochs/<k>/val.metrics.json for the epochs before the last one, the top-level val.metrics.json for
    the last one) and, once <run>/selection.json exists, the selected epoch, the metric, its value and
    'truncated'.  None when the run has nothing of it; never raises (half-written files are ignored)."""
    if not run:
        return None
    try:
        cand = repo / "outputs" / "candidates" / run
        epochs = []
        edir = cand / "epochs"
        if edir.is_dir():
            for p in edir.iterdir():
                if p.name.isdigit() and isinstance(read_json(p / "val.metrics.json"), dict):
                    epochs.append(int(p.name))
        last_done = isinstance(read_json(cand / "val.metrics.json"), dict)
        doc = read_json(repo / "outputs" / "sft" / run / "selection.json")
        if not epochs and not last_done and not isinstance(doc, dict):
            return None
        out: dict = {"epochs_validated": sorted(epochs), "last_validated": last_done,
                     "selected_epoch": None, "metric": None, "value": None, "truncated": None}
        if isinstance(doc, dict):
            sel = doc.get("selected")
            epoch = sel.get("epoch") if isinstance(sel, dict) else None
            metric = doc.get("metric") if isinstance(doc.get("metric"), str) else None
            out.update(selected_epoch=epoch if isinstance(epoch, int) else None, metric=metric,
                       truncated=doc.get("truncated") if isinstance(doc.get("truncated"), bool) else None)
            for cand_row in doc.get("candidates") if isinstance(doc.get("candidates"), list) else []:
                if isinstance(cand_row, dict) and cand_row.get("epoch") == epoch and metric:
                    out["value"] = _number(cand_row.get(metric))
        return out
    except Exception:  # the status command runs every 20 s inside the supervisor
        return None


def gpu_section() -> dict | None:
    # an SSH session has a minimal PATH: nvidia-smi lives in /opt/bin or /usr/local/nvidia/bin on Colab
    env = dict(os.environ, PATH=os.environ.get("PATH", "/usr/bin:/bin") + ":/opt/bin:/usr/local/nvidia/bin")
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, stdin=subprocess.DEVNULL, check=False, env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    try:
        name, util, used, total = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
        return {"name": name, "util": int(float(util)), "mem_used_mb": int(float(used)),
                "mem_total_mb": int(float(total))}
    except ValueError:
        return None


def disk_free_gb(path: Path) -> float | None:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        st = os.statvfs(probe)
    except OSError:
        return None
    return round(st.f_bavail * st.f_frsize / 2**30, 1)


def names_in(path: Path, suffix: str, prefix: str = "") -> list[str] | None:
    if not path.is_dir():
        return None
    out = []
    for p in sorted(path.iterdir()):
        if p.name.startswith(prefix) and p.name.endswith(suffix):
            out.append(p.name[len(prefix): len(p.name) - len(suffix) if suffix else None])
    return out


def results_section(ctl: Path) -> list | None:
    """One object per results archive: run, bytes, sha256 (None while the checksum file is missing, i.e.
    the archive may still be written) and pulled (PULLED_<run> exists and, when the checksum is known,
    holds that checksum; an archive of an older queue has no checksum file and counts as pulled once a
    non-empty marker exists).  The same rule is in kernel_launcher.is_pulled: keep them equal."""
    rdir = ctl / "results"
    if not rdir.is_dir():
        return None
    out = []
    for p in sorted(rdir.iterdir()):
        if not p.name.endswith(".tar.gz"):
            continue
        run = p.name[: -len(".tar.gz")]
        try:
            size = p.stat().st_size
        except OSError:
            size = None
        sha = None
        parts = (read_text(p.with_name(p.name + ".sha256")) or "").split()
        if parts and SHA_RE.fullmatch(parts[0]):
            sha = parts[0]
        marker = read_text(ctl / f"PULLED_{run}")
        pulled = marker is not None and (marker.split()[:1] == [sha] if sha else bool(marker.split()))
        out.append({"run": run, "bytes": size, "sha256": sha, "pulled": pulled})
    return out


def collect(ctl: Path, repo: Path, now: float | None = None) -> dict:
    """The status document; sections whose source is missing are None."""
    now = time.time() if now is None else now
    doc: dict = {"now": now}
    doc["setup"] = read_json(ctl / "setup.ok")
    queue = queue_section(ctl)
    doc["queue"] = queue
    run = None
    if queue["current"]:
        run = queue["current"]["run"]
    if run is None and queue["failed"]:
        # most recent failure: useful for diagnosis after the queue stopped
        failed_jobs = sorted((ctl / "queue").glob("*.job.failed"))
        if failed_jobs:
            info = parse_marker(failed_jobs[-1])
            run = info["run"] or job_run_name(failed_jobs[-1].with_name(failed_jobs[-1].name[:-7]))
    pipeline, run_dir = pipeline_section(repo, run)
    doc["pipeline"] = pipeline
    progress = read_json(run_dir / "progress.json") if run_dir else None
    doc["progress"] = progress if isinstance(progress, dict) else None
    age = None
    if doc["progress"] is not None:
        try:
            age = round(now - float(doc["progress"]["updated_at"]), 1)
        except (KeyError, TypeError, ValueError):
            age = None
    doc["progress_age_s"] = age
    generate, log_name, tail = generate_section(run_dir, now)
    doc["selection"] = selection_section(repo, run)
    doc["generate"] = generate
    doc["log"] = log_name
    doc["tail"] = tail
    doc["gpu"] = gpu_section()
    doc["disk_free_gb"] = disk_free_gb(ctl if ctl.exists() else repo)
    doc["results"] = results_section(ctl)
    doc["pulled"] = names_in(ctl, "", prefix="PULLED_") if ctl.is_dir() else None
    doc["sentinels"] = {"STOP": (ctl / "STOP").exists(), "HOLD": (ctl / "HOLD").exists()}
    return doc


def main() -> int:
    ctl = Path(os.environ.get("GENREC_CTL", "/content/genrec_ctl"))
    repo = Path(os.environ.get("GENREC_REPO", "/content/genrec_cloud"))
    try:
        doc = collect(ctl, repo)
    except Exception as exc:  # the status command must always print valid JSON
        doc = {"now": time.time(), "error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write(json.dumps(doc) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
