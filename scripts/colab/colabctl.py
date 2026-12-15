#!/usr/bin/env python3
"""Local driver for a remote-controlled run on Google Colab through the official Colab CLI.

Standard library only (Python >= 3.11).  Never interactive: every external call has a timeout, stdin
is closed, the session is always named, results are printed as compact JSON (or one short summary).

    colabctl.py preflight                   CLI, sign-in, ssh key, bundle, balance (no allocation)
    colabctl.py usage                       balance / rate / active assignments as JSON (+ usage_log.tsv)
    colabctl.py up [--gpu A100] [--high-mem] [--retries 6] [--backoff 60]
    colabctl.py push [--bundle P]           upload the bundle and extract it on the VM
    colabctl.py setup [--env K=V ...]       capture the kernel env, run vm_setup.sh on the VM
    colabctl.py smoke                       scripts/smoke_e2e.sh on the VM
    colabctl.py enqueue JOB...              validate and upload job files
    colabctl.py start [--per-device-batch N] [--infer-batch N] [--grace S] [--unpulled-grace S]
                      [--on-fail stop|continue] [--no-autopull]
                                            (starts the background puller `autopull` unless told not to)
    colabctl.py attach [--no-autopull]      new client for a running queue; (re)starts the puller too
    colabctl.py status [--json] | logs [-n 40]
    colabctl.py pull                        fetch every new result archive (no ssh needed)
    colabctl.py autopull [--interval 30]    pull results as they appear; ends when the queue has drained
    colabctl.py wait [--max-seconds 3000] [--poll 60] [--min-sps 0] [--balance-floor 30]
                                            block until the run needs attention; one summary line
    colabctl.py pull-ckpt RUN [--with-optimizer] [--selected] | push-ckpt RUN
    colabctl.py stop-queue | hold | unhold
    colabctl.py down [--force]              release the runtime (verifies the assignment is gone)
    colabctl.py ssh [--timeout S] -- CMD... one remote command

Exit codes: 0 ok, 1 failure, 2 usage error, 3 the operator must act (not signed in, possible orphan
runtime, runtime that cannot be released).  Environment: COLAB_BIN [colab], COLAB_SESSION [genrec],
COLAB_SSH_KEY [~/.ssh/colab_genrec_ed25519], COLAB_CLI_REQUEST_TIMEOUT [600 if unset],
COLABCTL_DIR [<repo>/.colab], COLABCTL_OUTPUT_ROOT [<repo>] (where
pulled results and checkpoints are written).  The tool only ever stops the session it is told by name; releasing
anything else is the separate, explicit scripts/colab/release_assignment.py.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXPECTED_CLI = "0.8.0"
VM_REPO = "/content/genrec_cloud"
VM_ENV = "/content/genrec_env"
VM_CTL = "/content/genrec_ctl"
DEFAULT_BUNDLE = "dist/genrec_cloud_bundle.tar.gz"
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_OPERATOR = 0, 1, 2, 3

_sleep = time.sleep  # tests replace this
_now = time.time  # the poll loops' clock; tests replace this together with _sleep
DOWNLOAD_TIMEOUT_S = 900.0  # one results archive through the contents API
AUTH_POLLS = 5  # autopull ends (exit 3) after this many polls in a row that ask for a sign-in
MAX_POLL_CRASHES = 20  # autopull gives up after this many unexpected failures in a row
STALE_AFTER_S = 120.0  # a status snapshot whose own clock stands still this long is frozen
RETRY_MAX_S = 600.0  # autopull: longest wait before it retries an archive that keeps failing


class CtlError(Exception):
    """A failure with an exit code; the message goes to stderr."""

    def __init__(self, message: str, code: int = EXIT_FAIL) -> None:
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------------------------------- config
@dataclass
class Cfg:
    colab_bin: str
    session: str
    key: str
    request_timeout: str
    workdir: Path
    out_root: Path
    env: dict = field(default_factory=dict)

    @property
    def state_path(self) -> Path:
        return self.workdir / "state.json"


def load_cfg(environ=None) -> Cfg:
    environ = os.environ if environ is None else environ
    workdir = Path(environ.get("COLABCTL_DIR") or REPO / ".colab")
    key = environ.get("COLAB_SSH_KEY") or str(Path.home() / ".ssh" / "colab_genrec_ed25519")
    cfg = Cfg(
        colab_bin=environ.get("COLAB_BIN", "colab"),
        session=environ.get("COLAB_SESSION", "genrec"),
        key=key,
        request_timeout=environ.get("COLAB_CLI_REQUEST_TIMEOUT") or "600",
        workdir=workdir,
        out_root=Path(environ.get("COLABCTL_OUTPUT_ROOT") or REPO),
    )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", cfg.session):
        raise CtlError(f"COLAB_SESSION '{cfg.session}' is not a simple name", EXIT_USAGE)
    try:
        if float(cfg.request_timeout) <= 0:
            raise ValueError
    except ValueError:
        raise CtlError(f"COLAB_CLI_REQUEST_TIMEOUT '{cfg.request_timeout}' is not a positive number",
                       EXIT_USAGE) from None
    env = dict(os.environ)
    env["NO_COLOR"] = "1"
    env["COLAB_CLI_REQUEST_TIMEOUT"] = cfg.request_timeout
    cfg.env = env
    return cfg


# ---------------------------------------------------------------------------------- redaction
_REDACT = [
    (re.compile(r"(colab-runtime-proxy-token=)[^&\s\"']+"), r"\1<redacted>"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+"), r"\1<redacted>"),
    (re.compile(r"(?i)((?:access|refresh|id)_token[\"']?\s*[=:]\s*[\"']?)[^&\s\"',}]+"), r"\1<redacted>"),
    (re.compile(r"ya29\.[A-Za-z0-9._-]+"), "<redacted>"),
    (re.compile(r"\b1//[A-Za-z0-9._-]{20,}"), "<redacted>"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}"), "<redacted>"),
]


def redact(text: str) -> str:
    """Mask tokens that could appear in CLI output."""
    for pattern, repl in _REDACT:
        text = pattern.sub(repl, text)
    return text


# ------------------------------------------------------------------------------ process helper
@dataclass
class Result:
    rc: int
    out: str = ""
    err: str = ""
    timed_out: bool = False

    @property
    def text(self) -> str:
        return (self.out + ("\n" if self.out and self.err else "") + self.err).strip()

    @property
    def ok(self) -> bool:
        return self.rc == 0 and not self.timed_out


def run_proc(argv: list[str], *, timeout: float, env: dict, log_to: Path | None = None) -> Result:
    """Run argv with stdin closed in its own process group; the group is killed on timeout."""
    out_f = None
    try:
        if log_to is not None:
            log_to.parent.mkdir(parents=True, exist_ok=True)
            out_f = open(log_to, "wb")  # noqa: SIM115 - closed in finally
            os.chmod(log_to, 0o600)
        try:
            proc = subprocess.Popen(
                argv, stdin=subprocess.DEVNULL,
                stdout=out_f if out_f else subprocess.PIPE,
                stderr=subprocess.STDOUT if out_f else subprocess.PIPE,
                start_new_session=True, env=env, text=out_f is None,
                encoding=None if out_f else "utf-8", errors=None if out_f else "replace",
            )
        except FileNotFoundError:
            return Result(127, "", f"{argv[0]}: command not found")
        except OSError as exc:  # e.g. PermissionError: the binary exists but cannot be executed
            return Result(126, "", f"{argv[0]}: cannot execute ({type(exc).__name__}: {exc.strerror or exc})")
        try:
            out, err = proc.communicate(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, signal.SIGKILL)
            out, err = proc.communicate()
            timed_out = True
        return Result(124 if timed_out else proc.returncode, out or "", err or "", timed_out)
    finally:
        if out_f:
            out_f.close()


def redact_file(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.write_text(redact(path.read_text(errors="replace")))


def colab(cfg: Cfg, args: list[str], *, timeout: float, log_to: Path | None = None) -> Result:
    res = run_proc([cfg.colab_bin, *args], timeout=timeout, env=cfg.env, log_to=log_to)
    if log_to is not None:
        redact_file(log_to)
    return res


_EXEC_RC = "__COLABCTL_RC__="
_EXEC_WRAPPER = '''import subprocess, sys
p = subprocess.run(["bash", "-c", {cmd!r}], cwd="/content", stdin=subprocess.DEVNULL,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
sys.stdout.write(p.stdout.decode("utf-8", "replace"))
print({marker!r} + str(p.returncode), flush=True)
'''


def ssh(cfg: Cfg, command: str, *, timeout: float = 120, log_to: Path | None = None) -> Result:
    """One remote command on the session (`colab ssh -s NAME -i KEY -- CMD`).

    With COLABCTL_REMOTE=exec the command runs through the kernel instead (`colab exec`, a Python
    wrapper around `bash -c`): for accounts or runtimes whose SSH endpoint answers HTTP 403. The
    command's exit status travels back on a marker line, which is removed from the output.
    """
    if os.environ.get("COLABCTL_REMOTE") != "exec":
        return colab(cfg, ["ssh", "-s", cfg.session, "-i", cfg.key, "--", command],
                     timeout=timeout, log_to=log_to)
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="remote_", suffix=".py", dir=cfg.workdir)
    with os.fdopen(fd, "w") as fh:
        fh.write(_EXEC_WRAPPER.format(cmd=command, marker=_EXEC_RC))
    try:
        res = colab(cfg, ["exec", "-s", cfg.session, "--timeout", str(int(max(timeout - 30, 30))),
                          "-f", name], timeout=timeout, log_to=log_to)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(name)
    text = log_to.read_text(errors="replace") if log_to is not None else res.out
    m = re.search(re.escape(_EXEC_RC) + r"(-?\d+)\s*$", text)
    if res.timed_out or m is None:
        return Result(res.rc if res.rc else 1, res.out, res.err, res.timed_out)
    out = res.out[: res.out.rfind(_EXEC_RC)] if log_to is None else res.out
    return Result(int(m.group(1)), out, res.err, False)


def is_lost(res: Result) -> bool:
    """True when the CLI says the session or its runtime is gone."""
    return (not res.ok) and bool(re.search(
        r"session '[^']*' not found|HTTP 404|No active sessions|\[colab\] Session '.*' not found",
        res.text, re.IGNORECASE))


def is_ssh_busy(res: Result) -> bool:
    """True when the runtime refused another ssh connection (one per runtime on some plans)."""
    return (not res.ok) and bool(re.search(r"HTTP 429|Already-active SSH session|SSH session limit",
                                           res.text, re.IGNORECASE))


def needs_auth(res: Result) -> bool:
    return bool(re.search(r"To authorize colab-cli|authorization code|EOF when reading a line",
                          res.text))


def _count(value) -> int:
    """len() of a list, 0 for anything else (a malformed status document must not crash a reader)."""
    return len(value) if isinstance(value, list) else 0


def _dict(value) -> dict:
    """`value` when it is a JSON object, else {} (documents come from the VM and may be odd)."""
    return value if isinstance(value, dict) else {}


def emit(obj) -> None:
    print(json.dumps(obj, separators=(",", ":")), flush=True)


def note(msg: str) -> None:
    print(f"colabctl: {msg}", file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------------- state
def load_state(cfg: Cfg) -> dict:
    try:
        data = json.loads(cfg.state_path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_state(cfg: Cfg, state: dict) -> None:
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    tmp = cfg.state_path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(state, fh, indent=2)
    os.replace(tmp, cfg.state_path)


def pid_alive(pid) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        if stat.rsplit(")", 1)[-1].split()[:1] == ["Z"]:
            return False
    except OSError:
        pass
    return True


def proc_start_ticks(pid) -> int | None:
    """Start time of a process in clock ticks since boot (field 22 of /proc/<pid>/stat), or None."""
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def autopull_alive(state: dict) -> bool:
    """The autopull process recorded in the state is running.

    A bare kill(pid, 0) is not enough: after a reboot the recorded pid can belong to any other process,
    and believing it would switch the puller off silently.  The command line must be an `autopull` of
    this tool and, when the state recorded the start time of the process, that must match too.
    """
    pid = state.get("autopull_pid")
    if not pid_alive(pid):
        return False
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    if b"colabctl" not in cmdline or b"autopull" not in cmdline:
        return False
    started = state.get("autopull_start")
    return started is None or proc_start_ticks(pid) == started


# ------------------------------------------------------------------------------ CLI parsers
USAGE_PATTERNS = {
    "balance": re.compile(r"Current balance:\s*(-?[0-9.]+)\s*compute units"),
    "rate_per_hour": re.compile(r"Usage rate:\s*(-?[0-9.]+)\s*/\s*hr"),
    "assignments": re.compile(r"Active assignments:\s*([0-9]+)"),
}


def parse_usage(text: str) -> dict | None:
    """{balance, rate_per_hour, assignments} from `colab usage`, or None when a line is missing."""
    out: dict = {}
    for key, pattern in USAGE_PATTERNS.items():
        m = pattern.search(text)
        if not m:
            return None
        out[key] = int(m.group(1)) if key == "assignments" else float(m.group(1))
    return out


RUN_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
SHA_RE = re.compile(r"[0-9a-f]{64}")
SESSION_RE = re.compile(r"^\[(?P<name>[^\]]*)\]\s+(?P<endpoint>\S+)(?P<rest>.*)$")


def parse_sessions(text: str) -> list[dict]:
    """Assignments listed by `colab sessions`; name '?' marks an assignment without local state."""
    sessions = []
    for line in text.splitlines():
        m = SESSION_RE.match(line.strip())
        if not m or "| Hardware:" not in line:  # "[colab] Pruned ..." chatter is not a session
            continue
        info = {"name": m["name"], "endpoint": m["endpoint"], "line": line.strip()}
        for part in m["rest"].split("|"):
            key, _, value = part.partition(":")
            if value and key.strip() in ("Hardware", "Shape", "Variant", "Status"):
                info[key.strip().lower()] = value.strip()
        sessions.append(info)
    return sessions


def list_sessions(cfg: Cfg) -> tuple[Result, list[dict]]:
    res = colab(cfg, ["sessions"], timeout=120)
    if needs_auth(res):
        raise CtlError(AUTH_HELP, EXIT_OPERATOR)
    return res, parse_sessions(res.text) if res.ok else []


AUTH_HELP = ("not signed in to Colab: run `colab sessions` once in an interactive terminal, open the "
             "printed URL, sign in and paste the code; then repeat this command")
RELEASE_HELP = (f"release it with: \"$(uv tool dir)/google-colab-cli/bin/python\" "
                f"{REPO / 'scripts/colab/release_assignment.py'} release <endpoint>")


def get_usage(cfg: Cfg, log: bool = True) -> dict:
    res = colab(cfg, ["usage"], timeout=60)
    if needs_auth(res):
        raise CtlError(AUTH_HELP, EXIT_OPERATOR)
    info = parse_usage(res.text) if res.ok else None
    if info is None:
        raise CtlError(f"`colab usage` failed or has an unexpected format (rc {res.rc}): "
                       f"{redact(res.text)[:300]}")
    if log:
        cfg.workdir.mkdir(parents=True, exist_ok=True)
        path = cfg.workdir / "usage_log.tsv"
        new = not path.exists()
        with open(path, "a") as fh:
            if new:
                fh.write("time\tbalance\trate_per_hour\tassignments\n")
            fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{info['balance']}\t"
                     f"{info['rate_per_hour']}\t{info['assignments']}\n")
    return info


def session_gone(cfg: Cfg) -> bool:
    """True when `colab sessions` (an account-level call, no runtime endpoint involved) proves that the
    session no longer exists.

    The text a failed `colab download` prints for a dead runtime depends on how far the CLI has got
    with pruning its local record (it can be "Session ... not found", a 404 or a plain HTTP error), so
    pollers ask the server's list after repeated failures.  An unreadable answer proves nothing.
    """
    try:
        res, sessions = list_sessions(cfg)
    except CtlError:
        return False
    if not res.ok:
        return False
    if any(s["name"] == cfg.session for s in sessions):
        return False
    return bool(sessions) or bool(re.search(r"no active sessions", res.text, re.IGNORECASE))


def require_session(cfg: Cfg) -> None:
    """A proxy-mode ssh with -s NAME would CREATE a missing session: confirm it exists first."""
    _, sessions = list_sessions(cfg)
    if not any(s["name"] == cfg.session for s in sessions):
        raise CtlError(f"session '{cfg.session}' is not listed by `colab sessions` (lost or released)")


# ---------------------------------------------------------------------------------- job files
VALUE_RE = re.compile(r"^[A-Za-z0-9_./=+:,@ -]*$")
JOB_KEYS = ("RUN", "CONFIG", "OVERRIDES", "EFFECTIVE_BATCH", "EVAL_SPLITS", "REUSE_STAGES_FROM",
            "KEEP", "INFER_MAX_SAMPLES", "DIAG_SAMPLES", "NUM_BEAMS", "SELECT_CHECKPOINT", "SELECT_METRIC")
METRIC_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*(@[1-9][0-9]{0,3})?", re.ASCII)  # like vm_queue.sh
FORBIDDEN_OVERRIDES = ("train.per_device_batch_size=", "train.grad_accum_steps=", "output_dir=")


class JobError(ValueError):
    pass


OVERRIDE_RE = re.compile(r"[+]{0,2}[A-Za-z_][A-Za-z0-9_.-]*=[A-Za-z0-9_./+:,@-]*", re.ASCII)
_INT_RE = re.compile(r"[1-9][0-9]{0,8}", re.ASCII)  # <= 9 digits, like vm_queue.sh (bash arithmetic wraps)


def _safe_rel(value: str) -> bool:
    return (not value.startswith("/") and ".." not in value
            and bool(re.fullmatch(r"[A-Za-z0-9_.][A-Za-z0-9_./+-]*", value, re.ASCII)))


def parse_kv_text(text: str, allowed: tuple[str, ...], where: str = "job") -> dict[str, str]:
    """The whitelist reader shared in spirit with vm_queue.sh (no source/eval)."""
    out: dict[str, str] = {}
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    for n, line in enumerate(lines, 1):
        if "\r" in line:
            raise JobError(f"{where}:{n}: carriage return")
        if re.fullmatch(r"[ \t\v\f]*(#.*)?", line):
            continue
        m = re.fullmatch(r"([A-Z][A-Z0-9_]*)=(.*)", line)
        if not m:
            raise JobError(f"{where}:{n}: expected KEY=VALUE")
        key, value = m.group(1), m.group(2)
        if key not in allowed:
            raise JobError(f"{where}:{n}: unknown key {key}")
        if not VALUE_RE.match(value):
            raise JobError(f"{where}:{n}: value of {key} has characters outside [A-Za-z0-9_./=+:,@ -]")
        if key in out:
            raise JobError(f"{where}:{n}: duplicate key {key}")
        out[key] = value.strip(" ")
    return out


def parse_job(path: Path, repo: Path | None = None) -> dict[str, str]:
    """Parse and validate a job file with the same rules as vm_queue.sh; returns the key/value dict."""
    path = Path(path)
    repo = Path(repo) if repo else REPO
    if not re.fullmatch(r"[0-9A-Za-z][A-Za-z0-9_.+-]*\.job", path.name):
        raise JobError(f"{path.name}: job file names must look like 10_name.job")
    try:
        text = path.read_bytes().decode("utf-8")  # bytes: universal newlines would hide a CR
    except UnicodeDecodeError:
        raise JobError(f"{path.name}: not valid UTF-8") from None
    job = parse_kv_text(text, JOB_KEYS, path.name)
    run, config = job.get("RUN", ""), job.get("CONFIG", "")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", run):
        raise JobError(f"{path.name}: RUN '{run}' is missing or not a simple name")
    if not config or not _safe_rel(config) or not (repo / config).is_file():
        raise JobError(f"{path.name}: CONFIG '{config}' is missing, unsafe or not a file in the repository")
    eff = job.get("EFFECTIVE_BATCH", "256")
    if not _INT_RE.fullmatch(eff):
        raise JobError(f"{path.name}: EFFECTIVE_BATCH '{eff}' is not a positive integer")
    for s in job.get("EVAL_SPLITS", "val test").split():
        if s not in ("val", "test"):
            raise JobError(f"{path.name}: EVAL_SPLITS may only contain val and test, got '{s}'")
    keep = job.get("KEEP", "").split()
    for k in keep:
        if k not in ("last", "stages", "selected"):
            raise JobError(f"{path.name}: KEEP may only contain last, stages and selected, got '{k}'")
    select, metric = job.get("SELECT_CHECKPOINT", ""), job.get("SELECT_METRIC", "")
    if select not in ("", "none", "epochs"):
        raise JobError(f"{path.name}: SELECT_CHECKPOINT may only be none or epochs, got '{select}'")
    if metric and not METRIC_RE.fullmatch(metric):
        raise JobError(f"{path.name}: SELECT_METRIC '{metric}' is not a metric name such as HR@10")
    if select == "epochs" and "val" not in job.get("EVAL_SPLITS", "val test").split():
        raise JobError(f"{path.name}: SELECT_CHECKPOINT=epochs needs val in EVAL_SPLITS")
    if metric and select != "epochs":
        raise JobError(f"{path.name}: SELECT_METRIC needs SELECT_CHECKPOINT=epochs")
    if "selected" in keep and select != "epochs":
        raise JobError(f"{path.name}: KEEP=selected needs SELECT_CHECKPOINT=epochs (nothing would be there)")
    reuse = job.get("REUSE_STAGES_FROM", "")
    if reuse and not _safe_rel(reuse):
        raise JobError(f"{path.name}: REUSE_STAGES_FROM '{reuse}' is unsafe")
    for k in ("INFER_MAX_SAMPLES", "DIAG_SAMPLES", "NUM_BEAMS"):
        if k in job and job[k] != "" and not _INT_RE.fullmatch(job[k]):
            raise JobError(f"{path.name}: {k} '{job[k]}' is not a positive integer")
    for tok in job.get("OVERRIDES", "").split(" "):
        if not tok:
            continue
        if not OVERRIDE_RE.fullmatch(tok):
            raise JobError(f"{path.name}: OVERRIDES token '{tok}' is not KEY=VALUE")
        if tok.lstrip("+").startswith(FORBIDDEN_OVERRIDES):  # the pipeline strips leading '+' from keys
            raise JobError(f"{path.name}: OVERRIDES must not set '{tok.lstrip('+').split('=')[0]}' "
                           "(the session decides the micro-batch, the queue the output directory)")
    return job


def accumulation(job: dict[str, str], per_device: int) -> int:
    """Gradient-accumulation steps the queue derives for this job."""
    eff = int(job.get("EFFECTIVE_BATCH", "256"))
    if eff % per_device:
        raise JobError(f"EFFECTIVE_BATCH {eff} is not divisible by PER_DEVICE_BATCH {per_device}")
    return eff // per_device


# ----------------------------------------------------------------------------- sub-commands
def cmd_preflight(cfg: Cfg, a) -> int:
    checks: dict = {}
    warnings: list[str] = []
    ok = True
    res = colab(cfg, ["version"], timeout=30)
    m = re.search(r"Version:\s*(\S+)", res.text)
    version = m.group(1) if m else None
    checks["cli"] = {"ok": res.ok and version is not None, "version": version}
    if not checks["cli"]["ok"]:
        ok = False
    elif version != EXPECTED_CLI:
        warnings.append(f"colab CLI {version}, this tool was written for {EXPECTED_CLI}")
    code = EXIT_OK
    if checks["cli"]["ok"]:
        res = colab(cfg, ["sessions"], timeout=120)
        if needs_auth(res):
            checks["auth"] = {"ok": False, "help": AUTH_HELP}
            ok, code = False, EXIT_OPERATOR
        elif not res.ok:
            checks["auth"] = {"ok": False, "error": redact(res.text)[:300]}
            ok = False
        else:
            sessions = parse_sessions(res.text)
            checks["auth"] = {"ok": True, "sessions": len(sessions)}
            if any(s["name"] == "?" for s in sessions):
                warnings.append("an assignment without local state ([?]) exists; see `colab sessions`")
    key = Path(cfg.key).expanduser()
    checks["ssh_key"] = {"ok": key.is_file() and key.with_name(key.name + ".pub").is_file(),
                         "path": str(key)}
    ok = ok and checks["ssh_key"]["ok"]
    bundle = REPO / DEFAULT_BUNDLE
    sha_file = bundle.with_name(bundle.name + ".sha256")
    checks["bundle"] = {"ok": False, "path": str(bundle)}
    if bundle.is_file() and sha_file.is_file():
        expected = sha_file.read_text().split()[0]
        checks["bundle"]["ok"] = _sha256(bundle) == expected
        checks["bundle"]["mb"] = round(bundle.stat().st_size / 2**20, 1)
    ok = ok and checks["bundle"]["ok"]
    if checks.get("auth", {}).get("ok"):
        try:
            checks["usage"] = {"ok": True, **get_usage(cfg)}
        except CtlError as exc:
            checks["usage"] = {"ok": False, "error": str(exc)}
            ok = False
    emit({"ok": ok, "checks": checks, "warnings": warnings})
    if ok:
        return EXIT_OK
    return code or EXIT_FAIL


def cmd_usage(cfg: Cfg, a) -> int:
    emit(get_usage(cfg))
    return EXIT_OK


def _orphan_report(cfg: Cfg, sessions: list[dict], baseline: set[str]) -> str:
    lines = [s["line"] for s in sessions if s["name"] == "?" and s["endpoint"] not in baseline]
    return ("possible orphan runtime(s) after a failed allocation:\n  " + "\n  ".join(lines)
            + f"\nthey may still burn compute units; if they are not yours to keep, {RELEASE_HELP}")


PROBE = (
    'export PATH="$PATH:/usr/local/nvidia/bin:/opt/bin"; '
    'echo "gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -1)"; '
    'echo "python=$(python3 --version 2>&1)"; '
    'echo "torch=$(python3 -c \'import torch; print(torch.__version__, torch.version.cuda)\' 2>/dev/null)"; '
    'echo "disk_free=$(df -h /content | tail -1 | awk \'{print $4}\')"; '
    'echo "cores=$(nproc)"; '
    'echo "ram_gb=$(free -g | awk \'/^Mem:/ {print $2}\')"; '
    'echo "uv=$(command -v uv >/dev/null 2>&1 && echo yes || echo no)"; '
    'echo "rsync=$(command -v rsync >/dev/null 2>&1 && echo yes || echo no)"'
)


def parse_probe(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep and re.fullmatch(r"[a-z_]+", key):
            out[key] = value.strip()
    return out


def run_probe(cfg: Cfg, attempts: int = 3) -> tuple[dict | None, str]:
    last = ""
    for i in range(attempts):
        res = ssh(cfg, PROBE, timeout=120)
        if res.ok:
            return parse_probe(res.out), ""
        last = redact(res.text)[:300]
        if is_lost(res):
            break
        if i + 1 < attempts:
            _sleep(10)
    return None, last


def cmd_up(cfg: Cfg, a) -> int:
    state = load_state(cfg)
    res, base = list_sessions(cfg)
    if not res.ok:
        raise CtlError(f"`colab sessions` failed (rc {res.rc}): {redact(res.text)[:300]}")
    if state.get("session"):
        if any(s["name"] == state["session"] or s["endpoint"] == state.get("endpoint") for s in base):
            raise CtlError(f"state.json records session '{state['session']}' and it is still listed on "
                           "the server: run `colabctl down` first")
        note(f"state.json recorded session '{state['session']}' ({state.get('endpoint')}), which the "
             "server no longer lists (released by the idle watchdog, or lost): forgetting it")
        cfg.state_path.unlink(missing_ok=True)
    if any(s["name"] == cfg.session for s in base):
        raise CtlError(f"a session named '{cfg.session}' is already listed on the server: use "
                       "`colabctl down` to release it, or pick another COLAB_SESSION")
    baseline = {s["endpoint"] for s in base if s["name"] == "?"}
    if baseline and not a.allow_unnamed:
        lines = [s["line"] for s in base if s["name"] == "?"]
        raise CtlError("assignment(s) without local state ([?]) already exist: an orphan of an earlier "
                       "failed `up` would keep burning units, and a second runtime must not be created "
                       "on top of it.\n  " + "\n  ".join(lines)
                       + f"\nif they are not yours to keep, {RELEASE_HELP}\nif they are (for example your own "
                       "notebook), repeat with --allow-unnamed", EXIT_OPERATOR)
    args = ["new", "-s", cfg.session, "--gpu", a.gpu] + (["--high-mem"] if a.high_mem else [])
    new_timeout = float(cfg.request_timeout) + 180
    last_error = ""
    created = None
    for attempt in range(1, a.retries + 1):
        res = colab(cfg, args, timeout=new_timeout)
        text = redact(res.text)
        if needs_auth(res):
            raise CtlError(AUTH_HELP, EXIT_OPERATOR)
        if res.ok and "READY" in text:
            break
        last_error = text[-400:] if text else f"rc {res.rc}{' (timeout)' if res.timed_out else ''}"
        note(f"attempt {attempt}/{a.retries} failed: {last_error[-200:]}")
        if "Backend rejected accelerator" in text:
            raise CtlError(f"the account cannot use {a.gpu}: {last_error}")
        # every failed attempt: look for an assignment that was created anyway
        res2, now_sessions = list_sessions(cfg)
        if not res2.ok:
            raise CtlError("allocation failed and `colab sessions` is unavailable, so a leaked "
                           "runtime cannot be ruled out; check `colab sessions` / "
                           "https://colab.research.google.com/ manage sessions before retrying",
                           EXIT_OPERATOR)
        mine = [s for s in now_sessions if s["name"] == cfg.session]
        new_orphans = [s for s in now_sessions if s["name"] == "?" and s["endpoint"] not in baseline]
        if mine:
            created = mine[0]
            note("`colab new` reported a failure but the session is listed: continuing with it")
            break
        if new_orphans:
            raise CtlError(_orphan_report(cfg, now_sessions, baseline), EXIT_OPERATOR)
        if attempt < a.retries:
            _sleep(a.backoff * attempt)
    else:
        raise CtlError(f"no {a.gpu} runtime after {a.retries} attempts: {last_error}")
    if created is None:
        res2, now_sessions = list_sessions(cfg)
        mine = [s for s in now_sessions if s["name"] == cfg.session]
        if not mine:
            raise CtlError("`colab new` succeeded but the session is not listed; "
                           + _orphan_report(cfg, now_sessions, baseline), EXIT_OPERATOR)
        created = mine[0]
    save_state(cfg, {"session": cfg.session, "accelerator": a.gpu.upper(), "high_mem": a.high_mem,
                     "endpoint": created["endpoint"], "created_at": int(time.time()),
                     "launcher_pid": None})
    usage = None
    with contextlib.suppress(CtlError):
        usage = get_usage(cfg)
    probe, error = run_probe(cfg)
    emit({"up": True, "session": cfg.session, "endpoint": created["endpoint"],
          "hardware": created.get("hardware"), "shape": created.get("shape"),
          "unnamed_assignments": sorted(baseline), "probe": probe, "usage": usage})
    if probe is None:
        raise CtlError(f"the runtime is up but ssh failed ({error}); it IS consuming units: fix ssh "
                       "or run `colabctl down`")
    return EXIT_OK


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def upload(cfg: Cfg, local: Path, remote: str, timeout: float = 900) -> None:
    res = colab(cfg, ["upload", "-s", cfg.session, str(local), remote], timeout=timeout)
    if not res.ok or re.search(r"(?i)\berror\b", res.text):
        raise CtlError(f"upload of {local.name} failed (rc {res.rc}): {redact(res.text)[:300]}")


def cmd_push(cfg: Cfg, a) -> int:
    bundle = Path(a.bundle) if a.bundle else REPO / DEFAULT_BUNDLE
    sha_file = bundle.with_name(bundle.name + ".sha256")
    if not bundle.is_file() or not sha_file.is_file():
        raise CtlError(f"{bundle} or its .sha256 is missing (run scripts/cloud/pack_bundle.sh)")
    expected = sha_file.read_text().split()[0]
    if _sha256(bundle) != expected:
        raise CtlError(f"{bundle} does not match {sha_file.name}")
    mb = bundle.stat().st_size / 2**20
    if mb > 200:
        raise CtlError(f"bundle is {mb:.0f} MB: colab upload sends one JSON body, use a smaller bundle")
    upload(cfg, bundle, f"/content/{bundle.name}")
    upload(cfg, sha_file, f"/content/{sha_file.name}")
    # overwriting scripts that a running queue (bash reads its script lazily) or pipeline uses corrupts the job
    guard = (f'if [ -f {VM_CTL}/queue.pid ] && kill -0 "$(cat {VM_CTL}/queue.pid)" 2>/dev/null; '
             "then echo QUEUE_RUNNING; exit 3; fi; ")
    cmd = (f"set -e; cd /content; {guard}sha256sum -c {shlex.quote(sha_file.name)} >/dev/null; "
           f"rm -rf /content/_extract; mkdir -p /content/_extract {VM_REPO} {VM_CTL}/queue {VM_CTL}/results; "
           f"tar xzf {shlex.quote(bundle.name)} -C /content/_extract; "
           f"cp -a /content/_extract/genrec_cloud/. {VM_REPO}/; rm -rf /content/_extract; "
           f"test -f {VM_REPO}/requirements.lock && echo PUSH_OK")
    res = ssh(cfg, cmd, timeout=600)
    if "QUEUE_RUNNING" in res.out:
        raise CtlError("the job queue is running on the VM: `stop-queue` (or wait for it to finish) "
                       "before pushing a new bundle over the code in use")
    if not res.ok or "PUSH_OK" not in res.out:
        raise CtlError(f"extracting the bundle failed (rc {res.rc}): {redact(res.text)[:300]}")
    emit({"push": True, "bundle": bundle.name, "mb": round(mb, 1), "sha256": expected})
    return EXIT_OK


def _tail(path: Path, n: int = 20) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


SETUP_ENV_KEYS = ("BASE_MODEL", "SKIP_MODEL", "TORCH_SPEC", "TORCH_INDEX_URL", "HF_TOKEN")


def cmd_setup(cfg: Cfg, a) -> int:
    assigns = []
    for item in a.env or []:
        key, sep, value = item.partition("=")
        if not sep or key not in SETUP_ENV_KEYS:
            raise CtlError(f"--env takes KEY=VALUE with KEY in {', '.join(SETUP_ENV_KEYS)}", EXIT_USAGE)
        assigns.append(f"{key}={shlex.quote(value)}")
    res = colab(cfg, ["exec", "-s", cfg.session, "--timeout", "120", "-f",
                      str(REPO / "scripts/colab/capture_env.py")], timeout=300)
    if not res.ok:
        raise CtlError(f"capturing the kernel environment failed (rc {res.rc}): {redact(res.text)[:300]}")
    log = cfg.workdir / f"setup_{int(time.time())}.log"
    cmd = f"{' '.join(assigns)} bash {VM_REPO}/scripts/colab/vm_setup.sh".strip()
    res = ssh(cfg, cmd, timeout=a.timeout, log_to=log)
    marker = ssh(cfg, f"cat {VM_CTL}/setup.ok", timeout=60)
    if not res.ok or not marker.ok:
        print(_tail(log), file=sys.stderr)
        raise CtlError(f"vm_setup.sh failed (rc {res.rc}{', timeout' if res.timed_out else ''}); "
                       f"full log: {log}")
    try:
        info = json.loads(marker.out)
    except ValueError:
        raise CtlError("setup.ok is not valid JSON") from None
    emit({"setup": True, "info": info, "log": str(log)})
    return EXIT_OK


def cmd_smoke(cfg: Cfg, a) -> int:
    log = cfg.workdir / f"smoke_{int(time.time())}.log"
    cmd = f"cd {VM_REPO} && PYTHON={VM_ENV}/bin/python bash scripts/smoke_e2e.sh"
    res = ssh(cfg, cmd, timeout=a.timeout, log_to=log)
    emit({"smoke": res.ok, "rc": res.rc, "timed_out": res.timed_out, "log": str(log),
          "tail": _tail(log, 8)})
    return EXIT_OK if res.ok else EXIT_FAIL


def queue_listing(cfg: Cfg) -> dict[str, str] | None:
    """job file name -> state (pending|running|done|failed) on the VM, None when ssh is unavailable."""
    res = ssh(cfg, f"ls -1 {VM_CTL}/queue 2>/dev/null; true", timeout=60)
    if not res.ok:
        return None
    names = [n.strip() for n in res.out.splitlines() if n.strip()]
    out: dict[str, str] = {}
    for n in names:
        if n.endswith(".job"):
            out[n] = "pending"
    for n in names:
        for suffix in (".running", ".done", ".failed"):
            if n.endswith(".job" + suffix):
                out[n[: -len(suffix)]] = suffix[1:]
    return out


def cmd_enqueue(cfg: Cfg, a) -> int:
    jobs = []
    for raw in a.jobs:
        path = Path(raw)
        try:
            jobs.append((path, parse_job(path)))
        except (JobError, OSError) as exc:
            raise CtlError(str(exc)) from None
    existing = queue_listing(cfg)
    if existing is None:
        note("could not list the VM queue over ssh; uploading without the duplicate check")
        existing = {}
    for path, _job in jobs:
        state = existing.get(path.name, "pending")
        if state != "pending":
            raise CtlError(f"{path.name} already has the marker '{state}' on the VM: rename the job or "
                           f"delete {VM_CTL}/queue/{path.name}.{state} over ssh")
    sent = []
    for path, job in jobs:
        upload(cfg, path, f"{VM_CTL}/queue/{path.name}", timeout=120)
        sent.append({"job": path.name, "run": job["RUN"]})
    emit({"enqueued": sent})
    return EXIT_OK


def status_snapshot(cfg: Cfg) -> dict | None:
    """The status document the kernel supervisor writes every poll, read without ssh.

    `colab download` goes through the Jupyter contents API, which keeps working while the single
    ssh connection of the runtime is busy (checkpoint rsync).  Adds `via` and `snapshot_age_s`.
    """
    return _status_snapshot(cfg)[0]


def _status_snapshot(cfg: Cfg) -> tuple[dict | None, Result]:
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    # one file per process: `autopull`, `wait` and a manual `pull` poll side by side and must not
    # delete or overwrite each other's download
    local = cfg.workdir / f"status_snapshot.{os.getpid()}.json"
    local.unlink(missing_ok=True)
    try:
        res = colab(cfg, ["download", "-s", cfg.session, f"{VM_CTL}/status.json", str(local)], timeout=120)
        if not res.ok or not local.is_file():
            return None, res
        try:
            doc = json.loads(local.read_text())
        except (OSError, ValueError):
            return None, res
    finally:
        local.unlink(missing_ok=True)
    if not isinstance(doc, dict):
        return None, res
    made = doc.get("now")
    doc["via"] = "snapshot"
    doc["snapshot_age_s"] = round(time.time() - made, 1) if isinstance(made, (int, float)) else None
    return doc, res


def vm_status(cfg: Cfg) -> tuple[dict | None, Result]:
    """Live status over ssh; the supervisor's snapshot when ssh is unavailable but the VM is not lost.

    COLABCTL_STATUS_VIA=snapshot skips ssh altogether: a background poller then never competes with
    the operator's ssh commands or a checkpoint rsync for the runtime's single ssh connection.
    """
    if os.environ.get("COLABCTL_STATUS_VIA") == "snapshot":
        return _status_snapshot(cfg)
    res = ssh(cfg, f"GENREC_CTL={VM_CTL} GENREC_REPO={VM_REPO} python3 {VM_REPO}/scripts/colab/vm_status.py",
              timeout=90)
    if res.ok:
        with contextlib.suppress(ValueError, IndexError):
            doc = json.loads(res.out.strip().splitlines()[-1])
            if isinstance(doc, dict):
                return doc, res
    if not is_lost(res):
        doc = status_snapshot(cfg)
        if doc is not None:
            return doc, res
    return None, res


def _cmdline(pid: int) -> bytes:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return b""


def _popen_detached(args: list[str], out, env: dict) -> subprocess.Popen:
    try:
        return subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                start_new_session=True, env=env)
    except OSError as exc:
        what = "command not found" if isinstance(exc, FileNotFoundError) else \
            f"cannot execute ({type(exc).__name__}: {exc.strerror or exc})"
        raise CtlError(f"{args[0]}: {what}") from exc


def spawn_exec(cfg: Cfg, code_file: Path, envs: list[str], tag: str) -> int:
    """Start `colab exec --timeout 0` detached (own session); returns its pid."""
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    log = cfg.workdir / f"exec_{tag}_{int(time.time())}.log"
    args = [cfg.colab_bin, "exec", "-s", cfg.session, "--timeout", "0"]
    for e in envs:
        args += ["--env", e]
    args += ["-f", str(code_file)]
    out = open(log, "ab")  # noqa: SIM115 - handed to the child
    try:
        os.chmod(log, 0o600)
        proc = _popen_detached(args, out, cfg.env)
    finally:
        out.close()
    return proc.pid


def spawn_autopull(cfg: Cfg) -> int:
    """Start `colabctl.py autopull` detached (own session, log .colab/autopull_<ts>.log); returns its pid.

    The child never uses ssh (COLABCTL_STATUS_VIA=snapshot): it must not compete with the operator's
    commands or a checkpoint rsync for the runtime's single ssh connection.
    """
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    log = cfg.workdir / f"autopull_{int(time.time())}.log"
    env = dict(cfg.env)
    env.update(COLABCTL_DIR=str(cfg.workdir), COLABCTL_OUTPUT_ROOT=str(cfg.out_root),
               COLAB_SESSION=cfg.session, COLAB_BIN=cfg.colab_bin, COLAB_SSH_KEY=cfg.key,
               COLABCTL_STATUS_VIA="snapshot")
    out = open(log, "ab")  # noqa: SIM115 - handed to the child
    try:
        os.chmod(log, 0o600)
        proc = _popen_detached([sys.executable, str(Path(__file__).resolve()), "autopull"], out, env)
    finally:
        out.close()
    # right after the exec /proc/<pid>/cmdline can still be empty: autopull_alive() would say "not running"
    deadline = time.time() + 5
    while time.time() < deadline and not _cmdline(proc.pid):
        time.sleep(0.01)
    return proc.pid


def ensure_autopull(cfg: Cfg) -> tuple[int, bool]:
    """(pid of the running autopull, whether it was started now); records pid and start time in the state."""
    state = load_state(cfg)
    if autopull_alive(state):
        return state["autopull_pid"], False
    pid = spawn_autopull(cfg)
    state["autopull_pid"] = pid
    state["autopull_start"] = proc_start_ticks(pid)
    save_state(cfg, state)
    return pid, True


def stop_autopull(state: dict) -> bool:
    """Terminate the autopull process recorded in the state; True only when a signal was delivered."""
    if not autopull_alive(state):  # a recycled pid is not ours
        return False
    pid = state["autopull_pid"]
    try:
        if os.getpgid(pid) == pid:  # started with start_new_session: it leads its own group
            os.killpg(pid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except OSError:
        return False
    return True


def cmd_start(cfg: Cfg, a) -> int:
    for flag, value in (("--per-device-batch", a.per_device_batch), ("--infer-batch", a.infer_batch)):
        if not 1 <= value <= 10**6:
            raise CtlError(f"{flag} must be a positive integer, got {value}", EXIT_USAGE)
    if a.grace < 0 or a.unpulled_grace < 0:
        raise CtlError(f"--grace and --unpulled-grace must not be negative, got {a.grace} / "
                       f"{a.unpulled_grace}", EXIT_USAGE)
    state = load_state(cfg)
    if pid_alive(state.get("launcher_pid")):
        raise CtlError(f"a launcher client (pid {state['launcher_pid']}) is already running: use "
                       "`status`; `stop-queue` to stop it")
    ok = ssh(cfg, f"test -f {VM_CTL}/setup.ok && echo SETUP_OK", timeout=60)
    if is_lost(ok):
        raise CtlError("the runtime is gone (session not found)")
    if "SETUP_OK" not in ok.out:
        raise CtlError("setup.ok is missing on the VM: run `colabctl setup` first")
    before, _ = vm_status(cfg)
    if before is None:
        raise CtlError("cannot read the VM status over ssh")
    queue = before.get("queue") or {}
    if queue.get("alive"):
        raise CtlError("the queue is already running on the VM; use `attach` if no client is connected")
    if not queue.get("pending") and not queue.get("current"):
        raise CtlError("no pending jobs: `enqueue` first (an idle runtime is released after the grace "
                       "period and would only burn units)")
    base_exit = ((queue.get("exit") or {}).get("at")) or 0
    session_env = cfg.workdir / "session.env"
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    session_env.write_text(f"PER_DEVICE_BATCH={a.per_device_batch}\nINFER_BATCH={a.infer_batch}\n"
                           f"ON_FAIL={a.on_fail}\n")
    upload(cfg, session_env, f"{VM_CTL}/session.env", timeout=120)
    rm = ssh(cfg, f"rm -f {VM_CTL}/STOP", timeout=60)
    if not rm.ok:
        raise CtlError(f"could not clear the STOP sentinel: {redact(rm.text)[:200]}")
    envs = [f"GENREC_IDLE_GRACE_S={int(a.grace)}", f"GENREC_UNPULLED_GRACE_S={int(a.unpulled_grace)}",
            "GENREC_POLL_S=20", "GENREC_HEARTBEAT_S=300"]
    pid = spawn_exec(cfg, REPO / "scripts/colab/kernel_launcher.py", envs, "launcher")
    state = load_state(cfg)
    state["launcher_pid"] = pid
    save_state(cfg, state)
    deadline = time.time() + a.wait
    seen = None
    while True:
        _sleep(a.poll)
        doc, _ = vm_status(cfg)
        if doc and doc.get("queue"):
            q = doc["queue"]
            seen = q
            if q.get("alive") or (((q.get("exit") or {}).get("at")) or 0) > base_exit:
                break
        if not pid_alive(pid):
            logs = sorted(cfg.workdir.glob("exec_launcher_*.log"))
            tail = redact(_tail(logs[-1], 8)) if logs else ""
            raise CtlError("the launcher client exited early (log: .colab/exec_launcher_*.log)"
                           + (f":\n{tail}" if tail else ""))
        if time.time() >= deadline:
            raise CtlError("the queue did not come up in time: check `status` and the exec log")
    autopull_pid = None if a.no_autopull else ensure_autopull(cfg)[0]
    emit({"started": True, "launcher_pid": pid, "autopull_pid": autopull_pid, "queue": seen,
          "per_device_batch": a.per_device_batch, "grace_s": int(a.grace),
          "unpulled_grace_s": int(a.unpulled_grace),
          "idle_grace_s": int(a.grace),
          "effective_grace_with_unpulled_s": max(int(a.grace), int(a.unpulled_grace))})
    return EXIT_OK


def cmd_attach(cfg: Cfg, a) -> int:
    """Re-attach a client to a running queue and (re)start the puller when it is not running (after a
    reboot of the laptop, or after an `autopull` that ended while jobs were still to come)."""
    state = load_state(cfg)
    if pid_alive(state.get("launcher_pid")):
        pid, new = state["launcher_pid"], False
    else:
        cfg.workdir.mkdir(parents=True, exist_ok=True)
        noop = cfg.workdir / "noop.py"
        noop.write_text("pass\n")
        pid, new = spawn_exec(cfg, noop, [], "attach"), True
        state = load_state(cfg)
        state["launcher_pid"] = pid
        save_state(cfg, state)
    autopull_pid, started = (None, False) if a.no_autopull else ensure_autopull(cfg)
    emit({"attached": True, "launcher_pid": pid, "new": new, "autopull_pid": autopull_pid,
          "autopull_started": started})
    return EXIT_OK


def fmt_eta(seconds) -> str:
    if not isinstance(seconds, (int, float)):
        return "?"
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def summarize(doc: dict, usage: dict | None, client_alive: bool, puller_alive: bool = False) -> str:
    q = doc.get("queue") or {}
    cur = q.get("current") or {}
    lines = []
    job = cur.get("job") or "-"
    lines.append(f"job: {job} (run {cur.get('run') or '-'}) | queue {'alive' if q.get('alive') else 'not running'}"
                 f" | done {_count(q.get('done'))} failed {_count(q.get('failed'))} "
                 f"pending {_count(q.get('pending'))}")
    if q.get("failed"):
        lines.append(f"FAILED: {', '.join(q['failed'])}  exit={q.get('exit')}")
    p = doc.get("pipeline") or {}
    pr = doc.get("progress") or {}
    if p:
        lines.append(f"step: {p.get('step') or '-'}")
    if pr:
        age = doc.get("progress_age_s")
        lines.append(
            f"train: stage {pr.get('stage')} ({(pr.get('stage_index') or 0) + 1}/{pr.get('n_stages')}) "
            f"epoch {pr.get('epoch')}/{pr.get('epochs')} step {pr.get('step')}/{pr.get('total_steps')} "
            f"loss {pr.get('loss')} | {pr.get('samples_per_s')} samples/s | ETA {fmt_eta(pr.get('eta_s'))}"
            f" | state {pr.get('state')} | updated {age}s ago")
    sel = doc.get("selection")
    if isinstance(sel, dict):
        done = ",".join(str(e) for e in sel.get("epochs_validated") or [])
        text = f"selection: epochs validated {done or '-'}" + (" + last" if sel.get("last_validated") else "")
        if sel.get("selected_epoch") is not None:
            text += (f" | selected epoch {sel['selected_epoch']} by {sel.get('metric')} = {sel.get('value')}"
                     + (" | TRUNCATED (rehearsal)" if sel.get("truncated") else ""))
        lines.append(text)
    g = doc.get("generate")
    if g:
        lines.append(f"generate: {g['split']} {g['done']}/{g['total']} ({g['rate']} samples/s)")
    gpu = doc.get("gpu")
    if gpu:
        lines.append(f"gpu: {gpu['name']} util {gpu['util']}% mem {gpu['mem_used_mb']}/{gpu['mem_total_mb']} MB"
                     f" | disk free {doc.get('disk_free_gb')} GB")
    tail = (f"client {'alive' if client_alive else 'not running'} | "
            f"autopull {'alive' if puller_alive else 'not running'}")
    if usage:
        lines.append(f"balance {usage['balance']} units | rate {usage['rate_per_hour']}/hr | "
                     f"assignments {usage['assignments']} | {tail}")
    else:
        lines.append(f"balance unknown | {tail}")
    sup = _dict(doc.get("supervisor"))
    entries = result_entries(doc)
    if entries is not None:
        unpulled = [e["run"] for e in entries if not e["pulled"]]
    else:  # an older bundle on the VM lists names only: the supervisor's own list is all there is
        unpulled = [str(r) for r in sup.get("unpulled") or []]
    if unpulled or sup:
        text = f"unpulled results: {', '.join(unpulled)}" if unpulled else "unpulled results: none"
        if sup:  # only the supervisor's snapshot (status.json) carries the grace in force
            release = sup.get("release_in_s")
            release = "-" if release is None else f"{release}s"
            text += f" | idle grace {sup.get('grace_s')}s, release in {release} if idle"
        lines.append(text)
    if (doc.get("sentinels") or {}).get("STOP") or (doc.get("sentinels") or {}).get("HOLD"):
        lines.append(f"sentinels: {doc['sentinels']}")
    if doc.get("via") == "snapshot":
        lines.append(f"(ssh busy: supervisor snapshot, {doc.get('snapshot_age_s')}s old)")
    return "\n".join(lines)


def cmd_status(cfg: Cfg, a) -> int:
    doc, res = vm_status(cfg)
    if doc is None:
        if is_lost(res):
            emit({"vm": "lost"})
            note("the runtime is gone; local pulls are the only copy of the results")
        else:
            emit({"vm": "unreachable", "error": redact(res.text)[:300]})
        return EXIT_FAIL
    usage = None
    with contextlib.suppress(CtlError):
        usage = get_usage(cfg)
    state = load_state(cfg)
    alive = pid_alive(state.get("launcher_pid"))
    pulling = autopull_alive(state)
    if a.json:
        emit({"vm": "ok", "status": doc, "usage": usage, "client_alive": alive, "autopull_alive": pulling})
    else:
        print(summarize(doc, usage, alive, pulling))
    return EXIT_OK


def cmd_logs(cfg: Cfg, a) -> int:
    n = int(a.n)
    cmd = (f"f=$(ls -t {VM_REPO}/outputs/sft/*/logs/*.log 2>/dev/null | head -1); "
           f"echo '== queue.log'; tail -n {n} {VM_CTL}/queue.log 2>/dev/null; "
           f"if [ -n \"$f\" ]; then echo \"== $f\"; tail -n {n} \"$f\"; fi")
    res = ssh(cfg, cmd, timeout=90)
    print(redact(res.text))
    return EXIT_OK if res.ok else EXIT_FAIL


def result_entries(doc: dict) -> list[dict] | None:
    """Result archives listed by a status document: {run, bytes, sha256, pulled}.

    sha256 is None while the archive may still be written.  None is returned when the document has
    no usable listing (an older bundle on the VM: names only, or no key at all).
    """
    if "results" not in doc:
        return None
    raw = doc["results"]
    if raw is None:
        return []
    if not isinstance(raw, list) or any(not isinstance(e, dict) for e in raw):
        return None
    out = []
    for e in raw:
        run, sha = e.get("run"), e.get("sha256")
        if not isinstance(run, str) or not RUN_RE.fullmatch(run):  # it ends up in local and remote paths
            continue
        out.append({"run": run, "bytes": e.get("bytes"), "pulled": bool(e.get("pulled")),
                    "sha256": sha if isinstance(sha, str) and SHA_RE.fullmatch(sha) else None})
    return out


def _ssh_results(cfg: Cfg) -> dict[str, str] | None:
    res = ssh(cfg, f"cd {VM_CTL} 2>/dev/null && sha256sum results/*.tar.gz 2>/dev/null; true", timeout=300)
    if not res.ok:
        return None
    out = {}
    for line in res.out.splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})\s+\*?results/([A-Za-z0-9_][A-Za-z0-9_.-]*)\.tar\.gz", line.strip())
        if m:  # anything that is not a plain run name is ignored (it ends up in local and remote paths)
            out[m.group(2)] = m.group(1)
    return out


def _snapshot_only() -> bool:
    return os.environ.get("COLABCTL_STATUS_VIA") == "snapshot"


def list_results(cfg: Cfg, doc: dict | None, *, allow_ssh: bool) -> list[dict] | None:
    """Result archives on the VM as {run, bytes, sha256, pulled}; None when they cannot be listed.

    `doc` is a status document (live over ssh, or the supervisor's snapshot when ssh is busy; None when
    neither answered).  sha256 is None for an archive without a checksum file (being packed, or packed
    by an older queue); pulled is None when only the ssh listing is available (the VM's marker is not
    known).  ssh (`sha256sum`) is used only when the document has no listing at all (older bundle) or
    to fill in the checksum of an archive that nothing is writing any more.  `allow_ssh=False` (the
    background puller) never touches it.
    """
    use_ssh = allow_ssh and not _snapshot_only()
    entries = result_entries(doc) if doc is not None else None
    if entries is not None:
        missing = [e for e in entries if e["sha256"] is None and not e["pulled"]]
        if missing and use_ssh and not _dict(doc.get("queue")).get("alive"):
            listing = _ssh_results(cfg) or {}
            for e in missing:
                e["sha256"] = listing.get(e["run"])
        return entries
    if not use_ssh:
        return None
    listing = _ssh_results(cfg)
    if listing is None:
        return None
    return [{"run": run, "bytes": None, "sha256": sha, "pulled": None} for run, sha in sorted(listing.items())]


def _pulled_sha(cfg: Cfg, run: str) -> str | None:
    try:
        return (cfg.workdir / "pulled" / run).read_text().strip()
    except OSError:
        return None


def safe_members(tar: tarfile.TarFile) -> list[tarfile.TarInfo]:
    """Members of a results archive; raises on anything that could escape or is not a plain file."""
    out = []
    for m in tar.getmembers():
        parts = Path(m.name).parts
        if m.name.startswith("/") or ".." in parts or not parts or parts[0] != "outputs":
            raise CtlError(f"unsafe path in results archive: {m.name}")
        if not (m.isreg() or m.isdir()):
            raise CtlError(f"unsupported member type in results archive: {m.name}")
        out.append(m)
    return out


def extract_results(archive: Path, dest: Path) -> int:
    with tarfile.open(archive, "r:gz") as tar:
        members = safe_members(tar)
        kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tar.extractall(dest, members=members, **kwargs)
    return len(members)


def mark_on_vm(cfg: Cfg, run: str, sha: str) -> bool:
    """PULLED_<run> (content: the checksum) on the VM through the contents API; never needs ssh."""
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    local = cfg.workdir / f"PULLED_{run}.upload"
    local.write_text(sha + "\n")
    try:
        upload(cfg, local, f"{VM_CTL}/PULLED_{run}", timeout=120)
    except CtlError:
        return False
    return True


def pull_one(cfg: Cfg, run: str, sha: str) -> tuple[dict | None, dict | None]:
    """Download, verify (sha256), extract and mark one result archive without ssh.

    Returns (pulled, None), (None, error) or (None, None) when another process pulled it meanwhile.
    A checksum mismatch or an unsafe archive extracts nothing.
    """
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    with open(cfg.workdir / "pull.lock", "a") as lock:  # `pull` and `autopull` may run side by side
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _pulled_sha(cfg, run) == sha:
            return None, None
        local = cfg.workdir / "results" / f"{run}.tar.gz"
        local.parent.mkdir(parents=True, exist_ok=True)
        local.unlink(missing_ok=True)  # a stale file must not pass for this download
        res = colab(cfg, ["download", "-s", cfg.session, f"{VM_CTL}/results/{run}.tar.gz", str(local)],
                    timeout=DOWNLOAD_TIMEOUT_S)
        if not res.ok or not local.is_file():
            local.unlink(missing_ok=True)
            if res.timed_out:
                why = f"download timed out after {DOWNLOAD_TIMEOUT_S:g} s"
            elif res.ok:
                why = "the download reported success but wrote no file"
            else:
                why = redact(res.text)[:200] or "download failed"
            return None, {"run": run, "error": why}
        if _sha256(local) != sha:
            local.unlink(missing_ok=True)
            return None, {"run": run, "error": "checksum mismatch"}
        try:
            n = extract_results(local, cfg.out_root)
        except CtlError as exc:
            return None, {"run": run, "error": str(exc)}
        except (tarfile.TarError, OSError, EOFError) as exc:
            return None, {"run": run, "error": f"cannot extract: {type(exc).__name__}: {exc}"[:200]}
        (cfg.workdir / "pulled").mkdir(parents=True, exist_ok=True)
        (cfg.workdir / "pulled" / run).write_text(sha + "\n")
        return {"run": run, "files": n, "marked_on_vm": mark_on_vm(cfg, run, sha)}, None


def cmd_pull(cfg: Cfg, a) -> int:
    doc, _ = vm_status(cfg)
    entries = list_results(cfg, doc, allow_ssh=True)
    if entries is None:
        raise CtlError("cannot list the results (neither ssh nor the supervisor's status snapshot answered)")
    pulled, failed, remarked, waiting = [], [], [], []
    for e in sorted(entries, key=lambda e: e["run"]):
        run, sha = e["run"], e["sha256"]
        if sha is None:
            if not e["pulled"]:
                waiting.append(run)
        elif _pulled_sha(cfg, run) != sha:
            item, err = pull_one(cfg, run, sha)
            if item:
                pulled.append(item)
            if err:
                failed.append(err)
        elif e["pulled"] is False and mark_on_vm(cfg, run, sha):  # pulled before, its marker upload failed
            remarked.append(run)
    if waiting:
        note(f"result archive(s) without a checksum: {', '.join(waiting)} (still being packed, or the pack "
             "failed): not pulled; retry later, or fetch over ssh")
    emit({"pulled": pulled, "failed": failed, "available": sorted(e["run"] for e in entries if e["sha256"]),
          "remarked": remarked, "waiting": waiting, "via": (doc or {}).get("via", "ssh"),
          "snapshot_age_s": (doc or {}).get("snapshot_age_s")})
    return EXIT_FAIL if failed else EXIT_OK


@dataclass
class _PullLoop:
    """State of the autopull loop between two polls."""

    advanced_at: float  # local time at which the snapshot's own clock last moved
    drained: int = 0  # consecutive fresh snapshots showing a drained queue
    failed: int = 0  # consecutive failures to read the snapshot
    auth: int = 0  # consecutive failures that ask for a sign-in
    last_now: float | None = None  # the snapshot's own clock at the last poll
    stale_reported: bool = False
    retry: dict = field(default_factory=dict)  # run -> (sha, failures, retry_at)
    reported: set = field(default_factory=set)  # runs already reported as checksum-less


def _autopull_poll(cfg: Cfg, a, st: _PullLoop) -> str | None:
    """One poll of `autopull`: "done" / "lost" when the loop is over, else None."""
    doc, res = _status_snapshot(cfg)
    if doc is None:
        st.failed += 1
        st.auth = st.auth + 1 if needs_auth(res) else 0
        if st.auth >= AUTH_POLLS:
            return "auth"  # only a human can sign in again: polling on would just fill the log
        if is_lost(res) or (st.failed >= 3 and session_gone(cfg)):
            return "lost"
        emit({"error": f"status snapshot unavailable (rc {res.rc}): {redact(res.text)[:200]}"})
        return None
    st.failed = st.auth = 0
    # a snapshot the supervisor has not rewritten since the last poll proves nothing new about the queue
    made = doc.get("now")
    numeric = isinstance(made, (int, float))
    fresh = not (numeric and st.last_now is not None and made <= st.last_now)
    if numeric:
        st.last_now = made if st.last_now is None else max(st.last_now, made)
    if fresh:
        st.advanced_at, st.stale_reported = _now(), False
    elif _now() - st.advanced_at >= STALE_AFTER_S and not st.stale_reported:
        st.stale_reported = True
        emit({"error": f"status snapshot unchanged for {_now() - st.advanced_at:.0f}s: the supervisor in "
                       "the VM may be down"})
    q = _dict(doc.get("queue"))
    entries = result_entries(doc)
    left: list[str] = []  # results that are not pulled and marked yet: the loop must not end
    if entries is None:
        emit({"error": "the status document has no result checksums (older bundle on the VM): use `pull`"})
        left.append("?")
        entries = []
    for e in entries:
        run, sha = e["run"], e["sha256"]
        if sha is None:
            if not e["pulled"]:
                left.append(run)
                if not q.get("alive") and run not in st.reported:  # while it runs this is a pack in progress
                    st.reported.add(run)
                    emit({"error": "result archive without a checksum (the pack failed?): nothing can pull "
                                   "it, fetch it by hand", "run": run})
            continue
        st.reported.discard(run)
        if _pulled_sha(cfg, run) != sha:
            before = st.retry.get(run)
            before = before if before and before[0] == sha else None
            if before and _now() < before[2]:  # it failed lately: do not download it again yet
                left.append(run)
                continue
            item, err = pull_one(cfg, run, sha)
            if err:
                fails = (before[1] if before else 0) + 1
                delay = min(RETRY_MAX_S, a.interval * 2 ** min(fails - 1, 20))
                st.retry[run] = (sha, fails, _now() + delay)
                emit({"error": err["error"], "run": run, "retry_in_s": round(delay)})
                left.append(run)
            elif item:
                st.retry.pop(run, None)
                emit({"pulled": item})
                if not item["marked_on_vm"]:
                    emit({"error": "marker upload failed (retried on the next poll)", "run": run})
                    left.append(run)
            elif _pulled_sha(cfg, run) != sha:
                left.append(run)
        elif not e["pulled"]:  # pulled here earlier, but the VM does not know: its marker upload failed
            if mark_on_vm(cfg, run, sha):
                emit({"marked": run})
            else:
                emit({"error": "marker upload failed (retried on the next poll)", "run": run})
                left.append(run)
    drained = isinstance(doc.get("queue"), dict) and not (q.get("alive") or q.get("current")
                                                          or q.get("pending"))
    if fresh:
        st.drained = st.drained + 1 if drained else 0
    return "done" if st.drained >= 2 and not left else None


def cmd_autopull(cfg: Cfg, a) -> int:
    """Pull every new result archive as soon as it appears; never uses ssh.

    Ends with {"autopull": "done"} (exit 0) once the queue has drained (no job running or pending) in
    two consecutive fresh snapshots and every result is pulled and marked, {"autopull": "lost"} (exit
    1) when the VM is gone, {"autopull": "auth", "instruction": ...} (exit 3) after AUTH_POLLS polls in
    a row that ask for a sign-in, {"autopull": "timeout"} (exit 1), or {"autopull": "error"} (exit 1) after
    MAX_POLL_CRASHES unexpected failures in a row.  Transient failures are logged as {"error": ...}
    and retried on the next poll (a result that keeps failing with growing pauses).
    """
    if a.interval < 0 or a.max_seconds < 0:
        raise CtlError("--interval and --max-seconds must not be negative", EXIT_USAGE)
    deadline = _now() + a.max_seconds
    st = _PullLoop(advanced_at=_now())
    crashes = 0
    while True:
        outcome = None
        try:
            outcome = _autopull_poll(cfg, a, st)
            crashes = 0
        except Exception as exc:  # noqa: BLE001 - nothing may end this loop with a traceback
            crashes += 1
            emit({"error": redact(f"{type(exc).__name__}: {exc}")[:200]})
            if crashes >= MAX_POLL_CRASHES:
                emit({"autopull": "error"})
                return EXIT_FAIL
        if outcome == "auth":
            emit({"autopull": "auth", "instruction": AUTH_HELP})
            return EXIT_OPERATOR
        if outcome is not None:
            emit({"autopull": outcome})
            return EXIT_OK if outcome == "done" else EXIT_FAIL
        if _now() >= deadline:
            emit({"autopull": "timeout"})
            return EXIT_FAIL
        _sleep(a.interval)


def _names(items) -> str:
    return ",".join(str(i) for i in items) if isinstance(items, list) and items else "-"


def wait_line(doc: dict, usage: dict | None, client_alive: bool, usage_fail: int = 0) -> str:
    q = _dict(doc.get("queue"))
    pr = _dict(doc.get("progress"))
    p = _dict(doc.get("pipeline"))
    g = _dict(doc.get("generate"))
    gpu = _dict(doc.get("gpu"))
    usage = usage or {}
    eta = pr.get("eta_s")
    entries = result_entries(doc) or []
    parts = [
        ("run", _dict(q.get("current")).get("run")), ("step", p.get("step")), ("stage", pr.get("stage")),
        ("ep", f"{pr.get('epoch')}/{pr.get('epochs')}"), ("it", f"{pr.get('step')}/{pr.get('total_steps')}"),
        ("loss", pr.get("loss")), ("sps", pr.get("samples_per_s")), ("pad", pr.get("pad_fraction")),
        ("eta_min", None if not isinstance(eta, (int, float)) else round(eta / 60, 1)),
        ("state", pr.get("state")), ("gen", f"{g.get('split')}:{g.get('done')}/{g.get('total')}@{g.get('rate')}"),
        ("gpu", f"{gpu.get('util')}%/{gpu.get('mem_used_mb')}MB"), ("mem_gb", pr.get("max_mem_gb")),
        ("done", _count(q.get("done"))), ("failed", _count(q.get("failed"))),
        ("pending", _count(q.get("pending"))), ("alive", q.get("alive")),
        ("done_jobs", _names(q.get("done"))), ("failed_jobs", _names(q.get("failed"))),
        ("results", len(entries)), ("unpulled", sum(1 for e in entries if not e["pulled"])),
        ("bal", usage.get("balance")), ("rate", usage.get("rate_per_hour")),
        ("assign", usage.get("assignments")), ("usage_fail", usage_fail), ("client", client_alive),
        ("age", doc.get("snapshot_age_s")),
    ]
    return " ".join(f"{k}={v}" for k, v in parts)


def cmd_wait(cfg: Cfg, a) -> int:
    """Block until the run needs attention; one summary line `EXIT <reason> | key=value ...`.

    Polls the supervisor's status snapshot (never ssh) and `colab usage`.  Reasons, in the order they
    are checked: job_failed, job_done, queue_not_alive (two consecutive polls: the first snapshot can
    predate the queue start), balance_floor, assignments_changed, slow (training samples/s below
    --min-sps on two consecutive polls), changed (pipeline step, stage or epoch differs from the first
    observation), vm_lost, vm_unreachable (three polls in a row without a usable snapshot: the
    download fails, or the snapshot of a running queue has not moved for STALE_AFTER_S), timeout.
    A repeated failure is checked against `colab sessions`: a session that is no longer listed is
    vm_lost.  Exit 1 only for the vm_* reasons.
    """
    if a.poll < 0 or a.max_seconds < 0:
        raise CtlError("--poll and --max-seconds must not be negative", EXIT_USAGE)
    t0 = _now()
    base = base_assign = None
    idle_polls = slow_polls = bad = usage_fail = 0
    last_now, advanced_at = None, t0
    last = "no observation"
    while True:
        doc, res = _status_snapshot(cfg)
        reason, detail, problem = None, "", None
        if doc is None:
            problem = " ".join(redact(res.text).split())[:120] or f"rc {res.rc}"
            if is_lost(res):
                reason, detail = "vm_lost", problem
        else:
            made = doc.get("now")
            if isinstance(made, (int, float)) and (last_now is None or made > last_now):
                last_now, advanced_at = made, _now()
            if _dict(doc.get("queue")).get("alive") and _now() - advanced_at >= STALE_AFTER_S:
                problem = (f"status snapshot frozen for {_now() - advanced_at:.0f}s (the supervisor in "
                           "the VM may be down)")
        if problem is not None:
            bad += 1
            if reason is None and bad >= 3:
                reason, detail = (("vm_lost", "session no longer listed by `colab sessions`")
                                  if session_gone(cfg) else ("vm_unreachable", problem))
        else:
            bad = 0
            usage = None
            try:
                usage = get_usage(cfg)
                usage_fail = 0
            except CtlError:
                usage_fail += 1
            client = pid_alive(load_state(cfg).get("launcher_pid"))
            last = wait_line(doc, usage, client, usage_fail)
            q = _dict(doc.get("queue"))
            pr = _dict(doc.get("progress"))
            key = (_count(q.get("done")), _count(q.get("failed")),
                   _dict(doc.get("pipeline")).get("step"), pr.get("stage"), pr.get("epoch"))
            if base is None:
                base = key
            # deleting a .failed / .done marker (the documented retry) lowers a count: re-baseline
            base = (min(base[0], key[0]), min(base[1], key[1]), *base[2:])
            idle_polls = 0 if q.get("alive") else idle_polls + 1
            n_assign = (usage or {}).get("assignments")
            if base_assign is None:
                base_assign = n_assign
            sps = pr.get("samples_per_s")
            training = pr.get("state") == "training" and isinstance(sps, (int, float))
            slow_polls = slow_polls + 1 if a.min_sps and training and sps < a.min_sps else 0
            if key[1] > base[1]:
                reason = "job_failed"
            elif key[0] > base[0]:
                reason = "job_done"
            elif idle_polls >= 2:
                reason = "queue_not_alive"
            elif usage and usage["balance"] < a.balance_floor:
                reason, detail = "balance_floor", f"{usage['balance']}<{a.balance_floor}"
            elif n_assign is not None and base_assign is not None and n_assign != base_assign:
                reason, detail = "assignments_changed", f"{base_assign}->{n_assign}"
            elif slow_polls >= 2:
                reason, detail = "slow", f"{sps}<{a.min_sps}"
            elif key[2:] != base[2:]:
                reason, detail = "changed", f"{base[2:]}->{key[2:]}"
        if reason is None and _now() - t0 >= a.max_seconds:
            reason = "timeout"
            if usage_fail >= 3:
                detail = f"balance guard off: `colab usage` failed {usage_fail} polls in a row"
        if reason:
            line = f"EXIT {reason} | " + (f"detail={detail} " if detail else "") + last
            print(" ".join(line.split()), flush=True)  # exactly one line, whatever the CLI printed
            return EXIT_FAIL if reason in ("vm_lost", "vm_unreachable") else EXIT_OK
        _sleep(a.poll)


def rsync_args(cfg: Cfg) -> list[str]:
    key = str(Path(cfg.key).expanduser())
    proxy = shlex.join([cfg.colab_bin, "ssh", "--proxy-mode", "-s", cfg.session, "-i", key])
    ssh_cmd = shlex.join(["ssh", "-i", key.removesuffix(".pub"), "-o", f"ProxyCommand={proxy}",
                          "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                          "-o", "LogLevel=ERROR"])
    return ["rsync", "-a", "--partial", "--inplace", "-e", ssh_cmd]


def _run_name(run: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", run):
        raise CtlError(f"bad run name '{run}'", EXIT_USAGE)
    return run


def cmd_pull_ckpt(cfg: Cfg, a) -> int:
    run = _run_name(a.run)
    require_session(cfg)
    run_dir = f"{VM_REPO}/outputs/sft/{run}"
    snap = f"/content/ckpt_snap_{run}"
    selected = bool(getattr(a, "selected", False))
    if selected:  # only the validation-selected weights: <run>/selected/ -> colab_ckpt/<run>/selected/
        prep = (f"set -e; rm -rf {snap}; mkdir -p {snap}; cd {run_dir}; n=0; "
                f"if [ -d selected ]; then cp -al selected {snap}/; n=1; fi; echo SNAPSHOT $n")
        empty = (f"run {run} has no selected/ directory on the VM (the job needs SELECT_CHECKPOINT=epochs and "
                 "KEEP=selected, and it must have finished)")
    else:
        prep = (f"set -e; rm -rf {snap}; mkdir -p {snap}; cd {run_dir}; n=0; "
                f"for p in ckpt_* stage_*; do if [ -e \"$p\" ]; then cp -al \"$p\" {snap}/; n=$((n+1)); fi; done; "
                f"echo SNAPSHOT $n")
        empty = f"nothing to pull for run {run} (no ckpt_*/stage_* directories, or ssh failed)"
    res = ssh(cfg, prep, timeout=600)
    m = re.search(r"SNAPSHOT (\d+)", res.out)
    if not res.ok or not m or m.group(1) == "0":
        ssh(cfg, f"rm -rf {snap}", timeout=120)
        raise CtlError(f"{empty}: {redact(res.text)[:200]}")
    dest = cfg.out_root / "outputs" / "colab_ckpt" / run
    dest.mkdir(parents=True, exist_ok=True)
    cmd = rsync_args(cfg)[:]
    if not a.with_optimizer:
        cmd += ["--exclude", "optimizer.pt"]
    cmd += [f"root@colab-runtime:{snap}/", f"{dest}/"]
    log = cfg.workdir / f"pull_ckpt_{int(time.time())}.log"
    r = run_proc(cmd, timeout=a.timeout, env=cfg.env, log_to=log)
    redact_file(log)  # the ProxyCommand is the colab CLI: its stderr may carry a proxy token
    ssh(cfg, f"rm -rf {snap}", timeout=300)
    emit({"pull_ckpt": r.ok, "run": run, "dest": str(dest), "rc": r.rc, "log": str(log),
          "with_optimizer": a.with_optimizer, "selected": selected})
    return EXIT_OK if r.ok else EXIT_FAIL


def cmd_push_ckpt(cfg: Cfg, a) -> int:
    run = _run_name(a.run)
    require_session(cfg)
    src = cfg.out_root / "outputs" / "colab_ckpt" / run
    if not src.is_dir():
        raise CtlError(f"{src} does not exist")
    target = f"{VM_REPO}/outputs/sft/{run}"
    mk = ssh(cfg, f"mkdir -p {target}", timeout=60)
    if not mk.ok:
        raise CtlError(f"cannot create {target}: {redact(mk.text)[:200]}")
    cmd = rsync_args(cfg) + [f"{src}/", f"root@colab-runtime:{target}/"]
    log = cfg.workdir / f"push_ckpt_{int(time.time())}.log"
    r = run_proc(cmd, timeout=a.timeout, env=cfg.env, log_to=log)
    redact_file(log)
    emit({"push_ckpt": r.ok, "run": run, "rc": r.rc, "log": str(log)})
    return EXIT_OK if r.ok else EXIT_FAIL


def _sentinel(cfg: Cfg, name: str, create: bool) -> int:
    remote = f"{VM_CTL}/{name}"
    if create:
        cfg.workdir.mkdir(parents=True, exist_ok=True)
        local = cfg.workdir / f"{name}.sentinel"
        local.write_text(f"{int(time.time())}\n")
        upload(cfg, local, remote, timeout=120)
    else:
        res = colab(cfg, ["rm", "-s", cfg.session, remote], timeout=120)
        if not res.ok:
            raise CtlError(f"could not remove {name}: {redact(res.text)[:200]}")
    emit({"sentinel": name, "set": create})
    return EXIT_OK


def cmd_stop_queue(cfg: Cfg, a) -> int:
    return _sentinel(cfg, "STOP", True)


def cmd_hold(cfg: Cfg, a) -> int:
    return _sentinel(cfg, "HOLD", True)


def cmd_unhold(cfg: Cfg, a) -> int:
    return _sentinel(cfg, "HOLD", False)


def cmd_down(cfg: Cfg, a) -> int:
    state = load_state(cfg)
    endpoint = state.get("endpoint")
    warnings = []
    doc, res = vm_status(cfg)
    if doc is not None:
        if (doc.get("queue") or {}).get("alive") and not a.force:
            raise CtlError("the queue is running: `stop-queue` first (or `down --force` to discard the job)")
        entries = list_results(cfg, doc, allow_ssh=True)
        if entries is None and not a.force:
            raise CtlError("cannot list the results over ssh (connection busy with a transfer?), so "
                           "unpulled results cannot be ruled out: retry when ssh is free, or `down --force`")
        if entries is not None:
            # an archive without a checksum cannot be shown to be pulled here: only the VM's marker counts
            unpulled = [e["run"] for e in entries
                        if (_pulled_sha(cfg, e["run"]) != e["sha256"] if e["sha256"] else not e["pulled"])]
            if unpulled and not a.force:
                raise CtlError(f"results not pulled yet: {', '.join(sorted(unpulled))}: run `pull` "
                               "first (or `down --force`)")
            if unpulled:
                warnings.append(f"discarding unpulled results: {', '.join(sorted(unpulled))}")
    else:
        warnings.append("VM status unavailable" + (" (session lost)" if is_lost(res) else "") +
                        "; releasing without the queue and results checks")
    stop = colab(cfg, ["stop", "-s", cfg.session], timeout=300)
    if needs_auth(stop):
        raise CtlError(AUTH_HELP, EXIT_OPERATOR)
    res2, sessions = list_sessions(cfg)
    if not res2.ok:
        raise CtlError("`colab stop` ran but `colab sessions` is unavailable, so the release cannot "
                       "be verified: check https://colab.research.google.com/ manage sessions", EXIT_OPERATOR)
    still = [s for s in sessions if (endpoint and s["endpoint"] == endpoint)
             or (not endpoint and s["name"] == cfg.session)]
    usage = None
    with contextlib.suppress(CtlError):
        usage = get_usage(cfg)
    if still:
        raise CtlError(f"the assignment is still listed after `colab stop` (rc {stop.rc}): "
                       f"{still[0]['line']}\n{RELEASE_HELP.replace('<endpoint>', still[0]['endpoint'])}",
                       EXIT_OPERATOR)
    if usage and usage["assignments"] > len(sessions):
        # the account counts more assignments than `colab sessions` showed: its output may not have
        # been understood, so "not listed" proves nothing
        raise CtlError(f"`colab usage` reports {usage['assignments']} active assignment(s) but `colab "
                       f"sessions` listed {len(sessions)}: cannot confirm the release. Run "
                       f"`colab sessions` by hand; if the runtime is still there, {RELEASE_HELP}",
                       EXIT_OPERATOR)
    cfg.state_path.unlink(missing_ok=True)
    stopped_autopull = stop_autopull(state)
    emit({"down": True, "session": cfg.session, "stop_rc": stop.rc, "usage": usage, "warnings": warnings,
          "autopull_stopped": stopped_autopull})
    if usage and usage.get("assignments"):
        note(f"{usage['assignments']} active assignment(s) remain on the account (not this session)")
    return EXIT_OK


def cmd_ssh(cfg: Cfg, a) -> int:
    cmd = list(a.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise CtlError("usage: colabctl.py ssh [--timeout S] -- CMD...", EXIT_USAGE)
    if os.environ.get("COLABCTL_REMOTE") == "exec":
        res = ssh(cfg, shlex.join(cmd), timeout=a.timeout)
    else:
        res = colab(cfg, ["ssh", "-s", cfg.session, "-i", cfg.key, "--", *cmd], timeout=a.timeout)
    if res.out:
        print(redact(res.out), end="" if res.out.endswith("\n") else "\n")
    if res.err:
        print(redact(res.err), file=sys.stderr, end="" if res.err.endswith("\n") else "\n")
    return res.rc if res.rc in range(0, 256) and not res.timed_out else EXIT_FAIL


# ------------------------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="colabctl.py", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("preflight").set_defaults(fn=cmd_preflight)
    sub.add_parser("usage").set_defaults(fn=cmd_usage)

    s = sub.add_parser("up")
    s.add_argument("--gpu", default="A100")
    s.add_argument("--high-mem", action="store_true")
    s.add_argument("--allow-unnamed", action="store_true",
                   help="proceed although [?] assignments (not created by this tool) already exist")
    s.add_argument("--retries", type=int, default=6)
    s.add_argument("--backoff", type=float, default=60.0)
    s.set_defaults(fn=cmd_up)

    s = sub.add_parser("push")
    s.add_argument("--bundle")
    s.set_defaults(fn=cmd_push)

    s = sub.add_parser("setup")
    s.add_argument("--env", action="append", metavar="KEY=VALUE")
    s.add_argument("--timeout", type=float, default=3600)
    s.set_defaults(fn=cmd_setup)

    s = sub.add_parser("smoke")
    s.add_argument("--timeout", type=float, default=1800)
    s.set_defaults(fn=cmd_smoke)

    s = sub.add_parser("enqueue")
    s.add_argument("jobs", nargs="+")
    s.set_defaults(fn=cmd_enqueue)

    s = sub.add_parser("start")
    s.add_argument("--per-device-batch", type=int, default=16)
    s.add_argument("--infer-batch", type=int, default=16)
    s.add_argument("--grace", type=float, default=5400)
    s.add_argument("--on-fail", choices=("stop", "continue"), default="stop")
    s.add_argument("--wait", type=float, default=180)
    s.add_argument("--poll", type=float, default=5)
    s.add_argument("--unpulled-grace", type=float, default=3600,
                   help="seconds the VM is kept while a result archive is not pulled yet "
                        "(GENREC_UNPULLED_GRACE_S; the idle grace is max(--grace, this))")
    s.add_argument("--no-autopull", action="store_true",
                   help="do not start the background puller (`autopull`)")
    s.set_defaults(fn=cmd_start)

    s = sub.add_parser("attach")
    s.add_argument("--no-autopull", action="store_true",
                   help="do not (re)start the background puller (`autopull`)")
    s.set_defaults(fn=cmd_attach)

    s = sub.add_parser("status")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("logs")
    s.add_argument("-n", type=int, default=40)
    s.set_defaults(fn=cmd_logs)

    sub.add_parser("pull").set_defaults(fn=cmd_pull)

    s = sub.add_parser("autopull")
    s.add_argument("--interval", type=float, default=30)
    s.add_argument("--max-seconds", type=float, default=86400)
    s.set_defaults(fn=cmd_autopull)

    s = sub.add_parser("wait")
    s.add_argument("--max-seconds", type=float, default=3000)
    s.add_argument("--poll", type=float, default=60)
    s.add_argument("--min-sps", type=float, default=0.0)
    s.add_argument("--balance-floor", type=float, default=30.0)
    s.set_defaults(fn=cmd_wait)

    s = sub.add_parser("pull-ckpt")
    s.add_argument("run")
    s.add_argument("--with-optimizer", action="store_true")
    s.add_argument("--selected", action="store_true",
                   help="copy only <run>/selected/ (validation-selected weights) to colab_ckpt/<RUN>/selected/")
    s.add_argument("--timeout", type=float, default=4 * 3600)
    s.set_defaults(fn=cmd_pull_ckpt)

    s = sub.add_parser("push-ckpt")
    s.add_argument("run")
    s.add_argument("--timeout", type=float, default=4 * 3600)
    s.set_defaults(fn=cmd_push_ckpt)

    sub.add_parser("stop-queue").set_defaults(fn=cmd_stop_queue)
    sub.add_parser("hold").set_defaults(fn=cmd_hold)
    sub.add_parser("unhold").set_defaults(fn=cmd_unhold)

    s = sub.add_parser("down")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_down)

    s = sub.add_parser("ssh")
    s.add_argument("--timeout", type=float, default=600)
    s.add_argument("cmd", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_ssh)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_cfg()
        return args.fn(cfg, args)
    except CtlError as exc:
        note(str(exc))
        return exc.code
    except subprocess.SubprocessError as exc:
        note(f"{type(exc).__name__}: {exc}")
        return EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
