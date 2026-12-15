#!/usr/bin/env python3
"""Local driver for the genrec sweep on the USC CARC cluster (Discovery).

Standard library only (Python >= 3.11).  Never interactive and never authenticating: the user opens
the SSH master connection by hand (`login-help` prints the command), this tool only reuses it.
Every external call has a timeout and a closed stdin; results are printed as JSON or short text.

    carcctl.py login-help                       the command the user runs to open the connection
    carcctl.py check                            connection, account, quota, queue, free GPUs (JSON)
    carcctl.py sh [--timeout S] -- COMMAND...   one remote command in a login shell
    carcctl.py push [--dry-run]                 pack the bundle, rsync it to the project directory
    carcctl.py plan KIND [options]              the exact sbatch command and its cost cap (no ssh)
    carcctl.py submit KIND [options] --approved-by TEXT
    carcctl.py status [--json]                  queue, recorded jobs, per-run progress
    carcctl.py logs JOB [-n N]                  tail of a job's log file
    carcctl.py pull [--with-candidates]         results (never weights) into outputs/carc/
    carcctl.py cancel JOB                       scancel, only for a job recorded by `submit`

KIND is env (environment job), rehearsal (one small task of the sweep script) or sweep (the matrix).
Defaults: env asks for a p100 in `debug`; rehearsal and sweep ask for ANY 40 GB+ card
(`--gpu any40`: --gres=gpu:1 --constraint=a40|l40s|a100, counted against the 36-GPU total only;
the queue for one model is much longer). `--partition debug,gpu` offers a job of at most 1 hour to
both partitions. sweep is ONE pass: --array 0-<last row>, --time 12:00:00, --select epochs (train,
validate every epoch, select, test), 8 CPUs, 32 GB, --time-min 03:00:00 (the scheduler may start a
task with any limit from 3 h to 12 h; a task that ends in TIMEOUT is submitted again by index:
status lists them and prints the command; --time-min none switches it off); --select none and
--splits-override val stay.
Every step that sends something (each rsync of pull, sbatch, scancel) asks the master anew first.
Exit codes: 0 ok, 1 failure or refusal, 2 usage error, 3 no live connection (nothing was sent).

Configuration: `.carc/config.env` (git-ignored; KEY=VALUE lines read without a shell, no expansion):
CARC_HOST, CARC_USER, CARC_ACCOUNT, CARC_SOCKET (SSH control socket), CARC_PROJECT_DIR (absolute
path on the cluster), optional CARC_ENV (conda prefix) and CARC_HF_HOME (Hugging Face cache).
Environment: CARCCTL_DIR [<repo>/.carc] (state: config, submissions, bundle), CARC_CONFIG
[$CARCCTL_DIR/config.env], CARCCTL_OUTPUT_ROOT [<repo>] (pull writes to <root>/outputs/carc/),
CARC_SSH_BIN [ssh], CARC_RSYNC_BIN [rsync] (tests point these at fake executables).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NO_CONNECTION = 0, 1, 2, 3
SSH_CONNECT_TIMEOUT = 20
LOG_DIR = "slurm_logs"
DEFAULT_ENV_DIR = "$HOME/carc_work/envs/genrec-py311"  # same default as scripts/carc/common.sh


class CtlError(Exception):
    """A failure with an exit code; the message goes to stderr."""

    def __init__(self, message: str, code: int = EXIT_FAIL) -> None:
        super().__init__(message)
        self.code = code


# ------------------------------------------------------------------------- limits and prices
# The tables below (GPU models, per-node maxima, per-user caps, partitions) are a SNAPSHOT of
# 2026-11-26, measured on the cluster for the user's guide and never re-read at run time. Free GPUs,
# queue length, the remaining allocation and the reservations change daily: `check` shows them live.
LIMITS_SNAPSHOT = "2026-11-26"


@dataclass(frozen=True)
class Gpu:
    weight: int      # service units per GPU and minute
    per_node: int    # most GPUs one node offers
    max_cpus: int    # most CPUs a single-node request may ask for
    max_mem_gb: int  # most memory (GB) a single-node request may ask for
    memory_gb: int   # memory of one card (smallest variant)
    bf16: bool


GPUS = {
    "p100": Gpu(4, 2, 20, 123, 16, False),
    "v100": Gpu(4, 2, 32, 184, 32, False),
    "a40": Gpu(8, 2, 32, 248, 48, True),
    "a100": Gpu(8, 2, 64, 248, 40, True),   # 40 GB or 80 GB card, the scheduler decides
    "l40s": Gpu(8, 4, 64, 748, 48, True),   # 3 per node on six nodes, 4 on a single node only
}
L40S_COMMON_PER_NODE = 3
# "any card with 40 GB and bf16": --gres=gpu:1 --constraint=a40|l40s|a100. The limits are the
# smallest ones of the three models (2 GPUs per node, 32 CPUs, 248 GB); billing is 8 per GPU.
ANY40 = "any40"
ANY40_MODELS = ("a40", "l40s", "a100")
ANY40_CONSTRAINT = "|".join(ANY40_MODELS)
ANY40_SPEC = Gpu(8, 2, 32, 248, 40, True)
DEBUG_LIST = "debug,gpu"  # the one partition list allowed: short jobs offered to both partitions
USER_GPU_CAPS = {"total": 36, "a100": 12, "a40": 12, "l40s": 6}  # per user, partition gpu


@dataclass(frozen=True)
class Partition:
    max_minutes: int
    gpus: frozenset[str]   # GPU models the partition has
    user_cpus: int         # per-user CPU cap
    user_running: int      # per-user running-job cap
    user_submitted: int    # per-user submitted-job cap (every array task counts)


PARTITIONS = {
    "gpu": Partition(2 * 24 * 60, frozenset(GPUS), 400, 36, 100),
    "debug": Partition(60, frozenset({"p100", "a40"}), 48, 5, 5),
}
MAX_ARRAY_SIZE = 5001  # indices 0..5000


def gpu_spec(name: str) -> Gpu:
    return ANY40_SPEC if name == ANY40 else GPUS[name]


def su_per_minute(cpus: int, mem_gb: float, gpu: str, gpus: int = 1, nodes: int = 1) -> float:
    """Service units per minute: CPUs + 0.25 x memory GB + GPU weight x GPUs, summed over nodes.

    Billed for the requested resources, not their use. Measured by the cluster guide: 4 CPU + 16 GB
    + 1 P100 = 12; 4 CPU + 16 GB + 1 A40 = 16; 4 nodes x (8 CPU + 32 GB + 2 P100) = 96.
    """
    return nodes * (cpus + 0.25 * mem_gb + gpu_spec(gpu).weight * gpus)


def num(value: float) -> int | float:
    return int(value) if float(value).is_integer() else round(value, 2)


def parse_time(text: str) -> int:
    """Seconds of `HH:MM:SS` or `D-HH:MM:SS` (hours below 24 after a day count)."""
    m = re.fullmatch(r"(?:(\d+)-)?(\d{1,3}):([0-5]\d):([0-5]\d)", text)
    if not m or (m[1] is not None and int(m[2]) > 23):
        raise ValueError(f"time limit '{text}' must look like HH:MM:SS or D-HH:MM:SS")
    days, hours, minutes, seconds = int(m[1] or 0), int(m[2]), int(m[3]), int(m[4])
    total = ((days * 24 + hours) * 60 + minutes) * 60 + seconds
    if total <= 0:
        raise ValueError("time limit must be positive")
    return total


def parse_array(spec: str) -> tuple[list[int], int | None]:
    """Indices and the `%limit` of a Slurm array specification (`0-8`, `1,3,5-9`, `0-9:3%2`)."""
    body, sep, limit_text = spec.partition("%")
    limit = None
    if sep:
        if not limit_text.isdigit() or int(limit_text) < 1:
            raise ValueError(f"array '{spec}': the %limit must be a positive integer")
        limit = int(limit_text)
    indices: set[int] = set()
    for part in body.split(","):
        m = re.fullmatch(r"(\d+)(?:-(\d+)(?::(\d+))?)?", part)
        if not m:
            raise ValueError(f"array '{spec}': cannot read '{part}' (use N, A-B, A-B:STEP)")
        low = int(m[1])
        high = int(m[2]) if m[2] is not None else low
        step = int(m[3]) if m[3] is not None else 1
        if step < 1 or high < low:
            raise ValueError(f"array '{spec}': '{part}' is not an ascending range with a step >= 1")
        if high >= MAX_ARRAY_SIZE:
            raise ValueError(f"array '{spec}': index {high} exceeds MaxArraySize {MAX_ARRAY_SIZE}")
        indices.update(range(low, high + 1, step))
    return sorted(indices), limit


# ---------------------------------------------------------------------------------- config
CONFIG_REQUIRED = ("CARC_HOST", "CARC_USER", "CARC_ACCOUNT", "CARC_SOCKET", "CARC_PROJECT_DIR")
CONFIG_OPTIONAL = ("CARC_ENV", "CARC_HF_HOME")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_REMOTE_PATH = re.compile(r"/[A-Za-z0-9._@+/-]+")


@dataclass
class Cfg:
    host: str
    user: str
    account: str
    socket: str
    project: str
    env: str | None
    hf_home: str | None
    ssh_bin: str
    rsync_bin: str
    state_dir: Path
    out_root: Path
    master_checked: bool = False

    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}"

    @property
    def submissions(self) -> Path:
        return self.state_dir / "submissions.jsonl"


def parse_env_file(text: str, origin: str = "config") -> dict[str, str]:
    """KEY=VALUE lines without a shell: `#` comments, optional quotes, nothing is expanded."""
    values: dict[str, str] = {}
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise CtlError(f"{origin}:{number}: expected KEY=VALUE")
        if value[:1] in ("'", '"'):
            end = value.find(value[0], 1)
            rest = value[end + 1:].strip() if end > 0 else "x"
            if end < 0 or (rest and not rest.startswith("#")):
                raise CtlError(f"{origin}:{number}: unbalanced quote or text after the quote")
            value = value[1:end]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()
        values[key] = value
    return values


def load_cfg(config_path: str | None = None, environ=None) -> Cfg:
    environ = os.environ if environ is None else environ
    state_dir = Path(environ.get("CARCCTL_DIR") or REPO / ".carc")
    path = Path(config_path or environ.get("CARC_CONFIG") or state_dir / "config.env")
    try:
        text = path.read_text()
    except OSError as exc:
        raise CtlError(
            f"cannot read the configuration {path}: {exc.strerror}. It holds KEY=VALUE lines for "
            f"{', '.join(CONFIG_REQUIRED)} (optional {', '.join(CONFIG_OPTIONAL)}); see "
            "docs/CLOUD_RUNBOOK.md section 5"
        ) from None
    values = parse_env_file(text, str(path))
    missing = [k for k in CONFIG_REQUIRED if not values.get(k)]
    if missing:
        raise CtlError(f"{path}: missing {', '.join(missing)}")
    for key in (*CONFIG_REQUIRED, *CONFIG_OPTIONAL):
        if re.search(r"[<>]", values.get(key, "")):
            raise CtlError(f"{path}: {key} still holds a placeholder")
    for key in ("CARC_USER", "CARC_ACCOUNT"):
        if not _NAME.fullmatch(values[key]):
            raise CtlError(f"{path}: {key} must be a plain name")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", values["CARC_HOST"]):
        raise CtlError(f"{path}: CARC_HOST must be a host name")
    remote_paths = {}
    for key in ("CARC_PROJECT_DIR", "CARC_ENV", "CARC_HF_HOME"):
        value = values.get(key)
        if not value:
            remote_paths[key] = None
            continue
        value = value.rstrip("/")
        if not _REMOTE_PATH.fullmatch(value):
            raise CtlError(f"{path}: {key} must be an absolute path of plain characters "
                           "(values are not expanded: no $VAR, ~, spaces or colons)")
        remote_paths[key] = value
    return Cfg(
        host=values["CARC_HOST"], user=values["CARC_USER"], account=values["CARC_ACCOUNT"],
        socket=str(Path(values["CARC_SOCKET"]).expanduser()),
        project=remote_paths["CARC_PROJECT_DIR"], env=remote_paths["CARC_ENV"],
        hf_home=remote_paths["CARC_HF_HOME"],
        ssh_bin=environ.get("CARC_SSH_BIN") or "ssh",
        rsync_bin=environ.get("CARC_RSYNC_BIN") or "rsync",
        state_dir=state_dir,
        out_root=Path(environ.get("CARCCTL_OUTPUT_ROOT") or REPO),
    )


# ------------------------------------------------------------------------ process helpers
@dataclass
class Result:
    rc: int
    out: str = ""
    err: str = ""
    timed_out: bool = False

    @property
    def text(self) -> str:
        return (self.out + ("\n" if self.out and self.err else "") + self.err).strip()


def run_proc(argv: list[str], *, timeout: float, cwd: Path | None = None,
             env: dict | None = None) -> Result:
    """Run argv (never a shell string); stdin closed, own process group, killed on timeout."""
    try:
        proc = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True, cwd=cwd, env=env, text=True, encoding="utf-8", errors="replace",
        )
    except FileNotFoundError:
        return Result(127, "", f"{argv[0]}: command not found")
    try:
        out, err = proc.communicate(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate()
        timed_out = True
    return Result(124 if timed_out else proc.returncode, out or "", err or "", timed_out)


def ssh_base(cfg: Cfg) -> list[str]:
    """ssh options of every call: reuse the master socket, never prompt, never become a master."""
    return [cfg.ssh_bin, "-S", cfg.socket, "-o", "BatchMode=yes", "-o", "ControlMaster=no",
            "-o", f"ConnectTimeout={SSH_CONNECT_TIMEOUT}"]


def login_command(cfg: Cfg) -> list[str]:
    return ["ssh", "-M", "-S", cfg.socket, "-o", "ControlPersist=12h", "-o",
            "ServerAliveInterval=60", cfg.target]


def login_help_text(cfg: Cfg) -> str:
    return (
        "The connection to the cluster is opened by you; this tool never authenticates.\n"
        "1. Connect the USC VPN.\n"
        "2. In a terminal of your own run this (the password and Duo prompts appear there):\n\n"
        f"    {shlex.join(login_command(cfg))}\n\n"
        "3. When the cluster's shell prompt appears the connection is open. The window may be\n"
        "   closed afterwards: the connection stays for 12 hours after the last session ends\n"
        "   (it ends at once when the VPN drops).\n"
        "4. Verify with: .venv/bin/python scripts/carc/carcctl.py check\n"
    )


def require_master(cfg: Cfg, *, again: bool = False) -> None:
    """Every remote action starts here: `ssh -O check` on the socket, else exit 3 with the login.

    The answer is remembered for the process; `again` asks anew (after a long local step)."""
    if cfg.master_checked and not again:
        return
    res = run_proc([*ssh_base(cfg), "-O", "check", cfg.target], timeout=15)
    if res.rc != 0:
        why = "the check timed out" if res.timed_out else (res.text or f"ssh exited with {res.rc}")
        raise CtlError(
            f"no live SSH master connection ({why}).\nNothing was sent to the cluster.\n\n"
            + login_help_text(cfg), EXIT_NO_CONNECTION)
    cfg.master_checked = True


def remote(cfg: Cfg, command: str, *, timeout: float = 120) -> Result:
    """One command in a login shell on the cluster (`bash -lc`), over the master connection."""
    require_master(cfg)
    argv = [*ssh_base(cfg), cfg.target, "bash -lc " + shlex.quote(command)]
    res = run_proc(argv, timeout=timeout)
    if res.timed_out:
        raise CtlError(f"the remote command timed out after {timeout:g} s: {command[:200]}")
    if res.rc == 255:
        tail = "\n".join(res.err.strip().splitlines()[-5:])[-500:] or "(no stderr)"
        raise CtlError(
            "ssh exited with 255, which usually means the connection was lost (it also covers "
            f"other ssh errors). Last lines of stderr:\n{tail}\n\n" + login_help_text(cfg),
            EXIT_NO_CONNECTION)
    return res


def ssh_for_rsync(cfg: Cfg) -> str:
    return shlex.join(ssh_base(cfg))


def q(text: str) -> str:
    return shlex.quote(text)


# ---------------------------------------------------------------------------- matrix rows
def read_matrix(path: Path) -> list[dict]:
    """Rows of a matrix file the way scripts/carc/sweep.sbatch reads them (comments stripped)."""
    rows = []
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split(None, 4)
        if len(parts) < 4:
            raise CtlError(f"{path}: row '{line}' needs <run> <splits> <effective batch> <config>")
        rows.append({"index": len(rows), "run": parts[0], "splits": parts[1].split(","),
                     "effective_batch": parts[2], "config": parts[3],
                     "overrides": parts[4].split() if len(parts) > 4 else []})
    return rows


# --------------------------------------------------------------------------------- plan
@dataclass(frozen=True)
class Kind:
    script: str
    job_name: str
    partition: str
    gpu: str
    cpus: int
    mem_gb: int
    time: str
    log_pattern: str
    matrix: str | None   # None: not an array job
    trains: bool         # needs a bf16 card with 40 GB or more
    time_min: str | None = None  # default --time-min (None: not asked for)


KINDS = {
    "env": Kind("scripts/carc/env.sbatch", "genrec-env", "debug", "p100", 4, 16, "00:50:00",
                "%x_%j", None, False),
    "rehearsal": Kind("scripts/carc/sweep.sbatch", "genrec-rehearsal", "gpu", ANY40, 8, 32,
                      "00:45:00", "%x_%A_%a", "scripts/carc/matrix_rehearsal.txt", True),
    "sweep": Kind("scripts/carc/sweep.sbatch", "genrec-sweep", "gpu", ANY40, 8, 32, "12:00:00",
                  "%x_%A_%a", "scripts/carc/matrix.txt", True, "03:00:00"),
}
REHEARSAL_SAMPLES = 64
DEFAULT_PER_DEVICE_BATCH = 16  # the same defaults as scripts/carc/sweep.sbatch
DEFAULT_INFER_BATCH = 48
_EXPORT_VALUE = re.compile(r"[A-Za-z0-9._/@+=-]+")


def build_plan(cfg: Cfg, args: argparse.Namespace) -> dict:
    """The complete, checked submission; raises CtlError('refused: ...') listing every problem."""
    kind = KINDS[args.kind]
    problems: list[str] = []
    warnings: list[str] = []
    gpu = args.gpu or kind.gpu
    partition_name = args.partition or kind.partition
    names = partition_name.split(",")
    if len(names) == 1:
        partition = PARTITIONS[partition_name]
    else:  # debug,gpu: a job may start in either, so every limit is the stricter of the two
        listed = [PARTITIONS[n] for n in names]
        partition = Partition(
            min(p.max_minutes for p in listed), frozenset().union(*(p.gpus for p in listed)),
            min(p.user_cpus for p in listed), min(p.user_running for p in listed),
            min(p.user_submitted for p in listed))
    gpus = 1 if args.gpus is None else args.gpus
    cpus = kind.cpus if args.cpus is None else args.cpus
    mem_gb = kind.mem_gb if args.mem_gb is None else args.mem_gb
    time_text = args.time or kind.time
    per_device = args.per_device_batch
    per_device = DEFAULT_PER_DEVICE_BATCH if per_device is None else per_device
    infer_batch = DEFAULT_INFER_BATCH if args.infer_batch is None else args.infer_batch
    for flag, value in (("--per-device-batch", per_device), ("--infer-batch", infer_batch)):
        if value < 1:
            problems.append(f"{flag} must be a positive integer")
    per_device = max(per_device, 1)
    model = gpu_spec(gpu)

    seconds = 0
    try:
        seconds = parse_time(time_text)
    except ValueError as exc:
        problems.append(str(exc))
    minutes = math.ceil(seconds / 60)
    time_min_text = None
    if args.time_min is not None and args.time_min.lower() == "none":
        pass
    elif args.time_min is not None:
        time_min_text = args.time_min
        try:
            min_seconds = parse_time(time_min_text)
        except ValueError as exc:
            problems.append(f"--time-min: {exc}")
        else:
            if seconds and min_seconds > seconds:
                problems.append(f"--time-min {time_min_text} is larger than --time {time_text}")
    elif kind.time_min is not None and seconds > parse_time(kind.time_min):
        time_min_text = kind.time_min  # the default applies only below the limit it is a floor of
    if len(names) > 1 and minutes > PARTITIONS["debug"].max_minutes:
        problems.append(f"--partition {partition_name}: the debug partition allows at most "
                        f"{PARTITIONS['debug'].max_minutes // 60} h, so a job offered to it needs "
                        f"--time of 01:00:00 or less (asked for {time_text}); use --partition gpu")
    elif minutes > partition.max_minutes:
        problems.append(f"time limit {time_text} exceeds the {partition_name} partition maximum of "
                        f"{partition.max_minutes // 60} h")

    if not ({gpu} if gpu != ANY40 else set(ANY40_MODELS)) & partition.gpus:
        problems.append(f"partition {partition_name} has no {gpu} GPUs")
    if gpus < 1 or gpus > model.per_node:
        problems.append(
            f"no Discovery node has {gpus} {gpu} GPUs (at most {model.per_node} per node)")
    elif gpu == "l40s" and gpus > L40S_COMMON_PER_NODE:
        warnings.append("4 l40s on one node exist on a single machine only: expect a long wait")
    if gpus != 1:
        problems.append(f"scripts/carc/*.sbatch train on one GPU per task (asked for {gpus})")
    if cpus < 1 or cpus > model.max_cpus:
        problems.append(f"{cpus} CPUs exceed the {gpu} node maximum of {model.max_cpus}")
    if mem_gb < 1 or mem_gb > model.max_mem_gb:
        problems.append(f"{mem_gb} GB exceed the {gpu} node maximum of {model.max_mem_gb} GB")
    if kind.trains and not (model.bf16 and model.memory_gb >= 40):
        problems.append(f"the {args.kind} recipe needs a bf16 card with at least 40 GB "
                        f"({gpu} has {model.memory_gb} GB{'' if model.bf16 else ', no bf16'}): "
                        "use a40, a100 or l40s")
    if gpu == ANY40:
        warnings.append(f"any40 = --gres=gpu:1 --constraint={ANY40_CONSTRAINT}: counted against "
                        f"the {USER_GPU_CAPS['total']}-GPU total only, not against the per-model "
                        "caps "
                        f"(a40 {USER_GPU_CAPS['a40']}, a100 {USER_GPU_CAPS['a100']}, "
                        f"l40s {USER_GPU_CAPS['l40s']}); the card a task got is in its log")
    if "debug" in names and gpu in ("a40", ANY40):
        warnings.append("debug has a single a40 node (2 GPUs): a job offered to it can start there "
                        "only while one of them is free")
    if gpu == "a100":
        warnings.append("a100 may be the 40 GB or the 80 GB card; its queue was the longest")

    # array and rows
    indices, limit = [0], None
    rows: list[dict] = []
    array_text = None
    if kind.matrix is None:
        if args.array:
            problems.append("the environment job is not an array")
    else:
        matrix_path = REPO / kind.matrix
        try:
            matrix_rows = read_matrix(matrix_path)
        except OSError:
            matrix_rows = []
            problems.append(f"{kind.matrix} not found next to this tool")
        else:
            if not matrix_rows:
                problems.append(f"{kind.matrix} has no rows")
        default_array = f"0-{max(len(matrix_rows) - 1, 0)}" if args.kind == "sweep" else "0"
        array_text = args.array or default_array
        try:
            indices, limit = parse_array(array_text)
        except ValueError as exc:
            problems.append(str(exc))
        for index in indices:
            if index >= len(matrix_rows):
                problems.append(f"array index {index} has no row in {kind.matrix} "
                                f"({len(matrix_rows)} rows)")
        rows = [dict(matrix_rows[i]) for i in indices if i < len(matrix_rows)]

    select = args.select or "epochs"
    override = args.splits_override
    for row in rows:
        splits = [override] if override else row["splits"]
        if not set(splits) <= {"val", "test"}:
            problems.append(f"row {row['index']} ({row['run']}): splits may only be val and test")
        if select == "epochs" and "val" not in splits:
            problems.append(f"row {row['index']} ({row['run']}): selection needs val in the splits")
        effective = row["effective_batch"]
        # the same test as `is_int` in sweep.sbatch: ASCII digits, no leading zero
        if not re.fullmatch(r"[1-9][0-9]*", effective) or int(effective) % per_device:
            problems.append(f"row {row['index']} ({row['run']}): effective batch {effective} is "
                            f"not a positive multiple of the micro-batch {per_device}")
        else:
            row["effective_batch"] = int(effective)
            row["accumulation"] = int(effective) // per_device
        row["splits"] = splits
        row["evaluates_test"] = "test" in splits
        row["overrides"] = " ".join(row["overrides"])

    if kind.matrix is None:
        for flag, value in (("--splits-override", override), ("--select", args.select),
                            ("--per-device-batch", args.per_device_batch),
                            ("--infer-batch", args.infer_batch)):
            if value is not None:
                problems.append(f"{flag} applies to rehearsal and sweep only")
    elif args.kind == "rehearsal" and override:
        problems.append("the rehearsal evaluates val only: --splits-override does not apply")

    n_tasks = len(indices)
    concurrent = min(limit, n_tasks) if limit else n_tasks
    if n_tasks > partition.user_submitted:
        problems.append(f"{n_tasks} tasks exceed the {partition.user_submitted} submitted jobs a "
                        f"user may hold in {partition_name} (every array task counts)")
    if concurrent > partition.user_running:
        problems.append(f"{concurrent} tasks running at once exceed the {partition.user_running} "
                        f"running jobs a user may have in {partition_name}: "
                        f"add %{partition.user_running}")
    if concurrent * gpus > USER_GPU_CAPS["total"]:
        problems.append(f"{concurrent * gpus} GPUs at once exceed the per-user cap of "
                        f"{USER_GPU_CAPS['total']}: throttle the array with %N")
    if gpu in USER_GPU_CAPS and concurrent * gpus > USER_GPU_CAPS[gpu]:
        problems.append(f"{concurrent * gpus} {gpu} GPUs at once exceed the per-user cap of "
                        f"{USER_GPU_CAPS[gpu]}: throttle the array with %{USER_GPU_CAPS[gpu]}")
    if concurrent * cpus > partition.user_cpus:
        problems.append(f"{concurrent * cpus} CPUs at once exceed the per-user cap of "
                        f"{partition.user_cpus}")

    exports: dict[str, str] = {}
    if kind.matrix is not None:
        exports["MATRIX"] = kind.matrix
        if override:
            exports["EVAL_SPLITS_OVERRIDE"] = override
        exports["SELECT_CHECKPOINT"] = select
        if args.kind == "rehearsal":
            exports["INFER_MAX_SAMPLES"] = str(REHEARSAL_SAMPLES)
            exports["DIAG_SAMPLES"] = str(REHEARSAL_SAMPLES)
        exports["PER_DEVICE_BATCH"] = str(per_device)
        exports["INFER_BATCH"] = str(infer_batch)
    if cfg.env:
        exports["GENREC_ENV"] = cfg.env
    if cfg.hf_home:
        exports["HF_HOME"] = cfg.hf_home
    for name, value in exports.items():
        if not _EXPORT_VALUE.fullmatch(value):
            problems.append(f"{name}={value!r} cannot be passed through --export")

    if problems:
        raise CtlError("refused:\n" + "\n".join(f"  - {p}" for p in problems))

    if args.kind == "sweep" and not args.time:
        warnings.append(f"the time limit {time_text} is the default, not derived from a measured "
                        "throughput: pass --time after the rehearsal")
    if time_min_text:
        warnings.append(
            f"--time-min {time_min_text}: the scheduler may start a task with any limit between "
            f"{time_min_text} and {time_text}; such a task can end in TIMEOUT; submitting the same "
            "index again resumes it from the epoch checkpoint (at most one epoch is lost); the "
            f"cost cap is computed on --time {time_text}")
    if select == "none" and kind.matrix is not None:
        warnings.append("SELECT_CHECKPOINT=none: no selection.json, only the last epoch is "
                        "evaluated")
    test_rows = [r["run"] for r in rows if r["evaluates_test"]]
    if test_rows:
        warnings.append(f"{len(test_rows)} task(s) evaluate the test split: {', '.join(test_rows)}")

    gres = [f"--gres=gpu:{gpus}", f"--constraint={ANY40_CONSTRAINT}"] if gpu == ANY40 else [
        f"--gres=gpu:{gpu}:{gpus}"]
    argv = ["sbatch", f"--account={cfg.account}", f"--partition={partition_name}",
            f"--job-name={kind.job_name}", *gres, "--nodes=1",
            f"--cpus-per-task={cpus}", f"--mem={mem_gb}G", f"--time={time_text}"]
    if time_min_text:
        argv.append(f"--time-min={time_min_text}")
    if array_text:
        argv.append(f"--array={array_text}")
    argv.append(f"--output={LOG_DIR}/{kind.log_pattern}.out")
    argv.append("--export=ALL" + "".join(f",{k}={v}" for k, v in exports.items()))
    argv.append(kind.script)

    rate = su_per_minute(cpus, mem_gb, gpu, gpus)
    cap_task = rate * minutes
    return {
        "kind": args.kind, "script": kind.script, "matrix": kind.matrix,
        "account": cfg.account, "partition": partition_name, "gpu": gpu, "gpus_per_node": gpus,
        "nodes": 1, "cpus_per_task": cpus, "mem_gb": mem_gb, "time": time_text,
        "time_min": time_min_text, "time_minutes": minutes, "array": array_text, "tasks": n_tasks,
        "max_concurrent": concurrent,
        "su_per_minute_per_task": num(rate),
        "su_per_minute_all_running": num(rate * concurrent),
        "cap_per_task": num(cap_task), "cap_total": num(cap_task * n_tasks),
        "limits_snapshot": LIMITS_SNAPSHOT,
        "exports": exports, "rows": rows, "warnings": warnings, "argv": argv,
        "command": f"cd {q(cfg.project)} && mkdir -p {LOG_DIR} && " + shlex.join(argv),
    }


# ---------------------------------------------------------------------------- submissions
def read_records(cfg: Cfg) -> list[dict]:
    try:
        lines = cfg.submissions.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    records = []
    for line in lines:
        with contextlib.suppress(ValueError):
            record = json.loads(line)
            if isinstance(record, dict):
                records.append(record)
    return records


def recorded_jobs(cfg: Cfg) -> list[str]:
    return [str(r["job_id"]) for r in read_records(cfg)
            if r.get("event", "submit") == "submit" and r.get("job_id")]


def append_record(cfg: Cfg, record: dict) -> None:
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(cfg.submissions, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


# The code a sweep task runs through. With SELECT_CHECKPOINT=epochs it must be the code that knows
# the selection: an older run_pipeline.sh ignores the variable and would evaluate test for the
# last epoch before any selection exists. With `none` the older code is exactly what pass 1 runs.
SELECTION_FILES = ("scripts/carc/common.sh", "scripts/cloud/run_pipeline.sh",
                   "scripts/cloud/pipeline_tools.py", "src/genrec/sft/train.py")


def preflight_files(plan: dict) -> list[str]:
    """Files whose content on the cluster must equal this checkout before `submit` sends sbatch."""
    files = [plan["script"], *([plan["matrix"]] if plan["matrix"] else [])]
    if plan["matrix"] and plan["exports"].get("SELECT_CHECKPOINT") == "epochs":
        files += SELECTION_FILES
    return files


def preflight_command(cfg: Cfg, plan: dict) -> str:
    files = preflight_files(plan)
    parts = [f"cd {q(cfg.project)} || exit 9"]
    if plan["kind"] != "env":
        env = q(cfg.env) if cfg.env else f'"{DEFAULT_ENV_DIR}"'
        parts.append(f"if [ -f {env}/genrec_env.ok ]; then echo env_ok; else echo env_missing; fi")
    parts.append("sha256sum -- " + " ".join(q(f) for f in files) + " 2>&1")
    parts.append(f"echo {ACTIVE_MARKER}; squeue --me -h -o '%i|%j|%T' 2>&1; echo squeue_rc=$?")
    return "; ".join(parts)


ACTIVE_MARKER = "@@active"
_ACTIVE_JOB = re.compile(r"(\d+)(?:_(\d+)|_\[([0-9,:%-]+)\])?")


def active_conflicts(plan: dict, lines: list[str]) -> list[str]:
    """Tasks still queued or running under this plan's job name whose run directory the plan would
    use again. Two tasks of one index would write the same checkpoints (a resubmission is only for
    tasks that ended). `lines` are the preflight output: the squeue rows follow the marker."""
    if ACTIVE_MARKER not in lines:
        raise CtlError("refused: the queue could not be read before submitting; look at "
                       "`carcctl.py sh -- 'squeue --me'` (or pass --skip-preflight)")
    tail = lines[lines.index(ACTIVE_MARKER) + 1:]
    if "squeue_rc=0" not in tail:
        raise CtlError("refused: `squeue --me` failed before submitting: "
                       f"{' '.join(tail)[-200:]} (or pass --skip-preflight)")
    name = KINDS[plan["kind"]].job_name
    wanted = set(parse_array(plan["array"])[0]) if plan["array"] else {0}
    clashes = []
    for row in tail:
        fields = row.split("|")
        if len(fields) != 3 or fields[1] != name:
            continue
        match = _ACTIVE_JOB.fullmatch(fields[0])
        if not match:  # one of ours, but not a job id this code knows: assume the worst
            clashes.append(f"job {fields[0]} ({fields[2]}, task list not readable)")
            continue
        job, state = match[1], fields[2]
        if plan["kind"] == "env":  # one environment directory: one environment job at a time
            clashes.append(f"job {job} ({state})")
            continue
        if match[2] is not None:  # a running task: 4242_3
            indices = {int(match[2])}
        elif match[3] is not None:  # pending tasks: 4242_[4-8%2]
            try:
                indices = set(parse_array(match[3])[0])
            except ValueError:
                indices = wanted  # unreadable: assume the worst
        else:  # a job without task suffix: any index may be inside
            indices = wanted
        common = sorted(indices & wanted)
        if common:
            clashes.append(f"job {job} ({state}, task(s) {','.join(map(str, common))})")
    return clashes


def preflight(cfg: Cfg, plan: dict) -> None:
    """Refuse a submission whose script, matrix or (with selection) pipeline code on the cluster
    differs from this checkout, or whose environment job has not finished (sweep and rehearsal)."""
    res = remote(cfg, preflight_command(cfg, plan), timeout=60)
    if res.rc == 9:
        raise CtlError(f"refused: the project directory {cfg.project} does not exist on the "
                       "cluster: run `carcctl.py push`")
    lines = res.out.splitlines()
    if plan["kind"] != "env" and "env_ok" not in lines:
        raise CtlError("refused: the environment has no genrec_env.ok marker: submit the "
                       "environment job (`plan env`) and wait for it to succeed")
    remote_hashes = {}
    for line in lines:
        m = re.fullmatch(r"([0-9a-f]{64})\s+\*?(\S+)", line.strip())
        if m:
            remote_hashes[m[2]] = m[1]
    stale = []
    for name in preflight_files(plan):
        local = sha256_file(REPO / name)
        if local is None or remote_hashes.get(name) != local:  # a file missing on both sides too
            stale.append(name)
    if stale:
        raise CtlError(f"refused: {', '.join(stale)} on the cluster differs from this checkout "
                       "(or is missing): run `carcctl.py push` first")
    clashes = active_conflicts(plan, lines)
    if clashes:
        raise CtlError(f"refused: {'; '.join(clashes)} still queued or running under the name "
                       f"{KINDS[plan['kind']].job_name}: a second task on the same run directory "
                       "would corrupt it. Wait for it, cancel it (`carcctl.py cancel`), or submit "
                       "only the indices that ended (--array)")


# --------------------------------------------------------------------------------- commands
def cmd_login_help(cfg: Cfg, args: argparse.Namespace) -> int:
    print(login_help_text(cfg), end="")
    return EXIT_OK


def parse_sections(text: str) -> dict[str, list[str]]:
    """Lines grouped under `@@name` markers."""
    sections: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        if line.startswith("@@"):
            current = line[2:].strip()
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    return sections


CHECK_SCRIPT = """\
echo @@hostname; hostname
echo @@myaccount; myaccount 2>&1 | head -n 12
echo @@myquota; myquota 2>&1 | head -n 20
echo @@squeue; squeue --me 2>&1 | head -n 40
echo @@gpus_free; noderes -f -g -p gpu 2>&1 | head -n 60
echo @@reservations; scontrol show reservation -o 2>&1 | cut -c1-240 | head -n 30
"""


def cmd_check(cfg: Cfg, args: argparse.Namespace) -> int:
    require_master(cfg)
    res = remote(cfg, CHECK_SCRIPT, timeout=180)
    doc = {"connection": "ok", "target": cfg.target, "limits_snapshot": LIMITS_SNAPSHOT,
           "recorded_jobs": recorded_jobs(cfg), **parse_sections(res.out)}
    print(json.dumps(doc, indent=2, ensure_ascii=False))
    return EXIT_OK if res.rc == 0 else EXIT_FAIL


# A guard against accidents, not a security boundary: job creation and cancellation go through
# plan/submit/cancel so that the cap and the approval are recorded. File names that merely end in
# `.sbatch` or contain the word (`sbatch_logs`) pass; a path-qualified `/usr/bin/sbatch` does not.
_FORBIDDEN = re.compile(r"(?<![\w.-])(?:[\w./-]*/)?(sbatch|srun|salloc|stmux|scancel)(?![\w.-])")


def cmd_sh(cfg: Cfg, args: argparse.Namespace) -> int:
    words = args.command
    if not words or not "".join(words).strip():
        raise CtlError("sh needs a command after --", EXIT_USAGE)
    # one word: a whole shell command string; several words: one command with these arguments
    command = words[0] if len(words) == 1 else shlex.join(words)
    hit = _FORBIDDEN.search(command)
    if hit:
        raise CtlError(f"refused: `{hit[1]}` creates or cancels jobs: use plan/submit/cancel, "
                       "which record the cost cap and the approval")
    res = remote(cfg, command, timeout=args.timeout)
    sys.stdout.write(res.out)
    sys.stderr.write(res.err)
    return res.rc


def cmd_plan(cfg: Cfg, args: argparse.Namespace) -> int:
    print(json.dumps(build_plan(cfg, args), indent=2, ensure_ascii=False))
    return EXIT_OK


def cmd_submit(cfg: Cfg, args: argparse.Namespace) -> int:
    plan = build_plan(cfg, args)
    approval = (args.approved_by or "").strip()
    if not approval:
        raise CtlError("refused: submit needs --approved-by TEXT, the user's approval (or the "
                       "standing instruction it rests on) for exactly this plan")
    if not args.skip_preflight:
        preflight(cfg, plan)
        require_master(cfg, again=True)  # the preflight is over: is the connection still ours?
    unsure = ("\nNothing was recorded. If the connection broke after sbatch ran, the job may exist "
              "anyway: look at `carcctl.py sh -- 'squeue --me'` before submitting again.")
    try:
        res = remote(cfg, plan["command"], timeout=120)
    except CtlError as exc:  # timeout or lost connection: the outcome of sbatch is unknown
        raise CtlError(f"{exc}{unsure}", exc.code) from None
    m = re.search(r"Submitted batch job (\d+)", res.out)
    if res.rc != 0 or not m:
        raise CtlError(f"sbatch did not return a job id (exit {res.rc}). "
                       f"Output: {res.text[-500:] or '(none)'}{unsure}")
    job_id = m[1]
    record = {"event": "submit", "time": datetime.now().astimezone().isoformat(timespec="seconds"),
              "job_id": job_id, "kind": plan["kind"], "approved_by": approval, "plan": plan,
              "preflight": "skipped" if args.skip_preflight else "passed",
              "sbatch_output": res.out.strip()}
    try:
        append_record(cfg, record)
    except OSError as exc:  # the job exists: say so, loudly, with what is needed to find it again
        raise CtlError(
            f"job {job_id} WAS submitted ({plan['kind']}, cap {plan['cap_total']} SU, approved by "
            f"{approval!r}) but could not be recorded in {cfg.submissions}: {exc.strerror}. "
            f"`carcctl.py cancel` refuses unrecorded jobs: use `scancel {job_id}` by hand if it "
            "has to be stopped.") from None
    print(json.dumps({"job_id": job_id, "kind": plan["kind"], "cap_total": plan["cap_total"],
                      "approved_by": approval, "recorded_in": str(cfg.submissions)},
                     indent=2, ensure_ascii=False))
    return EXIT_OK


_JOB_ID = re.compile(r"\d+(?:_\d+)?")


def cmd_cancel(cfg: Cfg, args: argparse.Namespace) -> int:
    if not _JOB_ID.fullmatch(args.job):
        raise CtlError(f"job id '{args.job}' must look like 123 or 123_4", EXIT_USAGE)
    base = args.job.split("_")[0]
    if base not in recorded_jobs(cfg):
        raise CtlError(f"refused: job {base} was not submitted through `submit` (see "
                       f"{cfg.submissions}); cancel it by hand if it is really yours")
    require_master(cfg, again=True)
    res = remote(cfg, f"scancel {args.job}", timeout=60)
    if res.rc != 0:
        raise CtlError(f"scancel failed (exit {res.rc}): {res.text[-300:]}")
    print(f"cancelled {args.job}")
    try:
        append_record(cfg, {"event": "cancel", "time": datetime.now().astimezone().isoformat(
            timespec="seconds"), "job_id": args.job})
    except OSError as exc:  # the job is cancelled; only the note about it is missing
        print(f"carcctl: warning: the cancellation could not be recorded: {exc.strerror}",
              file=sys.stderr)
    return EXIT_OK


def status_script(cfg: Cfg) -> str:
    """Light shell only (the login node is not for Python): one block per run directory."""
    return f"""\
cd {q(cfg.project)} || exit 9
for d in outputs/sft/*/; do
  [ -d "$d" ] || continue
  r=$(basename "$d")
  c=outputs/candidates/$r
  echo "@@run $r"
  printf 'progress='; head -c 4000 "$d/progress.json" 2>/dev/null | tr '\\n' ' '; echo
  printf 'step='; head -n 1 "$d/logs/current_step" 2>/dev/null; echo
  printf 'summary=%s\\n' "$([ -f "$d/summary.json" ] && echo yes || echo no)"
  printf 'selection=%s\\n' "$([ -f "$d/selection.json" ] && echo yes || echo no)"
  printf 'val=%s\\n' "$([ -f "$c/val.metrics.json" ] && echo yes || echo no)"
  printf 'test=%s\\n' "$([ -f "$c/test.metrics.json" ] && echo yes || echo no)"
  printf 'epochs_val='
  for f in "$c"/epochs/*/val.metrics.json; do
    [ -f "$f" ] && basename "$(dirname "$f")"
  done | sort -n | tr '\\n' ' '
  echo
done
"""


def parse_runs(text: str) -> dict[str, dict]:
    runs: dict[str, dict] = {}
    current = None
    for line in text.splitlines():
        if line.startswith("@@run "):
            current = runs.setdefault(line[6:].strip(), {})
            continue
        key, sep, value = line.partition("=")
        if current is None or not sep:
            continue
        value = value.strip()
        if key == "progress":
            try:
                current["progress"] = json.loads(value) if value else None
            except ValueError:
                current["progress"] = None
        elif key == "step":
            current["step"] = value.split()[0] if value else None
        elif key == "epochs_val":
            current["epochs_val"] = [int(x) for x in value.split() if x.isdigit()]
        elif key in ("summary", "selection", "val", "test"):
            current[key] = value == "yes"
    return runs


def elapsed_minutes(text: str) -> float | None:
    m = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d+):(\d+)(?:\.\d+)?", text.strip())
    if not m:
        return None
    return ((int(m[1] or 0) * 24 + int(m[2])) * 60 * 60 + int(m[3]) * 60 + int(m[4])) / 60


def parse_sacct(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        fields = line.split("|")
        if len(fields) < 6:
            continue
        names = ("job", "name", "state", "exit", "elapsed", "alloc")
        row = dict(zip(names, fields[:6], strict=True))
        billing = re.search(r"billing=(\d+(?:\.\d+)?)", row["alloc"])
        minutes = elapsed_minutes(row["elapsed"])
        if billing and minutes is not None:
            row["su_per_minute"] = num(float(billing[1]))
            row["su_estimate"] = num(float(billing[1]) * minutes)
        rows.append(row)
    return rows


BAD_TASK_STATES = ("TIMEOUT", "FAILED", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "CANCELLED")


def failed_tasks(records: list[dict], sacct: list[dict]) -> list[dict]:
    """Per recorded sweep/rehearsal submission: the array tasks that ended badly (sacct rows
    `<job>_<index>`) and the `submit` command that runs exactly those indices again."""
    states: dict[str, dict[int, str]] = {}
    for row in sacct:
        m = re.fullmatch(r"(\d+)_(\d+)", row["job"])
        state = row["state"].split()[0] if row["state"].strip() else ""
        if m and state in BAD_TASK_STATES:
            states.setdefault(m[1], {})[int(m[2])] = state
    subs = [r for r in records if r.get("event", "submit") == "submit" and r.get("job_id")
            and isinstance(r.get("plan"), dict) and r["plan"].get("array")]
    out = []
    for pos, rec in enumerate(subs):
        plan, job = rec["plan"], str(rec["job_id"])
        if rec.get("kind", plan.get("kind")) not in ("sweep", "rehearsal"):
            continue
        later: set[int] = set()  # indices a later submission of the same matrix runs again
        for other in subs[pos + 1:]:
            if other["plan"].get("matrix") == plan.get("matrix"):
                with contextlib.suppress(ValueError):
                    later.update(parse_array(other["plan"]["array"])[0])
        bad = {i: s for i, s in sorted(states.get(job, {}).items()) if i not in later}
        if not bad:
            continue
        limit = ""
        with contextlib.suppress(ValueError):
            limit = f"%{parse_array(plan['array'])[1]}" if "%" in plan["array"] else ""
        array = ",".join(str(i) for i in bad) + limit
        cmd = ["submit", plan["kind"], "--gpu", plan["gpu"], "--partition", plan["partition"],
               "--time", plan["time"], "--time-min", plan.get("time_min") or "none",
               "--mem-gb", str(plan["mem_gb"]), "--cpus", str(plan["cpus_per_task"]),
               "--array", array]
        exports = plan.get("exports", {})
        for flag, key in (("--select", "SELECT_CHECKPOINT"),
                          ("--splits-override", "EVAL_SPLITS_OVERRIDE"),
                          ("--per-device-batch", "PER_DEVICE_BATCH"),
                          ("--infer-batch", "INFER_BATCH")):
            if key in exports:
                cmd += [flag, exports[key]]
        cmd += ["--approved-by", "<who approved this resubmission>"]
        out.append({"job": job, "kind": plan["kind"], "tasks": {str(i): s for i, s in bad.items()},
                    "array": array,
                    "command": "scripts/carc/carcctl.py " + shlex.join(cmd)})
    return out


def cmd_status(cfg: Cfg, args: argparse.Namespace) -> int:
    require_master(cfg)
    # What the cluster did not answer is reported as a warning, never as "no jobs" or "no runs".
    doc: dict = {"squeue": [], "sacct": [], "runs": {}, "warnings": []}
    warnings = doc["warnings"]
    res = remote(cfg, "squeue --me -h -o '%i|%j|%T|%M|%l|%P|%R'", timeout=60)
    unread = 0
    for line in res.out.splitlines():
        fields = line.split("|")
        if len(fields) == 7:
            doc["squeue"].append(dict(zip(
                ("job", "name", "state", "elapsed", "limit", "partition", "reason"), fields,
                strict=True)))
        elif line.strip():
            unread += 1
    if res.rc != 0:
        warnings.append(f"squeue failed (exit {res.rc}): the queue below may be incomplete: "
                        f"{res.text[-200:]}")
    if unread:
        warnings.append(f"{unread} line(s) of the squeue output could not be read")
    jobs = recorded_jobs(cfg)[-20:]
    doc["recorded_jobs"] = jobs
    if jobs:
        res = remote(cfg, "sacct -X -P -n -j " + ",".join(jobs)
                     + " -o JobID,JobName,State,ExitCode,Elapsed,AllocTRES", timeout=60)
        doc["sacct"] = parse_sacct(res.out)
        doc["su_estimate_total"] = num(sum(r.get("su_estimate", 0) for r in doc["sacct"]))
        if res.rc != 0 or (res.out.strip() and not doc["sacct"]):
            warnings.append(f"sacct gave no usable answer (exit {res.rc}): {res.text[-200:]}")
    doc["resubmit"] = failed_tasks(read_records(cfg), doc["sacct"])
    res = remote(cfg, status_script(cfg), timeout=60)
    if res.rc == 9:
        warnings.append(f"the project directory {cfg.project} does not exist on the cluster "
                        "(run `carcctl.py push`): no run directories could be read")
    elif res.rc != 0:
        warnings.append(f"reading the run directories failed (exit {res.rc}): {res.text[-200:]}")
    doc["runs"] = parse_runs(res.out)
    if args.json:
        print(json.dumps(doc, indent=2, ensure_ascii=False))
        return EXIT_OK
    print(f"queue: {len(doc['squeue'])} job(s)")
    for row in doc["squeue"]:
        print(f"  {row['job']:<14} {row['name']:<18} {row['state']:<10} {row['elapsed']:>10} "
              f"of {row['limit']:<10} {row['partition']} {row['reason']}")
    if doc["sacct"]:
        print(f"recorded jobs (estimated service units so far: {doc['su_estimate_total']}, "
              "billing x elapsed):")
        for row in doc["sacct"]:
            print(f"  {row['job']:<14} {row['name']:<18} {row['state']:<12} exit {row['exit']:<5} "
                  f"{row['elapsed']:>10} ~{row.get('su_estimate', '?')} SU")
    for item in doc["resubmit"]:
        listed = ", ".join(f"{i} {st}" for i, st in item["tasks"].items())
        print(f"job {item['job']} ({item['kind']}): tasks that did not finish: {listed}")
        print("  to run exactly these indices again (the same options; nothing is sent by "
              f"status):\n    {item['command']}")
    for warning in warnings:
        print(f"WARNING: {warning}")
    print(f"runs: {len(doc['runs'])}")
    for name, run in doc["runs"].items():
        p = run.get("progress") or {}
        where = (f"{p.get('state')} {p.get('stage')} epoch {p.get('epoch')}/{p.get('epochs')} "
                 f"step {p.get('step')}/{p.get('total_steps')} {p.get('samples_per_s')} samples/s"
                 if p else "no progress.json")
        print(f"  {name:<28} {where}")
        print(f"  {'':<28} step={run.get('step') or '-'} val_epochs={run.get('epochs_val')} "
              f"selection={'yes' if run.get('selection') else 'no'} "
              f"val={'yes' if run.get('val') else 'no'} test={'yes' if run.get('test') else 'no'} "
              f"summary={'yes' if run.get('summary') else 'no'}")
    return EXIT_OK


def logs_command(cfg: Cfg, job: str, lines: int) -> str:
    return (
        f"cd {q(cfg.project)} || exit 9; "
        f"f=$(ls -t {LOG_DIR}/*_{job}.out {LOG_DIR}/*_{job}_*.out 2>/dev/null | head -n 1); "
        f'if [ -z "$f" ]; then echo "no log file for job {job}" >&2; exit 4; fi; '
        f'echo "== $f"; tail -n {lines} "$f" | tr "\\r" "\\n" | tail -n {lines} | cut -c1-500'
    )


def cmd_logs(cfg: Cfg, args: argparse.Namespace) -> int:
    if not _JOB_ID.fullmatch(args.job):
        raise CtlError(f"job id '{args.job}' must look like 123 or 123_4", EXIT_USAGE)
    res = remote(cfg, logs_command(cfg, args.job, max(1, min(args.lines, 2000))), timeout=60)
    sys.stdout.write(res.out)
    if res.rc != 0:
        raise CtlError(res.text or f"could not read the log of job {args.job} (exit {res.rc})")
    return EXIT_OK


WEIGHT_DIRS = ("ckpt_*", "epoch_*", "stage_*", "last", "selected")  # checkpoints of a run
# `*.tmp`: the trainer and the pipeline write a directory as `<name>.tmp` and rename it, so an
# unfinished or abandoned `last.tmp` / `selected.tmp` holds a full set of weights as well.
WEIGHT_FILES = ("*.safetensors", "optimizer.pt", "*.tmp")
RSYNC_TIMEOUT = 120


def rsync_argv(cfg: Cfg, source: str, dest: str, excludes=(), *, dry_run: bool = False,
               stats: bool = False, checksum: bool = False) -> list[str]:
    """rsync -rlt only: no -a, no permission/owner/group flags, never --delete.

    `checksum` compares file contents instead of size + mtime. The bundle is built with one fixed
    mtime for every file (byte-reproducible archives), so a changed file of unchanged size would
    otherwise be skipped for good.
    """
    argv = [cfg.rsync_bin, "-rlt", f"--timeout={RSYNC_TIMEOUT}", "-e", ssh_for_rsync(cfg)]
    if checksum:
        argv.append("--checksum")
    if stats:
        argv.append("--stats")
    if dry_run:
        argv += ["--dry-run", "--itemize-changes"]
    argv += [f"--exclude={pattern}" for pattern in excludes]
    return [*argv, source, dest]


def cmd_pull(cfg: Cfg, args: argparse.Namespace) -> int:
    root = cfg.out_root / "outputs" / "carc"
    remote_root = f"{cfg.target}:{cfg.project}"
    jobs = [
        ("sft", f"{remote_root}/outputs/sft/", root / "sft", (*WEIGHT_DIRS, *WEIGHT_FILES)),
        ("candidates", f"{remote_root}/outputs/candidates/", root / "candidates",
         WEIGHT_FILES if args.with_candidates else ("*.parquet", *WEIGHT_FILES)),
        ("slurm_logs", f"{remote_root}/{LOG_DIR}/", root / LOG_DIR, ()),
    ]
    report, failed = [], False
    for name, source, dest, excludes in jobs:
        # an rsync can run for 30 minutes: a dead master must stop the next one before it is sent
        require_master(cfg, again=True)
        dest.mkdir(parents=True, exist_ok=True)
        res = run_proc(rsync_argv(cfg, source, f"{dest}/", excludes), timeout=1800)
        # rsync says `change_dir "<dir>" failed: No such file or directory` for a missing source
        # directory; a file that vanished in the middle of a transfer is a real failure
        missing = res.rc == 23 and "change_dir" in res.err and "No such file" in res.err
        report.append({"what": name, "to": str(dest), "rc": res.rc,
                       "state": "missing on the cluster" if missing else
                       ("ok" if res.rc == 0 else "failed")})
        if res.rc != 0 and not missing:
            failed = True
            sys.stderr.write(f"rsync {name} failed (exit {res.rc}): {res.text[-300:]}\n")
    print(json.dumps({"pulled": report, "with_candidates": args.with_candidates}, indent=2))
    return EXIT_FAIL if failed else EXIT_OK


def cmd_push(cfg: Cfg, args: argparse.Namespace) -> int:
    require_master(cfg)  # before the (slow) local packing: without a connection nothing is done
    pack = REPO / "scripts" / "cloud" / "pack_bundle.sh"
    bundle = cfg.state_dir / "genrec_cloud_bundle.tar.gz"
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OUT=str(bundle))
    res = run_proc(["bash", str(pack)], timeout=600, cwd=REPO, env=env)
    if res.rc != 0:
        raise CtlError(f"pack_bundle.sh failed (exit {res.rc}): {res.text[-800:]}")
    stage = cfg.state_dir / "stage"
    source = stage / "genrec_cloud"  # the bundle's only top-level directory; siblings are not ours
    if stage.is_symlink() or source.is_symlink() or (stage.exists() and not stage.is_dir()):
        raise CtlError(f"{stage} must be a plain directory: remove or rename it by hand")
    if source.exists():
        shutil.rmtree(source)
    stage.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle) as tar:
        tar.extractall(stage, filter="data")
    if not source.is_dir():
        raise CtlError(f"the bundle has no genrec_cloud/ directory: {bundle}")
    require_master(cfg, again=True)  # the packing above took a while
    argv = rsync_argv(cfg, f"{source}/", f"{cfg.target}:{cfg.project}/", dry_run=args.dry_run,
                      stats=True, checksum=True)
    res = run_proc(argv, timeout=1800)
    if res.rc != 0:
        raise CtlError(f"rsync failed (exit {res.rc}): {res.text[-500:]}")
    if not args.dry_run:
        mk = remote(cfg, f"mkdir -p {q(cfg.project)}/{LOG_DIR}", timeout=60)
        if mk.rc != 0:
            raise CtlError(f"could not create {LOG_DIR}/ on the cluster: {mk.text[-300:]}")
    print("\n".join(res.out.splitlines()[-25:]))
    if args.dry_run:
        print("dry run: nothing was changed on the cluster")
    else:
        print(f"pushed {source} to {cfg.target}:{cfg.project}/ (no --delete: nothing was removed)")
    return EXIT_OK


# ----------------------------------------------------------------------------------- cli
def add_plan_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("kind", choices=sorted(KINDS))
    p.add_argument("--gpu", choices=[*sorted(GPUS), ANY40],
                   help="GPU model; any40 = any 40 GB+ card (a40, l40s or a100). Default: "
                        "any40 for rehearsal and sweep, p100 for env")
    p.add_argument("--gpus", type=int, help="GPUs per task (the scripts use exactly 1)")
    p.add_argument("--partition", choices=[*sorted(PARTITIONS), DEBUG_LIST],
                   metavar="PARTITION",
                   help=f"gpu or debug; '{DEBUG_LIST}' offers a job of at most 1 hour to both")
    p.add_argument("--time", help="HH:MM:SS or D-HH:MM:SS")
    p.add_argument("--time-min", help="HH:MM:SS or D-HH:MM:SS, at most --time: the scheduler may "
                   "start a task with any limit between this and --time (sbatch --time-min). "
                   "Default: 03:00:00 for sweep, none otherwise; 'none' switches it off")
    p.add_argument("--array", help="Slurm array spec, e.g. 0-8, 0,4, 0-8%%3 (sweep: all rows)")
    p.add_argument("--splits-override", choices=["val"],
                   help="evaluate only val whatever the rows say (EVAL_SPLITS_OVERRIDE)")
    p.add_argument("--select", choices=["epochs", "none"], help="SELECT_CHECKPOINT [epochs]")
    p.add_argument("--mem-gb", type=int)
    p.add_argument("--cpus", type=int)
    p.add_argument("--per-device-batch", type=int, help=f"[{DEFAULT_PER_DEVICE_BATCH}]")
    p.add_argument("--infer-batch", type=int, help=f"[{DEFAULT_INFER_BATCH}]")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="carcctl.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", help="configuration file [$CARCCTL_DIR/config.env]")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("login-help", help="print the login command for the user")
    sub.add_parser("check", help="connection, account, quota, queue, free GPUs (JSON)")
    p = sub.add_parser("sh", help="run one command remotely in a login shell (one argument: a "
                                  "shell command string; several: one command and its arguments)")
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("command", nargs=argparse.REMAINDER)
    p = sub.add_parser("push", help="pack the bundle and rsync it to the project directory")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("plan", help="the exact submission command and its cost cap")
    add_plan_args(p)
    p = sub.add_parser("submit", help="plan, then submit and record (needs --approved-by)")
    add_plan_args(p)
    p.add_argument("--approved-by", help="who or what approved exactly this submission")
    p.add_argument("--skip-preflight", action="store_true",
                   help="skip the remote check of scripts and environment (only if it is broken)")
    p = sub.add_parser("status", help="queue, recorded jobs and per-run progress")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("logs", help="tail of a job's log file")
    p.add_argument("job", help="123 or 123_4 (array task)")
    p.add_argument("-n", "--lines", type=int, default=40)
    p = sub.add_parser("pull", help="results into outputs/carc/ (weights are never fetched)")
    p.add_argument("--with-candidates", action="store_true",
                   help="include the candidate parquet files")
    p = sub.add_parser("cancel", help="scancel a job recorded by submit")
    p.add_argument("job", help="123 or 123_4")
    return ap


COMMANDS = {
    "login-help": cmd_login_help, "check": cmd_check, "sh": cmd_sh, "push": cmd_push,
    "plan": cmd_plan, "submit": cmd_submit, "status": cmd_status, "logs": cmd_logs,
    "pull": cmd_pull, "cancel": cmd_cancel,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "sh" and args.command[:1] == ["--"]:
        args.command = args.command[1:]
    try:
        cfg = load_cfg(args.config)
        return COMMANDS[args.cmd](cfg, args)
    except CtlError as exc:
        print(f"carcctl: {exc}", file=sys.stderr)
        return exc.code


if __name__ == "__main__":
    sys.exit(main())
