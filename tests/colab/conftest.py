"""Fixtures for the Colab tooling tests: a temporary repository with stub pipeline scripts."""

from __future__ import annotations

import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
COLAB_DIR = REPO / "scripts" / "colab"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


STUB_PIPELINE = r"""#!/usr/bin/env bash
# stub of scripts/cloud/run_pipeline.sh: records argv/env, behaves according to $STUB_DIR/behave_<run>
cfg="$1"; shift
run=""
for a in "$@"; do case "$a" in output_dir=*) run="${a#output_dir=}"; run="${run##*/}" ;; esac; done
{
  echo "RUN=$run CFG=$cfg ARGS=$*"
  echo "ENV RUN=$run PYTHON=$PYTHON HF_HOME=$HF_HOME EVAL_SPLITS=$EVAL_SPLITS INFER_BATCH=$INFER_BATCH" \
       "REUSE=${REUSE_STAGES_FROM-unset} MAXS=${INFER_MAX_SAMPLES-unset} DIAG=${DIAG_SAMPLES-unset}" \
       "BEAMS=${NUM_BEAMS-unset} SELECT=${SELECT_CHECKPOINT-unset} SMETRIC=${SELECT_METRIC-unset}" \
       "PGRP=$(ps -o pgid= -p $$ | tr -d ' ')"
} >>"$STUB_LOG"
mkdir -p "outputs/sft/$run/last" "outputs/sft/$run/stage_a" "outputs/sft/$run/ckpt_a" "outputs/sft/$run/epoch_1"
echo '{}' >"outputs/sft/$run/summary.json"
if [ "${SELECT_CHECKPOINT-}" = epochs ]; then  # the files the real pipeline writes with selection on
  cand="outputs/candidates/$run"
  mkdir -p "outputs/sft/$run/selected" "outputs/sft/$run/diagnostics_selected" "$cand/epochs/1" "$cand/selected"
  echo w >"outputs/sft/$run/selected/model.safetensors"
  echo '{"selected": {"epoch": 1}, "metric": "'"${SELECT_METRIC:-HR@50}"'"}' >"outputs/sft/$run/selection.json"
  echo '{}' >"outputs/sft/$run/diagnostics_selected/diagnostics.json"
  for f in "$cand/val.metrics.json" "$cand/epochs/1/val.metrics.json" "$cand/selected/val.metrics.json"; do
    echo '{"HR@50": 0.1}' >"$f"
  done
fi
behave="$(cat "$STUB_DIR/behave_$run" 2>/dev/null || echo ok)"
case "$behave" in
  ok) exit 0 ;;
  fail*) exit "${behave#fail }" ;;
  stubborn)
    ( trap '' TERM; exec sleep 300 ) &
    echo $! >"$STUB_DIR/child_$run"
    echo $$ >"$STUB_DIR/pipeline_$run"
    sleep 300
    exit 0 ;;
  sleep*)
    sleep 300 &
    echo $! >"$STUB_DIR/child_$run"
    echo $$ >"$STUB_DIR/pipeline_$run"
    sleep "${behave#sleep }"
    exit 0 ;;
esac
"""

STUB_COLLECT = r"""#!/usr/bin/env bash
mkdir -p "$(dirname "$OUT")"
echo "packed $RUN_NAMES" >"$OUT"
echo "COLLECT RUN_NAMES=$RUN_NAMES OUT=$OUT" >>"$STUB_LOG"
"""

GOOD_JOB = "RUN={run}\nCONFIG=configs/a.yaml\n"


class VM:
    """A fake VM: temporary repo + control directory + stub pipeline."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.repo = root / "repo"
        self.ctl = root / "ctl"
        self.env_dir = root / "env"
        self.stub_dir = root / "stub"
        self.log = root / "stub.log"
        for d in (self.repo / "scripts" / "colab", self.repo / "scripts" / "cloud",
                  self.repo / "configs", self.ctl / "queue", self.stub_dir):
            d.mkdir(parents=True, exist_ok=True)
        (self.repo / "configs" / "a.yaml").write_text("seed: 1\n")
        for name in ("vm_queue.sh", "kernel_launcher.py", "vm_status.py"):
            shutil.copy(COLAB_DIR / name, self.repo / "scripts" / "colab" / name)
        for name, body in (("run_pipeline.sh", STUB_PIPELINE), ("collect_results.sh", STUB_COLLECT)):
            path = self.repo / "scripts" / "cloud" / name
            path.write_text(body)
            path.chmod(0o755)
        self.log.write_text("")
        self.procs: list[subprocess.Popen] = []

    @property
    def env(self) -> dict:
        env = dict(os.environ)
        env.update(GENREC_REPO=str(self.repo), GENREC_CTL=str(self.ctl), GENREC_ENV=str(self.env_dir),
                   HF_HOME=str(self.root / "hf"), STUB_LOG=str(self.log), STUB_DIR=str(self.stub_dir))
        return env

    def job(self, name: str, text: str | None = None, **kw) -> Path:
        path = self.ctl / "queue" / name
        run = name.split("_", 1)[1].removesuffix(".job")
        path.write_text(text if text is not None else GOOD_JOB.format(run=run) +
                        "".join(f"{k}={v}\n" for k, v in kw.items()))
        return path

    def use_real_collect(self) -> None:
        """Replace the stub packer by the real scripts/cloud/collect_results.sh."""
        shutil.copy(REPO / "scripts" / "cloud" / "collect_results.sh",
                    self.repo / "scripts" / "cloud" / "collect_results.sh")

    def behave(self, run: str, what: str) -> None:
        (self.stub_dir / f"behave_{run}").write_text(what)

    def session(self, text: str) -> None:
        (self.ctl / "session.env").write_text(text)

    def run_queue(self, timeout: float = 30) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(self.repo / "scripts/colab/vm_queue.sh")], env=self.env,
                              capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)

    def start_queue(self) -> subprocess.Popen:
        proc = subprocess.Popen(["bash", str(self.repo / "scripts/colab/vm_queue.sh")], env=self.env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, start_new_session=True)
        self.procs.append(proc)
        return proc

    def stub_lines(self) -> list[str]:
        return [ln for ln in self.log.read_text().splitlines() if ln.startswith("RUN=")]

    def env_lines(self) -> list[str]:
        return [ln for ln in self.log.read_text().splitlines() if ln.startswith("ENV ")]

    def marker(self, job: str, state: str) -> str | None:
        p = self.ctl / "queue" / f"{job}.{state}"
        return p.read_text().strip() if p.exists() else None

    def wait_for(self, predicate, timeout: float = 15.0, what: str = "condition") -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        raise AssertionError(f"timed out waiting for {what}")

    def cleanup(self) -> None:
        for proc in self.procs:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                proc.wait()
        for pattern in ("child_*", "pipeline_*"):
            for f in self.stub_dir.glob(pattern):
                try:
                    os.kill(int(f.read_text().strip()), signal.SIGKILL)
                except (OSError, ValueError):
                    pass


NO_COLAB = "/nonexistent/colab-the-real-cli-must-not-run-in-tests"


@pytest.fixture(autouse=True)
def _never_the_real_colab(monkeypatch):
    """colabctl falls back to `colab` on PATH when COLAB_BIN is unset, and that CLI is signed in to a paid
    account.  Every test starts with COLAB_BIN pointing at nothing; the ones that need a CLI set their own
    fake (the `env` fixture of test_colabctl.py)."""
    monkeypatch.setenv("COLAB_BIN", NO_COLAB)


@pytest.fixture
def vm(tmp_path):
    machine = VM(tmp_path)
    yield machine
    machine.cleanup()


def autopull_processes(under: str) -> list[tuple[int, str]]:
    """(pid, COLABCTL_DIR) of live `colabctl.py autopull` processes whose COLABCTL_DIR starts with `under`."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes()
            if b"colabctl.py" not in cmdline or b"autopull" not in cmdline:
                continue
            for item in (entry / "environ").read_bytes().split(b"\0"):
                if item.startswith(b"COLABCTL_DIR=") and item[13:].decode(errors="replace").startswith(under):
                    found.append((int(entry.name), item[13:].decode(errors="replace")))
        except OSError:
            continue
    return found


def _outputs_snapshot() -> dict:
    """name -> newest mtime (ns) of everything below it, for the entries directly under outputs/sft and
    outputs/candidates of the real repository."""
    snap = {}
    for sub in ("sft", "candidates"):
        base = REPO / "outputs" / sub
        if not base.is_dir():
            continue
        for entry in base.iterdir():
            newest = entry.lstat().st_mtime_ns
            if entry.is_dir() and not entry.is_symlink():
                for root, dirs, files in os.walk(entry):
                    for name in (*dirs, *files):
                        newest = max(newest, os.lstat(os.path.join(root, name)).st_mtime_ns)
            snap[f"{sub}/{entry.name}"] = newest
    return snap


@pytest.fixture(scope="session", autouse=True)
def _session_hygiene(tmp_path_factory):
    """After the session: the real repository's outputs/ is as it was (a stub pipeline run with a relative
    path writes there), and no detached autopull of a test is left running."""
    before = _outputs_snapshot()
    yield
    after = _outputs_snapshot()
    touched = sorted(k for k in after if before.get(k) != after[k])
    assert not touched, f"tests wrote into the real repository: outputs/{touched}"
    base = str(tmp_path_factory.getbasetemp())
    deadline = time.time() + 5
    left = autopull_processes(base)
    while left and time.time() < deadline:
        time.sleep(0.1)
        left = autopull_processes(base)
    for pid, _ in left:
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass
    assert not left, f"autopull processes of the tests are still alive: {left}"
