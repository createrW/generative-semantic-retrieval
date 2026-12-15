"""Fixtures for the carcctl tests: a temporary repository, state directory and fake ssh/rsync."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shlex
import shutil
import stat
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ctl = load_module("carcctl_under_test", ROOT / "scripts/carc/carcctl.py")

# Made-up identifiers: none of them belongs to a real account or cluster.
HOST, USER, ACCOUNT = "login.example.invalid", "tester", "acct_demo"
PROJECT = "/srv/example/genrec_project"
ENV_DIR, HF_DIR = "/srv/example/envs/genrec", "/srv/example/hf"

MATRIX = """\
# test matrix
alpha  val,test  256  configs/a.yaml
beta   val       512  configs/a.yaml  stages.1.lr=2.0e-4            # sensitivity row
gamma  val,test  256  configs/b.yaml  +stages.0.save_every_epoch=true
"""
REHEARSAL = "rehearsal  val  64  configs/a.yaml  data.max_train_samples=4096 stages.1.epochs=2\n"
PACK_STUB = """\
#!/usr/bin/env bash
set -euo pipefail
tmp="$(mktemp -d)"
mkdir -p "$tmp/genrec_cloud/scripts" "$tmp/genrec_cloud/data"
echo hello >"$tmp/genrec_cloud/scripts/a.sh"
echo data >"$tmp/genrec_cloud/data/x.txt"
mkdir -p "$(dirname "$OUT")"
tar -C "$tmp" -czf "$OUT" genrec_cloud
rm -rf "$tmp"
echo "bundle: $OUT"
"""


class Fake:
    """Scenario builder and call-log reader for the fake executables."""

    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.rules: list[dict] = []
        self.save()

    def rule(self, match: str, *responses, prog: str = "ssh") -> Fake:
        self.rules.append({"match": match, "prog": prog, "responses": list(responses)})
        self.save()
        return self

    def save(self) -> None:
        (self.dir / "scenario.json").write_text(json.dumps({"rules": self.rules}))

    def calls(self, prog: str | None = None) -> list[dict]:
        path = self.dir / "calls.jsonl"
        if not path.exists():
            return []
        out = [json.loads(line) for line in path.read_text().splitlines()]
        return [c for c in out if prog is None or c["prog"] == prog]

    def remote_commands(self) -> list[str]:
        """Inner command of every `bash -lc` call (the `-O check` calls are not included)."""
        out = []
        for call in self.calls("ssh"):
            if "-O" in call["argv"]:
                continue
            words = shlex.split(call["argv"][-1])
            assert words[:2] == ["bash", "-lc"] and len(words) == 3, call["argv"]
            out.append(words[2])
        return out


@pytest.fixture(autouse=True)
def _never_reach_a_real_cluster(tmp_path, monkeypatch):
    """Default every test to blocked executables and an empty state directory.

    The `env` fixture replaces them with fakes. A test that forgot it can therefore neither run a
    real ssh/rsync nor read the repository's real `.carc/` directory.
    """
    monkeypatch.setenv("CARC_SSH_BIN", str(tmp_path / "blocked" / "ssh"))
    monkeypatch.setenv("CARC_RSYNC_BIN", str(tmp_path / "blocked" / "rsync"))
    monkeypatch.setenv("CARCCTL_DIR", str(tmp_path / "unused_state"))
    monkeypatch.delenv("CARC_CONFIG", raising=False)


@pytest.fixture(name="ctl")
def ctl_module():
    return ctl


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def env(tmp_path, monkeypatch, capsys):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("ssh", "rsync"):
        target = bindir / name
        shutil.copy(HERE / "fake_remote.py", target)
        target.chmod(target.stat().st_mode | stat.S_IXUSR)
    fake_dir = tmp_path / "fake"
    fake_dir.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    out_root = tmp_path / "out"
    repo = tmp_path / "repo"
    (repo / "scripts/carc").mkdir(parents=True)
    (repo / "scripts/cloud").mkdir(parents=True)
    (repo / "scripts/carc/env.sbatch").write_text("#!/bin/bash\n# environment job\n")
    (repo / "scripts/carc/sweep.sbatch").write_text("#!/bin/bash\n# sweep\n")
    (repo / "scripts/carc/matrix.txt").write_text(MATRIX)
    (repo / "scripts/carc/matrix_rehearsal.txt").write_text(REHEARSAL)
    (repo / "scripts/cloud/pack_bundle.sh").write_text(PACK_STUB)
    for name in ctl.SELECTION_FILES:  # the pipeline code a selecting submission depends on
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(f"# {name}\n")
    config = state / "config.env"
    config.write_text(
        "# made-up values for the tests\n"
        f"CARC_HOST={HOST}\nCARC_USER={USER}\nCARC_ACCOUNT={ACCOUNT}\n"
        f"CARC_SOCKET={tmp_path / 'ctl.sock'}\nCARC_PROJECT_DIR={PROJECT}\n"
        f"CARC_ENV={ENV_DIR}\nCARC_HF_HOME={HF_DIR}\n"
    )
    monkeypatch.setenv("CARCCTL_DIR", str(state))
    monkeypatch.setenv("CARCCTL_OUTPUT_ROOT", str(out_root))
    monkeypatch.setenv("CARC_SSH_BIN", str(bindir / "ssh"))
    monkeypatch.setenv("CARC_RSYNC_BIN", str(bindir / "rsync"))
    monkeypatch.setenv("FAKE_REMOTE_DIR", str(fake_dir))
    monkeypatch.delenv("CARC_CONFIG", raising=False)
    monkeypatch.setattr(ctl, "REPO", repo)

    class Env:
        pass

    e = Env()
    e.tmp, e.state, e.out_root, e.repo, e.config = tmp_path, state, out_root, repo, config
    e.host, e.user, e.account, e.project = HOST, USER, ACCOUNT, PROJECT
    e.sha = sha
    e.env_dir, e.hf_dir, e.ctl = ENV_DIR, HF_DIR, ctl
    e.fake = Fake(fake_dir)
    e.socket = str(tmp_path / "ctl.sock")
    e.bindir = bindir
    e.master_up = lambda: e.fake.rule(r"-O check", {"rc": 0, "err": "Master running (pid=4242)\n"})
    e.master_down = lambda: e.fake.rule(
        r"-O check", {"rc": 255, "err": "Control socket connect: No such file or directory\n"})

    def run(*args: str):
        rc = ctl.main(list(args))
        captured = capsys.readouterr()
        return rc, captured.out, captured.err

    def run_json(*args: str):
        rc, out, err = run(*args)
        return rc, (json.loads(out) if out.strip() else None), err

    e.run, e.run_json = run, run_json

    def preflight_ok(scripts=("scripts/carc/sweep.sbatch",), matrix="scripts/carc/matrix.txt",
                     env_ok=True, selection=True, wrong=(), absent=(), active=(), queue="ok"):
        """The cluster answers the preflight: marker, the checkout's hashes of the files a
        submission depends on (`selection`: the pipeline code too) and the queue. `wrong` /
        `absent` name files that differ from the checkout / are missing there; `active` are
        squeue rows (`%i|%j|%T`) of tasks still queued or running; `queue` is "ok", "failed" (squeue
        exits non-zero) or "unreadable" (no queue section at all)."""
        lines = ["env_ok"] if env_ok else ["env_missing"]
        names = [*scripts, *([matrix] if matrix else [])]
        names += ctl.SELECTION_FILES if selection else []
        for f in names:
            if f in absent:
                lines.append(f"sha256sum: {f}: No such file or directory")
            else:
                lines.append(f"{'0' * 64 if f in wrong else sha(repo / f)}  {f}")
        if queue != "unreadable":
            lines += ["@@active", *active, "squeue_rc=0" if queue == "ok" else "squeue_rc=1"]
        e.fake.rule(r"sha256sum", {"out": "\n".join(lines) + "\n"})

    e.preflight_ok = preflight_ok

    def records():
        path = state / "submissions.jsonl"
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    e.records = records
    return e
