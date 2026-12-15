"""scripts/colab/vm_setup.sh with a fake `uv` and the project's own interpreter standing in for the venv."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/colab/vm_setup.sh"


@pytest.fixture
def box(tmp_path):
    """A fake VM: repository with requirements.lock, an 'environment' whose python is this interpreter."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "requirements.lock").write_text("# lock\n")
    env_dir = tmp_path / "env"
    (env_dir / "bin").mkdir(parents=True)
    wrapper = env_dir / "bin" / "python"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    uv = bindir / "uv"
    uv.write_text('#!/bin/sh\nif [ "$1" = "--version" ]; then echo "uv fake"; exit 0; fi\n'
                  f'echo "$@" >>"{tmp_path}/uv.log"\n')
    uv.chmod(uv.stat().st_mode | stat.S_IXUSR)
    ctl = tmp_path / "ctl"

    def run(**extra):
        env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}", GENREC_REPO=str(repo),
                   GENREC_ENV=str(env_dir), GENREC_CTL=str(ctl), HF_HOME=str(tmp_path / "hf"),
                   SKIP_MODEL="1")
        env.update(extra)
        return subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=600,
                              stdin=subprocess.DEVNULL)

    box = type("Box", (), {})()
    box.run, box.repo, box.ctl, box.tmp, box.env_dir = run, repo, ctl, tmp_path, env_dir
    return box


def test_setup_writes_the_marker_last_and_installs_without_dependencies(box):
    (box.ctl).mkdir()
    (box.ctl / "setup.ok").write_text("stale")
    res = box.run()
    assert res.returncode == 0, res.stdout + res.stderr
    info = json.loads((box.ctl / "setup.ok").read_text())
    assert info["transformers"] == "5.24.1" and info["torch"] and "at" in info
    log = (box.tmp / "uv.log").read_text().splitlines()
    assert any(f"pip install --python {box.env_dir}/bin/python --no-deps -r {box.repo}/requirements.lock" in ln
               for ln in log)
    assert any(f"--no-deps -e {box.repo}" in ln for ln in log)
    assert not any("torch" in ln for ln in log)  # the image's torch is reused, none is installed
    env_sh = (box.ctl / "env.sh").read_text()
    assert f"export PYTHON={box.env_dir}/bin/python" in env_sh and "HF_HOME" in env_sh
    assert "skipped (SKIP_MODEL=1)" in res.stdout


def test_setup_installs_a_separate_torch_only_when_asked(box):
    res = box.run(TORCH_SPEC="torch==2.14.1", TORCH_INDEX_URL="https://example.invalid/whl/cu130")
    assert res.returncode == 0, res.stdout + res.stderr
    log = (box.tmp / "uv.log").read_text()
    assert "torch==2.14.1 --index-url https://example.invalid/whl/cu130" in log


def test_setup_fails_loudly_and_leaves_no_marker(box):
    (box.repo / "requirements.lock").unlink()
    res = box.run()
    assert res.returncode == 1 and "SETUP FAILED" in res.stderr and "requirements.lock" in res.stderr
    assert not (box.ctl / "setup.ok").exists()
    res = box.run(GENREC_REPO=str(box.tmp / "nowhere"))
    assert res.returncode == 1 and "colabctl push" in res.stderr


def test_a_failed_check_leaves_no_marker(box):
    """A python without the pinned transformers must fail the check step."""
    fake = box.env_dir / "bin" / "python"
    fake.write_text('#!/bin/sh\nexec python3 "$@"\n')
    res = box.run()
    assert res.returncode == 1 and "SETUP FAILED" in res.stderr
    assert not (box.ctl / "setup.ok").exists()
