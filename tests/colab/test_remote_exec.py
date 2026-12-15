"""COLABCTL_REMOTE=exec: remote commands through `colab exec` when the runtime's SSH endpoint answers 403."""
from __future__ import annotations

import importlib.util
import stat
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("colabctl_remote", REPO / "scripts/colab/colabctl.py")
ctl = importlib.util.module_from_spec(_spec)
sys.modules["colabctl_remote"] = ctl
_spec.loader.exec_module(ctl)


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    content = tmp_path / "content"
    content.mkdir()
    calls = tmp_path / "calls.txt"
    fake = tmp_path / "colab"
    # `exec -s S --timeout T -f FILE` runs FILE locally, with /content mapped to a temporary directory;
    # `ssh` fails the way the real endpoint did on 2026-12-03.
    fake.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import subprocess, sys
        args = sys.argv[1:]
        open({str(calls)!r}, "a").write(" ".join(args[:5]) + "\\n")
        if args[0] == "ssh":
            print("[colab] Forbidden (HTTP 403)", file=sys.stderr)
            sys.exit(255)
        src = open(args[args.index("-f") + 1]).read().replace('"/content"', {repr(chr(34) + str(content) + chr(34))})
        sys.exit(subprocess.run([sys.executable, "-c", src]).returncode)
        """))
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("COLAB_BIN", str(fake))
    monkeypatch.setenv("COLABCTL_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("COLAB_SESSION", "rt1")
    c = ctl.load_cfg()
    c.calls = calls
    c.content = content
    return c


def test_without_the_switch_the_ssh_endpoint_is_used(cfg, monkeypatch):
    monkeypatch.delenv("COLABCTL_REMOTE", raising=False)
    res = ctl.ssh(cfg, "echo hi")
    assert res.rc == 255 and "403" in res.err
    assert cfg.calls.read_text().startswith("ssh -s rt1")


def test_exec_channel_returns_the_commands_output_and_exit_status(cfg, monkeypatch):
    monkeypatch.setenv("COLABCTL_REMOTE", "exec")
    res = ctl.ssh(cfg, "pwd; echo 'two words' && exit 3", timeout=120)
    assert res.rc == 3 and not res.timed_out
    assert res.out.splitlines() == [str(cfg.content), "two words"]  # cwd /content, marker removed
    assert ctl._EXEC_RC not in res.out
    assert cfg.calls.read_text().startswith("exec -s rt1 --timeout 90")
    assert not list(cfg.workdir.glob("remote_*.py"))  # the wrapper file is cleaned up


def test_exec_channel_success_and_log_file(cfg, monkeypatch, tmp_path):
    monkeypatch.setenv("COLABCTL_REMOTE", "exec")
    log = tmp_path / "setup.log"
    res = ctl.ssh(cfg, "echo done", timeout=600, log_to=log)
    assert res.ok
    assert "done" in log.read_text()


def test_exec_channel_without_a_marker_is_a_failure(cfg, monkeypatch):
    """A kernel that dies before the wrapper prints its status must not read as success."""
    monkeypatch.setenv("COLABCTL_REMOTE", "exec")
    res = ctl.ssh(cfg, "kill -9 $PPID", timeout=120)
    assert not res.ok
