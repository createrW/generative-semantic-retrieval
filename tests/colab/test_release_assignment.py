"""scripts/colab/release_assignment.py: argument handling and the release logic with a fake client."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/colab/release_assignment.py"
_spec = importlib.util.spec_from_file_location("release_assignment", SCRIPT)
ra = importlib.util.module_from_spec(_spec)
sys.modules["release_assignment"] = ra
_spec.loader.exec_module(ra)


def assignment(endpoint: str):
    return SimpleNamespace(
        endpoint=endpoint, accelerator=SimpleNamespace(value="A100"), variant=SimpleNamespace(name="GPU"),
        machine_shape=SimpleNamespace(name="STANDARD"),
        runtime_proxy_info=SimpleNamespace(token="SECRET-TOKEN"))


class FakeClient:
    def __init__(self, endpoints):
        self.endpoints = list(endpoints)
        self.unassigned: list[str] = []

    def list_assignments(self):
        return [assignment(e) for e in self.endpoints]

    def unassign(self, endpoint):
        self.unassigned.append(endpoint)


def test_help_works_without_the_cli_package():
    res = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, timeout=60,
                         stdin=subprocess.DEVNULL)
    assert res.returncode == 0 and "release" in res.stdout and "list" in res.stdout


def test_argument_parsing():
    parser = ra.build_parser()
    assert parser.parse_args(["list"]).command == "list"
    assert parser.parse_args(["release", "ep-1"]).endpoint == "ep-1"
    for bad in ([], ["release"], ["frobnicate"]):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(bad)
        assert exc.value.code == 2


def test_list_prints_no_tokens():
    items = ra.list_assignments(FakeClient(["ep-1", "ep-2"]))
    assert [i["endpoint"] for i in items] == ["ep-1", "ep-2"]
    assert "SECRET-TOKEN" not in json.dumps(items)


def test_release_needs_the_exact_endpoint():
    client = FakeClient(["ep-1", "ep-2"])
    info = ra.release("ep-2", client)
    assert info["endpoint"] == "ep-2" and client.unassigned == ["ep-2"]
    with pytest.raises(SystemExit) as exc:
        ra.release("ep", client)  # a prefix is not enough
    assert "not listed" in str(exc.value) and client.unassigned == ["ep-2"]


def test_main_prints_json(monkeypatch, capsys):
    client = FakeClient(["ep-9"])
    monkeypatch.setattr(ra, "_client", lambda: client)
    assert ra.main(["list"]) == 0
    assert json.loads(capsys.readouterr().out.strip())["endpoint"] == "ep-9"
    assert ra.main(["release", "ep-9"]) == 0
    assert json.loads(capsys.readouterr().out)["released"]["endpoint"] == "ep-9"
    assert client.unassigned == ["ep-9"]
