"""`collect_results.sh` packs the artifacts of a run with checkpoint selection, not its weights."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

PLAIN_RUN = (
    "summary.json",
    "metrics.json",
    "train_log.jsonl",
    "pipeline_config.yaml",
    "logs/train.log",
    "diagnostics/diagnostics.json",
    "last/model.safetensors",
    "stage_x/weights.bin",
)
SELECTION_RUN = (
    "selection.json",
    "diagnostics_selected/diagnostics.json",
    "diagnostics_selected/pred_a.png",
    "selected/model.safetensors",
    "epoch_x_1/model.safetensors",
    "epoch_x_2/model.safetensors",
    "ckpt_x/optimizer.pt",
    "progress.json",
)
CANDIDATES = (
    "val.parquet",
    "val.metrics.json",
    "test.parquet",
    "test.metrics.json",
    "epochs/1/val.parquet",
    "epochs/1/val.metrics.json",
    "epochs/2/val.parquet",
    "epochs/2/val.metrics.json",
    "selected/val.parquet",
    "selected/val.metrics.json",
    "selected/test.parquet",
    "selected/test.metrics.json",
)


@pytest.fixture
def repo(tmp_path) -> Path:
    (tmp_path / "scripts" / "cloud").mkdir(parents=True)
    shutil.copy(
        REPO / "scripts/cloud/collect_results.sh", tmp_path / "scripts/cloud/collect_results.sh"
    )
    for run, rels in (("plain", PLAIN_RUN), ("chosen", PLAIN_RUN + SELECTION_RUN)):
        for rel in rels:
            f = tmp_path / "outputs" / "sft" / run / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(f"{run}:{rel}")
        for rel in CANDIDATES if run == "chosen" else ("val.parquet", "val.metrics.json"):
            f = tmp_path / "outputs" / "candidates" / run / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(f"{run}:{rel}")
    return tmp_path


def collect(repo: Path, **env) -> tuple[subprocess.CompletedProcess, set[str]]:
    out = repo / "out.tar.gz"
    proc = subprocess.run(
        ["bash", str(repo / "scripts/cloud/collect_results.sh")],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin:/usr/local/bin", "OUT": str(out), **env},
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    names = set()
    if out.exists():
        with tarfile.open(out) as tar:
            names = set(tar.getnames())
    return proc, names


def test_selection_artifacts_are_packed_and_weights_and_epoch_parquets_are_not(repo):
    proc, names = collect(repo, RUN_NAMES="chosen")
    assert proc.returncode == 0, proc.stderr
    sft, cand = "outputs/sft/chosen/", "outputs/candidates/chosen/"
    assert {
        sft + "selection.json",
        sft + "diagnostics_selected/diagnostics.json",
        sft + "diagnostics_selected/pred_a.png",
        sft + "summary.json",
        sft + "diagnostics/diagnostics.json",
    } <= names
    assert {
        cand + "epochs/1/val.metrics.json",
        cand + "epochs/2/val.metrics.json",
        cand + "selected/val.metrics.json",
        cand + "selected/val.parquet",
        cand + "selected/test.metrics.json",
        cand + "selected/test.parquet",
        cand + "val.parquet",
        cand + "test.parquet",
    } <= names
    assert not any(
        n.endswith("epochs/1/val.parquet") or n.endswith("epochs/2/val.parquet") for n in names
    )
    forbidden = ("selected/model", "epoch_x", "ckpt_x", "last/", "stage_x", "progress.json")
    assert not [n for n in names if sft in n and any(f in n for f in forbidden)]


def _colab_driver():
    """scripts/colab/colabctl.py (standard library only): its extractor consumes the archive."""
    name = "colabctl_as_archive_consumer"
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts/colab/colabctl.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up while it is being executed
    spec.loader.exec_module(module)
    return module


def test_hard_linked_selection_files_are_packed_as_plain_files_the_driver_extracts(repo, tmp_path):
    """Found by the first live selection run: `selected/` and `diagnostics_selected/` hold hard
    links of other packed files, tar stored the second name of each inode as a link member, and the
    Colab driver (which accepts plain files and directories only) refused the whole archive."""
    sft, cand = repo / "outputs/sft/chosen", repo / "outputs/candidates/chosen"
    links = {  # as `select-epoch` / `link-copy` make them
        cand / "selected/val.parquet": cand / "epochs/2/val.parquet",
        cand / "selected/val.metrics.json": cand / "epochs/2/val.metrics.json",
        cand / "selected/test.parquet": cand / "test.parquet",
        cand / "selected/test.metrics.json": cand / "test.metrics.json",
        sft / "diagnostics_selected/diagnostics.json": sft / "diagnostics/diagnostics.json",
    }
    for link, source in links.items():
        link.unlink()
        os.link(source, link)
    proc, names = collect(repo, RUN_NAMES="chosen", INCLUDE_EPOCH_CANDIDATES="1")
    assert proc.returncode == 0, proc.stderr
    with tarfile.open(repo / "out.tar.gz") as tar:
        not_plain = [m.name for m in tar.getmembers() if not (m.isreg() or m.isdir())]
    assert not_plain == []
    dest = tmp_path / "pulled"
    dest.mkdir()
    assert _colab_driver().extract_results(repo / "out.tar.gz", dest) == len(names)
    for link, source in links.items():
        pulled = dest / link.relative_to(repo)
        assert pulled.read_text() == source.read_text() and pulled.stat().st_nlink == 1


def test_per_epoch_candidate_parquets_are_packed_on_request(repo):
    _, names = collect(repo, RUN_NAMES="chosen", INCLUDE_EPOCH_CANDIDATES="1")
    cand = "outputs/candidates/chosen/"
    assert cand + "epochs/1/val.parquet" in names and cand + "epochs/2/val.parquet" in names
    _, default = collect(repo, RUN_NAMES="chosen", INCLUDE_EPOCH_CANDIDATES="0")
    assert cand + "epochs/1/val.parquet" not in default


def test_a_run_without_selection_is_packed_exactly_as_before(repo):
    _, names = collect(repo, RUN_NAMES="plain")
    assert names == {
        "outputs/sft/plain/summary.json",
        "outputs/sft/plain/metrics.json",
        "outputs/sft/plain/train_log.jsonl",
        "outputs/sft/plain/pipeline_config.yaml",
        "outputs/sft/plain/logs/train.log",
        "outputs/sft/plain/diagnostics/diagnostics.json",
        "outputs/candidates/plain/val.parquet",
        "outputs/candidates/plain/val.metrics.json",
    }


def test_packing_every_run_at_once_applies_the_same_rules(repo):
    proc, names = collect(repo)
    assert proc.returncode == 0, proc.stderr
    assert (
        "outputs/sft/chosen/selection.json" in names and "outputs/sft/plain/summary.json" in names
    )
    assert not any("epochs/" in n and n.endswith(".parquet") for n in names)
    assert not any("diagnostics_selected" in n for n in names if "/plain/" in n)
