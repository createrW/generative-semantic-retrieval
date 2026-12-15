"""Checkpoint selection through the REAL modules (tiny model, CPU).

The first pass is the pipeline script as committed before this task
(`fixtures/run_pipeline_pass1.sh`), run on validation only with every epoch kept - exactly what the
first pass of the cluster sweep does. The second pass is the new script with
SELECT_CHECKPOINT=epochs: it must finish the run without retraining and without regenerating what
exists.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from genrec.common.io import load_json
from genrec.sft.build_dataset import main as build_main
from genrec.sft.loading import load_model_and_tokenizer

REPO = Path(__file__).resolve().parents[2]
CLOUD = REPO / "scripts" / "cloud"
SMOKE_CONFIG = str(REPO / "configs" / "sft_smoke.yaml")
LEGACY = Path(__file__).parent / "fixtures" / "run_pipeline_pass1.sh"
K = 10
METRIC = f"HR@{K}"
EPOCHS = 3


def _env(data: Path, cand_root: Path, **extra) -> dict:
    return {
        "PATH": "/usr/bin:/bin:/usr/local/bin",
        "HOME": str(cand_root),
        "PYTHON": sys.executable,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "2",
        "DATA_DIR": str(data),
        "CAND_ROOT": str(cand_root),
        "NUM_GPUS": "1",
        "NUM_BEAMS": str(K),
        "INFER_BATCH": "8",
        "DIAG_SAMPLES": "32",
        "INFER_DEVICE": "cpu",
        "SELECT_METRIC": METRIC,
        **extra,
    }


def _pipeline(script: Path, run: Path, data: Path, cand_root: Path, **env):
    return subprocess.run(
        [
            "bash",
            str(script),
            SMOKE_CONFIG,
            f"output_dir={run}",
            f"stages.1.epochs={EPOCHS}",
            "stages.1.save_every_epoch=true",
        ],
        capture_output=True,
        text=True,
        env=_env(data, cand_root, **env),
        cwd=REPO,
    )


@pytest.fixture(scope="module")
def pass1(synthetic_data_dir, tmp_path_factory):
    """Data + a run finished by the OLD script: trained, diagnosed, `last` validated, no test."""
    root = tmp_path_factory.mktemp("selection_real")
    data = root / "data"
    shutil.copytree(synthetic_data_dir, data)
    build_main(["--config", SMOKE_CONFIG, f"data_dir={data}"])
    legacy = root / "legacy" / "scripts" / "cloud"
    legacy.mkdir(parents=True)
    shutil.copy(LEGACY, legacy / "run_pipeline.sh")
    os.symlink(CLOUD / "pipeline_tools.py", legacy / "pipeline_tools.py")
    os.symlink(REPO / "configs", root / "legacy" / "configs")  # configs/infer.yaml, relative
    run, cand = root / "outputs" / "sft" / "real", root / "cand"
    proc = _pipeline(legacy / "run_pipeline.sh", run, data, cand, EVAL_SPLITS="val")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return {"root": root, "data": data, "run": run, "cand": cand / "real"}


def _copy(pass1, tmp_path: Path) -> tuple[Path, Path]:
    """A private copy of the finished first pass (run directory and candidates)."""
    run, cand_root = tmp_path / "outputs" / "sft" / "real", tmp_path / "cand"
    shutil.copytree(pass1["run"], run)
    shutil.copytree(pass1["cand"].parent, cand_root)
    return run, cand_root


def _timings(run: Path) -> list[str]:
    return [r.split("\t")[0] for r in (run / "logs" / "timings.tsv").read_text().splitlines()]


def _state(path: Path) -> dict:
    cpu = torch.device("cpu")
    return load_model_and_tokenizer(path, cpu, dtype="fp32")[1].state_dict()


def test_the_first_pass_left_the_epochs_validation_of_last_and_no_test(pass1):
    run, cand = pass1["run"], pass1["cand"]
    for k in (1, 2, 3):
        assert (run / f"epoch_full_sft_{k}" / "genrec_meta.json").is_file(), k
    assert (cand / "val.metrics.json").is_file() and not list(cand.rglob("test.*"))
    assert not (run / "selection.json").exists()
    assert load_json(run / "summary.json")["test"] is None


def test_selection_pass_finishes_the_run_without_retraining(pass1, tmp_path):
    run, cand_root = _copy(pass1, tmp_path)
    cand = cand_root / "real"
    stamps = {
        name: path.stat().st_mtime_ns
        for name, path in (
            ("val", cand / "val.metrics.json"),
            ("diag", run / "diagnostics" / "diagnostics.json"),
            ("stage", run / "stage_full_sft" / "model.safetensors"),
        )
    }
    before = _timings(run)
    proc = _pipeline(
        CLOUD / "run_pipeline.sh",
        run,
        pass1["data"],
        cand_root,
        EVAL_SPLITS="val test",
        SELECT_CHECKPOINT="epochs",
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]

    # nothing the first pass produced was redone
    assert (cand / "val.metrics.json").stat().st_mtime_ns == stamps["val"]
    assert (run / "diagnostics" / "diagnostics.json").stat().st_mtime_ns == stamps["diag"]
    assert (run / "stage_full_sft" / "model.safetensors").stat().st_mtime_ns == stamps["stage"]
    after = _timings(run)
    assert after[: len(before)] == before
    new_steps = after[len(before) :]
    assert (
        "train" not in new_steps and "diagnose" not in new_steps and "generate_val" not in new_steps
    )
    assert "build_dataset" not in new_steps and "generate_val_e1" in new_steps

    # every epoch was validated on the full split, and the file names the argmax
    sel = load_json(run / "selection.json")
    assert [c["epoch"] for c in sel["candidates"]] == [1, 2, 3]
    values = {}
    for k in (1, 2, 3):
        metrics_file = (
            cand / "val.metrics.json"
            if k == EPOCHS
            else cand / "epochs" / str(k) / "val.metrics.json"
        )
        m = load_json(metrics_file)
        assert m["n_samples"] == 200 and m["K"] == K
        values[k] = m[METRIC]
    best = max(values, key=lambda k: (values[k], -k))
    assert sel["selected"]["epoch"] == best and sel["metric"] == METRIC
    assert {c["epoch"]: c[METRIC] for c in sel["candidates"]} == values
    assert sel["selected_is_fixed"] == (best == EPOCHS) and sel["n_samples"] == 200

    # `selected/` is a loadable model with exactly the weights of the winner
    source = run / ("last" if best == EPOCHS else f"epoch_full_sft_{best}")
    chosen, reference = _state(run / "selected"), _state(source)
    assert all(torch.equal(chosen[k], reference[k]) for k in reference)
    assert (cand / "selected" / "val.metrics.json").is_file()
    assert (run / "diagnostics_selected" / "diagnostics.json").is_file()

    # test exists for the fixed recipe and the selected checkpoint, and for nothing else
    for d in (cand, cand / "selected"):
        assert (d / "test.parquet").is_file() and load_json(d / "test.metrics.json")[
            "n_samples"
        ] == 200
    assert not list((cand / "epochs").rglob("test.*"))
    assert sorted(p.relative_to(cand).as_posix() for p in cand.rglob("test.*")) == [
        "selected/test.metrics.json",
        "selected/test.parquet",
        "test.metrics.json",
        "test.parquet",
    ]
    if best == EPOCHS:  # the selected checkpoint IS the fixed recipe: one generation, linked
        assert os.path.samefile(cand / "selected" / "test.parquet", cand / "test.parquet")
        assert "link_test_selected" in new_steps
    else:
        assert "generate_test_selected" in new_steps
        selected = load_json(cand / "selected" / "test.metrics.json")
        assert selected["config"]["model_dir"].endswith("/selected")
    # no test file existed before the selection, and selection.json was written before the first one
    assert sel["test_files_before_selection"] == []
    assert new_steps.index("select") < new_steps.index("generate_test")

    summary = load_json(run / "summary.json")
    assert summary["selection"] == sel
    assert (
        summary["val"][METRIC] == values[EPOCHS] and summary["val_selected"][METRIC] == values[best]
    )
    assert summary["test"] is not None and summary["test_selected"] is not None
    assert summary["diagnostics_selected"]["n_samples"] > 0

    # the smoke script's verifier agrees, and a repeated run skips everything
    verify = subprocess.run(
        [
            sys.executable,
            str(CLOUD / "pipeline_tools.py"),
            "verify-run",
            "--run-dir",
            str(run),
            "--cand-dir",
            str(cand),
            "--k",
            str(K),
            "--n-items",
            str(len(np.load(pass1["data"] / "sid" / "sid.npy"))),
            "--splits",
            "val",
            "test",
            "--data-dir",
            str(pass1["data"]),
            "--selection",
        ],
        capture_output=True,
        text=True,
    )
    assert verify.returncode == 0, verify.stdout + verify.stderr
    again = _pipeline(
        CLOUD / "run_pipeline.sh",
        run,
        pass1["data"],
        cand_root,
        EVAL_SPLITS="val test",
        SELECT_CHECKPOINT="epochs",
    )
    assert again.returncode == 0 and again.stdout.count("skipped") == 10, again.stdout
    assert load_json(run / "selection.json") == sel


def test_validation_only_selection_never_writes_a_test_file(pass1, tmp_path):
    run, cand_root = _copy(pass1, tmp_path)
    proc = _pipeline(
        CLOUD / "run_pipeline.sh",
        run,
        pass1["data"],
        cand_root,
        EVAL_SPLITS="val",
        SELECT_CHECKPOINT="epochs",
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert (run / "selection.json").is_file() and (run / "selected" / "genrec_meta.json").is_file()
    leftovers = [
        p for root in (cand_root, run) for p in root.rglob("*") if p.name.startswith("test")
    ]
    assert leftovers == []
    summary = load_json(run / "summary.json")
    assert summary["test"] is None and summary["test_selected"] is None
    assert (
        summary["val_selected"][METRIC] >= summary["val"][METRIC]
    )  # the selected epoch is at least `last`
