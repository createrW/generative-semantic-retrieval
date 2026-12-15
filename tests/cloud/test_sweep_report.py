"""`sweep_report.py`: states, per-epoch validation, both checkpoints, and the test discipline."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from genrec.common.io import save_json

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "cloud" / "sweep_report.py"
_spec = importlib.util.spec_from_file_location("sweep_report", SCRIPT)
report = importlib.util.module_from_spec(_spec)
sys.modules["sweep_report"] = report
_spec.loader.exec_module(report)  # type: ignore[union-attr]

SECRET_TEST = 0.7777  # a test number that must never appear where the rule forbids it
MATRIX = """\
# <run> <splits> <effective batch> <config> [overrides]
final       val,test  256  configs/sft_warmup_full.yaml
lr_variant  val       256  configs/sft_warmup_full.yaml  stages.1.lr=5.0e-5   # sensitivity
baseline    val,test  256  configs/sft_baseline_lora.yaml +stages.0.save_every_epoch=true
absent      val,test  256  configs/sft_warmup_only.yaml
"""


@pytest.fixture
def world(tmp_path):
    (tmp_path / "matrix.txt").write_text(MATRIX)
    return tmp_path


def metrics(hr50: float, n: int = 1000, **extra) -> dict:
    return {
        "HR@1": hr50 / 10,
        "HR@10": hr50 / 2,
        "HR@50": hr50,
        "NDCG@50": hr50 / 5,
        "coverage": 0.3,
        "n_samples": n,
        "K": 50,
        **extra,
    }


def write_val(root: Path, run: str, values: list[float], n: int = 1000, **extra) -> None:
    """Validation metrics of epochs 1..E (the last one is the top-level file)."""
    cand = root / "candidates" / run
    for k, value in enumerate(values, start=1):
        d = cand if k == len(values) else cand / "epochs" / str(k)
        d.mkdir(parents=True, exist_ok=True)
        save_json({**metrics(value, n), **extra}, d / "val.metrics.json")


def write_selection(root: Path, run: str, values: list[float], truncated=False, before=()) -> None:
    best = max(range(len(values)), key=lambda i: (values[i], -i)) + 1
    save_json(
        {
            "selected": {"epoch": best},
            "fixed": {"epoch": len(values)},
            "n_samples": 1000,
            "truncated": truncated,
            "metric": "HR@50",
            "test_files_before_selection": list(before),
            "candidates": [
                {"epoch": k, "HR@50": v, "n_samples": 1000} for k, v in enumerate(values, start=1)
            ],
        },
        root / "sft" / run / "selection.json",
    )
    cand = root / "candidates" / run / "selected"
    cand.mkdir(parents=True, exist_ok=True)
    save_json(metrics(values[best - 1]), cand / "val.metrics.json")


def write_test(root: Path, run: str, fixed: float, selected: float | None = None) -> None:
    cand = root / "candidates" / run
    cand.mkdir(parents=True, exist_ok=True)
    save_json(metrics(fixed), cand / "test.metrics.json")
    if selected is not None:
        (cand / "selected").mkdir(exist_ok=True)
        save_json(metrics(selected), cand / "selected" / "test.metrics.json")


def rows_by_run(world) -> dict:
    out = report.build_report(world / "matrix.txt", world, "HR@50")
    return {r["run"]: r for r in out["rows"]}


# ------------------------------------------------------------------------------------- matrix
def test_the_matrix_is_read_like_the_sbatch_reads_it(world):
    rows = report.read_matrix(world / "matrix.txt")
    assert [r["run"] for r in rows] == ["final", "lr_variant", "baseline", "absent"]
    assert rows[1]["splits"] == ["val"] and rows[1]["overrides"] == ["stages.1.lr=5.0e-5"]
    assert (
        rows[2]["overrides"] == ["+stages.0.save_every_epoch=true"]
        and rows[0]["effective_batch"] == 256
    )


def test_the_matrix_is_split_exactly_like_scripts_carc_sweep_sbatch_does(tmp_path):
    """Same comment, blank-line, tab and quote handling as the sbatch (sed, grep, read): quoting has
    no meaning there, and a `#` starts a comment wherever it stands."""
    matrix = tmp_path / "m.txt"
    matrix.write_text(
        "# header\n\n"
        'a   val,test  256  cfg.yaml  k="x y"  z=1   # trailing comment\n'
        "   b\tval\t512\tcfg2.yaml\tkey=v#hash  rest\n"
        "   \t  \n"
        "c val 256 cfg3.yaml\n"
    )
    rows = report.read_matrix(matrix)
    script = (
        "sed -e 's/#.*$//' \"$1\" | grep -v -E '^[[:space:]]*$' | "
        'while IFS= read -r LINE; do read -r RUN SPLITS EFFECTIVE CONFIG OVERRIDES <<<"$LINE"; '
        'printf "%s|%s|%s|%s|" "$RUN" "$SPLITS" "$EFFECTIVE" "$CONFIG"; '
        "for w in $OVERRIDES; do printf '%s,' \"$w\"; done; echo; done"
    )
    got = subprocess.run(
        ["bash", "-c", script, "bash", str(matrix)], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    mine = [
        "|".join([r["run"], ",".join(r["splits"]), str(r["effective_batch"]), r["config"]])
        + "|"
        + "".join(f"{o}," for o in r["overrides"])
        for r in rows
    ]
    assert mine == got and len(rows) == 3
    assert rows[0]["overrides"] == ['k="x', 'y"', "z=1"] and rows[1]["overrides"] == ["key=v"]


def test_a_malformed_row_is_refused(tmp_path):
    for bad in ("run val 256", "run test 256 cfg.yaml", "run val,dev 256 cfg.yaml"):
        (tmp_path / "m.txt").write_text(bad + "\n")
        with pytest.raises(ValueError, match="m.txt:1"):
            report.read_matrix(tmp_path / "m.txt")


def test_the_real_matrix_parses_and_an_empty_root_reports_everything_missing(tmp_path):
    out = report.build_report(REPO / "scripts/carc/matrix.txt", tmp_path, "HR@50")
    assert len(out["rows"]) >= 8 and {r["state"] for r in out["rows"]} == {"missing"}
    assert "missing" in report.format_report(out)


# ------------------------------------------------------------------------------------- states
def test_states_follow_the_files(world):
    write_val(world, "lr_variant", [0.10, 0.12, 0.11])  # validated, no selection
    (world / "sft" / "lr_variant").mkdir(parents=True)
    (world / "sft" / "baseline").mkdir(parents=True)  # a run directory with no validation yet
    write_val(world, "final", [0.10, 0.20, 0.15])
    write_selection(world, "final", [0.10, 0.20, 0.15])
    got = rows_by_run(world)
    assert got["absent"]["state"] == "missing"
    assert got["baseline"]["state"] == "training"
    assert got["lr_variant"]["state"] == "validated"
    assert got["final"]["state"] == "selected"  # selected, but the row wants test and none exists
    write_test(world, "final", 0.11, 0.12)
    assert rows_by_run(world)["final"]["state"] == "complete"
    write_test(world, "final", 0.11)  # the fixed one only: the selected checkpoint still lacks test
    (world / "candidates" / "final" / "selected" / "test.metrics.json").unlink()
    assert rows_by_run(world)["final"]["state"] == "selected"


def test_a_validation_only_row_is_complete_after_selection(world):
    write_val(world, "lr_variant", [0.10, 0.12, 0.11])
    write_selection(world, "lr_variant", [0.10, 0.12, 0.11])
    got = rows_by_run(world)["lr_variant"]
    assert got["state"] == "complete" and got["test"] == "not requested" and got["flags"] == []
    assert got["selected_epoch"] == 2 and got["fixed_epoch"] == 3 and got["n_samples"] == 1000
    assert got["val_by_epoch"] == {"1": 0.10, "2": 0.12, "3": 0.11}
    assert got["val_selected"]["HR@50"] == 0.12 and got["val_fixed"]["HR@50"] == 0.11


def test_both_checkpoints_are_reported_with_their_validation_and_test_numbers(world):
    write_val(world, "final", [0.10, 0.20, 0.15])
    write_selection(world, "final", [0.10, 0.20, 0.15])
    write_test(world, "final", 0.11, 0.13)
    got = rows_by_run(world)["final"]
    assert got["val_selected"]["HR@50"] == 0.20 and got["val_fixed"]["HR@50"] == 0.15
    assert got["test_selected"]["HR@50"] == 0.13 and got["test_fixed"]["HR@50"] == 0.11
    text = report.format_report(report.build_report(world / "matrix.txt", world, "HR@50"))
    assert (
        "e2* 20.00" in text and "selected epoch 2 | fixed recipe epoch 3 | n_samples 1000" in text
    )
    assert "test selected" in text and "13.00" in text and "11.00" in text


# --------------------------------------------------------------------------- test discipline
def test_no_test_number_is_shown_for_a_run_without_selection_json(world):
    write_val(world, "final", [0.10, 0.20, 0.15])
    write_test(world, "final", SECRET_TEST, SECRET_TEST)  # evaluated without a recorded selection
    out = report.build_report(world / "matrix.txt", world, "HR@50")
    got = {r["run"]: r for r in out["rows"]}["final"]
    assert got["state"] == "validated" and got["test"].startswith("hidden")
    assert got["test_fixed"] is None and got["test_selected"] is None
    blob = json.dumps(out) + report.format_report(out)
    assert str(SECRET_TEST) not in blob and "77.77" not in blob
    assert "hidden (no selection.json)" in report.format_report(out)


def test_cli_json_never_leaks_the_test_number_either(world):
    write_val(world, "final", [0.10, 0.20, 0.15])
    write_test(world, "final", SECRET_TEST)
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--matrix",
            str(world / "matrix.txt"),
            "--root",
            str(world),
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert str(SECRET_TEST) not in proc.stdout
    assert json.loads(proc.stdout)["rows"][0]["run"] == "final"
    text = subprocess.run(
        [sys.executable, str(SCRIPT), "--matrix", str(world / "matrix.txt"), "--root", str(world)],
        capture_output=True,
        text=True,
    )
    assert text.returncode == 0 and "states:" in text.stdout and "77.77" not in text.stdout


def test_a_validation_only_row_with_test_files_is_flagged(world):
    write_val(world, "lr_variant", [0.10, 0.12, 0.11])
    write_selection(world, "lr_variant", [0.10, 0.12, 0.11])
    write_test(world, "lr_variant", 0.2)
    assert rows_by_run(world)["lr_variant"]["flags"] == ["test_present_in_a_validation_only_row"]


def test_test_files_that_predate_the_selection_are_flagged(world):
    write_val(world, "final", [0.1, 0.2, 0.3])
    write_selection(world, "final", [0.1, 0.2, 0.3], before=["cand/final/test.parquet"])
    assert "test_files_existed_before_selection" in rows_by_run(world)["final"]["flags"]


def test_truncated_runs_are_flagged_from_the_selection_or_from_the_metrics(world):
    write_val(world, "final", [0.1, 0.2, 0.3])
    write_selection(world, "final", [0.1, 0.2, 0.3], truncated=True)
    assert "truncated" in rows_by_run(world)["final"]["flags"]
    # without a selection the metrics' own config snapshot tells (INFER_MAX_SAMPLES -> max_samples)
    write_val(world, "lr_variant", [0.1, 0.2], config={"max_samples": 64})
    assert "truncated" in rows_by_run(world)["lr_variant"]["flags"]
    text = report.format_report(report.build_report(world / "matrix.txt", world, "HR@50"))
    assert "!! truncated" in text


def test_epoch_labels_use_the_epoch_count_of_the_effective_config_before_selection(world):
    write_val(world, "final", [0.10, 0.12, 0.11, 0.09])
    run = world / "sft" / "final"
    run.mkdir(parents=True)
    (run / "pipeline_config.yaml").write_text(
        "stages:\n  - {name: a, epochs: 1}\n  - {name: b, epochs: 4}\n"
    )
    got = rows_by_run(world)["final"]
    assert got["epochs"] == 4 and list(got["val_by_epoch"]) == ["1", "2", "3", "4"]
    assert got["selected_epoch"] is None
    (run / "pipeline_config.yaml").unlink()
    assert list(rows_by_run(world)["final"]["val_by_epoch"]) == ["1", "2", "3", "last"]
