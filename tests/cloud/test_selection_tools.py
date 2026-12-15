"""`pipeline_tools.py`: selection, `materialize --keep-epochs`, link copies, summary keys."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from genrec.common.io import load_json, save_json

REPO = Path(__file__).resolve().parents[2]
CLOUD = REPO / "scripts" / "cloud"
SMOKE_CONFIG = str(REPO / "configs" / "sft_smoke.yaml")

_spec = importlib.util.spec_from_file_location(
    "pipeline_tools_selection", CLOUD / "pipeline_tools.py"
)
tools = importlib.util.module_from_spec(_spec)
sys.modules["pipeline_tools_selection"] = tools
_spec.loader.exec_module(tools)  # type: ignore[union-attr]

N_VAL = 10


class Env:
    """A run directory with an effective config of E epochs, a data dir and candidate metrics."""

    def __init__(self, tmp_path: Path, epochs: int = 3) -> None:
        self.run, self.cand, self.data = tmp_path / "run", tmp_path / "cand", tmp_path / "data"
        (self.data / "sft").mkdir(parents=True)
        pd.DataFrame({"user_idx": range(N_VAL)}).to_parquet(self.data / "sft" / "val.parquet")
        self.epochs = epochs
        self.eff = tools.materialize(
            SMOKE_CONFIG,
            [f"output_dir={self.run}", f"data_dir={self.data}", f"stages.1.epochs={epochs}"],
        )
        for k in range(1, epochs):  # weights of the epochs 1..E-1 and of `last`
            self.weights(self.run / f"epoch_full_sft_{k}", f"epoch {k}")
        self.weights(self.run / "last", f"epoch {epochs}")

    @staticmethod
    def weights(directory: Path, content: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "model.safetensors").write_text(content)
        (directory / "genrec_meta.json").write_text("{}")

    def val(self, epoch: int, hr50: float | None, n: int = N_VAL, **extra) -> None:
        """Validation candidates of one epoch (epoch E is the top-level val.* of `last`)."""
        d = self.cand if epoch == self.epochs else self.cand / "epochs" / str(epoch)
        d.mkdir(parents=True, exist_ok=True)
        (d / "val.parquet").write_text(f"candidates of epoch {epoch}")
        metrics = {"n_samples": n, "K": 50, "NDCG@50": 0.01, "candidates": str(d / "val.parquet")}
        if hr50 is not None:
            metrics["HR@50"] = hr50
        save_json({**metrics, **extra}, d / "val.metrics.json")

    def fill(self, values: list[float]) -> None:
        for epoch, value in enumerate(values, start=1):
            self.val(epoch, value)

    def select(self, **kw) -> dict:
        return tools.select_epoch(self.run, self.cand, self.eff, **kw)


@pytest.fixture
def env(tmp_path) -> Env:
    return Env(tmp_path)


# --------------------------------------------------------------------------------- the rule
def test_the_epoch_with_the_highest_validation_hr50_wins_even_when_it_is_not_the_last(env):
    env.fill([0.10, 0.30, 0.20])
    sel = env.select()
    assert sel["selected"]["epoch"] == 2 and sel["fixed"]["epoch"] == 3
    assert sel["selected_is_fixed"] is False
    assert sel["selected"]["source_dir"] == str(env.run / "epoch_full_sft_2")
    assert sel["fixed"]["model_dir"] == str(env.run / "last")
    assert [c["epoch"] for c in sel["candidates"]] == [1, 2, 3]
    assert [c["HR@50"] for c in sel["candidates"]] == [0.10, 0.30, 0.20]
    assert sel["candidates"][0]["metrics_file"] == str(
        env.cand / "epochs" / "1" / "val.metrics.json"
    )
    assert sel["candidates"][2]["metrics_file"] == str(env.cand / "val.metrics.json")
    assert sel["metric"] == "HR@50" and sel["split"] == "val" and sel["n_samples"] == N_VAL
    assert sel["stage"] == "full_sft" and sel["truncated"] is False
    assert "earliest" in sel["rule"] and sel["test_files_before_selection"] == []
    assert load_json(env.run / "selection.json") == sel


def test_the_last_epoch_can_win(env):
    env.fill([0.10, 0.20, 0.30])
    sel = env.select()
    assert sel["selected"]["epoch"] == 3 and sel["selected_is_fixed"] is True
    assert sel["selected"]["source_dir"] == str(env.run / "last")


@pytest.mark.parametrize(
    "values, winner",
    [
        ([0.2, 0.2, 0.2], 1),  # a three-way tie: the earliest epoch
        ([0.1, 0.3, 0.3], 2),  # a tie between a middle epoch and the last: the earlier one
        ([0.3, 0.1, 0.3], 1),
        ([0.1, 0.1, 0.1 + 1e-12], 3),  # a real (if tiny) difference is not a tie
    ],
)
def test_ties_go_to_the_earliest_epoch(env, values, winner):
    env.fill(values)
    assert env.select()["selected"]["epoch"] == winner


def test_a_single_epoch_last_stage_selects_itself(tmp_path):
    env = Env(tmp_path, epochs=1)
    env.fill([0.1])
    sel = env.select()
    assert sel["selected"]["epoch"] == 1 and sel["selected_is_fixed"] is True
    assert [c["epoch"] for c in sel["candidates"]] == [1]


def test_selected_directories_are_hard_links_of_the_winner(env):
    env.fill([0.10, 0.30, 0.20])
    env.select()
    assert (env.run / "selected" / "model.safetensors").read_text() == "epoch 2"
    assert os.path.samefile(
        env.run / "selected" / "model.safetensors",
        env.run / "epoch_full_sft_2" / "model.safetensors",
    )
    for name in ("val.parquet", "val.metrics.json"):
        assert os.path.samefile(env.cand / "selected" / name, env.cand / "epochs" / "2" / name), (
            name
        )
    assert not list(env.run.glob("*.tmp")) and not list(env.cand.rglob("*.tmp"))
    # the winner is the last epoch: `selected` links to `last/` and the top-level validation files
    env.val(2, 0.05)
    env.val(3, 0.90)
    (env.run / "selection.json").unlink()
    env.select()
    assert (env.run / "selected" / "model.safetensors").read_text() == "epoch 3"
    assert os.path.samefile(env.cand / "selected" / "val.parquet", env.cand / "val.parquet")


def test_every_epoch_must_have_been_validated(env):
    env.fill([0.1, 0.2, 0.3])
    (env.cand / "epochs" / "2" / "val.metrics.json").unlink()
    with pytest.raises(FileNotFoundError, match="epoch 2 of 3"):
        env.select()
    assert not (env.run / "selection.json").exists() and not (env.run / "selected").exists()


def test_candidates_must_cover_the_same_users_and_the_full_validation_split(env):
    env.fill([0.1, 0.2, 0.3])
    env.val(2, 0.2, n=N_VAL - 1)
    with pytest.raises(ValueError, match="different user counts"):
        env.select()
    env.val(2, 0.2)
    env.val(1, 0.1, K=10)
    with pytest.raises(ValueError, match="different item counts"):
        env.select()
    env.val(1, 0.1)
    for epoch, value in enumerate([0.1, 0.2, 0.3], start=1):
        env.val(epoch, value, n=N_VAL - 4)  # all equal, but not the full split
    with pytest.raises(ValueError, match="full split"):
        env.select()
    sel = env.select(truncated=True)  # a rehearsal may be partial, and says so
    assert sel["truncated"] is True and sel["n_samples"] == N_VAL - 4


def test_a_metric_that_does_not_exist_is_an_error_not_a_fallback(env):
    env.fill([0.1, 0.2, 0.3])
    env.val(2, None)
    with pytest.raises(ValueError, match="no HR@50"):
        env.select()
    for epoch in (1, 2, 3):
        env.val(epoch, None, **{"HR@10": 0.1 * epoch})
    assert env.select(metric="HR@10")["selected"]["epoch"] == 3


# ----------------------------------------------------------------------- freezing and rewriting
def test_an_existing_selection_with_the_same_numbers_is_left_alone(env):
    env.fill([0.10, 0.30, 0.20])
    first = env.select()
    stamp = (env.run / "selection.json").stat().st_mtime_ns
    inode = (env.run / "selected" / "model.safetensors").stat().st_ino
    assert env.select() == first
    assert (env.run / "selection.json").stat().st_mtime_ns == stamp
    assert (env.run / "selected" / "model.safetensors").stat().st_ino == inode


def test_selection_may_be_redone_while_no_test_file_exists(env):
    env.fill([0.10, 0.30, 0.20])
    assert env.select()["selected"]["epoch"] == 2
    env.val(1, 0.50)  # e.g. epoch 1 was validated again with another result
    sel = env.select()
    assert sel["selected"]["epoch"] == 1
    assert (env.run / "selected" / "model.safetensors").read_text() == "epoch 1"
    assert os.path.samefile(
        env.cand / "selected" / "val.metrics.json", env.cand / "epochs" / "1" / "val.metrics.json"
    )
    assert load_json(env.run / "selection.json")["selected"]["epoch"] == 1


def test_a_redone_selection_that_dies_half_way_leaves_no_stale_marker(env, monkeypatch):
    """Between relinking `selected/` and writing the new selection.json the old file must be gone:
    otherwise the pipeline would skip `select` and test weights selection.json does not name."""
    env.fill([0.10, 0.30, 0.20])
    assert env.select()["selected"]["epoch"] == 2
    env.val(1, 0.50)

    def boom(*args, **kwargs):
        raise RuntimeError("killed before the marker was written")

    monkeypatch.setattr(tools, "save_json", boom)
    with pytest.raises(RuntimeError, match="killed before the marker"):
        env.select()
    assert not (env.run / "selection.json").exists()
    monkeypatch.undo()
    sel = env.select()  # the rerun decides again from the files
    assert sel["selected"]["epoch"] == 1
    assert (env.run / "selected" / "model.safetensors").read_text() == "epoch 1"
    assert load_json(env.run / "selection.json")["selected"]["epoch"] == 1


def test_the_same_winner_from_different_numbers_is_a_new_decision(env):
    """`selection.json` records the numbers it was made from: the same winner with other numbers
    (validation regenerated with another batch size, say) is rewritten while no test file exists,
    and refused once one does."""
    env.fill([0.10, 0.30, 0.20])
    first = env.select()
    env.val(1, 0.11)  # epoch 2 still wins, but the numbers behind the decision changed
    second = env.select()
    assert second["selected"]["epoch"] == 2 and second["candidates"][0]["HR@50"] == 0.11
    assert load_json(env.run / "selection.json") == second != first
    (env.cand / "test.parquet").write_text("test candidates")
    env.val(1, 0.12)
    with pytest.raises(RuntimeError, match="fixed before test"):
        env.select()
    assert load_json(env.run / "selection.json") == second  # untouched


@pytest.mark.parametrize(
    "test_file", ["test.parquet", "test.metrics.json", "selected/test.parquet"]
)
def test_the_selection_is_frozen_once_a_test_file_exists(env, test_file):
    env.fill([0.10, 0.30, 0.20])
    frozen = env.select()
    path = env.cand / test_file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("test candidates")
    env.val(1, 0.50)
    with pytest.raises(RuntimeError, match="fixed before test"):
        env.select()
    assert load_json(env.run / "selection.json") == frozen  # untouched
    assert (env.run / "selected" / "model.safetensors").read_text() == "epoch 2"
    env.val(1, 0.10)  # restoring the old numbers is fine: the same winner from the same numbers
    assert env.select() == frozen


def test_a_missing_selected_directory_is_rebuilt_without_changing_the_decision(env):
    env.fill([0.10, 0.30, 0.20])
    first = env.select()
    (env.cand / "selected" / "test.parquet").write_text("selected test candidates")  # frozen now
    shutil.rmtree(env.run / "selected")
    assert env.select() == first
    assert (env.run / "selected" / "model.safetensors").read_text() == "epoch 2"
    assert (env.cand / "selected" / "test.parquet").read_text() == "selected test candidates"


def test_test_files_that_predate_the_selection_are_recorded(env, capsys):
    env.fill([0.10, 0.30, 0.20])
    (env.cand / "test.parquet").write_text("evaluated by a run without selection")
    sel = env.select()
    assert "existed before this selection" in capsys.readouterr().err
    assert sel["test_files_before_selection"] == [str(env.cand / "test.parquet")]
    assert env.select()["test_files_before_selection"] == sel["test_files_before_selection"]


def test_a_missing_selection_cannot_be_redone_once_selected_or_epoch_test_files_exist(env):
    """selection.json was deleted after test files of the selected / a non-last checkpoint were
    written: the decision they were made under is unknown, so no new one may be frozen. Test files
    of `last` alone (an earlier run without selection) are only recorded."""
    env.fill([0.10, 0.30, 0.20])
    env.select()
    for stray in ("selected/test.parquet", "epochs/1/test.metrics.json"):
        path = env.cand / stray
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test candidates")
        (env.run / "selection.json").unlink(missing_ok=True)
        with pytest.raises(RuntimeError, match="not known any more"):
            env.select()
        assert not (env.run / "selection.json").exists()
        path.unlink()
    (env.cand / "test.parquet").write_text("last, evaluated without selection")
    assert env.select()["test_files_before_selection"] == [str(env.cand / "test.parquet")]


def test_a_new_decision_discards_the_diagnostics_of_the_old_selected_checkpoint(env):
    env.fill([0.10, 0.30, 0.20])
    env.select()
    diag = env.run / "diagnostics_selected"
    diag.mkdir()
    (diag / "diagnostics.json").write_text("{}")
    env.select()  # same decision: nothing is touched
    assert (diag / "diagnostics.json").is_file()
    env.val(1, 0.50)  # epoch 1 wins now (no test file exists, so the selection may change)
    assert env.select()["selected"]["epoch"] == 1
    assert not diag.exists(), "diagnostics of epoch 2 must not be filed as those of epoch 1"


# --------------------------------------------------------------- provenance of the candidate files
def test_metrics_filed_under_the_wrong_checkpoint_are_refused(env):
    env.fill([0.10, 0.30, 0.20])
    env.val(1, 0.10, config={"model_dir": str(env.run / "epoch_full_sft_1")})
    env.val(2, 0.30, config={"model_dir": str(env.run / "epoch_full_sft_2")})
    env.val(3, 0.20, config={"model_dir": "outputs/sft/elsewhere/last"})  # another dir, same name
    assert env.select()["selected"]["epoch"] == 2
    (env.run / "selection.json").unlink()
    env.val(2, 0.90, config={"model_dir": str(env.run / "epoch_full_sft_1")})  # copied from epoch 1
    with pytest.raises(ValueError, match="filed as the candidate of epoch_full_sft_2"):
        env.select()
    env.val(2, 0.90)
    env.val(3, 0.20, config={"model_dir": str(env.run / "selected")})
    with pytest.raises(ValueError, match="filed as the candidate of last"):
        env.select()
    assert not (env.run / "selection.json").exists()


def test_candidates_decoded_with_different_settings_are_selected_but_warned_about(env, capsys):
    env.val(1, 0.10, config={"batch_size": 16, "num_beams": 50})
    env.val(2, 0.30, config={"batch_size": 48, "num_beams": 50})
    env.val(3, 0.20, config={"batch_size": 48, "num_beams": 50})
    assert env.select()["selected"]["epoch"] == 2
    err = capsys.readouterr().err
    assert "different batch_size" in err and "different num_beams" not in err


# --------------------------------------------------------------------------------- CLI helpers
def _cli(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(CLOUD / "pipeline_tools.py"), *map(str, args)],
        capture_output=True,
        text=True,
    )


def test_cli_select_epoch_last_stage_and_json_get(env):
    env.fill([0.10, 0.30, 0.20])
    got = _cli("last-stage", "--config", env.eff)
    assert got.stdout.split() == ["full_sft", "3"], got.stderr
    done = _cli("select-epoch", "--run-dir", env.run, "--cand-dir", env.cand, "--config", env.eff)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    assert out["selected_epoch"] == 2 and out["fixed_epoch"] == 3 and out["HR@50"]["2"] == 0.30
    sel = env.run / "selection.json"
    assert _cli("json-get", "--file", sel, "selected_is_fixed").stdout.strip() == "false"
    assert _cli("json-get", "--file", sel, "selected.epoch").stdout.strip() == "2"
    assert _cli("json-get", "--file", sel, "metric").stdout.strip() == "HR@50"
    env.val(2, None)
    (env.run / "selection.json").unlink()
    failed = _cli("select-epoch", "--run-dir", env.run, "--cand-dir", env.cand, "--config", env.eff)
    assert failed.returncode != 0 and "no HR@50" in failed.stderr


def test_link_copy_handles_files_directories_and_named_files(tmp_path):
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    (src / "a.txt").write_text("a")
    (src / "b.txt").write_text("b")
    (src / "sub" / "c.txt").write_text("c")
    tools.link_copy(src, tmp_path / "dir")
    assert (tmp_path / "dir" / "sub" / "c.txt").read_text() == "c"
    assert os.path.samefile(src / "a.txt", tmp_path / "dir" / "a.txt")
    tools.link_copy(src / "a.txt", tmp_path / "x" / "copy.txt")
    assert os.path.samefile(src / "a.txt", tmp_path / "x" / "copy.txt")
    tools.link_copy(src, tmp_path / "some", names=["b.txt"])
    assert [p.name for p in (tmp_path / "some").iterdir()] == ["b.txt"]
    (tmp_path / "dir" / "stale.txt").write_text("left over")
    tools.link_copy(src, tmp_path / "dir")  # replaces what is there
    assert not (tmp_path / "dir" / "stale.txt").exists()
    with pytest.raises(FileNotFoundError):
        tools.link_copy(tmp_path / "nowhere", tmp_path / "y")
    assert not list(tmp_path.rglob("*.tmp"))


def test_link_copy_falls_back_to_copies_across_file_systems(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    (src / "w.bin").write_bytes(b"weights")

    def no_link(*args, **kwargs):
        raise OSError("cross-device link")

    monkeypatch.setattr(tools.os, "link", no_link)
    tools.link_copy(src, tmp_path / "dir")
    tools.link_copy(src, tmp_path / "files", names=["w.bin"])
    for copy in (tmp_path / "dir" / "w.bin", tmp_path / "files" / "w.bin"):
        assert copy.read_bytes() == b"weights" and not os.path.samefile(copy, src / "w.bin")
    assert not list(tmp_path.rglob("*.tmp"))


# ------------------------------------------------------------- materialize / fingerprint / reuse
def test_materialize_keep_epochs_sets_the_flag_on_the_last_stage_only(tmp_path):
    plain = tools.materialize(
        SMOKE_CONFIG, [f"output_dir={tmp_path}/a", "stages.1.save_every_epoch=false"]
    )
    assert OmegaConf.load(plain).stages[1].save_every_epoch is False
    kept = tools.materialize(
        SMOKE_CONFIG,
        [f"output_dir={tmp_path}/b", "stages.1.save_every_epoch=false"],
        keep_epochs=True,
    )
    stages = OmegaConf.load(kept).stages
    assert stages[1].save_every_epoch is True
    assert "save_every_epoch" not in stages[0]  # the warm-up stage is not touched
    # a stage without the key gets it; a single-stage config works too
    cfg = tools.materialize(
        str(REPO / "configs" / "sft_warmup_only.yaml"),
        [f"output_dir={tmp_path}/c"],
        keep_epochs=True,
    )
    assert OmegaConf.load(cfg).stages[0].save_every_epoch is True


def test_an_explicit_override_with_the_same_effect_gives_the_same_config(tmp_path):
    warmup_only = str(REPO / "configs" / "sft_warmup_only.yaml")
    out = [f"output_dir={tmp_path}/o"]

    def effective(overrides, keep_epochs):
        return OmegaConf.to_container(
            OmegaConf.load(tools.materialize(warmup_only, overrides, keep_epochs=keep_epochs))
        )

    explicit = effective([*out, "+stages.0.save_every_epoch=true"], False)
    assert explicit["stages"][0]["save_every_epoch"] is True
    assert effective(out, True) == explicit
    assert effective([*out, "+stages.0.save_every_epoch=true"], True) == explicit


def test_materialize_cli_accepts_keep_epochs_between_options_and_overrides(tmp_path):
    out = _cli(
        "materialize",
        "--config",
        SMOKE_CONFIG,
        "--keep-epochs",
        f"data_dir={tmp_path}/d",
        f"output_dir={tmp_path}/r",
        "stages.1.lr=0.5",
    )
    assert out.returncode == 0, out.stderr
    stages = OmegaConf.load(out.stdout.strip()).stages
    assert stages[1].save_every_epoch is True and stages[1].lr == 0.5


def test_save_every_epoch_does_not_change_the_stage_fingerprint(tmp_path):
    def cfg(*overrides):
        eff = tools.materialize(SMOKE_CONFIG, [f"output_dir={tmp_path}/f", *overrides])
        return OmegaConf.to_container(OmegaConf.load(eff), resolve=True)

    on, off = cfg("stages.1.save_every_epoch=true"), cfg("stages.1.save_every_epoch=false")
    added = cfg("+stages.0.save_every_epoch=true")
    for i in (0, 1):
        assert tools.stage_fingerprint(on, i) == tools.stage_fingerprint(off, i)
        assert tools.stage_fingerprint(on, i) == tools.stage_fingerprint(added, i)
    # ... while a setting that changes the weights still does
    assert tools.stage_fingerprint(cfg("stages.1.lr=0.123"), 1) != tools.stage_fingerprint(on, 1)


def test_a_run_with_selection_still_reuses_a_matching_earlier_stage(tmp_path):
    src = tmp_path / "src"
    tools.materialize(SMOKE_CONFIG, [f"output_dir={src}"])  # an earlier run, no epoch weights asked
    (src / "progress.json").write_text(json.dumps({"num_processes": 1}))
    for stage in ("emb_warmup", "full_sft"):
        Env.weights(src / f"stage_{stage}", f"weights of {stage}")
    run = tmp_path / "target"
    eff = tools.materialize(
        SMOKE_CONFIG, [f"output_dir={run}", "stages.1.lr=0.2"], keep_epochs=True
    )
    assert tools.reuse_stages(src, eff) == ["emb_warmup"]
    assert OmegaConf.load(eff).stages[1].save_every_epoch is True


# -------------------------------------------------------------------------------- summary keys
def test_summary_carries_both_checkpoints_and_stays_unchanged_without_selection(env, tmp_path):
    base = tools.build_summary(env.run, env.eff, "cfg", [], env.cand)
    assert base["selection"] is None and base["val_selected"] is None
    assert base["test_selected"] is None and base["diagnostics_selected"] is None

    env.fill([0.10, 0.30, 0.20])
    env.select()
    save_json({"n_samples": N_VAL, "HR@50": 0.4}, env.cand / "test.metrics.json")
    save_json({"n_samples": N_VAL, "HR@50": 0.45}, env.cand / "selected" / "test.metrics.json")
    summary = tools.build_summary(env.run, env.eff, "cfg", [], env.cand)
    assert (
        summary["val"]["HR@50"] == 0.20 and summary["test"]["HR@50"] == 0.4
    )  # last: unchanged keys
    assert summary["val_selected"]["HR@50"] == 0.30 and summary["test_selected"]["HR@50"] == 0.45
    assert summary["selection"]["selected"]["epoch"] == 2
    assert "config" not in summary["val_selected"]


# ------------------------------------------------------------------------ verify-run (selection)
def _complete_selection_run(env: Env, hr: list[float], with_test: bool) -> dict:
    """The files of a finished selection run, enough for `verify_selection`."""
    env.fill(hr)
    sel = env.select()
    if with_test:
        for d in (env.cand, env.cand / "selected"):
            save_json({"n_samples": N_VAL, "HR@50": 0.4}, d / "test.metrics.json")
            (d / "test.parquet").write_text("test")
    (env.run / "diagnostics_selected").mkdir()
    save_json({"n_samples": 5}, env.run / "diagnostics_selected" / "diagnostics.json")
    steps = [
        "select",
        "diagnose_selected",
        "generate_val_e1",
        "evaluate_val_e1",
        "generate_val_e2",
        "evaluate_val_e2",
    ]
    if with_test:
        steps += ["generate_test_selected", "evaluate_test_selected"]
    timings = {s: 1 for s in steps}
    summary = {
        "selection": sel,
        "val_selected": {"HR@50": 1},
        "diagnostics_selected": {"x": 1},
        "test_selected": {"HR@50": 1} if with_test else None,
    }
    return {"summary": summary, "timings": timings}


def test_verify_selection_accepts_a_complete_run_and_names_what_is_missing(env):
    parts = _complete_selection_run(env, [0.1, 0.3, 0.2], with_test=True)

    def verify(splits=("val", "test"), **change):
        summary = {**parts["summary"], **change.pop("summary", {})}
        timings = change.pop("timings", parts["timings"])
        tools.verify_selection(env.run, env.cand, summary, splits, timings, 1)

    verify()
    with pytest.raises(AssertionError, match="timings.tsv has no row for step 'select'"):
        verify(timings={k: v for k, v in parts["timings"].items() if k != "select"})
    with pytest.raises(AssertionError, match="no step produced selected/test"):
        verify(timings={k: v for k, v in parts["timings"].items() if "test" not in k})
    with pytest.raises(AssertionError, match="test candidates of a non-selected epoch"):
        (env.cand / "epochs" / "1" / "test.parquet").write_text("a test file for epoch 1")
        verify()
    (env.cand / "epochs" / "1" / "test.parquet").unlink()
    with pytest.raises(AssertionError, match="test files exist although only"):
        verify(splits=("val",))
    sel = load_json(env.run / "selection.json")
    sel["selected"]["epoch"] = 3  # somebody edited the decision by hand
    sel["selected_is_fixed"] = True
    save_json(sel, env.run / "selection.json")
    with pytest.raises(AssertionError, match="the argmax is epoch 2"):
        verify(summary={"selection": sel})
