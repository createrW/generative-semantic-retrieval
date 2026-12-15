"""`run_pipeline.sh` with SELECT_CHECKPOINT=epochs: orchestration, test discipline, resume, D8.

The genrec modules are replaced by a fake interpreter whose validation / test metrics are looked
up from the epoch recorded in the checkpoint directory it is asked to evaluate, so every case (who
wins, ties, a non-final winner) is constructed, not hoped for. The fake records, with each call,
whether `selection.json` existed and which test files existed at that moment.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from genrec.common.io import load_json
from genrec.sft.build_dataset import main as build_main

REPO = Path(__file__).resolve().parents[2]
CLOUD = REPO / "scripts" / "cloud"
SMOKE_CONFIG = str(REPO / "configs" / "sft_smoke.yaml")
LEGACY_SCRIPT = Path(__file__).parent / "fixtures" / "run_pipeline_pass1.sh"

FAKE = """#!{python}
import json, os, runpy, shutil, sys
from pathlib import Path

args = sys.argv[1:]
mods = [i for i, a in enumerate(args[:-1]) if a == "-m" and args[i + 1].startswith("genrec.")]
if not mods:  # `python scripts/cloud/pipeline_tools.py ...` runs for real
    sys.argv = args
    runpy.run_path(args[0], run_name="__main__")
    sys.exit(0)
module, rest = args[mods[-1] + 1], args[mods[-1] + 2:]
launcher = " ".join(args[: mods[-1]])
kv = dict(a.split("=", 1) for a in rest if "=" in a and not a.startswith("--"))
# train / diagnose get the run's effective config; generate / evaluate get configs/infer.yaml and
# name the run through model_dir (<run>/last, <run>/epoch_*, <run>/selected)
if "model_dir" in kv:
    cfg, run = None, Path(kv["model_dir"]).parent
else:
    from omegaconf import OmegaConf
    cfg = OmegaConf.to_container(OmegaConf.load(rest[rest.index("--config") + 1]), resolve=True)
    run = Path(cfg["output_dir"])
cand = Path(os.environ["CAND_ROOT"]) / run.name
tests = []
if cand.exists():
    tests = sorted(p.relative_to(cand).as_posix() for p in cand.rglob("test.*"))
step_file = run / "logs" / "current_step"
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({{
        "module": module, "kv": kv, "launcher": launcher,
        "cuda": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "selection_exists": (run / "selection.json").exists(), "test_files": tests,
        "current_step": step_file.read_text().split()[0] if step_file.exists() else None,
    }}) + "\\n")
fail = os.environ.get("FAKE_FAIL_MODEL")
if module == "genrec.infer.generate" and fail and kv.get("model_dir", "").endswith(fail):
    print("injected failure", file=sys.stderr)
    sys.exit(3)
if module == "genrec.sft.train":
    for st in cfg["stages"]:
        name, epochs = st["name"], int(st["epochs"])
        stage = run / f"stage_{{name}}"
        stage.mkdir(parents=True, exist_ok=True)
        (stage / "model.safetensors").write_text(f"{{name}} epoch {{epochs}}")
        (stage / "genrec_meta.json").write_text(json.dumps({{"epoch": epochs, "stage": name}}))
        if st.get("save_every_epoch"):
            for k in range(1, epochs):
                d = run / f"epoch_{{name}}_{{k}}"
                d.mkdir(parents=True, exist_ok=True)
                (d / "model.safetensors").write_text(f"{{name}} epoch {{k}}")
                (d / "genrec_meta.json").write_text(json.dumps({{"epoch": k, "stage": name}}))
    shutil.copytree(run / f"stage_{{cfg['stages'][-1]['name']}}", run / "last", dirs_exist_ok=True)
    (run / "metrics.json").write_text(json.dumps({{
        "final_val_subset_eval": {{"acc_all4": 0.1}}, "n_processes": 1, "seconds_total": 2.0,
        "stages": [{{"stage": s["name"], "seconds": 1.0, "optimizer_steps": 2}}
                   for s in cfg["stages"]]}}))
elif module == "genrec.sft.diagnose":
    out = Path(kv.get("diagnose.out_dir") or cfg["diagnose"]["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    conc = {{"effective_codes": 3.0, "top1_share": 0.5}}
    lv = {{"acc_within_level": 0.5, "pred_concentration": conc, "target_concentration": conc,
           "kl_pred_to_target": 0.1}}
    model = kv.get("diagnose.model_dir") or cfg["diagnose"]["model_dir"]
    (out / "diagnostics.json").write_text(json.dumps({{
        "split": "val", "n_samples": 5, "acc_all4_teacher_forcing": 0.1, "popularity_hr50": 0.01,
        "levels": {{"a": lv}}, "model_dir": model}}))
elif module == "genrec.infer.generate":
    import pyarrow as pa
    import pyarrow.parquet as pq
    out = Path(kv["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    n, i = int(kv.get("num_shards", 1)), int(kv.get("shard_id", 0))
    name = kv["split"] + (".parquet" if n == 1 or kv.get("merge") == "true"
                          else f".shard{{i}}of{{n}}.parquet")
    ref = pq.read_table(Path(kv["data_dir"]) / "sft" / (kv["split"] + ".parquet"),
                        columns=["user_idx", "target"]).to_pydict()
    users, targets = ref["user_idx"], ref["target"]
    if kv.get("max_samples"):
        users, targets = users[: int(kv["max_samples"])], targets[: int(kv["max_samples"])]
    if ".shard" in name:
        users, targets = users[i::n], targets[i::n]
    k = int(kv["num_beams"])
    pq.write_table(pa.table({{"user_idx": users, "target": targets,
                              "cand_items": [list(range(u, u + k)) for u in users]}}),
                   out / name)
elif module == "genrec.infer.evaluate":
    import pyarrow.parquet as pq
    out = Path(kv["output_dir"])
    n = pq.ParquetFile(out / (kv["split"] + ".parquet")).metadata.num_rows
    epoch = json.loads((Path(kv["model_dir"]) / "genrec_meta.json").read_text())["epoch"]
    table = json.loads(os.environ["FAKE_HR"])[kv["split"]]
    (out / (kv["split"] + ".metrics.json")).write_text(json.dumps({{
        "HR@50": table[str(epoch)], "NDCG@50": 0.01, "n_samples": n, "K": int(kv["num_beams"]),
        "candidates": str(out / (kv["split"] + ".parquet")),
        "config": {{"model_dir": kv["model_dir"], "max_samples": kv.get("max_samples")}}}}))
"""


@pytest.fixture(scope="module")
def sft_data(synthetic_data_dir, tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("selection_data")
    shutil.copytree(synthetic_data_dir, d, dirs_exist_ok=True)
    build_main(["--config", SMOKE_CONFIG, f"data_dir={d}"])
    return d


def last_stage_config(run_dir: Path) -> dict:
    return OmegaConf.to_container(OmegaConf.load(run_dir / "pipeline_config.yaml"))["stages"][-1]


class Pipeline:
    """One pipeline invocation after another in the same tmp tree, driven by a fake interpreter."""

    def __init__(self, tmp_path: Path, data_dir: Path, name: str = "fake") -> None:
        self.tmp, self.data, self.name = tmp_path, data_dir, name
        self.fake = tmp_path / "fakepython"
        self.fake.write_text(FAKE.format(python=sys.executable))
        self.fake.chmod(0o755)
        self.log = tmp_path / "calls.jsonl"
        self.run_dir = tmp_path / "outputs" / "sft" / name
        self.cand_root = tmp_path / "cand"
        self.cand = self.cand_root / name

    def run(
        self, *, script: Path | None = None, hr=None, overrides=(), **env
    ) -> subprocess.CompletedProcess:
        self.log.unlink(missing_ok=True)
        hr = hr or {
            "val": {"1": 0.10, "2": 0.30, "3": 0.20},
            "test": {"1": 0.1, "2": 0.4, "3": 0.2},
        }
        full_env = {
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "PYTHON": str(self.fake),
            "FAKE_LOG": str(self.log),
            "FAKE_HR": json.dumps(hr),
            "DATA_DIR": str(self.data),
            "CAND_ROOT": str(self.cand_root),
            "NUM_GPUS": "1",
            "NUM_BEAMS": "5",
            "HOME": str(self.tmp),
            "SELECT_METRIC": "HR@50",
            **env,
        }
        return subprocess.run(
            [
                "bash",
                str(script or CLOUD / "run_pipeline.sh"),
                SMOKE_CONFIG,
                f"output_dir={self.run_dir}",
                "stages.1.epochs=3",
                *overrides,
            ],
            capture_output=True,
            text=True,
            env=full_env,
        )

    @property
    def calls(self) -> list[dict]:
        return (
            [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []
        )

    def by(self, module: str) -> list[dict]:
        return [c for c in self.calls if c["module"] == module]

    def models(self, module="genrec.infer.generate", split=None) -> list[str]:
        """Basenames (`last`, `epoch_full_sft_2`, `selected`) of the checkpoints a module got."""
        return [
            Path(c["kv"]["model_dir"]).name
            for c in self.by(module)
            if split is None or c["kv"]["split"] == split
            if "merge" not in c["kv"]
        ]

    def timings(self) -> list[str]:
        rows = (self.run_dir / "logs" / "timings.tsv").read_text().splitlines()
        return [r.split("\t")[0] for r in rows]

    def files(self, root: Path) -> set[str]:
        return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def pipe(tmp_path, sft_data) -> Pipeline:
    return Pipeline(tmp_path, sft_data)


def _ok(proc: subprocess.CompletedProcess) -> None:
    assert proc.returncode == 0, proc.stdout + proc.stderr


# ----------------------------------------------------------------- the rule and its artifacts
def test_selection_run_validates_every_epoch_selects_and_tests_only_two_checkpoints(pipe):
    proc = pipe.run(SELECT_CHECKPOINT="epochs")
    _ok(proc)
    sel = load_json(pipe.run_dir / "selection.json")
    assert sel["selected"]["epoch"] == 2 and sel["fixed"]["epoch"] == 3
    assert [c["HR@50"] for c in sel["candidates"]] == [0.10, 0.30, 0.20]
    assert sel["n_samples"] == 200 and sel["truncated"] is False and sel["stage"] == "full_sft"

    # validation of every epoch, `last` first; then test for `last` and `selected` and nothing else
    assert pipe.models(split="val") == ["last", "epoch_full_sft_1", "epoch_full_sft_2"]
    assert pipe.models(split="test") == ["last", "selected"]
    assert pipe.models("genrec.infer.evaluate", "test") == ["last", "selected"]
    assert pipe.by("genrec.sft.train")[0]["kv"] == {}
    assert (
        last_stage_config(pipe.run_dir)["save_every_epoch"] is True
    )  # --keep-epochs reached the trainer

    # the discipline: no test call before selection.json exists, no test file before the first
    # test call
    first_test = next(i for i, c in enumerate(pipe.calls) if c["kv"].get("split") == "test")
    assert all(c["selection_exists"] for c in pipe.calls[first_test:])
    assert all(not c["test_files"] for c in pipe.calls[:first_test])
    assert (pipe.cand / "epochs" / "1" / "val.metrics.json").is_file()
    assert (pipe.cand / "epochs" / "2" / "val.metrics.json").is_file()
    assert not list((pipe.cand / "epochs").rglob("test.*")), "a non-selected epoch got a test file"

    # artifacts
    assert (pipe.run_dir / "selected" / "model.safetensors").read_text() == "full_sft epoch 2"
    assert os.path.samefile(
        pipe.run_dir / "selected" / "model.safetensors",
        pipe.run_dir / "epoch_full_sft_2" / "model.safetensors",
    )
    assert load_json(pipe.cand / "selected" / "val.metrics.json")["HR@50"] == 0.30
    assert load_json(pipe.cand / "selected" / "test.metrics.json")["HR@50"] == 0.40
    assert load_json(pipe.cand / "test.metrics.json")["HR@50"] == 0.20  # `last`, the fixed recipe
    assert load_json(pipe.cand / "val.metrics.json")["HR@50"] == 0.20
    diag = [
        load_json(pipe.run_dir / d / "diagnostics.json")["model_dir"]
        for d in ("diagnostics", "diagnostics_selected")
    ]
    assert diag[0].endswith("/last") and diag[1].endswith("/selected")

    summary = load_json(pipe.run_dir / "summary.json")
    assert summary["selection"] == sel
    assert summary["val"]["HR@50"] == 0.20 and summary["test"]["HR@50"] == 0.20  # fixed recipe
    assert summary["val_selected"]["HR@50"] == 0.30 and summary["test_selected"]["HR@50"] == 0.40
    assert summary["diagnostics_selected"]["n_samples"] == 5
    assert not (pipe.run_dir / "logs" / "current_step").exists()
    for step in (
        "generate_val_e1",
        "evaluate_val_e2",
        "select",
        "diagnose_selected",
        "generate_test_selected",
        "evaluate_test_selected",
        "summary",
    ):
        assert step in pipe.timings(), step


def test_when_the_last_epoch_wins_selected_is_linked_not_regenerated(pipe):
    hr = {"val": {"1": 0.1, "2": 0.2, "3": 0.5}, "test": {"1": 0.0, "2": 0.0, "3": 0.4}}
    _ok(pipe.run(hr=hr, SELECT_CHECKPOINT="epochs"))
    assert load_json(pipe.run_dir / "selection.json")["selected_is_fixed"] is True
    assert pipe.models(split="test") == ["last"], (
        "one test generation: selected IS the fixed recipe"
    )
    assert os.path.samefile(pipe.cand / "selected" / "test.parquet", pipe.cand / "test.parquet")
    assert os.path.samefile(
        pipe.cand / "selected" / "test.metrics.json", pipe.cand / "test.metrics.json"
    )
    assert (
        len(pipe.by("genrec.sft.diagnose")) == 1
    )  # diagnostics_selected is a link of diagnostics/
    assert os.path.samefile(
        pipe.run_dir / "diagnostics_selected" / "diagnostics.json",
        pipe.run_dir / "diagnostics" / "diagnostics.json",
    )
    assert "link_test_selected" in pipe.timings() and "generate_test_selected" not in pipe.timings()
    summary = load_json(pipe.run_dir / "summary.json")
    assert summary["test_selected"] == summary["test"] and summary["val_selected"] == summary["val"]


def test_a_tie_between_a_middle_epoch_and_the_last_goes_to_the_earlier_one(pipe):
    hr = {"val": {"1": 0.1, "2": 0.3, "3": 0.3}, "test": {"1": 0.1, "2": 0.1, "3": 0.1}}
    _ok(pipe.run(hr=hr, EVAL_SPLITS="val", SELECT_CHECKPOINT="epochs"))
    sel = load_json(pipe.run_dir / "selection.json")
    assert sel["selected"]["epoch"] == 2 and sel["selected_is_fixed"] is False


def test_val_only_never_writes_a_test_file_anywhere(pipe):
    proc = pipe.run(EVAL_SPLITS="val", SELECT_CHECKPOINT="epochs")
    _ok(proc)
    assert (pipe.run_dir / "selection.json").is_file() and (pipe.run_dir / "selected").is_dir()
    assert pipe.models(split="test") == []
    assert all(c["kv"].get("split") in (None, "val") for c in pipe.calls)
    assert not [p for root in (pipe.cand_root, pipe.run_dir) for p in root.rglob("test*")]
    summary = load_json(pipe.run_dir / "summary.json")
    assert summary["test"] is None and summary["test_selected"] is None
    assert summary["val_selected"]["HR@50"] == 0.30 and summary["candidates"].keys() == {"val"}


def test_test_can_be_added_later_and_only_for_the_selected_and_the_last_epoch(pipe):
    _ok(pipe.run(EVAL_SPLITS="val", SELECT_CHECKPOINT="epochs"))
    again = pipe.run(EVAL_SPLITS="val test", SELECT_CHECKPOINT="epochs")
    _ok(again)
    assert pipe.by("genrec.sft.train") == []
    assert pipe.by("genrec.sft.diagnose") == []
    assert pipe.models(split="val") == []
    assert pipe.models(split="test") == ["last", "selected"]
    assert load_json(pipe.run_dir / "summary.json")["test_selected"]["HR@50"] == 0.40


def test_lost_selected_validation_files_make_the_select_step_run_again(pipe):
    """`select` is skipped only when the marker, the selected weights AND the selected validation
    files exist. With `<cand>/selected` gone it runs again, relinks them and decides the same."""
    _ok(pipe.run(EVAL_SPLITS="val", SELECT_CHECKPOINT="epochs"))
    before = (pipe.run_dir / "selection.json").read_bytes()
    assert pipe.timings().count("select") == 1
    shutil.rmtree(pipe.cand / "selected")
    _ok(pipe.run(EVAL_SPLITS="val", SELECT_CHECKPOINT="epochs"))
    assert pipe.timings().count("select") == 2
    assert pipe.models(split="val") == []  # no candidate was generated again
    assert os.path.samefile(
        pipe.cand / "selected" / "val.metrics.json", pipe.cand / "epochs" / "2" / "val.metrics.json"
    )
    assert (pipe.run_dir / "selection.json").read_bytes() == before


# ------------------------------------------------------------------------------ bad usage
@pytest.mark.parametrize(
    "env, needle",
    [
        ({"SELECT_CHECKPOINT": "best"}, "SELECT_CHECKPOINT"),
        ({"SELECT_CHECKPOINT": "epochs", "EVAL_SPLITS": "test"}, "needs val in EVAL_SPLITS"),
        ({"PRUNE_EPOCHS": "1"}, "PRUNE_EPOCHS=1 needs SELECT_CHECKPOINT=epochs"),
        ({"SELECT_CHECKPOINT": "epochs", "PRUNE_EPOCHS": "yes"}, "PRUNE_EPOCHS must be 0 or 1"),
    ],
)
def test_bad_selection_settings_exit_2_before_anything_runs(pipe, env, needle):
    proc = pipe.run(**env)
    assert proc.returncode == 2 and needle in proc.stderr, proc.stderr
    assert pipe.calls == [] and not pipe.run_dir.exists()


def test_selection_none_is_the_default_and_leaves_no_selection_artifact(pipe):
    _ok(pipe.run())  # EVAL_SPLITS defaults to "val test", SELECT_CHECKPOINT to none
    assert not (pipe.run_dir / "selection.json").exists()
    assert not (pipe.run_dir / "selected").exists() and not (pipe.cand / "selected").exists()
    assert (
        not (pipe.cand / "epochs").exists() and not (pipe.run_dir / "diagnostics_selected").exists()
    )
    assert pipe.models(split="val") == ["last"] and pipe.models(split="test") == ["last"]
    summary = load_json(pipe.run_dir / "summary.json")
    assert summary["selection"] is None and summary["val_selected"] is None
    assert summary["test_selected"] is None and summary["diagnostics_selected"] is None


# -------------------------------------------------------------------------- resume (AC2)
def test_resume_between_two_epoch_validations_recomputes_nothing_that_finished(tmp_path, sft_data):
    (tmp_path / "ref").mkdir()
    (tmp_path / "cut").mkdir()
    reference, cut = Pipeline(tmp_path / "ref", sft_data), Pipeline(tmp_path / "cut", sft_data)
    _ok(reference.run(SELECT_CHECKPOINT="epochs"))

    broken = cut.run(SELECT_CHECKPOINT="epochs", FAKE_FAIL_MODEL="epoch_full_sft_2")
    assert broken.returncode == 1
    assert (cut.cand / "epochs" / "1" / "val.metrics.json").is_file()
    assert not (cut.cand / "epochs" / "2" / "val.metrics.json").exists()
    assert not (cut.run_dir / "selection.json").exists() and not list(cut.cand.rglob("test.*"))
    assert (cut.run_dir / "logs" / "current_step").read_text().split()[0] == "generate_val_e2"

    resumed = cut.run(SELECT_CHECKPOINT="epochs")
    _ok(resumed)
    # nothing that finished is computed again: no training, no diagnose of `last`, no validation of
    # `last` or of epoch 1
    assert cut.by("genrec.sft.train") == [] and len(cut.by("genrec.sft.diagnose")) == 1
    assert cut.models(split="val") == ["epoch_full_sft_2"]
    assert cut.models(split="test") == ["last", "selected"]
    assert "--- build_dataset: skipped" in resumed.stdout and "--- train: skipped" in resumed.stdout
    assert "--- generate+evaluate val_e1: skipped" in resumed.stdout

    def comparable(path: Path) -> dict:
        sel = load_json(path / "selection.json")
        sel.pop("created_at")
        return json.loads(
            json.dumps(sel)
            .replace(str(path), "RUN")
            .replace(str(cut.cand_root), "C")
            .replace(str(reference.cand_root), "C")
        )

    assert comparable(cut.run_dir) == comparable(reference.run_dir)

    # a finished run calls nothing at all
    _ok(cut.run(SELECT_CHECKPOINT="epochs"))
    assert cut.calls == []


@pytest.mark.parametrize("gpus", ["1", "2"])
def test_a_generation_killed_halfway_leaves_partial_files_that_the_rerun_replaces(
    tmp_path, sft_data, gpus
):
    """The process dies inside the validation of epoch 2: a truncated candidate file (and, with
    shards, a stray shard file) are on disk but no metrics file. The rerun redoes that step only and
    ends with the artifacts of an uninterrupted run."""
    import pandas as pd

    (tmp_path / "ref").mkdir()
    (tmp_path / "cut").mkdir()
    reference, cut = Pipeline(tmp_path / "ref", sft_data), Pipeline(tmp_path / "cut", sft_data)
    _ok(reference.run(SELECT_CHECKPOINT="epochs", NUM_GPUS=gpus))
    broken = cut.run(SELECT_CHECKPOINT="epochs", NUM_GPUS=gpus, FAKE_FAIL_MODEL="epoch_full_sft_2")
    assert broken.returncode == 1
    junk = cut.cand / "epochs" / "2"
    junk.mkdir(parents=True, exist_ok=True)
    (junk / "val.parquet").write_bytes(b"PAR1 half a row group")
    if gpus == "2":
        (junk / "val.shard1of2.parquet").write_bytes(b"PAR1 half")
    assert not (junk / "val.metrics.json").exists()

    _ok(cut.run(SELECT_CHECKPOINT="epochs", NUM_GPUS=gpus))
    # one generation process per shard, all of them for the interrupted epoch only
    assert set(cut.models(split="val")) == {"epoch_full_sft_2"}
    assert len(cut.models(split="val")) == int(gpus) and cut.by("genrec.sft.train") == []
    assert load_json(junk / "val.metrics.json")["n_samples"] == 200
    for part in junk.glob("val*.parquet"):  # the merged file and every shard: all readable again
        assert len(pd.read_parquet(part)) > 0, part

    def comparable(run: Pipeline) -> str:
        sel = load_json(run.run_dir / "selection.json")
        sel.pop("created_at")
        return json.dumps(sel, sort_keys=True).replace(str(run.tmp), "T")

    assert comparable(cut) == comparable(reference)
    assert reference.files(reference.cand) == cut.files(cut.cand)


def test_a_failing_test_generation_keeps_the_selection_and_the_epochs_and_resumes(pipe):
    """The selected checkpoint's test generation fails: selection.json is frozen already, the epoch
    weights are not pruned (pruning waits for the summary), and the rerun does only what is left."""
    broken = pipe.run(SELECT_CHECKPOINT="epochs", PRUNE_EPOCHS="1", FAKE_FAIL_MODEL="/selected")
    assert broken.returncode == 1
    frozen = (pipe.run_dir / "selection.json").read_text()
    assert (pipe.cand / "test.metrics.json").is_file()  # `last` finished
    assert not (pipe.cand / "selected" / "test.metrics.json").exists()
    assert (pipe.run_dir / "epoch_full_sft_1").is_dir() and (
        pipe.run_dir / "epoch_full_sft_2"
    ).is_dir()
    assert not (pipe.run_dir / "summary.json").exists()

    _ok(pipe.run(SELECT_CHECKPOINT="epochs", PRUNE_EPOCHS="1"))
    assert (pipe.run_dir / "selection.json").read_text() == frozen
    assert pipe.models(split="test") == ["selected"]  # only what was missing
    assert pipe.by("genrec.sft.train") == [] and pipe.models(split="val") == []
    assert not list(pipe.run_dir.glob("epoch_*")), "the epoch weights are pruned after the summary"
    assert (pipe.run_dir / "selected" / "model.safetensors").read_text() == "full_sft epoch 2"
    assert (
        pipe.run_dir / "last" / "genrec_meta.json"
    ).is_file() and "prune_epochs" in pipe.timings()
    _ok(pipe.run(SELECT_CHECKPOINT="epochs", PRUNE_EPOCHS="1"))
    assert pipe.calls == [], "validated epochs must not need their weights again"


# ---------------------------------------------------------------- missing epochs, pruning
def test_epochs_that_were_never_kept_are_an_error_with_the_remedy(pipe):
    first = pipe.run(overrides=["stages.1.save_every_epoch=false"])  # SELECT_CHECKPOINT=none
    _ok(first)
    assert not (pipe.run_dir / "epoch_full_sft_1").exists()
    proc = pipe.run(
        SELECT_CHECKPOINT="epochs"
    )  # training is skipped: nothing can bring the epochs back
    assert proc.returncode == 1
    assert "epoch 1 of stage 'full_sft' cannot be validated" in proc.stderr
    assert "delete" in proc.stderr and "metrics.json" in proc.stderr
    assert not (pipe.run_dir / "selection.json").exists()
    assert not [c for c in pipe.calls if c["kv"].get("split") == "test"]


# ------------------------------------------------------------------ sharded generation, GPUs
def test_sharded_generation_works_for_the_new_steps(pipe):
    proc = pipe.run(SELECT_CHECKPOINT="epochs", NUM_GPUS="2", CUDA_VISIBLE_DEVICES="4,7")
    _ok(proc)
    gen = pipe.by("genrec.infer.generate")
    shards = [c for c in gen if "shard_id" in c["kv"]]
    assert {(Path(c["kv"]["model_dir"]).name, c["kv"]["split"]) for c in shards} == {
        (m, s)
        for m, s in [
            ("last", "val"),
            ("epoch_full_sft_1", "val"),
            ("epoch_full_sft_2", "val"),
            ("last", "test"),
            ("selected", "test"),
        ]
    }
    assert {c["cuda"] for c in shards} == {"4", "7"}
    merges = [c for c in gen if c["kv"].get("merge") == "true"]
    assert len(merges) == 5 and all(m["kv"]["num_shards"] == "2" for m in merges)
    for step in (
        "generate_val_e1",
        "merge_val_e1",
        "generate_test_selected",
        "merge_test_selected",
    ):
        assert step in pipe.timings(), step
    assert (pipe.run_dir / "logs" / "generate_val_e2_shard1.log").is_file()
    assert load_json(pipe.cand / "epochs" / "2" / "val.metrics.json")["n_samples"] == 200


# ------------------------------------------------ truncated rehearsal (INFER_MAX_SAMPLES)
def test_a_truncated_rehearsal_is_flagged_and_never_mistaken_for_the_full_split(pipe):
    proc = pipe.run(SELECT_CHECKPOINT="epochs", EVAL_SPLITS="val", INFER_MAX_SAMPLES="7")
    _ok(proc)
    sel = load_json(pipe.run_dir / "selection.json")
    assert sel["truncated"] is True and sel["n_samples"] == 7
    assert "TRUNCATED" in proc.stderr
    # the same candidates are refused as a result: without INFER_MAX_SAMPLES they are not the split
    (pipe.run_dir / "selection.json").unlink()
    shutil.rmtree(pipe.run_dir / "selected")
    shutil.rmtree(pipe.cand / "selected")
    refused = pipe.run(SELECT_CHECKPOINT="epochs", EVAL_SPLITS="val")
    assert refused.returncode == 1 and "full split" in refused.stdout + refused.stderr
    assert not (pipe.run_dir / "selection.json").exists()


def test_a_selection_made_from_a_truncated_rehearsal_is_never_reused_for_test(pipe):
    _ok(pipe.run(SELECT_CHECKPOINT="epochs", EVAL_SPLITS="val", INFER_MAX_SAMPLES="7"))
    assert load_json(pipe.run_dir / "selection.json")["truncated"] is True
    # the same directories again, now asking for test without the rehearsal variable: the existing
    # selection.json would be skipped and test generated for a checkpoint chosen on 7 users
    refused = pipe.run(SELECT_CHECKPOINT="epochs", EVAL_SPLITS="val test")
    assert refused.returncode == 1 and "TRUNCATED rehearsal" in refused.stderr
    assert pipe.models(split="test") == [] and not list(pipe.cand.rglob("test.*"))
    assert load_json(pipe.run_dir / "summary.json")["test"] is None  # the guard stopped the run
    # the rehearsal itself may be repeated (the variable is still set)
    _ok(pipe.run(SELECT_CHECKPOINT="epochs", EVAL_SPLITS="val", INFER_MAX_SAMPLES="7"))


# ------------------------------------------- the previous script, run by an earlier pass (D8)
def _legacy_repo(tmp_path: Path) -> Path:
    """`<root>/scripts/cloud/run_pipeline.sh` = the script as committed before this task, next to
    the CURRENT pipeline_tools.py (the cluster syncs the new code while old jobs run)."""
    script_dir = tmp_path / "legacy" / "scripts" / "cloud"
    script_dir.mkdir(parents=True)
    shutil.copy(LEGACY_SCRIPT, script_dir / "run_pipeline.sh")
    os.symlink(CLOUD / "pipeline_tools.py", script_dir / "pipeline_tools.py")
    os.symlink(REPO / "configs", tmp_path / "legacy" / "configs")  # configs/infer.yaml, relative
    return script_dir / "run_pipeline.sh"


def test_a_run_trained_and_validated_by_the_old_script_is_completed_without_retraining(
    tmp_path, sft_data
):
    pipe = Pipeline(tmp_path, sft_data)
    old = _legacy_repo(tmp_path)
    # pass 1: the old script, validation only, every epoch kept by the matrix row's override
    _ok(pipe.run(script=old, EVAL_SPLITS="val", overrides=["stages.1.save_every_epoch=true"]))
    assert not list(pipe.cand.rglob("test.*")) and not (pipe.run_dir / "selection.json").exists()
    pass1_val = (pipe.cand / "val.metrics.json").stat().st_mtime_ns
    pass1_diag = (pipe.run_dir / "diagnostics" / "diagnostics.json").stat().st_mtime_ns
    assert pipe.models("genrec.infer.evaluate") == ["last"]

    # pass 2: the new script
    proc = pipe.run(SELECT_CHECKPOINT="epochs", overrides=["stages.1.save_every_epoch=true"])
    _ok(proc)
    assert pipe.by("genrec.sft.train") == [], "the old pass already trained"
    assert pipe.by("genrec.sft.build_dataset") == []
    assert len(pipe.by("genrec.sft.diagnose")) == 1  # the selected checkpoint only; `last` exists
    assert pipe.by("genrec.sft.diagnose")[0]["kv"]["diagnose.model_dir"].endswith("/selected")
    assert pipe.models(split="val") == ["epoch_full_sft_1", "epoch_full_sft_2"], "`last` not redone"
    assert (pipe.cand / "val.metrics.json").stat().st_mtime_ns == pass1_val
    assert (pipe.run_dir / "diagnostics" / "diagnostics.json").stat().st_mtime_ns == pass1_diag
    assert pipe.models(split="test") == ["last", "selected"]
    assert all(c["selection_exists"] for c in pipe.calls if c["kv"].get("split") == "test")
    assert load_json(pipe.run_dir / "selection.json")["selected"]["epoch"] == 2


def test_the_old_script_runs_against_the_new_tools_including_stage_reuse(tmp_path, sft_data):
    """Every entry point the OLD script invokes (materialize, get, check-sft, reuse-stages, summary
    and the genrec modules), run against the new tools, on two runs where the second reuses the
    first."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first, second = (
        Pipeline(tmp_path / "a", sft_data, "src"),
        Pipeline(tmp_path / "b", sft_data, "dst"),
    )
    old = _legacy_repo(tmp_path)
    _ok(first.run(script=old))
    _ok(second.run(script=old, REUSE_STAGES_FROM=str(first.run_dir), overrides=["stages.1.lr=0.2"]))
    assert load_json(second.run_dir / "reused_stages.json")["stages"] == ["emb_warmup"]
    assert {c["module"] for c in first.calls} == {
        "genrec.sft.train",
        "genrec.sft.diagnose",
        "genrec.infer.generate",
        "genrec.infer.evaluate",
    }
    summary = load_json(first.run_dir / "summary.json")
    assert summary["val"]["n_samples"] == 200 and summary["test"]["n_samples"] == 200
    assert summary["selection"] is None  # the new summary keys exist and are null for the old flow
    assert load_json(second.run_dir / "summary.json")["reused_stages"]["stages"] == ["emb_warmup"]


def test_none_mode_issues_exactly_the_commands_and_files_of_the_old_script(tmp_path, sft_data):
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    old_dir.mkdir()
    new_dir.mkdir()
    old_pipe, new_pipe = Pipeline(old_dir, sft_data), Pipeline(new_dir, sft_data)
    _ok(old_pipe.run(script=_legacy_repo(old_dir), NUM_GPUS="2", CUDA_VISIBLE_DEVICES="0,1"))
    _ok(new_pipe.run(NUM_GPUS="2", CUDA_VISIBLE_DEVICES="0,1"))

    def normalised(pipe: Pipeline) -> list:
        text = json.dumps(
            [
                {k: c[k] for k in ("module", "kv", "launcher", "cuda", "current_step")}
                for c in pipe.calls
            ]
        )
        # generation shards run concurrently: their order in the log is not deterministic
        return sorted(
            json.dumps(c, sort_keys=True) for c in json.loads(text.replace(str(pipe.tmp), "TMP"))
        )

    assert normalised(old_pipe) == normalised(new_pipe)
    for root_old, root_new in (
        (old_pipe.run_dir, new_pipe.run_dir),
        (old_pipe.cand, new_pipe.cand),
    ):
        old_files, new_files = old_pipe.files(root_old), new_pipe.files(root_new)
        assert old_files == new_files
    assert old_pipe.timings() == new_pipe.timings()
    old_summary, new_summary = (load_json(p.run_dir / "summary.json") for p in (old_pipe, new_pipe))
    for key in ("val", "test", "diagnostics", "train", "candidates"):
        assert json.dumps(old_summary[key]).replace(str(old_dir), "T") == json.dumps(
            new_summary[key]
        ).replace(str(new_dir), "T"), key
