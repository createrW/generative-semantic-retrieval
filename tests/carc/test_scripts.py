"""The CARC job scripts, the matrix, and the driver's plans checked against each other."""

from __future__ import annotations

import importlib.util
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[2]
CARC = REPO / "scripts" / "carc"
SHELL_SCRIPTS = sorted([*CARC.glob("*.sh"), *CARC.glob("*.sbatch")])
SWEEP = CARC / "sweep.sbatch"
RUNBOOK = REPO / "docs" / "CLOUD_RUNBOOK.md"
LR_KEY = "stages.1.lr="
DEFAULT_MICRO_BATCH = 16


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


tools = _load("pipeline_tools_for_carc_tests", REPO / "scripts/cloud/pipeline_tools.py")


@pytest.fixture(scope="module")
def carcctl():
    # a private copy: these tests use the real repository, the driver tests patch REPO
    return _load("carcctl_for_script_tests", CARC / "carcctl.py")


def sbatch_option(script: Path, name: str) -> str:
    match = re.search(rf"^#SBATCH --{name}=(\S+)$", script.read_text(), re.MULTILINE)
    assert match, f"{script.name} has no #SBATCH --{name}"
    return match[1]


# ------------------------------------------------------------------------------ shell files
@pytest.mark.parametrize("script", SHELL_SCRIPTS, ids=lambda p: p.name)
def test_shell_syntax(script):
    result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_the_job_files_exist():
    for name in ("env.sbatch", "sweep.sbatch", "common.sh", "matrix.txt", "matrix_rehearsal.txt",
                 "carcctl.py"):
        assert (CARC / name).is_file(), name


def test_the_driver_runs_with_help_and_reads_no_configuration():
    env = {**os.environ, "CARCCTL_DIR": "/nonexistent/state"}
    for args in (["--help"], ["plan", "--help"], ["submit", "--help"], ["pull", "--help"]):
        result = subprocess.run([sys.executable, str(CARC / "carcctl.py"), *args], env=env,
                                capture_output=True, text=True, timeout=60)
        assert result.returncode == 0 and "usage" in result.stdout, result.stderr


# ---------------------------------------------------------------------------- site identifiers
PLACEHOLDER_FREE = re.compile(
    r"/(?:scratch|home|project)\d*/(?!<)[A-Za-z]|/Users/\w+|[\w-]+\.(?:hpc\.)?usc\.edu")


def test_no_site_paths_in_the_files_of_this_workstream():
    """Cluster paths with a user name and the cluster's host names never appear (they live in
    .carc/config.env); the runbook writes /scratch1/<NETID>/... and <LOGIN_HOST>."""
    files = [*CARC.glob("*"), *Path(__file__).parent.glob("*.py"), RUNBOOK]
    for path in files:
        if path.is_file() and path.suffix != ".pyc":
            hit = PLACEHOLDER_FREE.search(path.read_text())
            assert not hit, f"{path.relative_to(REPO)}: {hit[0]!r} looks like a site path"


def test_state_directory_is_git_ignored():
    assert "/.carc/" in (REPO / ".gitignore").read_text().splitlines()


@pytest.mark.skipif(not os.environ.get("CARC_SITE_CONFIG"),
                    reason="opt-in: CARC_SITE_CONFIG=<path of the real config.env>")
def test_no_committed_file_holds_a_value_of_the_site_configuration(carcctl):
    """Run by hand by whoever owns the configuration; it is never read by the default suite."""
    values = carcctl.parse_env_file(Path(os.environ["CARC_SITE_CONFIG"]).read_text())
    secrets = {v for k, v in values.items() if k != "CARC_SOCKET" and len(v) >= 4}
    # tracked files and files not yet added (a task's new files are untracked until its commit);
    # `.carc/` is git-ignored and therefore never listed
    listing = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    tracked = subprocess.run(listing, cwd=REPO, capture_output=True, check=True).stdout.split(b"\0")
    leaks = []
    for name in filter(None, tracked):
        path = REPO / name.decode()
        if not path.is_file():
            continue
        data = path.read_bytes()
        leaks += [name.decode() for s in secrets if s.encode() in data]
    assert not leaks, f"committed files hold site values: {sorted(set(leaks))}"  # names, no values


# -------------------------------------------------------------------------------- the matrix
def shell_row(matrix: Path, index: int) -> list[str]:
    """The row exactly as sweep.sbatch extracts it, split the way its `read -r` splits it."""
    cmd = (f"sed -e 's/#.*$//' {shlex.quote(str(matrix))} | grep -v -E '^[[:space:]]*$' "
           f"| sed -n '{index + 1}p'")
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout.split()


def last_stage(cfg) -> int:
    return len(cfg.stages) - 1


def check_rows(carcctl, matrix: Path) -> list[dict]:
    rows = carcctl.read_matrix(matrix)
    assert rows, f"{matrix.name} has no rows"
    names = [r["run"] for r in rows]
    assert len(set(names)) == len(names), f"run names must be unique: {names}"
    for row in rows:
        assert re.fullmatch(r"[A-Za-z0-9._-]+", row["run"]), row["run"]
        assert set(row["splits"]) <= {"val", "test"} and "val" in row["splits"], row
        assert row["effective_batch"].isdigit()
        assert int(row["effective_batch"]) % DEFAULT_MICRO_BATCH == 0, row
        assert (REPO / row["config"]).is_file(), row["config"]
        assert shell_row(matrix, row["index"]) == [
            row["run"], ",".join(row["splits"]), row["effective_batch"], row["config"],
            *row["overrides"]], f"sweep.sbatch would read row {row['index']} differently"
        cfg = tools.apply_overrides(OmegaConf.load(REPO / row["config"]), row["overrides"])
        assert cfg.seed is not None
    return rows


def test_every_matrix_row_resolves_the_way_sweep_sbatch_reads_it(carcctl):
    rows = check_rows(carcctl, CARC / "matrix.txt")
    for row in rows:
        cfg = tools.apply_overrides(OmegaConf.load(REPO / row["config"]), row["overrides"])
        # the weights of every epoch of the last stage are kept: selection needs them
        assert cfg.stages[last_stage(cfg)].save_every_epoch is True, row["run"]


def test_learning_rate_variants_never_evaluate_test(carcctl):
    rows = carcctl.read_matrix(CARC / "matrix.txt")
    variants = [r for r in rows if any(o.startswith(LR_KEY) for o in r["overrides"])]
    assert variants, "the matrix has no learning-rate rows"
    for row in variants:
        assert row["splits"] == ["val"], f"{row['run']}: a sensitivity row must not touch test"


def test_the_rehearsal_matrix_is_one_validation_only_row(carcctl):
    rows = check_rows(carcctl, CARC / "matrix_rehearsal.txt")
    assert len(rows) == 1 and rows[0]["splits"] == ["val"]
    cfg = tools.apply_overrides(OmegaConf.load(REPO / rows[0]["config"]), rows[0]["overrides"])
    assert cfg.stages[last_stage(cfg)].epochs >= 2, "the rehearsal must exercise epoch selection"


def read_job(path: Path) -> dict:
    job = {}
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            job[key.strip()] = value.strip()
    return job


def normal(overrides) -> list[str]:
    """Overrides without `save_every_epoch` (selection plumbing differs by design)."""
    return sorted(o.lstrip("+") for o in overrides if "save_every_epoch" not in o)


# Differences between the two descriptions of the experiment that are intended, not accidents.
MATRIX_ONLY = {"warmup_full_seed43"}  # design D6: the seed replicate exists on CARC only
COLAB_REHEARSAL_PREFIX = "rehearsal"  # Colab rehearsal jobs; the CARC one is matrix_rehearsal.txt


def test_matrix_and_colab_jobs_describe_the_same_runs(carcctl):
    matrix = {r["run"]: r for r in carcctl.read_matrix(CARC / "matrix.txt")}
    jobs = {}
    for path in sorted((REPO / "scripts/colab/jobs").glob("*.job")):
        job = read_job(path)
        jobs[job["RUN"]] = job
    assert set(matrix) - set(jobs) <= MATRIX_ONLY, sorted(set(matrix) - set(jobs))
    colab_only = set(jobs) - set(matrix)
    assert all(name.startswith(COLAB_REHEARSAL_PREFIX) for name in colab_only), sorted(colab_only)
    for name in colab_only:  # a rehearsal is never an experiment: validation only
        assert jobs[name].get("EVAL_SPLITS", "val test").split() == ["val"], name
    shared = sorted(set(matrix) & set(jobs))
    assert len(shared) >= 8, shared
    for run in shared:
        row, job = matrix[run], jobs[run]
        assert job["CONFIG"] == row["config"], run
        assert normal(job.get("OVERRIDES", "").split()) == normal(row["overrides"]), run
        assert int(job.get("EFFECTIVE_BATCH", "256")) == int(row["effective_batch"]), run
        assert job.get("EVAL_SPLITS", "val test").split() == row["splits"], run
        assert job.get("SELECT_CHECKPOINT") == "epochs", run  # every shared run selects its epoch


# ------------------------------------------------------------- the driver against the scripts
def test_driver_defaults_equal_the_sbatch_headers_and_defaults(carcctl):
    for kind, script in (("env", CARC / "env.sbatch"), ("sweep", SWEEP)):
        k = carcctl.KINDS[kind]
        assert int(sbatch_option(script, "cpus-per-task")) == k.cpus, kind
        assert int(sbatch_option(script, "mem").rstrip("G")) == k.mem_gb, kind
        assert sbatch_option(script, "job-name") == k.job_name, kind
        assert k.script == f"scripts/carc/{script.name}"
    assert sbatch_option(CARC / "env.sbatch", "time") == carcctl.KINDS["env"].time
    assert carcctl.KINDS["rehearsal"].script == "scripts/carc/sweep.sbatch"
    assert carcctl.KINDS["rehearsal"].cpus == carcctl.KINDS["sweep"].cpus
    assert carcctl.KINDS["rehearsal"].mem_gb == carcctl.KINDS["sweep"].mem_gb
    text = SWEEP.read_text()
    assert f'PER_DEVICE_BATCH="${{PER_DEVICE_BATCH:-{carcctl.DEFAULT_PER_DEVICE_BATCH}}}"' in text
    assert f'INFER_BATCH="${{INFER_BATCH:-{carcctl.DEFAULT_INFER_BATCH}}}"' in text
    assert 'SELECT_CHECKPOINT="${SELECT_CHECKPOINT:-epochs}"' in text
    assert carcctl.DEFAULT_PER_DEVICE_BATCH == DEFAULT_MICRO_BATCH
    assert 'MATRIX="${MATRIX:-scripts/carc/matrix.txt}"' in text
    assert carcctl.KINDS["sweep"].matrix == "scripts/carc/matrix.txt"
    # the environment the driver's preflight looks for is the one the job scripts default to
    default_env = f'GENREC_ENV="${{GENREC_ENV:-{carcctl.DEFAULT_ENV_DIR}}}"'
    assert default_env in (CARC / "common.sh").read_text()
    assert default_env in (CARC / "env.sbatch").read_text()
    assert "genrec_env.ok" in (CARC / "common.sh").read_text()
    assert "genrec_env.ok" in (CARC / "env.sbatch").read_text()


def shell_code(path: Path) -> str:
    """The file without comment lines and trailing comments (a variable that is only mentioned in
    the header is not read)."""
    lines = [re.sub(r"\s#.*$", "", ln) for ln in path.read_text().splitlines()
             if not ln.lstrip().startswith("#")]
    return "\n".join(lines)


def test_every_exported_variable_is_read_by_the_script_it_is_exported_to(carcctl):
    sweep = shell_code(SWEEP) + shell_code(CARC / "common.sh")
    env_job = shell_code(CARC / "env.sbatch")
    for name in ("MATRIX", "EVAL_SPLITS_OVERRIDE", "SELECT_CHECKPOINT", "INFER_MAX_SAMPLES",
                 "DIAG_SAMPLES", "PER_DEVICE_BATCH", "INFER_BATCH", "GENREC_ENV", "HF_HOME"):
        assert re.search(rf"\$\{{?{name}\b", sweep), f"sweep.sbatch/common.sh never read {name}"
    for name in ("GENREC_ENV", "HF_HOME"):
        assert re.search(rf"\$\{{?{name}\b", env_job), f"env.sbatch never reads {name}"
    # and every variable the driver can export is one of these (nothing is exported into the void)
    plan_text = (CARC / "carcctl.py").read_text()
    exported = set(re.findall(r'exports\["([A-Z_]+)"\]', plan_text))
    assert exported == {"MATRIX", "EVAL_SPLITS_OVERRIDE", "SELECT_CHECKPOINT", "INFER_MAX_SAMPLES",
                        "DIAG_SAMPLES", "PER_DEVICE_BATCH", "INFER_BATCH", "GENREC_ENV", "HF_HOME"}


@pytest.fixture
def real_cfg(tmp_path, carcctl):
    config = tmp_path / "config.env"
    config.write_text("CARC_HOST=login.example.invalid\nCARC_USER=tester\nCARC_ACCOUNT=acct_demo\n"
                      f"CARC_SOCKET={tmp_path}/s\nCARC_PROJECT_DIR=/srv/example/genrec_project\n"
                      "CARC_ENV=/srv/example/envs/genrec\nCARC_HF_HOME=/srv/example/hf\n")
    return carcctl.load_cfg(str(config), environ={"CARCCTL_DIR": str(tmp_path)})


PLANS = [
    ["env"], ["env", "--gpu", "a40"], ["sweep", "--gpu", "a40"], ["rehearsal"],
    ["rehearsal", "--gpu", "l40s"],
    ["sweep", "--time", "12:00:00"], ["sweep", "--splits-override", "val", "--time", "24:00:00"],
    ["sweep", "--gpu", "a100", "--time", "48:00:00", "--array", "0-3"],
    ["sweep", "--gpu", "l40s", "--time", "10:00:00", "--array", "0-5"],
    ["sweep", "--time", "12:00:00", "--select", "none", "--per-device-batch", "32"],
]


@pytest.mark.parametrize("args", PLANS, ids=lambda a: " ".join(a))
def test_every_planned_submission_respects_the_discovery_limits(carcctl, real_cfg, args):
    parsed = carcctl.build_parser().parse_args(["plan", *args])
    plan = carcctl.build_plan(real_cfg, parsed)
    gpu, model = plan["gpu"], carcctl.gpu_spec(plan["gpu"])
    partition = carcctl.PARTITIONS[plan["partition"]]
    assert plan["gpus_per_node"] <= model.per_node and plan["nodes"] == 1
    assert plan["cpus_per_task"] <= model.max_cpus and plan["mem_gb"] <= model.max_mem_gb
    assert plan["time_minutes"] <= partition.max_minutes
    assert gpu in partition.gpus or (gpu == "any40" and set(carcctl.ANY40_MODELS) & partition.gpus)
    assert plan["max_concurrent"] * plan["gpus_per_node"] <= carcctl.USER_GPU_CAPS.get(gpu, 36)
    assert plan["tasks"] <= partition.user_submitted
    assert (REPO / plan["script"]).is_file()
    if plan["matrix"]:
        assert (REPO / plan["matrix"]).is_file()
    # nothing left to fill in, and the command survives the shell quoting it will go through
    text = plan["command"]
    assert not re.search(r"[<>]|PLACEHOLDER|project_id", text), text
    inner = shlex.split(text)
    assert inner[:2] == ["cd", "/srv/example/genrec_project"]
    assert inner[2:5] == ["&&", "mkdir", "-p"]
    assert inner[inner.index("sbatch"):] == plan["argv"]
    assert plan["su_per_minute_per_task"] == carcctl.su_per_minute(
        plan["cpus_per_task"], plan["mem_gb"], gpu, plan["gpus_per_node"])
    export = next(a for a in plan["argv"] if a.startswith("--export=ALL"))
    assert all("=" in pair for pair in export.removeprefix("--export=ALL,").split(",") if pair)


def test_the_default_sweep_plan_covers_every_row_and_evaluates_test_only_where_the_matrix_says(
        carcctl, real_cfg):
    rows = carcctl.read_matrix(CARC / "matrix.txt")
    plan = carcctl.build_plan(real_cfg, carcctl.build_parser().parse_args(["plan", "sweep"]))
    assert plan["array"] == f"0-{len(rows) - 1}" and plan["tasks"] == len(rows)
    assert [r["evaluates_test"] for r in plan["rows"]] == ["test" in r["splits"] for r in rows]
    pass_one = carcctl.build_plan(real_cfg, carcctl.build_parser().parse_args(
        ["plan", "sweep", "--splits-override", "val"]))
    assert not any(r["evaluates_test"] for r in pass_one["rows"])


# ------------------------------------------------------------------------------------- runbook
def runbook_section(number: int) -> str:
    text = RUNBOOK.read_text()
    start = text.index(f"\n## {number}. ")
    end = text.index(f"\n## {number + 1}. ")
    return text[start:end]


def runbook_commands() -> list[list[str]]:
    """Every `carcctl ...` / `scripts/carc/carcctl.py ...` command line inside a code block of the
    CARC section, split like a shell would, with the placeholders of the text filled in."""
    fill = [("<T1>", "12:00:00"), ("<T2>", "12:00:00"), ("<作业号>_<任务下标>", "123_0"),
            ("<作业号>_0", "123_0"), ("<作业号>", "123")]
    commands, in_block = [], False
    for line in runbook_section(5).splitlines():
        line = line.strip()
        if line.startswith("```"):
            in_block = not in_block
            continue
        if not in_block or not (line.startswith("carcctl ")
                                or "scripts/carc/carcctl.py" in line.split("#")[0]):
            continue
        for old, new in fill:
            line = line.replace(old, new)
        words = shlex.split(line, comments=True)
        if words[0] == "carcctl":
            words = words[1:]
        elif "scripts/carc/carcctl.py" in words[1:2]:
            words = words[2:]
        else:
            continue
        commands.append(words)
    return commands


def test_every_command_of_the_runbook_is_accepted_by_the_driver(carcctl, real_cfg):
    commands = runbook_commands()
    assert len(commands) >= 15, commands
    parser = carcctl.build_parser()
    seen = set()
    for words in commands:
        args = parser.parse_args(words)  # unknown sub-command or flag: SystemExit
        seen.add(args.cmd)
        if args.cmd in ("plan", "submit"):
            plan = carcctl.build_plan(real_cfg, args)  # and the planner accepts the request
            assert plan["tasks"] >= 1
        if args.cmd == "submit":
            assert args.approved_by, f"the runbook submits without --approved-by: {words}"
        if args.cmd == "sh":
            command = args.command[1:] if args.command[:1] == ["--"] else args.command
            assert command and not carcctl._FORBIDDEN.search(" ".join(command)), words
    assert seen >= {"login-help", "check", "push", "plan", "submit", "status", "logs", "pull", "sh"}


def test_every_flag_the_runbook_names_exists(carcctl):
    """`--flag` words of the CARC section belong to the driver or to a named other tool."""
    others = {"--me", "--start",     # squeue
              "--export",            # sbatch
              "--gres", "--constraint",  # sbatch (what `--gpu any40` expands to)
              "--sort",              # squeue (queue reading, §5.0)
              "--checksum",          # rsync (push compares contents, see the `push` row)
              "--root",              # scripts/cloud/sweep_report.py
              "--delete"}            # "rsync never uses --delete"
    parser = carcctl.build_parser()
    known = set()
    for action in parser._subparsers._group_actions:
        for sub in action.choices.values():
            known |= {opt for a in sub._actions for opt in a.option_strings}
    mentioned = set(re.findall(r"--[a-z][a-z0-9-]*", runbook_section(5)))
    assert not (mentioned - known - others), sorted(mentioned - known - others)
    assert {"--approved-by", "--splits-override", "--select", "--with-candidates"} <= mentioned
    assert "--root" in sweep_report_flags(), "scripts/cloud/sweep_report.py lost --root"


def sweep_report_flags() -> set[str]:
    return set(re.findall(r'"(--[a-z-]+)"', (REPO / "scripts/cloud/sweep_report.py").read_text()))
