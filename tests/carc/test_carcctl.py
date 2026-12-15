"""scripts/carc/carcctl.py against fake `ssh` / `rsync` executables (no account, no cluster)."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import time

import pytest

LOGIN = "ssh -M -S {socket} -o ControlPersist=12h -o ServerAliveInterval=60 {user}@{host}"
SWEEP_EXPORT = ("--export=ALL,MATRIX=scripts/carc/matrix.txt,SELECT_CHECKPOINT=epochs,"
                "PER_DEVICE_BATCH=16,INFER_BATCH=48,GENREC_ENV=/srv/example/envs/genrec,"
                "HF_HOME=/srv/example/hf")


# ------------------------------------------------------------------------------ pure helpers
@pytest.mark.parametrize(("cpus", "mem", "gpu", "gpus", "nodes", "expected"), [
    (4, 16, "p100", 1, 1, 12),    # measured by the cluster guide
    (4, 16, "a40", 1, 1, 16),     # measured
    (8, 32, "a40", 1, 1, 24),     # table row of the guide
    (8, 32, "p100", 2, 4, 96),    # 4 nodes x (8 CPU + 32 GB + 2 P100), measured
    (16, 64, "a100", 2, 4, 192),  # table row of the guide
    (8, 64, "a40", 1, 1, 32),     # the sweep task
])
def test_cost_formula_reproduces_the_guides_examples(ctl, cpus, mem, gpus, nodes, gpu, expected):
    assert ctl.su_per_minute(cpus, mem, gpu, gpus, nodes) == expected


@pytest.mark.parametrize(("spec", "indices", "limit"), [
    ("0-8", list(range(9)), None),
    ("0,4", [0, 4], None),
    ("0-8:2", [0, 2, 4, 6, 8], None),
    ("1-3,5,7-9:2%2", [1, 2, 3, 5, 7, 9], 2),
    ("0-8%3", list(range(9)), 3),
    ("2,2,2", [2], None),
    ("7", [7], None),
])
def test_array_spec_counts_tasks_the_way_slurm_does(ctl, spec, indices, limit):
    assert ctl.parse_array(spec) == (indices, limit)


@pytest.mark.parametrize("spec", ["", "a", "3-1", "0-5:0", "%2", "0-5%0", "0-5%2%3", "5001",
                                  "0-9999999999", "1,,2", "5:2", "-3"])
def test_bad_array_specs_are_rejected(ctl, spec):
    with pytest.raises(ValueError):
        ctl.parse_array(spec)


@pytest.mark.parametrize(("text", "seconds"), [
    ("00:50:00", 3000), ("48:00:00", 172800), ("2-00:00:00", 172800), ("1-12:30:15", 131415),
])
def test_time_limits(ctl, text, seconds):
    assert ctl.parse_time(text) == seconds


@pytest.mark.parametrize("text", ["12h", "90", "00:00:00", "1-24:00:00", "10:61:00", ""])
def test_bad_time_limits_are_rejected(ctl, text):
    with pytest.raises(ValueError):
        ctl.parse_time(text)


def test_env_file_is_read_without_a_shell(ctl):
    values = ctl.parse_env_file(
        "# comment\n\nA=plain\nexport B='quoted # kept'\nC=\"two words\" # trailing\n"
        "D=$HOME/x   # expansion never happens\nE=\n")
    assert values == {"A": "plain", "B": "quoted # kept", "C": "two words", "D": "$HOME/x", "E": ""}
    for bad in ("no equals sign", "1A=x", "A='unbalanced", "A='x' y"):
        with pytest.raises(ctl.CtlError):
            ctl.parse_env_file(bad)


# --------------------------------------------------------------------------------- config
def test_config_errors_are_reported_without_touching_anything(env):
    env.config.write_text("CARC_HOST=h.example.invalid\n")
    rc, _, err = env.run("login-help")
    assert rc == 1 and "missing CARC_USER" in err
    env.config.write_text(env.config.read_text() + "CARC_USER=u\nCARC_ACCOUNT=<ACCOUNT>\n"
                          "CARC_SOCKET=/x\nCARC_PROJECT_DIR=/p\n")
    rc, _, err = env.run("login-help")
    assert rc == 1 and "placeholder" in err
    env.config.write_text(env.config.read_text().replace("<ACCOUNT>", "acct")
                          .replace("/p\n", "$HOME/proj\n"))
    rc, _, err = env.run("login-help")
    assert rc == 1 and "not expanded" in err
    env.config.unlink()
    rc, _, err = env.run("login-help")
    assert rc == 1 and "cannot read the configuration" in err
    assert env.fake.calls() == []


@pytest.mark.parametrize(("key", "value", "message"), [
    ("CARC_USER", "-oProxyCommand=x", "must be a plain name"),   # would be read as an ssh option
    ("CARC_USER", "a b", "must be a plain name"),
    ("CARC_USER", "a;b", "must be a plain name"),
    ("CARC_ACCOUNT", "-x", "must be a plain name"),
    ("CARC_ACCOUNT", "a$b", "must be a plain name"),
    ("CARC_HOST", "-oProxyCommand=x", "must be a host name"),
    ("CARC_HOST", "host name", "must be a host name"),
    ("CARC_HOST", "host/../x", "must be a host name"),
    ("CARC_PROJECT_DIR", "relative/dir", "absolute path of plain characters"),
    ("CARC_PROJECT_DIR", "/a b", "absolute path of plain characters"),
    ("CARC_PROJECT_DIR", "/a;rm", "absolute path of plain characters"),
    ("CARC_PROJECT_DIR", "/a'b", "absolute path of plain characters"),
    ("CARC_PROJECT_DIR", "/", "absolute path of plain characters"),
    ("CARC_ENV", "/e/$HOME", "absolute path of plain characters"),
    ("CARC_HF_HOME", "~/hf", "absolute path of plain characters"),
])
def test_config_values_that_could_reach_a_shell_or_an_ssh_option_are_refused(
        env, key, value, message):
    text = "".join(f"{k}={value if k == key else v}\n" for k, v in [
        ("CARC_HOST", env.host), ("CARC_USER", env.user), ("CARC_ACCOUNT", env.account),
        ("CARC_SOCKET", env.socket), ("CARC_PROJECT_DIR", env.project), ("CARC_ENV", env.env_dir),
        ("CARC_HF_HOME", env.hf_dir)])
    env.config.write_text(text)
    rc, _, err = env.run("plan", "sweep")
    assert rc == 1 and message in err, err
    assert env.fake.calls() == []


def test_config_option_selects_another_file(env):
    other = env.tmp / "other.env"
    other.write_text(env.config.read_text().replace("tester", "someone"))
    rc, out, _ = env.run("--config", str(other), "login-help")
    assert rc == 0 and "someone@" + env.host in out


def test_login_help_prints_the_command_and_sends_nothing(env):
    rc, out, _ = env.run("login-help")
    assert rc == 0
    assert LOGIN.format(socket=env.socket, user=env.user, host=env.host) in out
    assert env.fake.calls() == []


# ------------------------------------------------------------------- connection and ssh form
REMOTE_ACTIONS = {
    "check": ["check"],
    "sh": ["sh", "--", "hostname"],
    "status": ["status"],
    "logs": ["logs", "4242"],
    "pull": ["pull"],
    "push": ["push"],
    "submit": ["submit", "sweep", "--approved-by", "test"],
    "cancel": ["cancel", "4242"],
}


@pytest.mark.parametrize("action", sorted(REMOTE_ACTIONS))
def test_without_a_live_master_nothing_but_the_check_is_sent(env, action):
    env.master_down()
    if action == "cancel":
        record_job(env, "4242")
    rc, out, err = env.run(*REMOTE_ACTIONS[action])
    assert rc == 3, err
    assert LOGIN.format(socket=env.socket, user=env.user, host=env.host) in err
    calls = env.fake.calls()
    assert [c["prog"] for c in calls] == ["ssh"], calls
    assert "-O" in calls[0]["argv"] and "check" in calls[0]["argv"]
    assert out == ""
    if action == "push":  # nothing is built or staged when there is nobody to send it to
        assert not (env.state / "genrec_cloud_bundle.tar.gz").exists()
        assert not (env.state / "stage").exists()


@pytest.fixture
def open_stdin():
    """Point fd 0 at a pipe that never delivers EOF: a child that inherits it is not on /dev/null.

    (pytest's own capture makes fd 0 /dev/null, which would make a "stdin is closed" check vacuous.)
    """
    read_end, write_end = os.pipe()
    saved = os.dup(0)
    os.dup2(read_end, 0)
    try:
        yield
    finally:
        os.dup2(saved, 0)
        for fd in (saved, read_end, write_end):
            os.close(fd)


def test_every_ssh_call_reuses_the_socket_in_batch_mode_with_stdin_closed(env, open_stdin):
    env.master_up()
    env.fake.rule(r"bash -lc", {"out": "ok\n"})
    rc, out, _ = env.run("sh", "--", "hostname")
    assert rc == 0 and out == "ok\n"
    check, command = env.fake.calls("ssh")
    base = ["-S", env.socket, "-o", "BatchMode=yes", "-o", "ControlMaster=no",
            "-o", "ConnectTimeout=20"]
    assert check["argv"] == [*base, "-O", "check", f"{env.user}@{env.host}"]
    assert command["argv"][:len(base)] == base
    assert command["argv"][-2] == f"{env.user}@{env.host}"
    assert command["argv"][-1] == "bash -lc hostname"
    assert check["stdin_devnull"] and command["stdin_devnull"]


def test_remote_command_is_one_quoted_argument_of_a_login_shell(env):
    env.master_up()
    env.fake.rule(r"bash -lc", {"out": ""})
    nasty = "echo 'it'\"s\" $HOME \"a b\"; cat <<'EOF'\nx y\nEOF"
    assert env.run("sh", "--", nasty)[0] == 0
    argv = env.fake.calls("ssh")[-1]["argv"]
    assert argv[-1] == "bash -lc " + shlex.quote(nasty)
    assert shlex.split(argv[-1]) == ["bash", "-lc", nasty]
    # several words: they stay separate arguments of one command, however odd
    assert env.run("sh", "--", "echo", "it's", "a b", "$HOME", "`x`", "")[0] == 0
    inner = shlex.split(env.fake.calls("ssh")[-1]["argv"][-1])[2]
    assert shlex.split(inner) == ["echo", "it's", "a b", "$HOME", "`x`", ""]


NASTY = [
    "echo 'it'\"s\" $HOME \"a b\"; cat <<'EOF'\nx y\nEOF",
    "printf '%s' `id` $(id) ${HOME} \\n \\\\ ! * ? ~ & | ; > < ( ) { } [ ] # %",
    "echo 'unbalanced",
    "echo \"unbalanced",
    "ls\ttab  two  spaces\n\n  indented",
    "echo ünïcode '日本語' $'a\\nb'",
    "",
]


@pytest.mark.parametrize("command", NASTY, ids=range(len(NASTY)))
def test_remote_argument_survives_a_real_shell_as_exactly_one_argument(env, command):
    """ssh hands the single remote string to the login shell of the cluster; parse it with a real
    /bin/sh whose `bash` is a recorder and check that bash receives -lc and the exact command."""
    env.master_up()
    env.fake.rule(r"bash -lc", {"out": ""})
    assert env.run("sh", "--timeout", "30", "--", command or " ")[0] in (0, 2)
    calls = [c for c in env.fake.calls("ssh") if "-O" not in c["argv"]]
    if not command:
        assert calls == []  # an empty command is refused before anything is sent
        return
    remote_string = calls[-1]["argv"][-1]
    recorder = env.tmp / "recorder"
    recorder.mkdir(exist_ok=True)
    out = recorder / "argv.json"
    fake_bash = recorder / "bash"
    fake_bash.write_text(f"#!{sys.executable}\nimport json, sys\n"
                         f"json.dump(sys.argv[1:], open({str(out)!r}, 'w'))\n")
    fake_bash.chmod(fake_bash.stat().st_mode | stat.S_IXUSR)
    done = subprocess.run(
        ["/bin/sh", "-c", remote_string], env={"PATH": f"{recorder}:/usr/bin:/bin"},
        capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
    assert done.returncode == 0 and done.stdout == "" and done.stderr == "", done
    assert json.loads(out.read_text()) == ["-lc", command]


def test_sh_needs_a_command(env):
    env.master_up()
    for args in (["sh", "--"], ["sh"], ["sh", "--", " "]):
        rc, _, err = env.run(*args)
        assert rc == 2 and "needs a command" in err
    assert env.fake.calls() == []


def test_sh_returns_the_remote_exit_code_and_both_streams(env):
    env.master_up()
    env.fake.rule(r"bash -lc", {"rc": 7, "out": "to stdout\n", "err": "to stderr\n"})
    rc, out, err = env.run("sh", "--", "false")
    assert (rc, out, err) == (7, "to stdout\n", "to stderr\n")


def test_ssh_failure_after_the_check_is_reported_as_a_lost_connection(env):
    env.master_up()
    env.fake.rule(r"bash -lc", {"rc": 255, "err": "Permission denied (publickey)\n"})
    rc, _, err = env.run("sh", "--", "hostname")
    assert rc == 3 and "ControlPersist=12h" in err
    assert "ssh exited with 255, which usually means the connection was lost" in err
    assert "Permission denied (publickey)" in err and "ssh failed" not in err


def test_a_hanging_remote_command_is_killed_at_the_timeout(env):
    env.master_up()
    env.fake.rule(r"bash -lc", {"sleep": 5})
    started = time.monotonic()
    rc, _, err = env.run("sh", "--timeout", "0.3", "--", "sleep 99")
    assert rc == 1 and "timed out" in err
    assert time.monotonic() - started < 4.5


def test_run_proc_kills_the_process_group_on_timeout(ctl):
    started = time.monotonic()
    res = ctl.run_proc(["sleep", "5"], timeout=0.2)
    assert res.timed_out and res.rc == 124 and time.monotonic() - started < 4.5
    assert ctl.run_proc(["/nonexistent/binary"], timeout=1).rc == 127


@pytest.mark.parametrize("command", ["sbatch job.sh", "cd x && srun -n1 hostname", "scancel 5",
                                     "salloc -t 5", "stmux", "echo hi | sbatch",
                                     "/usr/bin/sbatch job.sh", "cd sbatch_dir && sbatch x"])
def test_sh_refuses_commands_that_create_or_cancel_jobs(env, command):
    env.master_up()
    rc, _, err = env.run("sh", "--", command)
    assert rc == 1 and "plan/submit/cancel" in err
    assert env.fake.calls() == []


@pytest.mark.parametrize("command", ["ls slurm_logs", "cat scripts/carc/sweep.sbatch",
                                     "squeue --me", "echo scancel_not_a_command",
                                     "ls scripts/slurm/*.sbatch", "ls sbatch_logs"])
def test_sh_allows_everything_else(env, command):
    env.master_up()
    env.fake.rule(r"bash -lc", {"out": ""})
    assert env.run("sh", "--", command)[0] == 0


# ----------------------------------------------------------------------------------- plan
def plan_of(env, *args):
    rc, doc, err = env.run_json("plan", *args)
    assert rc == 0, err
    assert env.fake.calls() == [], "a plan is computed offline"
    return doc


def test_sweep_plan_is_the_exact_command_with_its_cap(env):
    doc = plan_of(env, "sweep")
    assert doc["argv"] == [
        "sbatch", f"--account={env.account}", "--partition=gpu", "--job-name=genrec-sweep",
        "--gres=gpu:1", "--constraint=a40|l40s|a100", "--nodes=1", "--cpus-per-task=8",
        "--mem=32G", "--time=12:00:00", "--time-min=03:00:00", "--array=0-2",
        "--output=slurm_logs/%x_%A_%a.out",
        SWEEP_EXPORT, "scripts/carc/sweep.sbatch"]
    assert doc["command"] == (f"cd {env.project} && mkdir -p slurm_logs && "
                              + shlex.join(doc["argv"]))
    assert "'--constraint=a40|l40s|a100'" in doc["command"]  # the | never reaches a shell bare
    assert shlex.split(doc["command"].split("&&", 2)[2]) == doc["argv"]
    assert (doc["partition"], doc["gpu"], doc["gpus_per_node"], doc["cpus_per_task"],
            doc["mem_gb"], doc["time"], doc["tasks"]) == ("gpu", "any40", 1, 8, 32, "12:00:00", 3)
    assert doc["su_per_minute_per_task"] == 24 and doc["su_per_minute_all_running"] == 72
    assert doc["cap_per_task"] == 17280 and doc["cap_total"] == 3 * 17280  # on --time, not time-min
    assert doc["time_min"] == "03:00:00"
    assert doc["limits_snapshot"] == "2026-11-26"
    assert any("default" in w for w in doc["warnings"])  # time limit not from a measured throughput
    assert [r["run"] for r in doc["rows"]] == ["alpha", "beta", "gamma"]
    assert doc["rows"][0] == {"index": 0, "run": "alpha", "splits": ["val", "test"],
                              "effective_batch": 256, "config": "configs/a.yaml", "overrides": "",
                              "accumulation": 16, "evaluates_test": True}
    assert doc["rows"][1]["evaluates_test"] is False and doc["rows"][1]["accumulation"] == 32


def test_pass_one_plan_overrides_the_splits_so_that_test_is_never_touched(env):
    doc = plan_of(env, "sweep", "--splits-override", "val", "--time", "08:00:00",
                  "--array", "0-2%2", "--select", "none", "--per-device-batch", "32",
                  "--infer-batch", "64")
    assert doc["exports"] == {
        "MATRIX": "scripts/carc/matrix.txt", "EVAL_SPLITS_OVERRIDE": "val",
        "SELECT_CHECKPOINT": "none", "PER_DEVICE_BATCH": "32", "INFER_BATCH": "64",
        "GENREC_ENV": env.env_dir, "HF_HOME": env.hf_dir}
    assert all(r["splits"] == ["val"] and not r["evaluates_test"] for r in doc["rows"])
    assert doc["rows"][0]["accumulation"] == 8
    assert doc["max_concurrent"] == 2 and doc["su_per_minute_all_running"] == 48
    assert doc["cap_total"] == 3 * 24 * 480
    assert not any("default" in w for w in doc["warnings"])
    assert any("SELECT_CHECKPOINT=none" in w for w in doc["warnings"])


def test_rehearsal_plan_is_the_sweep_script_on_the_rehearsal_matrix(env):
    doc = plan_of(env, "rehearsal")
    assert doc["array"] == "0" and doc["tasks"] == 1 and doc["time"] == "00:45:00"
    assert "--job-name=genrec-rehearsal" in doc["argv"] and "--array=0" in doc["argv"]
    assert doc["script"] == "scripts/carc/sweep.sbatch"
    assert doc["exports"] == {
        "MATRIX": "scripts/carc/matrix_rehearsal.txt", "SELECT_CHECKPOINT": "epochs",
        "INFER_MAX_SAMPLES": "64", "DIAG_SAMPLES": "64", "PER_DEVICE_BATCH": "16",
        "INFER_BATCH": "48", "GENREC_ENV": env.env_dir, "HF_HOME": env.hf_dir}
    assert "EVAL_SPLITS_OVERRIDE" not in doc["exports"]
    assert doc["cap_total"] == 1080 and doc["mem_gb"] == 32
    assert doc["time_min"] is None and not [a for a in doc["argv"] if "time-min" in a]


def test_any40_is_the_default_of_rehearsal_and_sweep_and_p100_of_env(env):
    for kind in ("rehearsal", "sweep"):
        doc = plan_of(env, kind)
        assert doc["gpu"] == "any40"
        assert ["--gres=gpu:1", "--constraint=a40|l40s|a100"] == [
            a for a in doc["argv"] if a.startswith(("--gres", "--constraint"))]
        assert doc["su_per_minute_per_task"] == 24  # 8 + 8 + 8 per GPU, like a40
        assert any("36-GPU total only" in w and "per-model" in w for w in doc["warnings"])
    assert plan_of(env, "env")["gpu"] == "p100"
    explicit = plan_of(env, "sweep", "--gpu", "any40")
    assert explicit["argv"] == plan_of(env, "sweep")["argv"]
    old = plan_of(env, "sweep", "--gpu", "a40")  # the single-model forms are unchanged
    assert "--gres=gpu:a40:1" in old["argv"] and not [a for a in old["argv"] if "constraint" in a]


def test_one_pass_sweep_defaults(env):
    doc = plan_of(env, "sweep")
    assert (doc["array"], doc["time"], doc["cpus_per_task"], doc["mem_gb"]) == (
        "0-2", "12:00:00", 8, 32)  # every row of the (3-row) test matrix
    assert doc["exports"]["SELECT_CHECKPOINT"] == "epochs" and "EVAL_SPLITS_OVERRIDE" not in doc[
        "exports"]
    assert plan_of(env, "sweep", "--select", "none", "--splits-override", "val")["exports"][
        "SELECT_CHECKPOINT"] == "none"


def test_any40_uses_the_smallest_node_limits_of_its_three_models(env):
    assert plan_of(env, "env", "--gpu", "any40")["gpu"] == "any40"  # debug has an a40
    rc, _, err = env.run("plan", "sweep", "--gpu", "any40", "--cpus", "64")
    assert rc == 1 and "64 CPUs exceed the any40 node maximum of 32" in err


def test_a_short_job_may_be_offered_to_debug_and_gpu(env):
    doc = plan_of(env, "rehearsal", "--partition", "debug,gpu", "--time", "01:00:00")
    assert "--partition=debug,gpu" in doc["argv"] and doc["partition"] == "debug,gpu"
    assert any("debug has a single a40 node (2 GPUs)" in w for w in doc["warnings"])
    a40 = plan_of(env, "rehearsal", "--partition", "debug,gpu", "--gpu", "a40")
    assert any("single a40 node" in w for w in a40["warnings"])
    assert not any("single a40 node" in w for w in plan_of(env, "rehearsal")["warnings"])
    assert not any("single a40 node" in w for w in plan_of(
        env, "rehearsal", "--partition", "debug,gpu", "--gpu", "l40s")["warnings"])
    rc, out, err = env.run("plan", "rehearsal", "--partition", "debug,gpu", "--time", "01:00:01")
    assert rc == 1 and out == "" and "debug partition allows at most 1 h" in err
    rc, _, err = env.run("plan", "sweep", "--partition", "debug,gpu")  # 12 h default
    assert rc == 1 and "debug partition allows at most 1 h" in err
    for bad in ("gpu,debug", "debug,gpu,gpu", "debug,"):
        with pytest.raises(SystemExit) as stop:  # argparse: usage error
            env.run("plan", "rehearsal", "--partition", bad)
        assert stop.value.code == 2
    # the stricter caps of debug apply to a job that may start there
    many_rows(env, 10)
    rc, _, err = env.run("plan", "sweep", "--partition", "debug,gpu", "--time", "01:00:00",
                         "--array", "0-5")
    assert rc == 1 and "running jobs a user may have" in err


def test_env_plan_is_a_small_debug_job(env):
    doc = plan_of(env, "env")
    assert doc["argv"] == [
        "sbatch", f"--account={env.account}", "--partition=debug", "--job-name=genrec-env",
        "--gres=gpu:p100:1", "--nodes=1", "--cpus-per-task=4", "--mem=16G", "--time=00:50:00",
        "--output=slurm_logs/%x_%j.out",
        f"--export=ALL,GENREC_ENV={env.env_dir},HF_HOME={env.hf_dir}", "scripts/carc/env.sbatch"]
    assert doc["array"] is None and doc["tasks"] == 1 and doc["rows"] == []
    assert doc["su_per_minute_per_task"] == 12 and doc["cap_total"] == 12 * 50
    assert plan_of(env, "env", "--gpu", "a40")["su_per_minute_per_task"] == 16
    assert plan_of(env, "sweep", "--mem-gb", "64")["su_per_minute_per_task"] == 32


def test_the_config_decides_which_variables_are_exported(env):
    text = env.config.read_text().replace(f"CARC_ENV={env.env_dir}\n", "").replace(
        f"CARC_HF_HOME={env.hf_dir}\n", "")
    env.config.write_text(text)
    assert plan_of(env, "env")["exports"] == {}
    assert plan_of(env, "env")["argv"][-2] == "--export=ALL"
    assert "GENREC_ENV" not in plan_of(env, "sweep")["exports"]


@pytest.mark.parametrize(("args", "message"), [
    (["sweep", "--gpus", "8"], "no Discovery node has 8 any40 GPUs"),
    (["sweep", "--gpu", "a40", "--gpus", "8"], "no Discovery node has 8 a40 GPUs"),
    (["sweep", "--gpus", "3"], "no Discovery node has 3 any40 GPUs (at most 2 per node)"),
    (["sweep", "--gpus", "0"], "no Discovery node has 0 any40"),
    (["sweep", "--gpus", "2"], "one GPU per task"),
    (["sweep", "--gpu", "l40s", "--gpus", "5"], "at most 4 per node"),
    (["sweep", "--time", "2-00:00:01"], "exceeds the gpu partition maximum"),
    (["env", "--time", "01:00:01"], "exceeds the debug partition maximum"),
    (["sweep", "--time", "12h"], "must look like"),
    (["sweep", "--cpus", "33"], "33 CPUs exceed the any40 node maximum of 32"),
    (["sweep", "--gpu", "a40", "--cpus", "33"], "33 CPUs exceed the a40 node maximum of 32"),
    (["sweep", "--cpus", "0"], "0 CPUs"),
    (["sweep", "--mem-gb", "249"], "249 GB exceed the any40 node maximum of 248"),
    (["env", "--mem-gb", "124"], "124 GB exceed the p100 node maximum of 123"),
    (["sweep", "--gpu", "p100"], "bf16 card with at least 40 GB"),
    (["sweep", "--gpu", "v100"], "bf16 card with at least 40 GB"),
    (["rehearsal", "--gpu", "p100"], "bf16 card with at least 40 GB"),
    (["env", "--gpu", "a100"], "partition debug has no a100"),
    (["sweep", "--array", "0-5"], "array index 3 has no row"),
    (["sweep", "--array", "0-2%0"], "%limit"),
    (["sweep", "--array", "x"], "cannot read"),
    (["env", "--array", "0-3"], "not an array"),
    (["rehearsal", "--splits-override", "val"], "evaluates val only"),
    (["env", "--select", "none"], "applies to rehearsal and sweep only"),
    (["env", "--splits-override", "val"], "applies to rehearsal and sweep only"),
    (["sweep", "--per-device-batch", "7"], "not a positive multiple of the micro-batch 7"),
    (["sweep", "--per-device-batch", "0"], "must be a positive integer"),
    (["sweep", "--infer-batch", "-3"], "must be a positive integer"),
])
def test_plan_refuses_what_discovery_or_the_scripts_cannot_run(env, args, message):
    rc, out, err = env.run("plan", *args)
    assert rc == 1 and out == "" and message in err, err
    assert env.fake.calls() == []


def many_rows(env, n):
    (env.repo / "scripts/carc/matrix.txt").write_text(
        "".join(f"r{i} val 256 configs/a.yaml\n" for i in range(n)))


@pytest.mark.parametrize(("args", "ok", "message"), [
    (["sweep", "--gpu", "a40", "--array", "0-11"], True, ""),
    (["sweep", "--gpu", "a40", "--array", "0-12"], False,
     "13 a40 GPUs at once exceed the per-user cap of 12"),
    (["sweep", "--gpu", "a40", "--array", "0-39%12"], True, ""),
    (["sweep", "--gpu", "a40", "--array", "0-12%13"], False, "13 a40 GPUs at once"),
    (["sweep", "--gpu", "a40", "--array", "0-39:4"], True, ""),
    # any40 is held against the total of 36 only, not against a40 / a100 / l40s separately
    (["sweep", "--array", "0-35"], True, ""),
    (["sweep", "--array", "0-39%36"], True, ""),
    (["sweep", "--array", "0-36%37"], False, "37 GPUs at once exceed the per-user cap of 36"),
    (["sweep", "--gpu", "l40s", "--array", "0-5"], True, ""),
    (["sweep", "--gpu", "l40s", "--array", "0-6"], False, "7 l40s GPUs at once exceed"),
    (["sweep", "--gpu", "a100", "--cpus", "64", "--array", "0-11"], False, "768 CPUs at once"),
    (["sweep", "--gpu", "a100", "--cpus", "32", "--array", "0-11"], True, ""),
    (["sweep", "--array", "0-100%6", "--gpu", "l40s"], False, "101 tasks exceed the 100 submitted"),
])
def test_plan_counts_array_tasks_against_the_per_user_caps(env, args, ok, message):
    many_rows(env, 120)
    rc, out, err = env.run("plan", *args)
    assert (rc == 0) == ok, err
    assert message in err


def test_the_total_gpu_cap_and_the_running_job_cap_are_checked_on_their_own(env, monkeypatch):
    """Every GPU model has a type cap below the total of 36, and the gpu partition's 36 running
    jobs equal it, so the two limits are reached only through the debug partition (5 running jobs)
    or with the type caps out of the way: pin each check separately."""
    many_rows(env, 120)
    rc, _, err = env.run("plan", "sweep", "--partition", "debug", "--time", "01:00:00",
                         "--array", "0-5")
    assert rc == 1 and "6 tasks running at once exceed the 5 running jobs" in err
    assert env.run("plan", "sweep", "--partition", "debug", "--time", "01:00:00",
                   "--array", "0-4")[0] == 0
    monkeypatch.setitem(env.ctl.USER_GPU_CAPS, "total", 5)
    monkeypatch.setitem(env.ctl.USER_GPU_CAPS, "a40", 99)
    rc, _, err = env.run("plan", "sweep", "--array", "0-5")
    assert rc == 1 and "6 GPUs at once exceed the per-user cap of 5" in err
    assert env.run("plan", "sweep", "--array", "0-4")[0] == 0


def test_limits_table_is_the_guides_snapshot_of_2026_11_26(ctl):
    """The values come from the user's CARC guide (sections 4 and 5, measured 2026-11-26). The
    driver never re-reads them: when the cluster changes, change them here and there together."""
    assert ctl.LIMITS_SNAPSHOT == "2026-11-26"
    got = {name: (g.weight, g.per_node, g.max_cpus, g.max_mem_gb, g.memory_gb, g.bf16)
           for name, g in ctl.GPUS.items()}
    assert got == {
        "p100": (4, 2, 20, 123, 16, False), "v100": (4, 2, 32, 184, 32, False),
        "a40": (8, 2, 32, 248, 48, True), "a100": (8, 2, 64, 248, 40, True),
        "l40s": (8, 4, 64, 748, 48, True)}
    assert ctl.L40S_COMMON_PER_NODE == 3
    assert ctl.USER_GPU_CAPS == {"total": 36, "a100": 12, "a40": 12, "l40s": 6}
    gpu, debug = ctl.PARTITIONS["gpu"], ctl.PARTITIONS["debug"]
    assert (gpu.max_minutes, gpu.user_cpus, gpu.user_running, gpu.user_submitted) == (
        2880, 400, 36, 100)
    assert (debug.max_minutes, debug.user_cpus, debug.user_running, debug.user_submitted) == (
        60, 48, 5, 5)
    assert gpu.gpus == {"p100", "v100", "a40", "a100", "l40s"} and debug.gpus == {"p100", "a40"}
    assert ctl.MAX_ARRAY_SIZE == 5001


def test_the_cap_covers_every_task_of_the_array_whatever_the_throttle(env):
    many_rows(env, 40)
    doc = plan_of(env, "sweep", "--array", "0-23%12", "--time", "01:00:00")
    assert doc["tasks"] == 24 and doc["max_concurrent"] == 12
    assert doc["su_per_minute_all_running"] == 12 * 24
    assert doc["cap_total"] == 24 * 24 * 60


def test_the_two_day_limit_is_allowed_exactly(env):
    assert plan_of(env, "sweep", "--time", "48:00:00")["time_minutes"] == 2880
    assert plan_of(env, "sweep", "--time", "2-00:00:00")["cap_per_task"] == 24 * 2880


def test_a_row_without_val_cannot_be_selected(env):
    (env.repo / "scripts/carc/matrix.txt").write_text("odd test 256 configs/a.yaml\n")
    rc, _, err = env.run("plan", "sweep")
    assert rc == 1 and "selection needs val" in err
    assert env.run("plan", "sweep", "--select", "none")[0] == 0


@pytest.mark.parametrize("effective", ["0256", "25.6", "-256", "²56", "0", "256x", ""])
def test_an_effective_batch_that_sweep_sbatch_would_refuse_is_refused_by_the_plan(env, effective):
    """sweep.sbatch accepts only ASCII digits without a leading zero (its `is_int`)."""
    (env.repo / "scripts/carc/matrix.txt").write_text(f"odd val {effective} configs/a.yaml\n")
    rc, _, err = env.run("plan", "sweep")
    assert rc == 1 and ("not a positive multiple" in err or "needs <run>" in err), err


def test_a_missing_matrix_is_refused(env):
    (env.repo / "scripts/carc/matrix.txt").unlink()
    rc, _, err = env.run("plan", "sweep")
    assert rc == 1 and "scripts/carc/matrix.txt not found" in err


# --------------------------------------------------------------------------------- submit
def submit_ok(env, job="4242"):
    env.master_up()
    env.preflight_ok()
    env.fake.rule(r"sbatch --account", {"out": f"Submitted batch job {job}\n"})


def test_submit_refuses_without_approval_and_sends_nothing(env):
    env.master_up()
    for extra in ([], ["--approved-by", "   "]):
        rc, out, err = env.run("submit", "sweep", *extra)
        assert rc == 1 and "--approved-by" in err and out == ""
    assert env.fake.calls() == [] and env.records() == []


def test_submit_runs_the_planned_command_and_records_plan_job_and_approval(env):
    submit_ok(env)
    plan = plan_of(env, "sweep", "--splits-override", "val", "--time", "08:00:00")
    rc, doc, err = env.run_json("submit", "sweep", "--splits-override", "val", "--time", "08:00:00",
                                "--approved-by", "standing instruction of 2026-11-27")
    assert rc == 0, err
    assert doc["job_id"] == "4242" and doc["cap_total"] == plan["cap_total"]
    commands = env.fake.remote_commands()
    assert len(commands) == 2 and "sha256sum" in commands[0]
    assert commands[1] == plan["command"]
    [record] = env.records()
    assert record["job_id"] == "4242" and record["event"] == "submit"
    assert record["approved_by"] == "standing instruction of 2026-11-27"
    assert record["plan"] == plan and record["time"] and record["preflight"] == "passed"
    assert (env.state / "submissions.jsonl").stat().st_mode & 0o777 == 0o600
    assert env.ctl.recorded_jobs(env.ctl.load_cfg()) == ["4242"]


@pytest.mark.parametrize("reply", [{"out": "sbatch: error: Batch job submission failed\n", "rc": 1},
                                   {"out": "queued somewhere\n", "rc": 0},
                                   {"out": "", "rc": 0},
                                   {"out": "Submitted batch job 77\n", "rc": 1}])
def test_submit_fails_loudly_and_records_nothing_without_a_job_id(env, reply):
    env.master_up()
    env.preflight_ok()
    env.fake.rule(r"sbatch --account", reply)
    rc, out, err = env.run("submit", "sweep", "--approved-by", "t")
    assert rc == 1 and "did not return a job id" in err and out == ""
    assert "Nothing was recorded" in err and "squeue --me" in err  # and how to look for a stray job
    assert env.records() == [] and not (env.state / "submissions.jsonl").exists()


def test_submit_checks_the_environment_marker_and_the_scripts_before_sbatch(env):
    env.master_up()
    env.preflight_ok(env_ok=False)
    rc, _, err = env.run("submit", "sweep", "--approved-by", "t")
    assert rc == 1 and "genrec_env.ok" in err
    assert not any("sbatch --account" in c for c in env.fake.remote_commands())
    assert env.records() == []


def test_submit_refuses_a_stale_matrix_on_the_cluster(env):
    env.master_up()
    env.preflight_ok(wrong=["scripts/carc/matrix.txt"])
    rc, _, err = env.run("submit", "sweep", "--approved-by", "t")
    assert rc == 1 and "scripts/carc/matrix.txt" in err and "push" in err
    assert "sweep.sbatch" not in err  # only the stale file is named
    assert len(env.fake.remote_commands()) == 1 and env.records() == []


@pytest.mark.parametrize("problem", ["wrong", "absent"])
@pytest.mark.parametrize("name", ["scripts/carc/sweep.sbatch", "scripts/carc/common.sh",
                                  "scripts/cloud/run_pipeline.sh",
                                  "scripts/cloud/pipeline_tools.py", "src/genrec/sft/train.py"])
def test_submit_with_selection_needs_the_selection_code_on_the_cluster(env, name, problem):
    """An older run_pipeline.sh ignores SELECT_CHECKPOINT and would evaluate test for the last epoch
    before any selection exists: the planned submission must not go out against it."""
    env.master_up()
    env.preflight_ok(**{problem: [name]})
    for kind in ("sweep", "rehearsal"):
        rc, _, err = env.run("submit", kind, "--approved-by", "t")
        assert rc == 1 and name in err and "push" in err, err
    assert not any("sbatch --account" in c for c in env.fake.remote_commands())
    assert env.records() == []


def test_the_selection_code_is_not_needed_for_a_first_pass_without_selection(env):
    """Pass 1 (`--select none`) is meant to run on whatever pipeline code the cluster has."""
    env.master_up()
    env.preflight_ok(selection=False)  # the cluster reports only the sbatch script and the matrix
    env.fake.rule(r"sbatch --account", "Submitted batch job 31\n")
    rc, _, err = env.run("submit", "sweep", "--splits-override", "val", "--select", "none",
                         "--approved-by", "t")
    assert rc == 0, err
    assert "scripts/cloud/run_pipeline.sh" not in env.fake.remote_commands()[0]
    # the same cluster state does not do for a selecting pass
    rc, _, err = env.run("submit", "sweep", "--approved-by", "t")
    assert rc == 1 and "scripts/cloud/run_pipeline.sh" in err


@pytest.mark.parametrize(("rows", "clash"), [
    (["4242_0|genrec-sweep|RUNNING"], "job 4242 (RUNNING, task(s) 0)"),
    (["4242_[1-2]|genrec-sweep|PENDING"], "job 4242 (PENDING, task(s) 1,2)"),
    (["4242_[0-2%2]|genrec-sweep|PENDING"], "job 4242 (PENDING, task(s) 0,1,2)"),
    (["4242_[2,7-9]|genrec-sweep|PENDING"], "job 4242 (PENDING, task(s) 2)"),
    (["4242|genrec-sweep|RUNNING"], "job 4242 (RUNNING, task(s) 0,1,2)"),
    (["4242_1|genrec-sweep|COMPLETING", "4243_9|genrec-sweep|RUNNING"],
     "job 4242 (COMPLETING, task(s) 1)"),
    (["4242_[x-y]|genrec-sweep|PENDING"], "job 4242_[x-y] (PENDING, task list not readable)"),
    (["4242_[5-3]|genrec-sweep|PENDING"], "job 4242 (PENDING, task(s) 0,1,2)"),  # unreadable range
])
def test_submit_refuses_a_task_whose_run_directory_a_live_task_still_uses(env, rows, clash):
    """Resubmitting a sweep is for tasks that ended: a second task of the same index would write
    the same checkpoints."""
    env.master_up()
    env.preflight_ok(active=rows)
    rc, _, err = env.run("submit", "sweep", "--approved-by", "t")
    assert rc == 1 and clash in err and "genrec-sweep" in err, err
    assert not any("sbatch --account" in c for c in env.fake.remote_commands())
    assert env.records() == []


@pytest.mark.parametrize(("args", "rows"), [
    (["sweep"], ["4242_0|genrec-rehearsal|RUNNING", "4243|genrec-env|RUNNING", "5|other|RUNNING"]),
    (["sweep", "--array", "1,2"], ["4242_0|genrec-sweep|RUNNING"]),
    (["sweep", "--array", "0"], ["4242_[1-2]|genrec-sweep|PENDING", "4242_5|genrec-sweep|RUNNING"]),
    (["rehearsal"], ["4242_0|genrec-sweep|RUNNING"]),
    (["env"], ["4242_0|genrec-sweep|RUNNING", "99_0|genrec-rehearsal|PENDING"]),
    (["sweep"], ["garbage", "a|b", "4242_0|genrec-sweep"]),
])
def test_submit_goes_ahead_when_no_live_task_shares_its_run_directory(env, args, rows):
    env.master_up()
    env.preflight_ok(active=rows, scripts=("scripts/carc/env.sbatch",) if args[0] == "env" else
                     ("scripts/carc/sweep.sbatch",),
                     matrix=None if args[0] == "env" else
                     "scripts/carc/matrix_rehearsal.txt" if args[0] == "rehearsal" else
                     "scripts/carc/matrix.txt", selection=args[0] != "env")
    env.fake.rule(r"sbatch --account", "Submitted batch job 8\n")
    rc, _, err = env.run("submit", *args, "--approved-by", "t")
    assert rc == 0, err


def test_submit_refuses_a_second_environment_job_and_an_unreadable_queue(env):
    env.master_up()
    env.preflight_ok(active=["77|genrec-env|RUNNING"], scripts=("scripts/carc/env.sbatch",),
                     matrix=None, selection=False)
    rc, _, err = env.run("submit", "env", "--approved-by", "t")
    assert rc == 1 and "job 77 (RUNNING)" in err
    for queue, message in (("failed", "`squeue --me` failed"), ("unreadable", "could not be read")):
        env.fake.rules.clear()
        env.fake.save()
        env.master_up()
        env.preflight_ok(queue=queue)
        rc, _, err = env.run("submit", "sweep", "--approved-by", "t")
        assert rc == 1 and message in err and "--skip-preflight" in err, err
        assert not any("sbatch --account" in c for c in env.fake.remote_commands())


def test_a_file_missing_on_the_cluster_and_in_the_checkout_is_not_a_match(env):
    env.master_up()
    (env.repo / "src/genrec/sft/train.py").unlink()
    env.preflight_ok(absent=["src/genrec/sft/train.py"])
    rc, _, err = env.run("submit", "sweep", "--approved-by", "t")
    assert rc == 1 and "src/genrec/sft/train.py" in err


def test_submit_that_cannot_tell_whether_sbatch_ran_records_nothing_and_says_so(
        env, monkeypatch):
    env.master_up()
    env.preflight_ok()
    env.fake.rule(r"sbatch --account", {"rc": 255, "err": "Connection reset by peer\n"})
    rc, _, err = env.run("submit", "sweep", "--approved-by", "t")
    assert rc == 3 and "squeue --me" in err and "may exist" in err and "ControlPersist" in err
    assert env.records() == []
    # and a command that outlives its timeout (the job may be queued already)
    real = env.ctl.run_proc

    def slow_sbatch(argv, **kwargs):
        if "sbatch --account" in " ".join(argv):
            return env.ctl.Result(124, "", "", True)
        return real(argv, **kwargs)

    monkeypatch.setattr(env.ctl, "run_proc", slow_sbatch)
    rc, _, err = env.run("submit", "sweep", "--approved-by", "t")
    assert rc == 1 and "timed out" in err and "squeue --me" in err and env.records() == []


def test_a_submission_that_cannot_be_recorded_still_reports_its_job_id(env):
    submit_ok(env, job="555")
    (env.state / "submissions.jsonl").mkdir()  # the record file cannot be opened for appending
    rc, out, err = env.run("submit", "sweep", "--approved-by", "t")
    assert rc == 1 and out == ""
    assert "job 555 WAS submitted" in err and "scancel 555" in err and "not be recorded" in err


def test_submit_refuses_when_the_project_directory_is_missing(env):
    env.master_up()
    env.fake.rule(r"sha256sum", {"rc": 9})
    rc, _, err = env.run("submit", "sweep", "--approved-by", "t")
    assert rc == 1 and "does not exist on the cluster" in err


def test_environment_job_needs_no_marker_only_its_script(env):
    env.master_up()
    env.preflight_ok(scripts=("scripts/carc/env.sbatch",), matrix=None, selection=False,
                     env_ok=False)  # no marker: the environment job is what creates it
    env.fake.rule(r"sbatch --account", "Submitted batch job 9\n")
    rc, doc, err = env.run_json("submit", "env", "--approved-by", "t")
    assert rc == 0, err
    assert doc["job_id"] == "9" and "env_ok" not in env.fake.remote_commands()[0]


def test_skip_preflight_sends_only_the_sbatch(env):
    env.master_up()
    env.fake.rule(r"sbatch --account", "Submitted batch job 5\n")
    rc, _, err = env.run("submit", "sweep", "--approved-by", "t", "--skip-preflight")
    assert rc == 0, err
    assert len(env.fake.remote_commands()) == 1
    assert [r["preflight"] for r in env.records()] == ["skipped"]


def master_dies_after(env, alive_checks):
    """`-O check` answers ok `alive_checks` times, then reports the master gone."""
    ok = {"rc": 0, "err": "Master running (pid=4242)\n"}
    gone = {"rc": 255, "err": "Control socket connect: No such file or directory\n"}
    env.fake.rule(r"-O check", *([ok] * alive_checks), gone)


def test_submit_asks_for_the_master_again_before_sbatch(env):
    master_dies_after(env, 1)  # alive for the preflight, gone before sbatch
    env.preflight_ok()
    env.fake.rule(r"sbatch --account", {"out": "Submitted batch job 7\n"})
    rc, out, err = env.run("submit", "sweep", "--approved-by", "t")
    assert rc == 3 and "no live SSH master" in err and out == ""
    assert len(env.fake.remote_commands()) == 1 and "sha256sum" in env.fake.remote_commands()[0]
    assert env.records() == []


def test_cancel_asks_for_the_master_again_before_scancel(env):
    record_job(env, "4242")
    master_dies_after(env, 0)
    env.fake.rule(r"scancel", {"out": ""})
    rc, _, err = env.run("cancel", "4242")
    assert rc == 3 and env.fake.remote_commands() == []


def test_pull_asks_for_the_master_again_before_every_rsync(env):
    master_dies_after(env, 1)  # alive for the first rsync, gone before the second
    env.fake.rule(r".", {"out": ""}, prog="rsync")
    rc, out, err = env.run("pull")
    assert rc == 3 and "no live SSH master" in err
    assert [c["prog"] for c in env.fake.calls()] == ["ssh", "rsync", "ssh"]


def test_submit_refuses_an_invalid_plan_before_any_connection(env):
    env.master_up()
    rc, _, err = env.run("submit", "sweep", "--gpus", "8", "--approved-by", "t")
    assert rc == 1 and "no Discovery node has 8" in err
    assert env.fake.calls() == []


# --------------------------------------------------------------------------------- cancel
def record_job(env, job="4242"):
    with (env.state / "submissions.jsonl").open("a") as fh:
        fh.write(json.dumps({"event": "submit", "job_id": job}) + "\n")


def test_cancel_refuses_jobs_that_were_not_recorded(env):
    env.master_up()
    rc, _, err = env.run("cancel", "999")
    assert rc == 1 and "not submitted through" in err
    record_job(env, "4242")
    assert env.run("cancel", "999_1")[0] == 1
    assert env.fake.calls() == []


def test_cancel_runs_scancel_for_a_recorded_job_or_array_task(env):
    env.master_up()
    env.fake.rule(r"scancel", {"out": ""})
    record_job(env, "4242")
    assert env.run("cancel", "4242")[0] == 0
    assert env.run("cancel", "4242_3")[0] == 0
    assert env.fake.remote_commands() == ["scancel 4242", "scancel 4242_3"]
    events = [r["event"] for r in env.records()]
    assert events == ["submit", "cancel", "cancel"]
    assert env.ctl.recorded_jobs(env.ctl.load_cfg()) == ["4242"]  # a cancel is not a submission


def test_damaged_lines_in_the_record_file_do_not_hide_the_recorded_jobs(env):
    (env.state / "submissions.jsonl").write_text(
        'not json\n5\n[1, 2]\n"text"\n{"event": "submit", "job_id": "7"}\n\n{"event":')
    assert env.ctl.recorded_jobs(env.ctl.load_cfg()) == ["7"]
    env.master_up()
    env.fake.rule(r"scancel", {"out": ""})
    assert env.run("cancel", "7")[0] == 0


def test_cancel_succeeds_even_when_its_own_note_cannot_be_written(env):
    env.master_up()
    env.fake.rule(r"scancel", {"out": ""})
    record_job(env, "4242")
    (env.state / "submissions.jsonl").chmod(0o444)  # readable, not writable
    if os.access(env.state / "submissions.jsonl", os.W_OK):  # root ignores the mode
        pytest.skip("file permissions are not enforced for this user")
    rc, out, err = env.run("cancel", "4242")
    assert rc == 0 and "cancelled 4242" in out and "could not be recorded" in err


@pytest.mark.parametrize("job", ["4242;reboot", "$(id)", "42 43", "x", "4242_", ""])
def test_cancel_accepts_only_plain_job_ids(env, job):
    env.master_up()
    record_job(env, "4242")
    rc, _, err = env.run("cancel", job)
    assert rc == 2 and "must look like" in err
    assert env.fake.calls() == []


def test_time_min_is_one_argv_element_with_the_warning_and_the_cap_on_time(env):
    doc = plan_of(env, "rehearsal", "--time-min", "00:20:00")
    assert doc["time_min"] == "00:20:00" and "--time-min=00:20:00" in doc["argv"]
    assert doc["argv"].index("--time-min=00:20:00") == doc["argv"].index("--time=00:45:00") + 1
    assert doc["cap_total"] == 24 * 45 == 1080
    [warning] = [w for w in doc["warnings"] if "--time-min" in w]
    for part in ("between 00:20:00 and 00:45:00", "TIMEOUT", "same index again", "one epoch",
                 "cost cap is computed on --time"):
        assert part in warning
    assert plan_of(env, "env", "--time-min", "00:10:00")["time_min"] == "00:10:00"
    assert plan_of(env, "sweep", "--time-min", "1-00:00:00", "--time", "2-00:00:00")["time_min"] \
        == "1-00:00:00"
    assert plan_of(env, "sweep", "--time-min", "12:00:00")["time_min"] == "12:00:00"  # == --time


@pytest.mark.parametrize(("args", "message"), [
    (["sweep", "--time", "02:00:00", "--time-min", "03:00:00"], "larger than --time"),
    (["rehearsal", "--time-min", "00:46:00"], "larger than --time"),
    (["sweep", "--time-min", "180"], "must look like"),
    (["sweep", "--time-min", "30:00"], "must look like"),
    (["sweep", "--time-min", "00:00:00"], "must be positive"),
])
def test_time_min_is_refused_when_malformed_or_above_the_time_limit(env, args, message):
    rc, _, err = env.run("plan", *args)
    assert rc == 1 and message in err and "--time-min" in err
    assert env.fake.calls() == []


def test_time_min_defaults_to_three_hours_for_the_sweep_only_and_can_be_switched_off(env):
    assert plan_of(env, "sweep")["time_min"] == "03:00:00"
    for kind in ("env", "rehearsal"):
        doc = plan_of(env, kind)
        assert doc["time_min"] is None and not [a for a in doc["argv"] if "time-min" in a]
        assert not any("--time-min" in w for w in doc["warnings"])
    off = plan_of(env, "sweep", "--time-min", "none")
    assert off["time_min"] is None and not [a for a in off["argv"] if "time-min" in a]
    assert not any("TIMEOUT" in w for w in off["warnings"])
    # the default is a floor of the default limit only: a short explicit --time drops it
    short = plan_of(env, "sweep", "--time", "01:00:00")
    assert short["time_min"] is None and not [a for a in short["argv"] if "time-min" in a]
    assert plan_of(env, "sweep", "--time-min", "06:00:00")["time_min"] == "06:00:00"


def test_default_memory_of_rehearsal_and_sweep_is_32_gb_env_keeps_16(env):
    assert plan_of(env, "rehearsal")["mem_gb"] == 32
    assert plan_of(env, "sweep")["mem_gb"] == 32
    assert plan_of(env, "env")["mem_gb"] == 16
    assert "--mem=32G" in plan_of(env, "sweep")["argv"]
    full = plan_of(env, "sweep", "--array", "0-2")  # 24 SU/min: 8 CPUs + 0.25 x 32 GB + 8
    assert full["su_per_minute_per_task"] == 24 and full["cap_per_task"] == 17280


# --------------------------------------------------------------------------------- status
STATUS_RUNS = """\
@@run warmup_full
progress={"run": "warmup_full", "state": "training", "stage": "full_sft", "epoch": 2, "epochs": 4, \
"step": 1500, "total_steps": 4064, "samples_per_s": 111.6, "updated_at": 1.0}
step=generate_val_e1
summary=no
selection=no
val=yes
test=no
epochs_val=1 2
@@run beta
progress=
step=
summary=yes
selection=yes
val=yes
test=yes
epochs_val=1 2 3 4
"""
SACCT = ("4242_0|genrec-sweep|RUNNING|0:0|01:30:00|billing=32,cpu=8,gres/gpu=1,mem=64G,node=1\n"
         "4242_1|genrec-sweep|COMPLETED|0:0|1-00:00:30|billing=32,cpu=8\n")
SQUEUE = ("4242_0|genrec-sweep|RUNNING|1:30:00|12:00:00|gpu|c01-01\n"
          "4242_[1-2]|genrec-sweep|PENDING|0:00|12:00:00|gpu|(Priority)\n")


def status_scenario(env):
    env.master_up()
    env.fake.rule(r"squeue --me", SQUEUE)
    env.fake.rule(r"sacct", SACCT)
    env.fake.rule(r"@@run", STATUS_RUNS)


def test_status_json_combines_queue_recorded_jobs_and_run_directories(env):
    status_scenario(env)
    record_job(env, "4242")
    rc, doc, err = env.run_json("status", "--json")
    assert rc == 0, err
    assert [row["state"] for row in doc["squeue"]] == ["RUNNING", "PENDING"]
    assert doc["squeue"][1]["job"] == "4242_[1-2]" and doc["squeue"][1]["reason"] == "(Priority)"
    assert doc["recorded_jobs"] == ["4242"]
    assert [r["state"] for r in doc["sacct"]] == ["RUNNING", "COMPLETED"]
    assert doc["sacct"][0]["su_estimate"] == 32 * 90
    assert doc["sacct"][1]["su_estimate"] == 32 * 1440.5
    assert doc["su_estimate_total"] == 32 * 90 + 32 * 1440.5
    run = doc["runs"]["warmup_full"]
    assert run["progress"]["epoch"] == 2 and run["progress"]["samples_per_s"] == 111.6
    assert run["step"] == "generate_val_e1" and run["epochs_val"] == [1, 2]
    flags = (run["val"], run["test"], run["selection"], run["summary"])
    assert flags == (True, False, False, False)
    done = doc["runs"]["beta"]
    assert done["progress"] is None and done["step"] is None and done["epochs_val"] == [1, 2, 3, 4]
    assert done["selection"] and done["test"]
    commands = env.fake.remote_commands()
    assert any("sacct -X -P -n -j 4242" in c for c in commands)
    script = commands[-1]
    assert f"cd {env.project} || exit 9" in script and "python" not in script  # light shell only


def test_status_without_recorded_jobs_skips_sacct_and_prints_a_summary(env):
    status_scenario(env)
    rc, out, err = env.run("status")
    assert rc == 0, err
    assert not any("sacct" in c for c in env.fake.remote_commands())
    assert "queue: 2 job(s)" in out and "warmup_full" in out and "val_epochs=[1, 2]" in out
    assert "epoch 2/4 step 1500/4064 111.6 samples/s" in out


def test_status_reports_what_the_cluster_did_not_answer_as_warnings(env):
    env.master_up()
    record_job(env, "4242")
    env.fake.rule(r"squeue --me", {"rc": 1, "out": "", "err": "squeue: error: Socket timed out\n"})
    env.fake.rule(r"sacct", {"rc": 1, "err": "sacct: error: slurmdbd down\n"})
    env.fake.rule(r"@@run", {"rc": 9})
    rc, doc, err = env.run_json("status", "--json")
    assert rc == 0, err
    assert doc["squeue"] == [] and doc["sacct"] == [] and doc["runs"] == {}
    joined = " | ".join(doc["warnings"])
    assert "squeue failed (exit 1)" in joined and "Socket timed out" in joined
    assert "sacct gave no usable answer" in joined
    assert "project directory" in joined and "push" in joined
    rc, out, _ = env.run("status")
    assert rc == 0 and out.count("WARNING:") == 3 and "queue: 0 job(s)" in out


def test_status_tolerates_unreadable_remote_output(env):
    env.master_up()
    record_job(env, "4242")
    env.fake.rule(r"squeue --me", "Welcome to the cluster\n4242|short|row\n")
    env.fake.rule(r"sacct", "no|pipes|here\n4242|x|DONE|0:0|zz:zz|billing=xx\n")
    env.fake.rule(r"@@run", "noise before\n@@run odd\nprogress={not json\nstep=\nepochs_val=a b 3\n"
                  "val=maybe\nkey without equals\n")
    rc, doc, err = env.run_json("status", "--json")
    assert rc == 0, err
    assert doc["squeue"] == [] and any("could not be read" in w for w in doc["warnings"])
    assert [r["state"] for r in doc["sacct"]] == ["DONE"] and "su_estimate" not in doc["sacct"][0]
    assert doc["runs"] == {"odd": {"progress": None, "step": None, "epochs_val": [3], "val": False}}
    assert env.run("status")[0] == 0


def test_parse_runs_and_sacct_ignore_noise(ctl):
    assert ctl.parse_runs("") == {} and ctl.parse_runs("progress=1\nstep=x\n") == {}
    assert ctl.parse_sacct("") == [] and ctl.parse_sacct("a|b\n\nnot a table\n") == []
    assert ctl.elapsed_minutes("1-00:00:30.5") == 1440.5 and ctl.elapsed_minutes("n/a") is None


# ----------------------------------------------------------------------------------- logs
def test_logs_tail_the_newest_file_of_the_job(env):
    env.master_up()
    env.fake.rule(r"slurm_logs", {"out": "== slurm_logs/genrec-sweep_4242_3.out\nline\n"})
    rc, out, _ = env.run("logs", "4242_3", "-n", "25")
    assert rc == 0 and out.startswith("== slurm_logs/")
    command = env.fake.remote_commands()[0]
    assert "slurm_logs/*_4242_3.out" in command and "tail -n 25" in command
    assert f"cd {env.project} || exit 9" in command


def test_logs_report_a_missing_file_and_refuse_odd_job_ids(env):
    env.master_up()
    env.fake.rule(r"slurm_logs", {"rc": 4, "err": "no log file for job 7\n"})
    rc, _, err = env.run("logs", "7")
    assert rc == 1 and "no log file" in err
    rc, _, err = env.run("logs", "7;ls")
    assert rc == 2 and len(env.fake.remote_commands()) == 1


# ------------------------------------------------------------------------------------ pull
def rsync_calls(env):
    return [c["argv"] for c in env.fake.calls("rsync")]


def option_words(argv):
    """Every option of an rsync call (the `-e` value and the exclude patterns are values)."""
    words, skip = [], False
    for a in argv:
        if skip:
            skip = False
        elif a == "-e":
            skip = True
        elif a.startswith("-"):
            words.append(a)
    return words


def test_pull_fetches_results_but_never_weights(env, open_stdin):
    env.master_up()
    env.fake.rule(r".", {"out": ""}, prog="rsync")
    rc, doc, err = env.run_json("pull")
    assert rc == 0, err
    sft, cand, logs = rsync_calls(env)
    remote = f"{env.user}@{env.host}:{env.project}"
    root = env.out_root / "outputs/carc"
    assert sft[-2:] == [f"{remote}/outputs/sft/", f"{root}/sft/"]
    assert cand[-2:] == [f"{remote}/outputs/candidates/", f"{root}/candidates/"]
    assert logs[-2:] == [f"{remote}/slurm_logs/", f"{root}/slurm_logs/"]
    for call in (sft, cand, logs):
        flags = [w for w in option_words(call) if not w.startswith("--exclude=")]
        assert call[0] == "-rlt" and flags == ["-rlt", "--timeout=120"]
        ssh_cmd = shlex.split(call[call.index("-e") + 1])
        assert ssh_cmd[1:] == ["-S", env.socket, "-o", "BatchMode=yes", "-o", "ControlMaster=no",
                               "-o", "ConnectTimeout=20"]
    excluded = {a.removeprefix("--exclude=") for a in sft if a.startswith("--exclude=")}
    # `*.tmp`: last.tmp / selected.tmp / epoch_*.tmp are unfinished copies of weights
    assert excluded == {"ckpt_*", "epoch_*", "stage_*", "last", "selected", "*.safetensors",
                        "optimizer.pt", "*.tmp"}
    assert {a for a in cand if a.startswith("--exclude=")} == {
        "--exclude=*.parquet", "--exclude=*.safetensors", "--exclude=optimizer.pt",
        "--exclude=*.tmp"}
    assert not [a for a in logs if a.startswith("--exclude")]
    assert all((root / d).is_dir() for d in ("sft", "candidates", "slurm_logs"))
    assert doc["with_candidates"] is False and [x["state"] for x in doc["pulled"]] == ["ok"] * 3
    calls = env.fake.calls()
    # a fresh check before each of the 3 rsyncs
    assert [c["prog"] for c in calls] == ["ssh", "rsync"] * 3
    assert all(c["stdin_devnull"] for c in calls)


def test_pull_with_candidates_adds_the_parquet_files_but_still_no_weights(env):
    env.master_up()
    env.fake.rule(r".", {"out": ""}, prog="rsync")
    assert env.run("pull", "--with-candidates")[0] == 0
    cand = rsync_calls(env)[1]
    assert {a for a in cand if a.startswith("--exclude=")} == {
        "--exclude=*.safetensors", "--exclude=optimizer.pt", "--exclude=*.tmp"}


def test_pull_tolerates_a_directory_that_does_not_exist_yet_but_not_other_failures(env):
    env.master_up()
    missing = {"rc": 23, "err": 'rsync: [sender] change_dir "/p/outputs/candidates" failed: '
                                "No such file or directory (2)\nrsync error: some files/attrs "
                                "were not transferred (see previous errors) (code 23)"}
    env.fake.rule(r"outputs/candidates", missing, prog="rsync")
    env.fake.rule(r".", {"out": ""}, prog="rsync")
    rc, doc, _ = env.run_json("pull")
    assert rc == 0 and [x["state"] for x in doc["pulled"]] == ["ok", "missing on the cluster", "ok"]
    env.fake.rules.clear()
    env.fake.save()
    env.master_up()
    env.fake.rule(r"outputs/sft", {"rc": 12, "err": "protocol error"}, prog="rsync")
    env.fake.rule(r".", {"out": ""}, prog="rsync")
    rc, _, err = env.run("pull")
    assert rc == 1 and "failed (exit 12)" in err


def test_pull_does_not_mistake_a_vanished_file_for_a_missing_directory(env):
    env.master_up()
    vanished = {"rc": 23, "err": 'rsync: [sender] send_files failed to open "/p/outputs/sft/a/x": '
                                 "No such file or directory (2)"}
    env.fake.rule(r"outputs/sft", vanished, prog="rsync")
    env.fake.rule(r".", {"out": ""}, prog="rsync")
    rc, _, err = env.run("pull")
    assert rc == 1 and "failed (exit 23)" in err


# ------------------------------------------------------------------------------------ push
def test_push_packs_the_bundle_and_rsyncs_the_extracted_tree_without_delete(env, open_stdin):
    env.master_up()
    env.fake.rule(r".", {"out": "Number of files: 3\n"}, prog="rsync")
    env.fake.rule(r"mkdir -p", {"out": ""})
    rc, out, err = env.run("push")
    assert rc == 0, err
    stage = env.state / "stage" / "genrec_cloud"
    assert (stage / "scripts/a.sh").read_text() == "hello\n"
    (call,) = rsync_calls(env)
    assert call[0] == "-rlt"
    assert call[-2:] == [f"{stage}/", f"{env.user}@{env.host}:{env.project}/"]
    # --checksum: the bundle gives every file the same mtime, so size + mtime would skip a file
    # that changed without changing its size
    assert option_words(call) == ["-rlt", "--timeout=120", "--checksum", "--stats"]
    assert "--delete" not in " ".join(call) and "-a" not in call
    assert env.fake.remote_commands() == [f"mkdir -p {env.project}/slurm_logs"]
    # the connection is checked before the bundle is built and again right before the transfer
    kinds = ["check" if "-O" in c["argv"] else "command" for c in env.fake.calls("ssh")]
    assert kinds == ["check", "check", "command"]
    assert all(c["stdin_devnull"] for c in env.fake.calls())
    assert "no --delete" in out
    # a second push starts from a clean copy of the bundle tree and leaves its siblings alone
    (stage / "stale.txt").write_text("left over")
    (stage.parent / "other").mkdir()
    (stage.parent / "other" / "keep.txt").write_text("not ours")
    assert env.run("push")[0] == 0 and not (stage / "stale.txt").exists()
    assert (stage.parent / "other" / "keep.txt").read_text() == "not ours"


def test_push_dry_run_changes_nothing_on_the_cluster(env):
    env.master_up()
    env.fake.rule(r".", {"out": ""}, prog="rsync")
    rc, out, _ = env.run("push", "--dry-run")
    assert rc == 0 and "dry run" in out
    (call,) = rsync_calls(env)
    assert "--dry-run" in call and "--checksum" in call
    assert env.fake.remote_commands() == []


def test_push_stops_when_the_bundle_cannot_be_built(env):
    env.master_up()
    stub = env.repo / "scripts/cloud/pack_bundle.sh"
    stub.write_text("#!/usr/bin/env bash\necho nope >&2\nexit 1\n")
    rc, _, err = env.run("push")
    assert rc == 1 and "pack_bundle.sh failed" in err
    assert [("-O" in c["argv"], c["prog"]) for c in env.fake.calls()] == [(True, "ssh")]  # no rsync


def test_push_reports_an_rsync_failure_and_creates_nothing_remotely(env):
    env.master_up()
    env.fake.rule(r".", {"rc": 12, "err": "protocol error"}, prog="rsync")
    rc, _, err = env.run("push")
    assert rc == 1 and "rsync failed (exit 12)" in err
    assert env.fake.remote_commands() == []


# ------------------------------------------------- the remote scripts, run in a local bash
def bash(command: str, **extra_env: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=30,
                          stdin=subprocess.DEVNULL, env={**os.environ, **extra_env})


def isolated_bash(env, command: str, **extra_env: str) -> subprocess.CompletedProcess:
    """Run a remote script locally with a PATH that holds only a stub `squeue` and the coreutil the
    script needs, so a machine that has Slurm cannot run a real scheduler command here."""
    stubs = env.tmp / "stub_path"
    trip = env.tmp / "squeue_calls"
    if not stubs.exists():
        stubs.mkdir()
        (stubs / "squeue").write_text(f'#!/bin/sh\necho "$@" >> {trip}\nexit 0\n')
        (stubs / "squeue").chmod(0o755)
        for tool in ("sha256sum",):
            (stubs / tool).symlink_to(shutil.which(tool))
    bash_bin = shutil.which("bash")
    resolved = subprocess.run([bash_bin, "-c", "command -v squeue"], capture_output=True, text=True,
                              env={"PATH": str(stubs)}).stdout.strip()
    assert resolved == str(stubs / "squeue"), resolved  # tripwire: only the stub can be found
    res = subprocess.run([bash_bin, "-c", command], capture_output=True, text=True, timeout=30,
                         stdin=subprocess.DEVNULL, env={"PATH": str(stubs), **extra_env})
    assert not res.stderr.count("command not found"), res.stderr  # the PATH holds what is needed
    return res


def local_project(env, name="proj"):
    """A project directory laid out like the one on the cluster, with a cfg that points at it."""
    project = env.tmp / name
    project.mkdir()
    cfg = env.ctl.load_cfg()
    cfg.project = str(project)
    return project, cfg


def test_status_script_reads_a_project_directory_with_light_shell_only(env):
    project, cfg = local_project(env)
    run = project / "outputs/sft/alpha"
    (run / "logs").mkdir(parents=True)
    (run / "progress.json").write_text(json.dumps({"state": "training", "epoch": 2}) + "\n")
    (run / "logs/current_step").write_text("generate_val_e1 1700000000\n")
    cand = project / "outputs/candidates/alpha"
    for k in (2, 1, 10):
        (cand / "epochs" / str(k)).mkdir(parents=True)
        (cand / "epochs" / str(k) / "val.metrics.json").write_text("{}")
    (cand / "val.metrics.json").write_text("{}")
    done = project / "outputs/sft/beta"
    done.mkdir(parents=True)
    for name in ("summary.json", "selection.json"):
        (done / name).write_text("{}")
    (project / "outputs/candidates/beta").mkdir(parents=True)
    (project / "outputs/candidates/beta/test.metrics.json").write_text("{}")
    result = bash(env.ctl.status_script(cfg))
    assert result.returncode == 0, result.stderr
    runs = env.ctl.parse_runs(result.stdout)
    assert runs["alpha"] == {
        "progress": {"state": "training", "epoch": 2}, "step": "generate_val_e1", "summary": False,
        "selection": False, "val": True, "test": False, "epochs_val": [1, 2, 10]}
    assert runs["beta"] == {"progress": None, "step": None, "summary": True, "selection": True,
                            "val": False, "test": True, "epochs_val": []}


def test_status_script_fails_cleanly_without_a_project_directory(env):
    _, cfg = local_project(env)
    cfg.project = str(env.tmp / "missing")
    assert bash(env.ctl.status_script(cfg)).returncode == 9


def test_logs_command_picks_the_newest_log_of_the_job_and_keeps_lines_short(env):
    project, cfg = local_project(env)
    logs = project / "slurm_logs"
    logs.mkdir()
    (logs / "genrec-sweep_4242_3.out").write_text("old\n")
    (logs / "genrec-sweep_4242_4.out").write_text(
        "a\nb\rprogress 1\rprogress 2\n" + "x" * 900 + "\n")
    (logs / "genrec-env_77.out").write_text("env log\n")
    result = bash(env.ctl.logs_command(cfg, "4242_4", 3))
    assert result.returncode == 0, result.stderr
    first, *rest = result.stdout.splitlines()
    assert first == "== slurm_logs/genrec-sweep_4242_4.out"
    assert rest[:2] == ["progress 1", "progress 2"] and len(rest[2]) == 500 and len(rest) == 3
    assert bash(env.ctl.logs_command(cfg, "77", 5)).stdout.splitlines()[0] == (
        "== slurm_logs/genrec-env_77.out")
    assert "== slurm_logs/genrec-sweep_4242_" in bash(env.ctl.logs_command(cfg, "4242", 5)).stdout
    missing = bash(env.ctl.logs_command(cfg, "9", 5))
    assert missing.returncode == 4 and "no log file for job 9" in missing.stderr


def test_preflight_command_reports_the_marker_and_the_hashes(env):
    project, cfg = local_project(env)
    (project / "scripts/carc").mkdir(parents=True)
    for name in ("sweep.sbatch", "matrix.txt"):
        (project / "scripts/carc" / name).write_text((env.repo / "scripts/carc" / name).read_text())
    for name in env.ctl.SELECTION_FILES:
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        (project / name).write_text((env.repo / name).read_text())
    cfg.env = str(env.tmp / "envdir")
    plan = {"kind": "sweep", "script": "scripts/carc/sweep.sbatch",
            "matrix": "scripts/carc/matrix.txt", "exports": {"SELECT_CHECKPOINT": "none"}}
    out = isolated_bash(env, env.ctl.preflight_command(cfg, plan))
    assert out.returncode == 0 and out.stdout.splitlines()[0] == "env_missing"
    (env.tmp / "envdir").mkdir()
    (env.tmp / "envdir/genrec_env.ok").write_text("{}")

    def answer(plan):
        """The marker line, the hash lines, and the queue section that closes the answer."""
        lines = isolated_bash(env, env.ctl.preflight_command(cfg, plan)).stdout.splitlines()
        marker = lines.index("@@active")
        assert lines[-1].startswith("squeue_rc=")  # whatever squeue did here, it is reported
        return lines[0], lines[1:marker]

    head, hashes = answer(plan)
    assert head == "env_ok"
    assert hashes == [f"{env.sha(env.repo / f)}  {f}" for f in (plan["script"], plan["matrix"])]
    # with selection the pipeline code is part of the check; a file missing there is reported
    plan["exports"] = {"SELECT_CHECKPOINT": "epochs"}
    files = [plan["script"], plan["matrix"], *env.ctl.SELECTION_FILES]
    assert env.ctl.preflight_files(plan) == files
    assert answer(plan)[1] == [f"{env.sha(env.repo / f)}  {f}" for f in files]
    (project / "scripts/cloud/run_pipeline.sh").unlink()
    broken = "\n".join(answer(plan)[1])
    assert "No such file" in broken and "run_pipeline.sh" in broken
    assert f"{env.sha(env.repo / 'scripts/cloud/run_pipeline.sh')}  scripts/cloud" not in broken
    cfg.project = str(env.tmp / "missing")
    assert isolated_bash(env, env.ctl.preflight_command(cfg, plan)).returncode == 9
    # tripwire: the queue was read through the stub on the isolated PATH, never a real squeue
    assert (env.tmp / "squeue_calls").read_text().split() == ["--me", "-h", "-o", "%i|%j|%T"] * (
        len((env.tmp / "squeue_calls").read_text().splitlines()))
    assert (env.tmp / "squeue_calls").read_text().strip()


def test_preflight_looks_for_the_marker_where_the_job_scripts_default_to(env):
    """Without CARC_ENV the jobs use $HOME/carc_work/envs/genrec-py311 (scripts/carc/common.sh)."""
    project, cfg = local_project(env)
    (project / "scripts/carc").mkdir(parents=True)
    (project / "scripts/carc/sweep.sbatch").write_text("x")
    cfg.env = None
    plan = {"kind": "rehearsal", "script": "scripts/carc/sweep.sbatch", "matrix": None,
            "exports": {"SELECT_CHECKPOINT": "none"}}
    command = env.ctl.preflight_command(cfg, plan)
    home = env.tmp / "home"
    (home / "carc_work/envs/genrec-py311").mkdir(parents=True)
    assert isolated_bash(env, command, HOME=str(home)).stdout.splitlines()[0] == "env_missing"
    (home / "carc_work/envs/genrec-py311/genrec_env.ok").write_text("{}")
    assert isolated_bash(env, command, HOME=str(home)).stdout.splitlines()[0] == "env_ok"


def test_every_remote_script_is_valid_shell(env):
    _, cfg = local_project(env)
    plan = {"kind": "env", "script": "scripts/carc/env.sbatch", "matrix": None}
    for script in (env.ctl.CHECK_SCRIPT, env.ctl.status_script(cfg),
                   env.ctl.logs_command(cfg, "1", 5), env.ctl.preflight_command(cfg, plan)):
        assert subprocess.run(["bash", "-n", "-c", script], capture_output=True).returncode == 0


# ----------------------------------------------------------------------------------- check
def test_check_prints_one_json_document(env):
    env.master_up()
    env.fake.rule(r"@@hostname", {"out": (
        "@@hostname\nlogin-node\n@@myaccount\nAccount Limit\nacct 10\n"
        "@@squeue\n@@gpus_free\na40 free 3\n@@reservations\n")})
    rc, doc, err = env.run_json("check")
    assert rc == 0, err
    assert doc["connection"] == "ok" and doc["hostname"] == ["login-node"]
    assert doc["gpus_free"] == ["a40 free 3"] and doc["squeue"] == [] and doc["reservations"] == []
    assert doc["myaccount"] == ["Account Limit", "acct 10"]
    assert doc["limits_snapshot"] == "2026-11-26"
    script = env.fake.remote_commands()[0]
    for needle in ("hostname", "myaccount", "myquota", "squeue --me", "noderes -f -g -p gpu",
                   "scontrol show reservation"):
        assert needle in script
    assert "python" not in script


def test_subcommand_help_needs_no_configuration(ctl, capsys):
    for sub in ("login-help", "check", "sh", "push", "plan", "submit", "status", "logs", "pull",
                "cancel"):
        with pytest.raises(SystemExit) as exc:
            ctl.main([sub, "--help"])
        assert exc.value.code == 0
        assert "usage" in capsys.readouterr().out


# ------------------------------------------------------------ status: tasks to submit again
def record_submission(env, job, plan):
    with (env.state / "submissions.jsonl").open("a") as fh:
        fh.write(json.dumps({"event": "submit", "job_id": job, "kind": plan["kind"],
                             "plan": plan}) + "\n")


def sacct_rows(job, states):
    return "".join(f"{job}_{i}|genrec-sweep|{st}|0:0|01:00:00|billing=24,cpu=8\n"
                   for i, st in states.items())


def set_sacct(env, text):
    env.fake.rules = [r for r in env.fake.rules if r["match"] != "sacct"]
    env.fake.rule(r"sacct", text)


def test_status_lists_unfinished_tasks_and_suggests_the_submission_of_exactly_those(env):
    env.master_up()
    plan = plan_of(env, "sweep", "--array", "0-2%2", "--splits-override", "val",
                   "--time", "08:00:00", "--time-min", "02:00:00")
    record_submission(env, "4242", plan)
    env.fake.rule(r"squeue --me", "")
    env.fake.rule(r"@@run", "")
    set_sacct(env, sacct_rows("4242", {0: "TIMEOUT", 1: "COMPLETED", 2: "OUT_OF_MEMORY"})
                  + "4242_3|x|CANCELLED by 1000|0:0|00:10:00|billing=24\n"
                  + "4242_[4-5]|x|PENDING|0:0|00:00:00|\n")
    rc, doc, err = env.run_json("status", "--json")
    assert rc == 0, err
    [item] = doc["resubmit"]
    assert item["job"] == "4242" and item["tasks"] == {
        "0": "TIMEOUT", "2": "OUT_OF_MEMORY", "3": "CANCELLED"}
    assert item["array"] == "0,2,3%2"
    argv = shlex.split(item["command"])
    assert argv[1:3] == ["submit", "sweep"]
    options = {k: v for k, v in zip(argv[3::2], argv[4::2], strict=False)}
    assert options["--array"] == "0,2,3%2" and options["--time"] == "08:00:00"
    assert options["--time-min"] == "02:00:00" and options["--mem-gb"] == "32"
    assert options["--splits-override"] == "val" and options["--gpu"] == "any40"
    assert options["--partition"] == "gpu" and options["--select"] == "epochs"
    assert options["--cpus"] == "8" and "--approved-by" in options
    rc, out, _ = env.run("status")
    assert rc == 0 and "0 TIMEOUT, 2 OUT_OF_MEMORY, 3 CANCELLED" in out and item["command"] in out
    assert not any("sbatch" in c for c in env.fake.remote_commands())  # never submits by itself


def test_the_suggested_command_plans_to_the_same_submission_with_only_the_array_changed(env):
    env.master_up()
    cases = [["sweep", "--time", "08:00:00", "--time-min", "none", "--array", "0-2"],
             ["sweep", "--array", "0-2", "--select", "none", "--per-device-batch", "32"],
             ["sweep", "--array", "0-2", "--partition", "debug,gpu", "--time", "00:30:00",
              "--gpu", "a40", "--infer-batch", "24", "--cpus", "6", "--mem-gb", "24"]]
    for plan in [plan_of(env, *a) for a in cases]:
        record_submission(env, "4242", plan)
        env.fake.rule(r"squeue --me", "")
        env.fake.rule(r"@@run", "")
        set_sacct(env, sacct_rows("4242", {1: "FAILED"}))
        _, doc, _ = env.run_json("status", "--json")
        argv = shlex.split(doc["resubmit"][0]["command"])[2:]
        argv = argv[:argv.index("--approved-by")]
        again = env.run_json("plan", *argv)[1]
        expected = dict(plan, array="1", tasks=1, cap_total=plan["cap_per_task"],
                        su_per_minute_all_running=plan["su_per_minute_per_task"],
                        max_concurrent=1, rows=again["rows"],
                    warnings=again["warnings"])
        expected["argv"] = [("--array=1" if a.startswith("--array=") else a)
                            for a in plan["argv"]]
        expected["command"] = plan["command"].replace(f"--array={plan['array']}", "--array=1")
        assert again == expected
        (env.state / "submissions.jsonl").unlink()


@pytest.mark.parametrize("state", ["TIMEOUT", "FAILED", "OUT_OF_MEMORY", "NODE_FAIL",
                                   "PREEMPTED", "CANCELLED"])
def test_every_bad_final_state_is_listed_for_resubmission(env, state):
    env.master_up()
    env.fake.rule(r"squeue --me", "")
    env.fake.rule(r"@@run", "")
    record_submission(env, "4242", plan_of(env, "sweep", "--array", "0-2"))
    set_sacct(env, sacct_rows("4242", {0: "COMPLETED", 2: state}))
    [item] = env.run_json("status", "--json")[1]["resubmit"]
    assert item["tasks"] == {"2": state} and item["array"] == "2"


def test_status_suggests_nothing_for_finished_tasks_other_kinds_or_tasks_run_again(env):
    env.master_up()
    env.fake.rule(r"squeue --me", "")
    env.fake.rule(r"@@run", "")
    first = plan_of(env, "sweep", "--array", "0-2")
    second = plan_of(env, "sweep", "--array", "0")
    record_submission(env, "4242", first)
    record_job(env, "5000")  # a record without a plan is skipped
    set_sacct(env, sacct_rows("4242", {0: "COMPLETED", 1: "RUNNING", 2: "PENDING"}))
    assert env.run_json("status", "--json")[1]["resubmit"] == []
    assert "to run exactly" not in env.run("status")[1]
    set_sacct(env, sacct_rows("4242", {0: "TIMEOUT", 1: "FAILED"}))
    assert env.run_json("status", "--json")[1]["resubmit"][0]["array"] == "0,1"
    # task 0 was submitted again (job 4343) and is running: only task 1 is still open
    record_submission(env, "4343", second)
    set_sacct(env, sacct_rows("4242", {0: "TIMEOUT", 1: "FAILED"})
                  + sacct_rows("4343", {0: "RUNNING"}))
    [item] = env.run_json("status", "--json")[1]["resubmit"]
    assert item["job"] == "4242" and item["array"] == "1"
    set_sacct(env, sacct_rows("4242", {0: "TIMEOUT", 1: "FAILED"})
                  + sacct_rows("4343", {0: "TIMEOUT"}))
    assert [(i["job"], i["array"]) for i in env.run_json("status", "--json")[1]["resubmit"]] == [
        ("4242", "1"), ("4343", "0")]
