#!/usr/bin/env python3
"""A fake `colab` (and `rsync`) executable for the colabctl tests.

It records every call and answers from a scenario file; nothing here touches the network or an
account.  Environment: FAKE_COLAB_DIR = directory holding scenario.json (input) and calls.jsonl,
counters.json, uploads/ (output).

scenario.json: {"rules": [{"match": "<regex on the joined argv>", "responses": [<response>, ...]}]}
A response is a string (stdout, rc 0) or {"rc": 0, "out": "", "err": "", "sleep": 0,
"write_file": "<text for the last argv element>", "copy_file": "<path copied to the last argv element>",
"stamp_now": true}.  stamp_now sets the "now" key of the JSON written by write_file to n + 1 for the
n-th call of the rule (a status snapshot the supervisor keeps rewriting).
The n-th matching call gets responses[min(n, len - 1)].  No rule matching: rc 99.
"""
import fcntl
import json
import os
import re
import shutil
import sys
import time

d = os.environ["FAKE_COLAB_DIR"]
prog = os.path.basename(sys.argv[0])
argv = sys.argv[1:]
try:
    same = os.path.samestat(os.fstat(0), os.stat("/dev/null"))
except OSError:
    same = False
record = {
    "prog": prog, "argv": argv, "stdin_devnull": same,
    "timeout_env": os.environ.get("COLAB_CLI_REQUEST_TIMEOUT"), "no_color": os.environ.get("NO_COLOR"),
}
with open(os.path.join(d, "calls.jsonl"), "a") as fh:
    fh.write(json.dumps(record) + "\n")

if argv and argv[0] == "upload" and len(argv) >= 2:
    os.makedirs(os.path.join(d, "uploads"), exist_ok=True)
    local, remote = argv[-2], argv[-1]
    try:
        shutil.copy(local, os.path.join(d, "uploads", remote.strip("/").replace("/", "__")))
    except OSError:
        pass

line = " ".join(argv)
scenario = json.load(open(os.path.join(d, "scenario.json")))
counters_path = os.path.join(d, "counters.json")
# A detached `colab exec` (the launcher) and the polling driver call this program at the same time: the
# read-modify-write of the counters must not lose an update, or "the n-th call" is no longer deterministic.
lock = open(os.path.join(d, "counters.lock"), "a")
fcntl.flock(lock, fcntl.LOCK_EX)
try:
    counters = json.load(open(counters_path))
except (OSError, ValueError):
    counters = {}
for i, rule in enumerate(scenario["rules"]):
    if rule.get("prog", "colab") == prog and re.search(rule["match"], line):
        n = counters.get(str(i), 0)
        counters[str(i)] = n + 1
        with open(counters_path, "w") as out:
            json.dump(counters, out)
        fcntl.flock(lock, fcntl.LOCK_UN)
        resp = rule["responses"][min(n, len(rule["responses"]) - 1)]
        if isinstance(resp, str):
            resp = {"out": resp}
        if resp.get("sleep"):
            time.sleep(resp["sleep"])
        if "write_file" in resp:
            text = resp["write_file"]
            if resp.get("stamp_now"):
                doc = json.loads(text)
                doc["now"] = n + 1
                text = json.dumps(doc)
            open(argv[-1], "w").write(text)
        if "copy_file" in resp:
            shutil.copy(resp["copy_file"], argv[-1])
        sys.stdout.write(resp.get("out", ""))
        sys.stderr.write(resp.get("err", ""))
        sys.exit(resp.get("rc", 0))
sys.stderr.write("fake: no rule for: " + line + "\n")
sys.exit(99)
