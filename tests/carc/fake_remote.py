#!/usr/bin/env python3
"""A fake `ssh` (and `rsync`) executable for the carcctl tests.

It records every call and answers from a scenario file; nothing here touches a network, an account
or a real socket.  Environment: FAKE_REMOTE_DIR = directory holding scenario.json (input) and
calls.jsonl, counters.json (output).

scenario.json: {"rules": [{"match": "<regex on the joined argv>", "prog": "ssh",
"responses": [<response>, ...]}]}.  A response is a string (stdout, rc 0) or
{"rc": 0, "out": "", "err": "", "sleep": 0}.  The n-th matching call gets
responses[min(n, len - 1)].  No rule matching: rc 99.
"""
import json
import os
import re
import sys
import time

d = os.environ["FAKE_REMOTE_DIR"]
prog = os.path.basename(sys.argv[0])
argv = sys.argv[1:]
try:
    same = os.path.samestat(os.fstat(0), os.stat("/dev/null"))
except OSError:
    same = False
with open(os.path.join(d, "calls.jsonl"), "a") as fh:
    fh.write(json.dumps({"prog": prog, "argv": argv, "stdin_devnull": same}) + "\n")

line = " ".join(argv)
scenario = json.load(open(os.path.join(d, "scenario.json")))
counters_path = os.path.join(d, "counters.json")
try:
    counters = json.load(open(counters_path))
except (OSError, ValueError):
    counters = {}
for i, rule in enumerate(scenario["rules"]):
    if rule.get("prog", "ssh") == prog and re.search(rule["match"], line):
        n = counters.get(str(i), 0)
        counters[str(i)] = n + 1
        json.dump(counters, open(counters_path, "w"))
        resp = rule["responses"][min(n, len(rule["responses"]) - 1)]
        if isinstance(resp, str):
            resp = {"out": resp}
        if resp.get("sleep"):
            time.sleep(resp["sleep"])
        sys.stdout.write(resp.get("out", ""))
        sys.stderr.write(resp.get("err", ""))
        sys.exit(resp.get("rc", 0))
sys.stderr.write("fake: no rule for: " + line + "\n")
sys.exit(99)
