#!/usr/bin/env python3
"""Emergency release of a Colab assignment by endpoint id (runs under the Colab CLI's interpreter).

Use it when `colab stop` cannot release a runtime (for example after a lost local state or an orphan
created by a timed-out `colab new`).  It imports the CLI's own client, so run it with the CLI's Python:

    "$(uv tool dir)/google-colab-cli/bin/python" scripts/colab/release_assignment.py list
    "$(uv tool dir)/google-colab-cli/bin/python" scripts/colab/release_assignment.py release <endpoint>

`list` prints one JSON line per assignment on the account (endpoint, accelerator, variant, shape; no
tokens).  `release` needs the exact endpoint string and prints what it released.  Nothing here is called
by colabctl.py: releasing something this tool did not create is always an explicit operator decision.
Exit codes: 0 ok, 1 failure, 2 usage.
"""
from __future__ import annotations

import argparse
import json
import sys


def _client():
    """An authorized CLI client (imports the CLI package lazily so --help works without it)."""
    from colab_cli.auth import get_credentials
    from colab_cli.client import Client, Prod

    return Client(Prod(), get_credentials())


def _describe(assignment) -> dict:
    return {
        "endpoint": assignment.endpoint,
        "accelerator": assignment.accelerator.value,
        "variant": assignment.variant.name,
        "shape": assignment.machine_shape.name,
    }


def list_assignments(client=None) -> list[dict]:
    client = client or _client()
    return [_describe(a) for a in client.list_assignments()]


def release(endpoint: str, client=None) -> dict:
    """Unassign `endpoint` (must be listed on the account); returns what was released."""
    client = client or _client()
    found = [a for a in client.list_assignments() if a.endpoint == endpoint]
    if not found:
        raise SystemExit(f"endpoint {endpoint!r} is not listed on this account (nothing released)")
    info = _describe(found[0])
    client.unassign(endpoint)
    return info


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list the assignments of the account")
    r = sub.add_parser("release", help="release one assignment by its exact endpoint id")
    r.add_argument("endpoint")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "list":
        for item in list_assignments():
            print(json.dumps(item))
        return 0
    info = release(args.endpoint)
    print(json.dumps({"released": info}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
