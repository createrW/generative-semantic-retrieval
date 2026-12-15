#!/usr/bin/env python
"""Entry point: write every diagram SVG to docs/figures/ (and the charts when charts.py exists)."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import diagrams  # noqa: E402

OUT = HERE.parent.parent / "docs" / "figures"


def main() -> int:
    n_warn = diagrams.build_all(OUT)
    if (HERE / "charts.py").exists():
        import charts  # noqa: E402

        charts.main()
    print(f"diagrams written to {OUT} ({n_warn} layout warnings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
