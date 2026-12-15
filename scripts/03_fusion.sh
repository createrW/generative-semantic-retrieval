#!/usr/bin/env bash
# Train the selected fusion variant (gated) and evaluate it against the raw baselines.
# Extra arguments are dotlist overrides, e.g. scripts/03_fusion.sh train.epochs=5 device=cpu
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
scripts/locked.sh $PY -m genrec.fusion.train --config configs/fusion.yaml "$@"
scripts/locked.sh $PY -m genrec.fusion.evaluate --config configs/fusion.yaml "$@"
