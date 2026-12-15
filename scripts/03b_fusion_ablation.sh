#!/usr/bin/env bash
# Train every non-default variant into data/fusion/variants/<name>/ and evaluate all of them.
# The selected model (variant=gated, data/fusion/) is never overwritten here.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for v in gated_noreg scalar_gate mean concat text_only image_only; do
  scripts/locked.sh $PY -m genrec.fusion.train --config configs/fusion.yaml variant=$v "$@"
done
scripts/locked.sh $PY -m genrec.fusion.evaluate --config configs/fusion.yaml eval.sweep=true "$@"
