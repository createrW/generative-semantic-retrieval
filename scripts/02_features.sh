#!/usr/bin/env bash
# Stage 2: SigLIP2 text + image embeddings -> data/features/. Needs data/images (stage 1).
# Extra arguments are dotlist overrides, e.g. scripts/02_features.sh image.batch_size=64 device=cpu
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
scripts/locked.sh "$PY" -I -m genrec.features.extract --config "${CONFIG:-configs/features.yaml}" "$@"
