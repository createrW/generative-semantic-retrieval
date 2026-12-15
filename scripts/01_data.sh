#!/usr/bin/env bash
# Stage 1: download raw files -> preprocess -> download images.
# Usage: scripts/01_data.sh [dotlist overrides, e.g. images.limit=200]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${CONFIG:-configs/data.yaml}"
PY="${PY:-.venv/bin/python}"

"$PY" -I -m genrec.data.download   --config "$CONFIG" "$@"
"$PY" -I -m genrec.data.preprocess --config "$CONFIG" "$@"
"$PY" -I -m genrec.data.images     --config "$CONFIG" "$@"
