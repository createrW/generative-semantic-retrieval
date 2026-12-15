#!/usr/bin/env bash
# Stage 04: train the RQ-VAE on data/fusion/item_emb.npy, then assign unique 4-token SIDs.
# Usage: scripts/locked.sh scripts/04_sid.sh [key=value ...]   (overrides go to both steps)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
CONFIG="${CONFIG:-configs/rqvae.yaml}"
"$PY" -m genrec.sid.train --config "$CONFIG" "$@"
"$PY" -m genrec.sid.assign --config "$CONFIG" "$@"
