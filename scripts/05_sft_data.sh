#!/usr/bin/env bash
# Stage 05: build data/sft/{train,val,test}.parquet from data/processed/sequences.parquet.
# Usage: scripts/05_sft_data.sh [key=value ...]
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
CONFIG="${CONFIG:-configs/sft_warmup_full.yaml}"
"$PY" -m genrec.sft.build_dataset --config "$CONFIG" "$@"
