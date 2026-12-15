#!/usr/bin/env bash
# Stage 07: constrained beam-search candidates + HR/NDCG for one split (generate evaluates itself).
# Usage: scripts/locked.sh scripts/07_infer.sh [split=val|test] [model_dir=...] [key=value ...]
# Sharded: run with num_shards=N shard_id=i for every i, then once with num_shards=N merge=true.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
CONFIG="${CONFIG:-configs/infer.yaml}"
"$PY" -m genrec.infer.generate --config "$CONFIG" "$@"
