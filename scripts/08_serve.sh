#!/usr/bin/env bash
# Stage 08: serve the generative recall model (FastAPI + uvicorn). Long-running: do NOT wrap in locked.sh.
# Usage: scripts/08_serve.sh [key=value ...]   e.g. scripts/08_serve.sh serve.port=8080 device=cpu
# See the module docstring of src/genrec/serve/app.py for curl examples.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
CONFIG="${CONFIG:-configs/serve.yaml}"
exec "$PY" -m genrec.serve.app --config "$CONFIG" "$@"
