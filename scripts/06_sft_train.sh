#!/usr/bin/env bash
# Stage 06: multi-stage SFT, then diagnostics of the final model.
# Single GPU:  scripts/06_sft_train.sh [key=value ...]
# Multi GPU:   NPROC=8 scripts/06_sft_train.sh train.per_device_batch_size=32 train.grad_accum_steps=1
# Other recipe: CONFIG=configs/sft_baseline_lora.yaml scripts/06_sft_train.sh
# (Locally wrap with scripts/locked.sh; on a cloud node call it directly.)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
CONFIG="${CONFIG:-configs/sft_warmup_full.yaml}"
NPROC="${NPROC:-1}"
if [ "$NPROC" -gt 1 ]; then
  "$PY" -m accelerate.commands.launch --multi_gpu --num_processes "$NPROC" \
    -m genrec.sft.train --config "$CONFIG" "$@"
else
  "$PY" -m genrec.sft.train --config "$CONFIG" "$@"
fi
"$PY" -m genrec.sft.diagnose --config "$CONFIG" "$@"
