#!/bin/bash
# Job array: one row of scripts/carc/matrix.txt per array index, one GPU each. Generic SLURM fallback;
# on USC CARC Discovery use scripts/carc/sweep.sbatch (it carries the site's conventions). Same matrix,
# same row format, same arguments to scripts/cloud/run_pipeline.sh.
#
#   mkdir -p slurm_logs
#   sbatch scripts/slurm/sft_sweep.sbatch                      # all rows, one GPU each (in parallel if free)
#   sbatch --array=0,4 scripts/slurm/sft_sweep.sbatch          # a subset
#   sbatch --array=0-10%2 scripts/slurm/sft_sweep.sbatch        # at most 2 running at once
#   python scripts/cloud/sweep_report.py                       # afterwards: one table of every run
#
# Matrix row: <run> <splits> <effective batch> <config> [key=value overrides ...]
#   splits           val: validation only (a sensitivity run never touches test); val,test: both
#   effective batch  rows per optimizer step; accumulation = effective batch / PER_DEVICE_BATCH
# Every run keeps the weights of every epoch of its last stage and selects the reported checkpoint on
# the full validation split (SELECT_CHECKPOINT=epochs, see .trellis/spec/ml/evaluation-protocol.md);
# test is touched only afterwards. Jobs are independent and resumable: resubmit the same index to
# continue after a time-out.
#
# Environment (pass with `sbatch --export=ALL,NAME=value`): MATRIX (default scripts/carc/matrix.txt),
# PER_DEVICE_BATCH (default 16: fits a 40 GB card; 64 needs about 50 GB), EVAL_SPLITS_OVERRIDE (e.g. "val"
# for a first pass that must not touch test), SELECT_CHECKPOINT (default epochs), INFER_BATCH.
# ADAPT the #SBATCH lines (account/partition are PLACEHOLDERS; the gres GPU string is site specific).
#SBATCH --job-name=genrec-sweep
#SBATCH --account=<project_id>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-10
#SBATCH --output=slurm_logs/%x_%A_%a.out
set -euo pipefail
# shellcheck disable=SC1091
source "${GENREC_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh"

MATRIX="${MATRIX:-scripts/carc/matrix.txt}"
IDX="${SLURM_ARRAY_TASK_ID:?run this file with sbatch (job array)}"
[ -f "$MATRIX" ] || { echo "matrix file $MATRIX not found" >&2; exit 1; }
LINE="$(sed -e 's/#.*$//' "$MATRIX" | grep -v -E '^[[:space:]]*$' | sed -n "$((IDX + 1))p")"
[ -n "$LINE" ] || { echo "no row $IDX in $MATRIX" >&2; exit 1; }
read -r RUN SPLITS EFFECTIVE CONFIG OVERRIDES <<<"$LINE"

PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-16}"
is_int() { case "$1" in '' | *[!0-9]* | 0*) return 1 ;; *) return 0 ;; esac; }
case "$RUN" in '' | *[!A-Za-z0-9._-]*) echo "row $IDX: bad run name '$RUN'" >&2; exit 1 ;; esac
is_int "$EFFECTIVE" || { echo "row $IDX: effective batch '$EFFECTIVE' is not a positive integer" >&2; exit 1; }
is_int "$PER_DEVICE_BATCH" || { echo "PER_DEVICE_BATCH '$PER_DEVICE_BATCH' is not a positive integer" >&2; exit 1; }
if [ $((EFFECTIVE % PER_DEVICE_BATCH)) -ne 0 ]; then
  echo "row $IDX: effective batch $EFFECTIVE is not divisible by PER_DEVICE_BATCH $PER_DEVICE_BATCH" >&2
  exit 1
fi
[ -f "$CONFIG" ] || { echo "row $IDX: config $CONFIG not found" >&2; exit 1; }
ACCUM=$((EFFECTIVE / PER_DEVICE_BATCH))
SPLITS="${EVAL_SPLITS_OVERRIDE:-${SPLITS//,/ }}"
for s in $SPLITS; do
  case "$s" in val | test) ;; *) echo "row $IDX: splits may only contain val and test, got '$s'" >&2; exit 1 ;; esac
done
export EVAL_SPLITS="$SPLITS" NUM_GPUS=1 SELECT_CHECKPOINT="${SELECT_CHECKPOINT:-epochs}"
echo "array index $IDX -> run=$RUN config=$CONFIG batch=${PER_DEVICE_BATCH}x${ACCUM}=$EFFECTIVE splits='$EVAL_SPLITS' select=$SELECT_CHECKPOINT overrides: $OVERRIDES"
# shellcheck disable=SC2086
bash scripts/cloud/run_pipeline.sh "$CONFIG" "output_dir=outputs/sft/$RUN" \
  "train.per_device_batch_size=$PER_DEVICE_BATCH" "train.grad_accum_steps=$ACCUM" $OVERRIDES
