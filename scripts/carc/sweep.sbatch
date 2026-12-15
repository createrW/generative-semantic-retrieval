#!/bin/bash
# One row of scripts/carc/matrix.txt per array task on USC CARC Discovery: one configuration on one
# GPU through scripts/cloud/run_pipeline.sh, everything in one job: train (the weights of every epoch
# of the last stage are kept) -> diagnose -> validate every epoch -> select the epoch on validation
# (selection.json) -> test for the selected checkpoint and for the last epoch. A row whose splits
# column says `val` stops after the selection and never touches test.
#
# Submit from the project directory on /scratch1, from a login shell; account, partition, GPU,
# time limit, array indices and the log file are given on the command line, for example:
#
#   mkdir -p slurm_logs
#   sbatch --account=<ACCOUNT> --partition=gpu --gres=gpu:1 --constraint="a40|l40s|a100" \
#          --mem=32G --time=12:00:00 --time-min=03:00:00 --array=0-10 \
#          --output=slurm_logs/%x_%A_%a.out scripts/carc/sweep.sbatch
#
# --time-min lets the scheduler start a task with any limit between 3 h and 12 h, so that it fits a
# backfill gap (a low-priority task gets no reservation); such a task may end in TIMEOUT and is then
# submitted again with the same index. 32 GB: the small-scale test peaked at 10.5 GB of host memory.
#
# The GPU needs 40 GB or more (full-parameter training peaks at 33.6 GB with micro-batch 16) and
# native bf16: a40, l40s or a100. Asking for any of the three starts sooner than asking for one.
#
# A task is resumable: submit the same index again and every finished step is skipped (training
# continues at the next epoch from the rolling checkpoint).
#
# Environment (all optional; pass with `sbatch --export=ALL,NAME=value`):
#   MATRIX                matrix file                                   (default scripts/carc/matrix.txt)
#   PER_DEVICE_BATCH      micro-batch on the GPU                        (default 16: fits a 40 GB card and is
#                         what the Colab run used; accumulation = the row's effective batch / this)
#   INFER_BATCH           users per beam-search batch                   (default 48)
#   EVAL_SPLITS_OVERRIDE  evaluate these splits instead of the row's, e.g. "val" for a pass that must
#                         not touch test yet (the same index submitted again later adds test)
#   SELECT_CHECKPOINT     forwarded to run_pipeline.sh                  (default epochs; none = only last/)
#   SELECT_METRIC, PRUNE_EPOCHS   read by run_pipeline.sh from the environment (defaults HR@50 and 0;
#                         PRUNE_EPOCHS=1 deletes epoch_*/ after the summary, selected/ keeps the weights)
#   INFER_MAX_SAMPLES, DIAG_SAMPLES   forwarded; REHEARSAL ONLY, such a run is never a result
#   and the variables of scripts/carc/common.sh (GENREC_DIR, GENREC_ENV, HF_HOME, ...)
#SBATCH --job-name=genrec-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
set -euo pipefail
GENREC_DIR="${GENREC_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# shellcheck disable=SC1091
source "$GENREC_DIR/scripts/carc/common.sh"

MATRIX="${MATRIX:-scripts/carc/matrix.txt}"
IDX="${SLURM_ARRAY_TASK_ID:?submit this file with sbatch --array=<indices>}"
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

export EVAL_SPLITS="$SPLITS" NUM_GPUS=1 INFER_BATCH="${INFER_BATCH:-48}"
export SELECT_CHECKPOINT="${SELECT_CHECKPOINT:-epochs}"
[ -z "${INFER_MAX_SAMPLES:-}" ] || export INFER_MAX_SAMPLES
[ -z "${DIAG_SAMPLES:-}" ] || export DIAG_SAMPLES
echo "task $IDX: run=$RUN config=$CONFIG batch=${PER_DEVICE_BATCH}x${ACCUM}=$EFFECTIVE splits='$EVAL_SPLITS' select=$SELECT_CHECKPOINT overrides: $OVERRIDES"
# shellcheck disable=SC2086
bash scripts/cloud/run_pipeline.sh "$CONFIG" "output_dir=outputs/sft/$RUN" \
  "train.per_device_batch_size=$PER_DEVICE_BATCH" "train.grad_accum_steps=$ACCUM" $OVERRIDES
