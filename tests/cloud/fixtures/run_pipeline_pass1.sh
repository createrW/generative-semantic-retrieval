#!/usr/bin/env bash
# Platform-neutral driver (CARC / Colab / rented box):
#   build SFT tables (if missing) -> train (stage-resumable) -> diagnose -> for each split:
#   sharded generation over all visible GPUs -> merge -> evaluate -> <run>/summary.json
#
# Usage (from anywhere; the script cd's to the repository root):
#   scripts/cloud/run_pipeline.sh <sft-config.yaml> [key=value overrides for the trainer ...]
#   scripts/cloud/run_pipeline.sh configs/sft_warmup_full.yaml stages.1.lr=2.0e-4 output_dir=outputs/sft/x
#
# Overrides use the OmegaConf dotlist syntax and may index list items (stages.1.lr=5e-5); the key
# must exist in the config (use +key=value to add one).  They are applied once, written to
# <output_dir>/pipeline_config.yaml and that effective config drives every step.
#
# Environment (all optional):
#   PYTHON        interpreter                                         (default: python)
#   DATA_DIR      data directory holding processed/ sid/ sft/         (default: data)
#   NUM_GPUS      GPUs used for training and generation shards        (default: number of visible GPUs, min 1)
#   LAUNCHER      "python" or "accelerate" (multi-GPU training)       (default: python)
#   EVAL_SPLITS   splits to generate + evaluate                       (default: "val test")
#   NUM_BEAMS     K = candidates per user                             (default: 50)
#   INFER_BATCH   users per beam-search batch                         (default: 16)
#   DIAG_SAMPLES  validation samples for the collapse diagnostics     (default: 5000)
#   INFER_DEVICE  device for diagnose/generate: auto|cuda|cpu         (default: auto)
#   INFER_CONFIG  generation config                                   (default: configs/infer.yaml)
#   CAND_ROOT     candidates go to $CAND_ROOT/<run_name>/             (default: outputs/candidates)
#   REUSE_STAGES_FROM  run directory of an earlier run: its finished leading stages are copied
#                 (hard links) into this run when the training setup of those stages is identical
#                 (pipeline_tools.py reuse-stages); the trainer then skips them.  The copied stages
#                 are listed in <run>/reused_stages.json and in summary.json ("reused_stages").
#   INFER_MAX_SAMPLES  DEBUG / REHEARSAL ONLY: generate and evaluate only the first N samples of
#                 every split.  A truncated run must NEVER be reported as a result.
#
# Every step is skipped when its output already exists, so a killed job is resumed by running the
# same command again (training resumes from the last epoch checkpoint ckpt_<stage>/ when
# train.checkpoint_every_epoch is on, else at stage granularity).  While a step runs,
# <run>/logs/current_step holds "<step> <unix seconds>"; it is removed when the pipeline ends
# successfully and stays after a failure (naming the failed step).  Training progress is in
# <run>/progress.json.  To redo a step delete its output:
#   metrics.json + last/ (train), <diagnose.out_dir>/diagnostics.json, $CAND_ROOT/<run>/<split>.metrics.json.
# Test is evaluated only for the splits listed in EVAL_SPLITS: use EVAL_SPLITS=val while selecting,
# then EVAL_SPLITS=test once for the chosen run (see scripts/cloud/select_best.py).
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
  awk 'NR > 1 { if (/^#/) { sub(/^# ?/, ""); print } else exit }' "$0"
  [ "$#" -ge 1 ] && exit 0 || exit 2
fi
CFG="$1"
shift
OVERRIDES=("$@")

cd "$(dirname "$0")/../.."
PYTHON="${PYTHON:-python}"
DATA_DIR="${DATA_DIR:-data}"
LAUNCHER="${LAUNCHER:-python}"
EVAL_SPLITS="${EVAL_SPLITS:-val test}"
NUM_BEAMS="${NUM_BEAMS:-50}"
INFER_BATCH="${INFER_BATCH:-16}"
DIAG_SAMPLES="${DIAG_SAMPLES:-5000}"
INFER_DEVICE="${INFER_DEVICE:-auto}"
INFER_CONFIG="${INFER_CONFIG:-configs/infer.yaml}"
CAND_ROOT="${CAND_ROOT:-outputs/candidates}"
REUSE_STAGES_FROM="${REUSE_STAGES_FROM:-}"
INFER_MAX_SAMPLES="${INFER_MAX_SAMPLES:-}"
TOOLS="scripts/cloud/pipeline_tools.py"
export TOKENIZERS_PARALLELISM=false

case "$LAUNCHER" in python | accelerate) ;; *) echo "LAUNCHER must be python or accelerate" >&2; exit 2 ;; esac
if [ -n "$INFER_MAX_SAMPLES" ]; then
  case "$INFER_MAX_SAMPLES" in '' | *[!0-9]* | 0) echo "INFER_MAX_SAMPLES must be a positive integer" >&2; exit 2 ;; esac
fi
for s in $EVAL_SPLITS; do
  case "$s" in val | test) ;; *) echo "EVAL_SPLITS may only contain val and test, got '$s'" >&2; exit 2 ;; esac
done

# ---- visible GPUs ------------------------------------------------------------------------------
VISIBLE=()
if [ "${CUDA_VISIBLE_DEVICES+set}" = set ] && [ -n "$CUDA_VISIBLE_DEVICES" ]; then
  IFS=, read -r -a VISIBLE <<<"$CUDA_VISIBLE_DEVICES"
fi
if [ -z "${NUM_GPUS:-}" ]; then
  if [ "${CUDA_VISIBLE_DEVICES+set}" = set ]; then
    NUM_GPUS="${#VISIBLE[@]}"
  elif command -v nvidia-smi >/dev/null 2>&1; then
    NUM_GPUS="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)"
  else
    NUM_GPUS=0
  fi
  [ "$NUM_GPUS" -ge 1 ] || NUM_GPUS=1
fi
if [ "${#VISIBLE[@]}" -gt 0 ] && [ "$NUM_GPUS" -gt "${#VISIBLE[@]}" ]; then
  echo "NUM_GPUS=$NUM_GPUS but CUDA_VISIBLE_DEVICES lists only ${#VISIBLE[@]} device(s)" >&2
  exit 2
fi
# CUDA_VISIBLE_DEVICES value for generation shard $1 (empty string when GPUs are hidden on purpose).
shard_device() {
  if [ "${#VISIBLE[@]}" -gt 0 ]; then echo "${VISIBLE[$1]}"
  elif [ "${CUDA_VISIBLE_DEVICES+set}" = set ]; then echo ""
  else echo "$1"; fi
}

# ---- effective config + run directory ----------------------------------------------------------
EFF="$("$PYTHON" "$TOOLS" materialize --config "$CFG" "data_dir=$DATA_DIR" ${OVERRIDES[@]+"${OVERRIDES[@]}"})"
RUN="$("$PYTHON" "$TOOLS" get --config "$EFF" output_dir)"
DATA_DIR="$("$PYTHON" "$TOOLS" get --config "$EFF" data_dir)"   # a data_dir= override wins over $DATA_DIR
DIAG_DIR="$("$PYTHON" "$TOOLS" get --config "$EFF" diagnose.out_dir)"
RUN_NAME="$(basename "$RUN")"
CAND_DIR="$CAND_ROOT/$RUN_NAME"
LOGS="$RUN/logs"
mkdir -p "$LOGS" "$CAND_DIR"
echo "run: $RUN_NAME | config: $CFG | effective config: $EFF | GPUs: $NUM_GPUS | launcher: $LAUNCHER"

# run_step <name> <command...>: log to $LOGS/<name>.log, record wall-clock, stop loudly on failure.
run_step() {
  local name="$1"
  shift
  local t0="$SECONDS"
  echo "[$(date +%H:%M:%S)] >>> $name"
  echo "$name $(date +%s)" >"$LOGS/current_step"
  if ! "$@" 2>&1 | tee "$LOGS/$name.log"; then
    echo "!!! step '$name' FAILED - see $LOGS/$name.log" >&2
    exit 1
  fi
  printf '%s\t%d\n' "$name" "$((SECONDS - t0))" >>"$LOGS/timings.tsv"
}
skip() { echo "[$(date +%H:%M:%S)] --- $1: skipped ($2 already exists)"; }

# ---- 1. SFT tables -----------------------------------------------------------------------------
if [ -f "$DATA_DIR/sft/train.parquet" ] && [ -f "$DATA_DIR/sft/val.parquet" ] \
  && [ -f "$DATA_DIR/sft/test.parquet" ] && [ -f "$DATA_DIR/sft/stats.json" ]; then
  skip build_dataset "$DATA_DIR/sft/"
  "$PYTHON" "$TOOLS" check-sft --config "$EFF"
else
  run_step build_dataset "$PYTHON" -m genrec.sft.build_dataset --config "$EFF"
fi

# ---- 2. training -------------------------------------------------------------------------------
if [ -f "$RUN/metrics.json" ] && [ -f "$RUN/last/genrec_meta.json" ]; then
  skip train "$RUN/metrics.json"
else
  if [ -n "$REUSE_STAGES_FROM" ]; then
    echo "[$(date +%H:%M:%S)] >>> reuse-stages from $REUSE_STAGES_FROM"
    TRAIN_PROCS=1
    [ "$LAUNCHER" = accelerate ] && TRAIN_PROCS="$NUM_GPUS"
    "$PYTHON" "$TOOLS" reuse-stages --from-run "$REUSE_STAGES_FROM" --config "$EFF" \
      --num-processes "$TRAIN_PROCS"
  fi
  if [ "$LAUNCHER" = accelerate ]; then
    LAUNCH=("$PYTHON" -m accelerate.commands.launch --num_processes "$NUM_GPUS")
    [ "$NUM_GPUS" -gt 1 ] && LAUNCH+=(--multi_gpu)
    run_step train "${LAUNCH[@]}" -m genrec.sft.train --config "$EFF"
  else
    run_step train "$PYTHON" -m genrec.sft.train --config "$EFF"
  fi
fi

# ---- 3. collapse diagnostics (validation split) ------------------------------------------------
if [ -f "$DIAG_DIR/diagnostics.json" ]; then
  skip diagnose "$DIAG_DIR/diagnostics.json"
else
  run_step diagnose "$PYTHON" -m genrec.sft.diagnose --config "$EFF" \
    "diagnose.max_samples=$DIAG_SAMPLES" "device=$INFER_DEVICE"
fi

# ---- 4. constrained beam search + evaluation per split -----------------------------------------
GEN_ARGS=("data_dir=$DATA_DIR" "model_dir=$RUN/last" "output_dir=$CAND_DIR"
  "num_beams=$NUM_BEAMS" "batch_size=$INFER_BATCH" "device=$INFER_DEVICE")
if [ -n "$INFER_MAX_SAMPLES" ]; then
  GEN_ARGS+=("max_samples=$INFER_MAX_SAMPLES")
  echo "!!! INFER_MAX_SAMPLES=$INFER_MAX_SAMPLES: generation and evaluation are TRUNCATED (rehearsal only; never report these numbers)" >&2
fi

generate_split() {
  local split="$1"
  if [ "$NUM_GPUS" -le 1 ]; then
    run_step "generate_$split" "$PYTHON" -m genrec.infer.generate --config "$INFER_CONFIG" \
      "${GEN_ARGS[@]}" "split=$split"
    return
  fi
  rm -f "$CAND_DIR/$split".shard*of*.parquet
  local pids=() i
  local t0="$SECONDS"
  echo "generate_$split $(date +%s)" >"$LOGS/current_step"
  for ((i = 0; i < NUM_GPUS; i++)); do
    (
      CUDA_VISIBLE_DEVICES="$(shard_device "$i")" "$PYTHON" -m genrec.infer.generate \
        --config "$INFER_CONFIG" "${GEN_ARGS[@]}" "split=$split" \
        "num_shards=$NUM_GPUS" "shard_id=$i"
    ) >"$LOGS/generate_${split}_shard$i.log" 2>&1 &
    pids+=("$!")
  done
  echo "[$(date +%H:%M:%S)] >>> generate_$split: $NUM_GPUS shards running (logs: $LOGS/generate_${split}_shard*.log)"
  local failed=0
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "!!! generation shard $i FAILED - see $LOGS/generate_${split}_shard$i.log" >&2; failed=1; }
  done
  [ "$failed" -eq 0 ] || exit 1
  printf 'generate_%s\t%d\n' "$split" "$((SECONDS - t0))" >>"$LOGS/timings.tsv"
  run_step "merge_$split" "$PYTHON" -m genrec.infer.generate --config "$INFER_CONFIG" \
    "${GEN_ARGS[@]}" "split=$split" "num_shards=$NUM_GPUS" merge=true
}

for split in $EVAL_SPLITS; do
  if [ -f "$CAND_DIR/$split.metrics.json" ]; then
    skip "generate+evaluate $split" "$CAND_DIR/$split.metrics.json"
    continue
  fi
  generate_split "$split"
  run_step "evaluate_$split" "$PYTHON" -m genrec.infer.evaluate --config "$INFER_CONFIG" \
    "${GEN_ARGS[@]}" "split=$split"
done

# ---- 5. summary --------------------------------------------------------------------------------
run_step summary "$PYTHON" "$TOOLS" summary --run-dir "$RUN" --config "$EFF" \
  --base-config "$CFG" --cand-dir "$CAND_DIR" ${OVERRIDES[@]+"${OVERRIDES[@]}"}
rm -f "$LOGS/current_step"
echo "done: $RUN/summary.json | candidates: $CAND_DIR"
