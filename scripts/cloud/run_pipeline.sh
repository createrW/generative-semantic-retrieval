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
#                 every split.  A truncated run must NEVER be reported as a result (a selection.json made
#                 with it is refused when the variable is not set on a later call: no test for it).
#   SELECT_CHECKPOINT  none | epochs                                  (default: none)
#                 epochs: keep the weights of every epoch of the LAST stage, validate each one on the
#                 full validation split, select the epoch with the highest SELECT_METRIC (ties: the
#                 earliest) and only then touch test: for `last/` (the fixed recipe, the last epoch)
#                 and, when it differs, for the selected epoch - never for any other checkpoint.
#                 Needs val in EVAL_SPLITS.  Results: <run>/selection.json, <run>/selected/ (weights),
#                 <run>/diagnostics_selected/, $CAND_ROOT/<run>/epochs/<k>/val.* (epochs 1..E-1;
#                 epoch E is the top-level val.* of `last/`), $CAND_ROOT/<run>/selected/{val,test}.*.
#   SELECT_METRIC validation metric the selection ranks on            (default: HR@50; with
#                 NUM_BEAMS < 50 that metric does not exist: rehearsals pass e.g. HR@10)
#   PRUNE_EPOCHS  1: delete <run>/epoch_* after a successful summary (<run>/selected/ keeps the
#                 selected weights through its hard links); needs SELECT_CHECKPOINT=epochs  (default: 0)
#
# Every step is skipped when its output already exists, so a killed job is resumed by running the
# same command again (training resumes from the last epoch checkpoint ckpt_<stage>/ when
# train.checkpoint_every_epoch is on, else at stage granularity).  While a step runs,
# <run>/logs/current_step holds "<step> <unix seconds>"; it is removed when the pipeline ends
# successfully and stays after a failure (naming the failed step).  Training progress is in
# <run>/progress.json.  To redo a step delete its output:
#   metrics.json + last/ (train), <diagnose.out_dir>/diagnostics.json, $CAND_ROOT/<run>/<split>.metrics.json,
#   $CAND_ROOT/<run>/epochs/<k>/val.metrics.json (epoch k), <run>/selection.json (selection; only while
#   no test file exists - afterwards the selection is frozen).
# Test is evaluated only for the splits listed in EVAL_SPLITS: use EVAL_SPLITS=val for a run that
# must not touch test (a sensitivity analysis), "val test" for the rest.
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
SELECT_CHECKPOINT="${SELECT_CHECKPOINT:-none}"
SELECT_METRIC="${SELECT_METRIC:-HR@50}"
PRUNE_EPOCHS="${PRUNE_EPOCHS:-0}"
TOOLS="scripts/cloud/pipeline_tools.py"
export TOKENIZERS_PARALLELISM=false

case "$LAUNCHER" in python | accelerate) ;; *) echo "LAUNCHER must be python or accelerate" >&2; exit 2 ;; esac
if [ -n "$INFER_MAX_SAMPLES" ]; then
  case "$INFER_MAX_SAMPLES" in '' | *[!0-9]* | 0) echo "INFER_MAX_SAMPLES must be a positive integer" >&2; exit 2 ;; esac
fi
HAS_VAL=0
HAS_TEST=0
for s in $EVAL_SPLITS; do
  case "$s" in
    val) HAS_VAL=1 ;;
    test) HAS_TEST=1 ;;
    *) echo "EVAL_SPLITS may only contain val and test, got '$s'" >&2; exit 2 ;;
  esac
done
case "$SELECT_CHECKPOINT" in none | epochs) ;; *) echo "SELECT_CHECKPOINT must be none or epochs, got '$SELECT_CHECKPOINT'" >&2; exit 2 ;; esac
case "$PRUNE_EPOCHS" in 0 | 1) ;; *) echo "PRUNE_EPOCHS must be 0 or 1, got '$PRUNE_EPOCHS'" >&2; exit 2 ;; esac
if [ "$SELECT_CHECKPOINT" = epochs ] && [ "$HAS_VAL" -eq 0 ]; then
  echo "SELECT_CHECKPOINT=epochs needs val in EVAL_SPLITS: the selection is made on the validation split" >&2
  exit 2
fi
if [ "$PRUNE_EPOCHS" = 1 ] && [ "$SELECT_CHECKPOINT" != epochs ]; then
  echo "PRUNE_EPOCHS=1 needs SELECT_CHECKPOINT=epochs: without a selection the epoch weights are the only copies" >&2
  exit 2
fi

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
MATERIALIZE=("$PYTHON" "$TOOLS" materialize --config "$CFG")
if [ "$SELECT_CHECKPOINT" = epochs ]; then MATERIALIZE+=(--keep-epochs); fi   # weights of every epoch
EFF="$("${MATERIALIZE[@]}" "data_dir=$DATA_DIR" ${OVERRIDES[@]+"${OVERRIDES[@]}"})"
RUN="$("$PYTHON" "$TOOLS" get --config "$EFF" output_dir)"
DATA_DIR="$("$PYTHON" "$TOOLS" get --config "$EFF" data_dir)"   # a data_dir= override wins over $DATA_DIR
DIAG_DIR="$("$PYTHON" "$TOOLS" get --config "$EFF" diagnose.out_dir)"
RUN_NAME="$(basename "$RUN")"
CAND_DIR="$CAND_ROOT/$RUN_NAME"
LOGS="$RUN/logs"
mkdir -p "$LOGS" "$CAND_DIR"
echo "run: $RUN_NAME | config: $CFG | effective config: $EFF | GPUs: $NUM_GPUS | launcher: $LAUNCHER | select: $SELECT_CHECKPOINT"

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

# ---- 4. constrained beam search + evaluation -----------------------------------------------------
# Arguments shared by every generate / evaluate call (model_dir and output_dir are per call).
GEN_COMMON=("data_dir=$DATA_DIR" "num_beams=$NUM_BEAMS" "batch_size=$INFER_BATCH" "device=$INFER_DEVICE")
if [ -n "$INFER_MAX_SAMPLES" ]; then
  GEN_COMMON+=("max_samples=$INFER_MAX_SAMPLES")
  echo "!!! INFER_MAX_SAMPLES=$INFER_MAX_SAMPLES: generation and evaluation are TRUNCATED (rehearsal only; never report these numbers)" >&2
fi

# generate_split <split> <model_dir> <out_dir> [tag]: candidates of one checkpoint into <out_dir>/<split>.parquet
# (sharded over the GPUs, then merged).  Steps are named generate_<split><tag>, merge_<split><tag>.
generate_split() {
  local split="$1" model_dir="$2" out_dir="$3" tag="${4:-}"
  local args=("model_dir=$model_dir" "output_dir=$out_dir" "${GEN_COMMON[@]}")
  if [ "$NUM_GPUS" -le 1 ]; then
    run_step "generate_${split}${tag}" "$PYTHON" -m genrec.infer.generate --config "$INFER_CONFIG" \
      "${args[@]}" "split=$split"
    return
  fi
  rm -f "$out_dir/$split".shard*of*.parquet
  local pids=() i
  local t0="$SECONDS"
  echo "generate_${split}${tag} $(date +%s)" >"$LOGS/current_step"
  for ((i = 0; i < NUM_GPUS; i++)); do
    (
      CUDA_VISIBLE_DEVICES="$(shard_device "$i")" "$PYTHON" -m genrec.infer.generate \
        --config "$INFER_CONFIG" "${args[@]}" "split=$split" \
        "num_shards=$NUM_GPUS" "shard_id=$i"
    ) >"$LOGS/generate_${split}${tag}_shard$i.log" 2>&1 &
    pids+=("$!")
  done
  echo "[$(date +%H:%M:%S)] >>> generate_${split}${tag}: $NUM_GPUS shards running (logs: $LOGS/generate_${split}${tag}_shard*.log)"
  local failed=0
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "!!! generation shard $i FAILED - see $LOGS/generate_${split}${tag}_shard$i.log" >&2; failed=1; }
  done
  [ "$failed" -eq 0 ] || exit 1
  printf 'generate_%s\t%d\n' "${split}${tag}" "$((SECONDS - t0))" >>"$LOGS/timings.tsv"
  run_step "merge_${split}${tag}" "$PYTHON" -m genrec.infer.generate --config "$INFER_CONFIG" \
    "${args[@]}" "split=$split" "num_shards=$NUM_GPUS" merge=true
}

# eval_split <split> <model_dir> <out_dir> [tag]: generate + evaluate; skipped when <out_dir>/<split>.metrics.json exists.
eval_split() {
  local split="$1" model_dir="$2" out_dir="$3" tag="${4:-}"
  if [ -f "$out_dir/$split.metrics.json" ]; then
    skip "generate+evaluate ${split}${tag}" "$out_dir/$split.metrics.json"
    return 0
  fi
  generate_split "$split" "$model_dir" "$out_dir" "$tag"
  run_step "evaluate_${split}${tag}" "$PYTHON" -m genrec.infer.evaluate --config "$INFER_CONFIG" \
    "model_dir=$model_dir" "output_dir=$out_dir" "${GEN_COMMON[@]}" "split=$split"
}

if [ "$SELECT_CHECKPOINT" = none ]; then
  for split in $EVAL_SPLITS; do
    eval_split "$split" "$RUN/last" "$CAND_DIR"
  done
else
  # ---- 4a. validation of every epoch of the last stage (epoch E is `last/`, validated first) ------
  LAST_STAGE_INFO="$("$PYTHON" "$TOOLS" last-stage --config "$EFF")"
  read -r LAST_STAGE LAST_EPOCHS <<<"$LAST_STAGE_INFO"
  eval_split val "$RUN/last" "$CAND_DIR"
  for ((k = 1; k < LAST_EPOCHS; k++)); do
    EPOCH_DIR="$RUN/epoch_${LAST_STAGE}_$k"
    if [ ! -f "$CAND_DIR/epochs/$k/val.metrics.json" ] && [ ! -f "$EPOCH_DIR/genrec_meta.json" ]; then
      echo "!!! epoch $k of stage '$LAST_STAGE' cannot be validated: $EPOCH_DIR is missing or incomplete." >&2
      echo "    This run was trained without save_every_epoch on that stage (or its epoch weights were pruned" >&2
      echo "    before they were validated). To train it again with every epoch kept, delete" >&2
      echo "    $RUN/metrics.json $RUN/last $RUN/stage_$LAST_STAGE and what was computed from them" >&2
      echo "    ($DIAG_DIR, $CAND_DIR/val.*) and run the same command again." >&2
      exit 1
    fi
    eval_split val "$EPOCH_DIR" "$CAND_DIR/epochs/$k" "_e$k"
  done

  # ---- 4b. selection: fixed by the validation numbers alone, BEFORE any test file is written -------
  SEL_JSON="$RUN/selection.json"
  SELECT_ARGS=(select-epoch --run-dir "$RUN" --cand-dir "$CAND_DIR" --config "$EFF" --metric "$SELECT_METRIC")
  if [ -n "$INFER_MAX_SAMPLES" ]; then SELECT_ARGS+=(--truncated); fi
  if [ -f "$SEL_JSON" ] && [ -f "$RUN/selected/genrec_meta.json" ] && [ -f "$CAND_DIR/selected/val.metrics.json" ]; then
    skip select "$SEL_JSON"
  else
    run_step select "$PYTHON" "$TOOLS" "${SELECT_ARGS[@]}"
  fi
  # a selection made from a truncated rehearsal (INFER_MAX_SAMPLES) is never final: without the
  # variable now, test would be generated for a checkpoint chosen on a handful of users
  SEL_TRUNCATED="$("$PYTHON" "$TOOLS" json-get --file "$SEL_JSON" truncated)"
  if [ "$SEL_TRUNCATED" = true ] && [ -z "$INFER_MAX_SAMPLES" ]; then
    echo "!!! $SEL_JSON was made from a TRUNCATED rehearsal (INFER_MAX_SAMPLES) and INFER_MAX_SAMPLES is not set now." >&2
    echo "    Rehearsal output is never a result: use a new output_dir, or delete $SEL_JSON, $RUN/selected," >&2
    echo "    $CAND_DIR/selected, $CAND_DIR/epochs and every truncated file $CAND_DIR/val.* $CAND_DIR/test.*" >&2
    echo "    (a truncated test file left behind would be reused as the test result) to start over." >&2
    exit 1
  fi
  SEL_IS_FIXED="$("$PYTHON" "$TOOLS" json-get --file "$SEL_JSON" selected_is_fixed)"
  SEL_EPOCH="$("$PYTHON" "$TOOLS" json-get --file "$SEL_JSON" selected.epoch)"
  echo "selection: epoch $SEL_EPOCH of $LAST_EPOCHS (selected is the fixed recipe: $SEL_IS_FIXED)"

  # ---- 4c. diagnostics of the selected checkpoint (the fixed recipe's are the ones above) -----------
  SEL_DIAG="$RUN/diagnostics_selected"
  if [ -f "$SEL_DIAG/diagnostics.json" ]; then
    skip diagnose_selected "$SEL_DIAG/diagnostics.json"
  elif [ "$SEL_IS_FIXED" = true ]; then
    run_step diagnose_selected "$PYTHON" "$TOOLS" link-copy "$DIAG_DIR" "$SEL_DIAG"
  else
    run_step diagnose_selected "$PYTHON" -m genrec.sft.diagnose --config "$EFF" \
      "diagnose.max_samples=$DIAG_SAMPLES" "device=$INFER_DEVICE" \
      "diagnose.model_dir=$RUN/selected" "diagnose.out_dir=$SEL_DIAG"
  fi

  # ---- 4d. test: the fixed recipe (`last/`) and the selected checkpoint, no other ------------------
  if [ "$HAS_TEST" -eq 1 ]; then
    eval_split test "$RUN/last" "$CAND_DIR"
    if [ "$SEL_IS_FIXED" = true ]; then
      if [ -f "$CAND_DIR/selected/test.metrics.json" ]; then
        skip link_test_selected "$CAND_DIR/selected/test.metrics.json"
      else
        run_step link_test_selected "$PYTHON" "$TOOLS" link-copy "$CAND_DIR" "$CAND_DIR/selected" \
          --names test.parquet test.metrics.json
      fi
    else
      eval_split test "$RUN/selected" "$CAND_DIR/selected" "_selected"
    fi
  fi
fi

# ---- 5. summary --------------------------------------------------------------------------------
run_step summary "$PYTHON" "$TOOLS" summary --run-dir "$RUN" --config "$EFF" \
  --base-config "$CFG" --cand-dir "$CAND_DIR" ${OVERRIDES[@]+"${OVERRIDES[@]}"}
if [ "$PRUNE_EPOCHS" = 1 ]; then   # only after the summary: <run>/selected/ holds the selected weights
  run_step prune_epochs find "$RUN" -maxdepth 1 -type d -name 'epoch_*' -exec rm -rf {} +
fi
rm -f "$LOGS/current_step"
echo "done: $RUN/summary.json | candidates: $CAND_DIR"
