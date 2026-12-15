#!/usr/bin/env bash
# End-to-end dry run of the exact cloud code path on CPU with the tiny model and synthetic data:
#   synthetic dataset + SID table -> scripts/cloud/run_pipeline.sh (SFT tables -> two-stage training
#   -> diagnose -> sharded generate -> merge -> evaluate for val and test -> summary.json),
#   then a second invocation that must skip every step (resume check); then a second run with
#   SELECT_CHECKPOINT=epochs (three epochs kept, every one validated, the best one selected on
#   validation, test only for it and for the last epoch) and its own resume check.
# Takes a few minutes and never touches a GPU (CUDA_VISIBLE_DEVICES is hidden).
#
#   scripts/locked.sh bash scripts/smoke_e2e.sh        # locally (wait for the heavy-process lock)
#   bash scripts/smoke_e2e.sh                           # on a cloud node / Colab
# Environment: PYTHON (default .venv/bin/python when present, else python), SMOKE_SHARDS (default 2:
# generation shards on CPU, exercises the multi-GPU merge path), SMOKE_DIR (default: a fresh temp
# dir), KEEP_SMOKE=1 (keep the temp dir after success).
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${PYTHON:-}" ]; then
  if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; else PYTHON=python; fi
fi
export PYTHON
SHARDS="${SMOKE_SHARDS:-2}"
K=10
if [ -n "${SMOKE_DIR:-}" ]; then mkdir -p "$SMOKE_DIR"; TMP="$(cd "$SMOKE_DIR" && pwd)"
else TMP="$(mktemp -d "${TMPDIR:-/tmp}/genrec_smoke.XXXXXX")"; fi
cleanup() {
  status=$?
  if [ "$status" -ne 0 ]; then echo "SMOKE FAILED (exit $status); inspect $TMP" >&2
  elif [ "${KEEP_SMOKE:-0}" = 1 ]; then echo "kept $TMP"
  else rm -rf "$TMP"; fi
}
trap cleanup EXIT

export CUDA_VISIBLE_DEVICES=""          # the smoke test must never use (or wait for) a GPU
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

echo "== 1/6 synthetic dataset in $TMP/data"
"$PYTHON" - "$TMP/data" <<'PY'
import sys
from genrec.testing import make_synthetic_dataset, make_synthetic_sid

make_synthetic_dataset(sys.argv[1])
sid = make_synthetic_sid(sys.argv[1])
print(f"synthetic items: {len(sid)}")
PY
N_ITEMS="$("$PYTHON" -c "import numpy as np,sys; print(np.load(sys.argv[1]).shape[0])" "$TMP/data/sid/sid.npy")"

RUN="$TMP/outputs/sft/smoke"
CAND="$TMP/outputs/candidates"
export DATA_DIR="$TMP/data" NUM_GPUS="$SHARDS" NUM_BEAMS="$K" INFER_BATCH=8 DIAG_SAMPLES=64
export INFER_DEVICE=cpu CAND_ROOT="$CAND"

echo "== 2/6 pipeline (build_dataset -> train -> diagnose -> generate -> evaluate)"
bash scripts/cloud/run_pipeline.sh configs/sft_smoke.yaml "output_dir=$RUN"

echo "== 3/6 verify artifacts"
"$PYTHON" scripts/cloud/pipeline_tools.py verify-run --run-dir "$RUN" \
  --cand-dir "$CAND/smoke" --k "$K" --n-items "$N_ITEMS" --splits val test \
  --data-dir "$TMP/data" --shards "$SHARDS"

echo "== 4/6 resume check: a second run must skip every step"
bash scripts/cloud/run_pipeline.sh configs/sft_smoke.yaml "output_dir=$RUN" | tee "$TMP/second_run.log"
skipped="$(grep -c -- '--- .*: skipped' "$TMP/second_run.log" || true)"
if [ "$skipped" -ne 5 ]; then   # build_dataset, train, diagnose, val, test (the summary always reruns)
  echo "expected 5 skipped steps on the second run, saw $skipped" >&2
  exit 1
fi

# ---- checkpoint selection: three epochs of the last stage, one generation process (no shards) -------
SEL_RUN="$TMP/outputs/sft/smoke_select"
SEL_ARGS=("output_dir=$SEL_RUN" stages.1.epochs=3)
echo "== 5/6 selection pipeline (SELECT_CHECKPOINT=epochs: validate every epoch -> select -> test)"
export SELECT_CHECKPOINT=epochs SELECT_METRIC=HR@10   # K = 10 here: the rule's HR@50 does not exist
NUM_GPUS=1 bash scripts/cloud/run_pipeline.sh configs/sft_smoke.yaml "${SEL_ARGS[@]}"
"$PYTHON" scripts/cloud/pipeline_tools.py verify-run --run-dir "$SEL_RUN" \
  --cand-dir "$CAND/smoke_select" --k "$K" --n-items "$N_ITEMS" --splits val test \
  --data-dir "$TMP/data" --shards 1 --selection

echo "== 6/6 selection resume check: a second run must skip every step"
NUM_GPUS=1 bash scripts/cloud/run_pipeline.sh configs/sft_smoke.yaml "${SEL_ARGS[@]}" | tee "$TMP/second_select.log"
skipped="$(grep -c -- '--- .*: skipped' "$TMP/second_select.log" || true)"
# build_dataset, train, diagnose, val, val_e1, val_e2, select, diagnose_selected, test, test_selected
if [ "$skipped" -ne 10 ]; then
  echo "expected 10 skipped steps on the second selection run, saw $skipped" >&2
  exit 1
fi
echo "SMOKE OK: $RUN/summary.json, $SEL_RUN/summary.json (selected epoch: $("$PYTHON" scripts/cloud/pipeline_tools.py json-get --file "$SEL_RUN/selection.json" selected.epoch))"
