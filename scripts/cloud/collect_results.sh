#!/usr/bin/env bash
# Pack what must be sent back from the cloud: summaries, metrics, diagnostics, logs and candidate
# parquet files of every run - NOT the model weights (6 GB per fp32 checkpoint) unless asked.
# A run with checkpoint selection (SELECT_CHECKPOINT=epochs) also sends selection.json,
# diagnostics_selected/, the validation metrics of every epoch (candidates/<run>/epochs/<k>/val.metrics.json)
# and the selected candidates (candidates/<run>/selected/*); the candidate parquet files of epochs
# 1..E-1 are left out (they are large and only the validation metrics matter) unless asked.
#
#   scripts/cloud/collect_results.sh                       # -> dist/genrec_results.tar.gz
#   INCLUDE_MODEL=warmup_full scripts/cloud/collect_results.sh   # also outputs/sft/warmup_full/last/
#   RUN_NAMES="warmup_full warmup_only" OUT=dist/two.tar.gz scripts/cloud/collect_results.sh   # only these runs
#
# Environment: OUT (default dist/genrec_results.tar.gz), SFT_ROOT (default outputs/sft),
#              CAND_ROOT (default outputs/candidates), INCLUDE_MODEL (run name whose last/ is added),
#              INCLUDE_EPOCH_CANDIDATES (1: also pack candidates/<run>/epochs/<k>/*.parquet; default 0),
#              RUN_NAMES (optional, space or comma separated: pack only these runs' directories under
#              SFT_ROOT and CAND_ROOT; default: every run).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${OUT:-dist/genrec_results.tar.gz}"
SFT_ROOT="${SFT_ROOT:-outputs/sft}"
CAND_ROOT="${CAND_ROOT:-outputs/candidates}"

# search roots: every run, or only the runs named in RUN_NAMES
SFT_DIRS=("$SFT_ROOT")
CAND_DIRS=("$CAND_ROOT")
if [ -n "${RUN_NAMES:-}" ]; then
  SFT_DIRS=()
  CAND_DIRS=()
  for run in ${RUN_NAMES//,/ }; do
    if ! [[ "$run" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]]; then
      echo "collect_results: bad run name '$run' in RUN_NAMES" >&2
      exit 2
    fi
    [ -d "$SFT_ROOT/$run" ] && SFT_DIRS+=("$SFT_ROOT/$run")
    [ -d "$CAND_ROOT/$run" ] && CAND_DIRS+=("$CAND_ROOT/$run")
  done
fi
# depths are relative to the search root: a run directory sits one level below SFT_ROOT
OFF=0
[ -z "${RUN_NAMES:-}" ] || OFF=1

# per-epoch candidate parquet files (candidates/<run>/epochs/<k>/) only on request
CAND_PRUNE=(-not -path '*/epochs/[0-9]*/*.parquet')
[ "${INCLUDE_EPOCH_CANDIDATES:-0}" != 1 ] || CAND_PRUNE=()

mapfile -t FILES < <(
  {
    for d in ${SFT_DIRS[@]+"${SFT_DIRS[@]}"}; do
      find "$d" -mindepth $((2 - OFF)) -maxdepth $((2 - OFF)) \( -name summary.json -o -name metrics.json \
        -o -name train_log.jsonl -o -name pipeline_config.yaml -o -name selection.json \) 2>/dev/null
      find "$d" -mindepth $((3 - OFF)) -maxdepth $((3 - OFF)) \( -path '*/diagnostics/*' \
        -o -path '*/diagnostics_selected/*' \) -type f 2>/dev/null
      find "$d" -mindepth $((3 - OFF)) -maxdepth $((3 - OFF)) -path '*/logs/*' -type f 2>/dev/null
    done
    for d in ${CAND_DIRS[@]+"${CAND_DIRS[@]}"}; do
      find "$d" -type f \( -name '*.parquet' -o -name '*.json' \) ${CAND_PRUNE[@]+"${CAND_PRUNE[@]}"} 2>/dev/null
    done
    if [ -n "${INCLUDE_MODEL:-}" ]; then find "$SFT_ROOT/$INCLUDE_MODEL/last" -type f; fi
  } | LC_ALL=C sort -u
)
if [ "${#FILES[@]}" -eq 0 ]; then
  echo "collect_results: nothing found under $SFT_ROOT / $CAND_ROOT (run scripts/cloud/run_pipeline.sh first)" >&2
  exit 1
fi
mkdir -p "$(dirname "$OUT")"
# --hard-dereference: selected/ and diagnostics_selected/ are hard links of other packed files. tar
# would store the second name of an inode as a LINK member, and the Colab driver refuses any member
# that is not a plain file or a directory (a link inside an archive can point outside of it).
tar --hard-dereference -czf "$OUT" "${FILES[@]}"
echo "packed ${#FILES[@]} files -> $OUT ($(du -h "$OUT" | cut -f1)); sha256: $(sha256sum "$OUT" | cut -d' ' -f1)"
