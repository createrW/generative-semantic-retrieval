#!/usr/bin/env bash
# Build the single archive to upload to a cloud machine: code + minimal data (no images, no
# features, no raw files, no model weights - the base model is downloaded on the cloud side).
#
#   scripts/cloud/pack_bundle.sh                      # -> dist/genrec_cloud_bundle.tar.gz (+ .sha256)
#   DATA_DIR=/other/data OUT=/tmp/b.tar.gz scripts/cloud/pack_bundle.sh
#
# Environment: DATA_DIR (default data), OUT (default dist/genrec_cloud_bundle.tar.gz),
#              BUNDLE_MAX_MB (default 100; the build fails above it).
# The archive has one top-level directory, genrec_cloud/, containing src/ configs/ scripts/ tests/
# docs/ notebooks/ pyproject.toml requirements.{txt,lock} and data/{processed,sid,sft}.
# The build is byte-reproducible for identical inputs (sorted entries, fixed mtime, gzip -n).
set -euo pipefail
cd "$(dirname "$0")/../.."
DATA_DIR="${DATA_DIR:-data}"
OUT="${OUT:-dist/genrec_cloud_bundle.tar.gz}"
MAX_MB="${BUNDLE_MAX_MB:-100}"
TOP=genrec_cloud

# <path relative to DATA_DIR>|<command that produces it>
REQUIRED_DATA=(
  "processed/sequences.parquet|python -m genrec.data.preprocess --config configs/data.yaml"
  "processed/users.parquet|python -m genrec.data.preprocess --config configs/data.yaml"
  "processed/items.parquet|python -m genrec.data.preprocess --config configs/data.yaml"
  "processed/stats.json|python -m genrec.data.preprocess --config configs/data.yaml"
  "sid/sid.npy|scripts/04_sid.sh (python -m genrec.sid.assign --config configs/rqvae.yaml)"
  "sid/stats.json|scripts/04_sid.sh (python -m genrec.sid.assign --config configs/rqvae.yaml)"
  "sft/train.parquet|scripts/05_sft_data.sh (python -m genrec.sft.build_dataset --config configs/sft_warmup_full.yaml)"
  "sft/val.parquet|scripts/05_sft_data.sh"
  "sft/test.parquet|scripts/05_sft_data.sh"
  "sft/stats.json|scripts/05_sft_data.sh"
)
REQUIRED_CODE=(pyproject.toml requirements.txt requirements.lock src configs scripts)

missing=0
for entry in "${REQUIRED_DATA[@]}"; do
  rel="${entry%%|*}"
  if [ ! -f "$DATA_DIR/$rel" ]; then
    echo "pack_bundle: MISSING $DATA_DIR/$rel   (produce it with: ${entry#*|})" >&2
    missing=1
  fi
done
for path in "${REQUIRED_CODE[@]}"; do
  [ -e "$path" ] || { echo "pack_bundle: MISSING $path" >&2; missing=1; }
done
if [ "$missing" -ne 0 ]; then
  echo "pack_bundle: refusing to build an incomplete bundle (see the lines above)." >&2
  exit 1
fi

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
ROOT="$STAGE/$TOP"
mkdir -p "$ROOT"
for path in "${REQUIRED_CODE[@]}" tests docs notebooks; do
  [ -e "$path" ] && cp -a "$path" "$ROOT/"
done
rm -rf "$ROOT/docs/_drafts"
find "$ROOT" \( -name __pycache__ -o -name '*.pyc' -o -name '.pytest_cache' -o -name '.ruff_cache' \
  -o -name '*.egg-info' \) -prune -exec rm -rf {} +
for entry in "${REQUIRED_DATA[@]}"; do
  rel="${entry%%|*}"
  mkdir -p "$ROOT/data/$(dirname "$rel")"
  cp -p "$DATA_DIR/$rel" "$ROOT/data/$rel"
done
{
  echo "genrec cloud bundle"
  # no build timestamp here: it would break byte-reproducibility (two builds of identical
  # inputs must give identical archives); the build time is printed to stdout instead
  echo "git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "n_items: $(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['n_items'])" "$DATA_DIR/processed/stats.json" 2>/dev/null || echo unknown)"
  echo "--- files ---"
  (cd "$ROOT" && find . -type f | LC_ALL=C sort)
} >"$ROOT/BUNDLE_MANIFEST.txt"

mkdir -p "$(dirname "$OUT")"
tar --sort=name --mtime='2026-01-01 00:00:00' --owner=0 --group=0 --numeric-owner \
  -C "$STAGE" -cf - "$TOP" | gzip -n -9 >"$OUT"

BYTES="$(stat -c %s "$OUT")"
SHA="$(sha256sum "$OUT" | cut -d' ' -f1)"
echo "$SHA  $(basename "$OUT")" >"$OUT.sha256"
echo "bundle:  $OUT"
echo "size:    $((BYTES / 1024 / 1024)) MiB ($BYTES bytes)"
echo "sha256:  $SHA   (verify after upload: sha256sum -c $(basename "$OUT").sha256)"
if [ "$BYTES" -gt $((MAX_MB * 1024 * 1024)) ]; then
  echo "pack_bundle: bundle is larger than ${MAX_MB} MB (BUNDLE_MAX_MB)" >&2
  exit 1
fi
