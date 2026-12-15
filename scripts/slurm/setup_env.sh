#!/usr/bin/env bash
# One-time environment setup for a SLURM cluster (run it ONCE on a LOGIN node, which has internet).
#   - creates a Python >= 3.11 virtual environment in $GENREC_ENV
#   - installs torch (build matching the GPU driver), then requirements.lock, then genrec (editable)
#   - pre-downloads the base model into $HF_HOME so compute nodes can run with HF_HUB_OFFLINE=1
#
#   cd genrec_cloud && bash scripts/slurm/setup_env.sh
#
# Environment (all optional):
#   GENREC_ENV       virtualenv directory                              (default: $HOME/envs/genrec)
#   GENREC_MODULES   space-separated `module load` names, e.g. "gcc cuda"   (default: none)  <-- PLACEHOLDER
#   PYTHON_BIN       a Python >= 3.11 executable                       (default: python3.11, else python3)
#   TORCH_SPEC       what to install for torch                         (default: "torch torchvision")
#   TORCH_INDEX_URL  pip index with the CUDA wheels matching the node's driver, e.g.
#                    https://download.pytorch.org/whl/cu126  (check `nvidia-smi` and pytorch.org first;
#                    leave empty to take the default PyPI wheel)       (default: empty)
#   HF_HOME          Hugging Face cache; put it on a large filesystem  (default: $HOME/.cache/huggingface)
#   BASE_MODEL       model to pre-download                             (default: Qwen/Qwen2.5-1.5B)
#   HF_TOKEN         only needed if the model repo is gated (Qwen2.5 is not)
set -euo pipefail

# ---- PLACEHOLDER: cluster-specific modules (names differ per site; see `module avail`) -----------
# module purge
# module load gcc cuda        # only needed when compiling; the pip torch wheels ship their own CUDA
if [ -n "${GENREC_MODULES:-}" ]; then
  module purge
  # shellcheck disable=SC2086
  module load $GENREC_MODULES
fi

cd "$(dirname "$0")/../.."
GENREC_ENV="${GENREC_ENV:-$HOME/envs/genrec}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-1.5B}"
TORCH_SPEC="${TORCH_SPEC:-torch torchvision}"

if [ -z "${PYTHON_BIN:-}" ]; then
  if command -v python3.11 >/dev/null 2>&1; then PYTHON_BIN=python3.11; else PYTHON_BIN=python3; fi
fi
"$PYTHON_BIN" - <<'PY'
import sys
if sys.version_info < (3, 11):
    sys.exit(f"Python >= 3.11 is required (transformers 5.24.1), found {sys.version.split()[0]}; "
             "set PYTHON_BIN, load a newer python module, or use conda/uv to get one")
PY

if [ ! -x "$GENREC_ENV/bin/python" ]; then
  echo "creating environment in $GENREC_ENV"
  "$PYTHON_BIN" -m venv "$GENREC_ENV"
fi
PIP=("$GENREC_ENV/bin/python" -m pip)
"${PIP[@]}" install --upgrade pip

echo "== torch ($TORCH_SPEC${TORCH_INDEX_URL:+ from $TORCH_INDEX_URL})"
# shellcheck disable=SC2086
"${PIP[@]}" install $TORCH_SPEC ${TORCH_INDEX_URL:+--index-url "$TORCH_INDEX_URL"}

echo "== pinned requirements"
if [ -f requirements.lock ]; then "${PIP[@]}" install -r requirements.lock
else echo "requirements.lock missing, falling back to loose requirements.txt" >&2; "${PIP[@]}" install -r requirements.txt; fi
"${PIP[@]}" install -e . --no-deps

echo "== sanity check"
"$GENREC_ENV/bin/python" - <<'PY'
import torch, transformers
print("torch", torch.__version__, "| cuda build", torch.version.cuda, "| transformers", transformers.__version__)
if transformers.__version__ != "5.24.1":
    raise SystemExit(f"transformers {transformers.__version__} != 5.24.1 required by genrec")
PY

echo "== pre-downloading $BASE_MODEL into $HF_HOME"
"$GENREC_ENV/bin/hf" download "$BASE_MODEL"
echo "done. Submit jobs with e.g.: sbatch scripts/slurm/sft_run.sbatch  (see docs/CLOUD_RUNBOOK.md)"
