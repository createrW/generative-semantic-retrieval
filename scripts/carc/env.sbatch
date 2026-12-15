#!/bin/bash
# Environment job for USC CARC Discovery. Run it INSIDE a job: the login nodes are for light work
# only (no pip, no Python). It creates or updates the project's Python environment, checks it on the
# node's GPU and downloads the base model. Idempotent: a rerun repeats only what is missing.
#
# Submit from the project directory on /scratch1, from a login shell. Everything site specific
# (account, partition, GPU model, log file) is given on the command line, for example:
#
#   mkdir -p slurm_logs
#   sbatch --account=<ACCOUNT> --partition=debug --gres=gpu:p100:1 --time=00:50:00 \
#          --output=slurm_logs/%x_%j.out scripts/carc/env.sbatch
#
# Environment (all optional):
#   GENREC_DIR       project directory                      (default: the directory sbatch was called from)
#   GENREC_ENV       conda prefix of the environment        (default: $HOME/carc_work/envs/genrec-py311)
#   HF_HOME          Hugging Face cache, on a large filesystem   (default: huggingface/ next to the project directory)
#   GENREC_TMPDIR    temporary files, on disk               (default: tmp/ next to the project directory)
#   PYTHON_VERSION   [3.11]      TORCH_SPEC ["torch==2.14.1 torchvision==0.29.1"]
#   TORCH_INDEX_URL  [https://download.pytorch.org/whl/cu126]   (the last torch line with cu126 wheels;
#                    it covers every GPU model of the cluster)
#   BASE_MODEL       [Qwen/Qwen2.5-1.5B]     SKIP_MODEL=1 skips the download
# The success marker $GENREC_ENV/genrec_env.ok (JSON: versions, node, GPU) is written last;
# scripts/carc/common.sh refuses to run without it.
#SBATCH --job-name=genrec-env
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:50:00
set -euo pipefail

GENREC_DIR="${GENREC_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
GENREC_ENV="${GENREC_ENV:-$HOME/carc_work/envs/genrec-py311}"
export HF_HOME="${HF_HOME:-$(dirname "$GENREC_DIR")/huggingface}"
export TMPDIR="${GENREC_TMPDIR:-$(dirname "$GENREC_DIR")/tmp}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
TORCH_SPEC="${TORCH_SPEC:-torch==2.14.1 torchvision==0.29.1}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-1.5B}"
# The node's /tmp is RAM that counts against the job's memory: wheels are unpacked on disk instead.
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONPATH PYTHONHOME

die() { echo "ENV FAILED: $*" >&2; exit 1; }
step() { echo "== [$(date +%H:%M:%S)] $*"; }

cd "$GENREC_DIR" || die "cannot enter $GENREC_DIR"
[ -f requirements.lock ] && [ -f pyproject.toml ] && [ -d src/genrec ] \
  || die "$GENREC_DIR is not the project directory (requirements.lock, pyproject.toml, src/genrec)"
mkdir -p "$HF_HOME" "$TMPDIR" "$(dirname "$GENREC_ENV")"
rm -f "$GENREC_ENV/genrec_env.ok"

step "node"
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} cpus=${SLURM_CPUS_PER_TASK:-?} dir=$PWD env=$GENREC_ENV"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "no GPU visible"

step "conda environment (python $PYTHON_VERSION)"
if [ ! -x "$GENREC_ENV/bin/python" ]; then
  # `module` is a shell function that a job only has when it was submitted from a login shell.
  set +eu
  type module >/dev/null 2>&1 || . /etc/profile.d/modules.sh
  module purge
  module load conda
  set -eu
  command -v conda >/dev/null 2>&1 || die "no conda after 'module load conda'"
  if ! conda create -y -q -p "$GENREC_ENV" "python=$PYTHON_VERSION" pip; then
    # The package channel may be unreachable from a compute node: fall back to a virtual
    # environment on the conda module's own interpreter (it only has to be >= 3.11).
    echo "WARNING: conda create failed; falling back to a venv on the conda base interpreter" >&2
    rm -rf "$GENREC_ENV"
    BASE_PY="$(conda info --base)/bin/python"
    [ -x "$BASE_PY" ] || die "no base interpreter at $BASE_PY"
    "$BASE_PY" -m venv "$GENREC_ENV" || die "could not create a virtual environment in $GENREC_ENV"
  fi
fi
PY="$GENREC_ENV/bin/python"
[ -x "$PY" ] || die "no interpreter in $GENREC_ENV"
export PATH="$GENREC_ENV/bin:$PATH"
"$PY" -c 'import sys; assert sys.version_info >= (3, 11), sys.version; print("python", sys.version.split()[0])' \
  || die "Python >= 3.11 is required (transformers 5.24.1)"

step "torch ($TORCH_SPEC from $TORCH_INDEX_URL)"
# shellcheck disable=SC2086
"$PY" -m pip install -q $TORCH_SPEC --index-url "$TORCH_INDEX_URL"

step "requirements.lock (--no-deps: the lock is a complete freeze and must never pull another torch)"
"$PY" -m pip install -q --no-deps -r requirements.lock
"$PY" -m pip install -q --no-deps -e .

step "checks"
"$PY" - "$GENREC_ENV/check.json" <<'PY' || die "version or GPU check failed (see above)"
import json
import sys

import torch
import transformers

if tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 6):
    raise SystemExit(f"torch {torch.__version__} < 2.6")
if transformers.__version__ != "5.24.1":
    raise SystemExit(f"transformers {transformers.__version__} != 5.24.1 (genrec uses the 5.x API)")
import accelerate
import peft

import genrec  # noqa: F401

info = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
        "transformers": transformers.__version__, "accelerate": accelerate.__version__,
        "peft": peft.__version__, "gpu": None, "vram_gb": None, "bf16": None}
if torch.cuda.is_available():
    info["gpu"] = torch.cuda.get_device_name(0)
    info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    info["bf16"] = bool(torch.cuda.is_bf16_supported())
    x = torch.randn(256, 256, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16 if info["bf16"] else torch.float16):
        y = x @ x
    torch.cuda.synchronize()
    assert bool(torch.isfinite(y).all()), "autocast matmul produced non-finite values"
else:
    print("WARNING: torch.cuda.is_available() is False on this node")
print(json.dumps(info))
json.dump(info, open(sys.argv[1], "w"))
PY

if [ "${SKIP_MODEL:-0}" = 1 ]; then
  step "base model: skipped (SKIP_MODEL=1)"
else
  step "base model $BASE_MODEL -> $HF_HOME"
  [ -x "$GENREC_ENV/bin/hf" ] || die "$GENREC_ENV/bin/hf missing (huggingface-hub 2.x)"
  "$GENREC_ENV/bin/hf" download "$BASE_MODEL" >/dev/null || die "download of $BASE_MODEL failed"
  # the jobs run with HF_HUB_OFFLINE=1: prove now that the cache alone is enough
  HF_HUB_OFFLINE=1 "$PY" -c 'import sys
from transformers import AutoConfig, AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
cfg = AutoConfig.from_pretrained(sys.argv[1])
print("offline load ok: vocab", len(tok), "hidden", cfg.hidden_size, "layers", cfg.num_hidden_layers)' \
    "$BASE_MODEL" || die "the cached model cannot be loaded offline"
fi

step "done"
"$PY" - "$GENREC_ENV" <<'PY'
import json
import os
import socket
import sys
import time
from pathlib import Path

env = Path(sys.argv[1])
info = json.loads((env / "check.json").read_text())
info.update(at=int(time.time()), node=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"),
            hf_home=os.environ.get("HF_HOME"))
tmp = env / "genrec_env.ok.tmp"
tmp.write_text(json.dumps(info))
tmp.replace(env / "genrec_env.ok")
print("ENV OK", json.dumps(info))
PY
