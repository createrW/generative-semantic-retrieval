#!/usr/bin/env bash
# Environment setup on the Colab VM (idempotent; run over SSH by `colabctl.py setup`).
#
# Creates a virtual environment that REUSES the image's CUDA torch (--system-site-packages: it matches
# the driver), installs requirements.lock without dependencies (the lock is a complete freeze and must
# never pull a torch wheel), installs genrec editable, checks versions and the GPU, downloads the base
# model and writes $GENREC_CTL/setup.ok (JSON) as the very last step.
#
# Environment: GENREC_REPO [/content/genrec_cloud]  GENREC_ENV [/content/genrec_env]
#   GENREC_CTL [/content/genrec_ctl]  HF_HOME [/content/hf_cache]  BASE_MODEL [Qwen/Qwen2.5-1.5B]
#   SKIP_MODEL=1 (skip the download)  TORCH_SPEC / TORCH_INDEX_URL (only when set: install a separate torch)
#   HF_TOKEN is used only when the caller exports it (Qwen2.5 is not gated).
set -euo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/opt/bin:/usr/local/nvidia/bin:${PATH:-}"

REPO="${GENREC_REPO:-/content/genrec_cloud}"
ENV_DIR="${GENREC_ENV:-/content/genrec_env}"
CTL="${GENREC_CTL:-/content/genrec_ctl}"
export HF_HOME="${HF_HOME:-/content/hf_cache}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-1.5B}"
mkdir -p "$CTL" "$HF_HOME"
rm -f "$CTL/setup.ok"

die() { echo "SETUP FAILED: $*" >&2; exit 1; }
step() { echo "== $*"; }

# 1. environment captured from the notebook kernel (CUDA paths); a failure to read it is not fatal
# shellcheck disable=SC1091
[ -f "$CTL/kernel_env.sh" ] && . "$CTL/kernel_env.sh"
[ -d /usr/lib64-nvidia ] && export LD_LIBRARY_PATH="/usr/lib64-nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -d "$REPO" ] || die "$REPO does not exist (run colabctl push first)"
[ -f "$REPO/requirements.lock" ] || die "$REPO/requirements.lock missing"

# 2. probe
step "probe"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "nvidia-smi failed"
else
  echo "no nvidia-smi (no GPU?)"
fi
SYS_PY="$(command -v python3 || true)"
[ -n "$SYS_PY" ] || die "no python3 on the VM"
echo "system python: $("$SYS_PY" --version 2>&1)"
"$SYS_PY" -c 'import torch; print("image torch", torch.__version__, "cuda build", torch.version.cuda)' 2>&1 || echo "image torch: not importable"
df -h /content /dev/shm 2>/dev/null || true
echo "cores: $(nproc) | $(free -g | awk '/^Mem:/ {print "ram_gb=" $2}')"

# 3. uv (fallback: plain venv + pip)
step "tooling"
HAVE_UV=1
if ! command -v uv >/dev/null 2>&1; then
  "$SYS_PY" -m pip install -q uv 2>&1 | tail -n 2 || true
  command -v uv >/dev/null 2>&1 || HAVE_UV=0
fi
[ "$HAVE_UV" -eq 1 ] && echo "uv: $(uv --version)" || echo "uv unavailable: falling back to venv + pip"

# 4. environment (reuses the image's torch)
step "environment $ENV_DIR"
if [ ! -x "$ENV_DIR/bin/python" ]; then
  if [ "$HAVE_UV" -eq 1 ]; then
    uv venv --system-site-packages --python "$SYS_PY" "$ENV_DIR"
  else
    "$SYS_PY" -m venv --system-site-packages "$ENV_DIR"
  fi
fi
PY="$ENV_DIR/bin/python"
[ -x "$PY" ] || die "no interpreter in $ENV_DIR"
pipi() {
  if [ "$HAVE_UV" -eq 1 ]; then uv pip install --python "$PY" "$@"; else "$PY" -m pip install -q "$@"; fi
}
if [ -n "${TORCH_SPEC:-}" ]; then
  step "separate torch ($TORCH_SPEC)"
  # shellcheck disable=SC2086
  pipi $TORCH_SPEC ${TORCH_INDEX_URL:+--index-url "$TORCH_INDEX_URL"}
fi

# 5. pinned requirements and the package
step "requirements.lock (--no-deps) and genrec"
pipi --no-deps -r "$REPO/requirements.lock"
pipi --no-deps -e "$REPO"

# 6. checks with the venv interpreter
step "checks"
"$PY" - "$CTL/check.json" <<'PY' || die "version or GPU check failed (see above)"
import json
import sys

import torch
import transformers

if tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 6):
    raise SystemExit(f"torch {torch.__version__} < 2.6")
if transformers.__version__ != "5.24.1":
    raise SystemExit(f"transformers {transformers.__version__} != 5.24.1 (genrec uses the 5.x API)")
import genrec  # noqa: F401

info = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
        "transformers": transformers.__version__, "gpu": None, "vram_gb": None, "bf16": None}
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
    print("WARNING: torch.cuda.is_available() is False (CPU-only runtime?)")
print(json.dumps(info))
json.dump(info, open(sys.argv[1], "w"))
PY

# 7. base model
if [ "${SKIP_MODEL:-0}" = 1 ]; then
  step "base model: skipped (SKIP_MODEL=1)"
else
  step "base model $BASE_MODEL -> $HF_HOME"
  [ -x "$ENV_DIR/bin/hf" ] || die "$ENV_DIR/bin/hf missing (huggingface-hub 2.x)"
  "$ENV_DIR/bin/hf" download "$BASE_MODEL" >/dev/null || die "download of $BASE_MODEL failed"
fi

# 8. rsync (best effort)
if ! command -v rsync >/dev/null 2>&1; then
  step "rsync"
  { apt-get install -y -q rsync >/dev/null 2>&1 || echo "WARNING: could not install rsync (pull-ckpt needs it)"; }
fi

# 9. env.sh for the queue, then the success marker (last)
{
  echo "# written by vm_setup.sh"
  echo "export PYTHON=$(printf '%q' "$PY")"
  echo "export HF_HOME=$(printf '%q' "$HF_HOME")"
  echo "export PATH=$(printf '%q' "$PATH")"
  echo "export LD_LIBRARY_PATH=$(printf '%q' "${LD_LIBRARY_PATH:-}")"
} >"$CTL/env.sh"
"$PY" - "$CTL" <<'PY'
import json
import sys
import time
from pathlib import Path

ctl = Path(sys.argv[1])
info = json.loads((ctl / "check.json").read_text())
info["at"] = int(time.time())
tmp = ctl / "setup.ok.tmp"
tmp.write_text(json.dumps(info))
tmp.replace(ctl / "setup.ok")
PY
echo "setup complete: $(cat "$CTL/setup.ok")"
