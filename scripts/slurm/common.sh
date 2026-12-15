# Sourced by the .sbatch files: environment, offline model cache, working directory.
# Variables (all optional): GENREC_DIR (default: the directory sbatch was called from),
# GENREC_ENV (default $HOME/envs/genrec), GENREC_MODULES (PLACEHOLDER: modules to load),
# HF_HOME, HF_HUB_OFFLINE (default 1: compute nodes use the cache filled by setup_env.sh).
set -euo pipefail
GENREC_DIR="${GENREC_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
GENREC_ENV="${GENREC_ENV:-$HOME/envs/genrec}"
if [ -n "${GENREC_MODULES:-}" ]; then
  module purge
  # shellcheck disable=SC2086
  module load $GENREC_MODULES
fi
# shellcheck disable=SC1091
source "$GENREC_ENV/bin/activate"
export PYTHON=python
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
cd "$GENREC_DIR"
echo "host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-unset} dir=$PWD job=${SLURM_JOB_ID:-none} task=${SLURM_ARRAY_TASK_ID:-none}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
