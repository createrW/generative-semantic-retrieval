# Sourced by the CARC job scripts: project directory, Python environment, caches, thread counts.
#
# Nothing here depends on the state of the submitting shell: the environment built by
# scripts/carc/env.sbatch is used through its absolute path (no `module`, no `conda activate`),
# and modules inherited from the submitting shell are dropped so that their Python cannot shadow it.
#
# Variables (all optional): GENREC_DIR (default: the directory sbatch was called from),
# GENREC_ENV (default $HOME/carc_work/envs/genrec-py311), HF_HOME (default: huggingface/ next to the
# project directory), HF_HUB_OFFLINE (default 1: the base model is in the cache), GENREC_TMPDIR
# (default: tmp/ next to the project directory).
set -euo pipefail
GENREC_DIR="${GENREC_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
GENREC_ENV="${GENREC_ENV:-$HOME/carc_work/envs/genrec-py311}"
if [ ! -x "$GENREC_ENV/bin/python" ] || [ ! -f "$GENREC_ENV/genrec_env.ok" ]; then
  echo "no verified environment at $GENREC_ENV: run scripts/carc/env.sbatch first" >&2
  exit 1
fi
set +eu
type module >/dev/null 2>&1 || { [ -f /etc/profile.d/modules.sh ] && . /etc/profile.d/modules.sh; }
type module >/dev/null 2>&1 && module purge
set -eu
unset PYTHONPATH PYTHONHOME
export PATH="$GENREC_ENV/bin:$PATH"
export PYTHON="$GENREC_ENV/bin/python"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
# A job runs the code of ITS project directory. The environment holds an editable install that points
# at the directory it was built from; a second copy of the project (a new version under test next to
# the one queued jobs use) would silently import that other copy. PYTHONPATH wins over the install,
# and the check below stops the job if the package still comes from somewhere else.
export PYTHONPATH="$GENREC_DIR/src"
export HF_HOME="${HF_HOME:-$(dirname "$GENREC_DIR")/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
# The node's /tmp is RAM that counts against the job's memory: temporary files go to disk.
export TMPDIR="${GENREC_TMPDIR:-$(dirname "$GENREC_DIR")/tmp}"
mkdir -p "$TMPDIR"
THREADS="${SLURM_CPUS_PER_TASK:-4}"
[ "$THREADS" -gt 4 ] && THREADS=4   # the data-loader workers need the other cores
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" NUMEXPR_NUM_THREADS="$THREADS"
cd "$GENREC_DIR"
PKG_DIR="$("$PYTHON" -c 'import os, genrec; print(os.path.realpath(os.path.dirname(genrec.__file__)))')"
if [ "$PKG_DIR" != "$(realpath "$GENREC_DIR")/src/genrec" ]; then
  echo "the genrec package resolves to $PKG_DIR, not to $GENREC_DIR/src/genrec: this job would not run the code of its project directory" >&2
  exit 1
fi
echo "host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-unset} dir=$PWD job=${SLURM_JOB_ID:-none} task=${SLURM_ARRAY_TASK_ID:-none} env=$GENREC_ENV"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "environment: $(cat "$GENREC_ENV/genrec_env.ok")"
