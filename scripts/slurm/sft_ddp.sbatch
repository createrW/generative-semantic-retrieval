#!/bin/bash
# One SFT configuration on N GPUs of ONE node (data parallel via accelerate); generation afterwards is
# sharded over the same GPUs. The effective batch stays 256: per-GPU batch x N x accumulation = 256.
#
#   mkdir -p slurm_logs
#   sbatch scripts/slurm/sft_ddp.sbatch                                          # 2 GPUs, the default
#   NGPU=2 PER_DEVICE_BATCH=16 sbatch --gres=gpu:a100:2 scripts/slurm/sft_ddp.sbatch   # 40 GB cards
#
# HOW MANY GPUs: as many as ONE node has. run_pipeline.sh launches `accelerate launch` on a single
# node; it cannot span nodes. On USC CARC Discovery there is no 8-GPU node (at most 2 GPUs per node
# for p100/v100/a40/a100, 3 for l40s), so the default is 2 and a request for 8 GPUs on one node is
# rejected by the scheduler. Data-parallel training of one configuration over several nodes is not
# supported here; the experiment matrix runs one configuration per GPU instead (sft_sweep.sbatch).
# --gres below must match NGPU (pass it on the command line when you change NGPU).
# Every GPU holds a full replica (about 25 GB of weights+grads+Adam state, see the runbook), so
# 40 GB cards need PER_DEVICE_BATCH=16 (or model.gradient_checkpointing=true).
# ADAPT the #SBATCH lines (account/partition are PLACEHOLDERS; the gres GPU string is site specific).
#SBATCH --job-name=genrec-ddp
#SBATCH --account=<project_id>
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x_%j.out
set -euo pipefail
# shellcheck disable=SC1091
source "${GENREC_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh"

NGPU="${NGPU:-2}"
PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-32}"
EFFECTIVE_BATCH="${EFFECTIVE_BATCH:-256}"
CONFIG="${CONFIG:-configs/sft_warmup_full.yaml}"
OVERRIDES="${OVERRIDES:-}"
DEN=$((NGPU * PER_DEVICE_BATCH))
if [ $((EFFECTIVE_BATCH % DEN)) -ne 0 ]; then
  echo "EFFECTIVE_BATCH=$EFFECTIVE_BATCH is not divisible by NGPU*PER_DEVICE_BATCH=$DEN" >&2
  exit 2
fi
ACCUM=$((EFFECTIVE_BATCH / DEN))
export NUM_GPUS="$NGPU" LAUNCHER=accelerate EVAL_SPLITS="${EVAL_SPLITS:-val test}"
echo "DDP: $NGPU GPUs x per-device batch $PER_DEVICE_BATCH x accumulation $ACCUM = $EFFECTIVE_BATCH"
# shellcheck disable=SC2086
bash scripts/cloud/run_pipeline.sh "$CONFIG" \
  "train.per_device_batch_size=$PER_DEVICE_BATCH" "train.grad_accum_steps=$ACCUM" $OVERRIDES
