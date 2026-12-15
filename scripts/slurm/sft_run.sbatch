#!/bin/bash
# One SFT configuration on ONE GPU: train -> diagnose -> generate -> evaluate (scripts/cloud/run_pipeline.sh).
#
#   mkdir -p slurm_logs
#   sbatch scripts/slurm/sft_run.sbatch                                          # final recipe
#   CONFIG=configs/sft_baseline_lora.yaml sbatch scripts/slurm/sft_run.sbatch
#   CONFIG=configs/sft_warmup_full.yaml OVERRIDES="stages.1.lr=2.0e-4 output_dir=outputs/sft/x" \
#     sbatch --time=16:00:00 scripts/slurm/sft_run.sbatch
#
# ADAPT THE #SBATCH LINES TO YOUR SITE: account/partition names are PLACEHOLDERS, and the GPU type
# string of --gres differs per cluster (`sinfo -o "%P %G"` lists them: gpu:a100:1, gpu:a100-80g:1, ...).
# Estimates (not measurements) are in docs/CLOUD_RUNBOOK.md. A time-out is resumable: submit again and
# training continues at the next epoch from ckpt_<stage>/ (train.checkpoint_every_epoch), every other
# finished step is skipped. With SELECT_CHECKPOINT=epochs in the job's environment
# (`sbatch --export=ALL,SELECT_CHECKPOINT=epochs ...`) every epoch of the last stage is kept and
# validated and the reported checkpoint is selected on validation (run_pipeline.sh header).
#SBATCH --job-name=genrec-sft
#SBATCH --account=<project_id>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x_%j.out
set -euo pipefail
# shellcheck disable=SC1091
source "${GENREC_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/common.sh"

CONFIG="${CONFIG:-configs/sft_warmup_full.yaml}"
OVERRIDES="${OVERRIDES:-}"            # space-separated key=value pairs (no spaces inside a value)
export NUM_GPUS=1 EVAL_SPLITS="${EVAL_SPLITS:-val test}"
# shellcheck disable=SC2086
bash scripts/cloud/run_pipeline.sh "$CONFIG" $OVERRIDES
