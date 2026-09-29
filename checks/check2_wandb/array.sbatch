#!/bin/bash
#SBATCH --job-name=chk2-array
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:30:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x-%A_%a.out
# Check 2-B (W&B), 2026-09-29. Criteria fixed before submitting; evaluated by checks/check2_wandb/check.py.
# The run of check 1-B (checks/check1_slurm/array.sbatch) with W&B on: 4 array tasks, each the 2-A run.
# Criteria: 4 tasks; each task passes the 2-A criteria (JobName chk2-array, time limit 00:30:00); 4 different
#           W&B runs, each pointing to its own task (config.ledger.slurm_job_id); every line of the check-2
#           ledger is valid JSON.
# Same fixed settings as checks/check2_wandb/single.sbatch.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)"; exit 1; }
OUT=$PROJECT/checks/check2_wandb
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
echo "job $SLURM_JOB_ID (array $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID) on $(hostname), commit $(git rev-parse HEAD 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PROJECT/envs/soap/bin/python scripts/train.py \
  --optimizer adamw --lr 1e-3 --warmup-steps 20 --global-batch 256 --micro-batch 32 \
  --role test --seed 5 --seed-role test --horizon-ot 0 --wandb-group check2-wandb \
  --ledger "$OUT/runs.jsonl" --ckpt-dir "$OUT/ckpt" \
  --max-steps 300 --measure-skip 20 --est-gpu-hours 0.15 --cap-gpu-hours 0.4 \
  --run-id "chk2_array_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
