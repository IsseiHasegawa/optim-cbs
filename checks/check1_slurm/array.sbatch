#!/bin/bash
#SBATCH --job-name=chk1-array
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:30:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x-%A_%a.out
# Check 1-B (SLURM), 2026-09-28. Criteria fixed before submitting; evaluated by checks/check1_slurm/check.py.
# The real runs will be many jobs at once that all append to one ledger. Here: 4 array tasks, each the
# 1-A run on its own H100.
# Criteria: 4 tasks; each task passes the 1-A criteria (JobName chk1-array, time limit 00:30:00);
#           4 different run ids; afterwards every line of the check ledger is valid JSON.
# Recorded, not a criterion: how many tasks ran at the same time (depends on the queue), nodes, waits.
# Same fixed settings as checks/check1_slurm/single.sbatch.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)"; exit 1; }
OUT=$PROJECT/checks/check1_slurm
RUN_ID="chk1_array_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "job $SLURM_JOB_ID (array $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID) on $(hostname), commit $(git rev-parse HEAD 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PROJECT/envs/soap/bin/python scripts/train.py \
  --optimizer adamw --lr 1e-3 --warmup-steps 20 --global-batch 256 --micro-batch 32 \
  --role test --seed 5 --seed-role test --horizon-ot 0 --no-wandb \
  --ledger "$OUT/runs.jsonl" --ckpt-dir "$OUT/ckpt" \
  --max-steps 300 --measure-skip 20 --est-gpu-hours 0.15 --cap-gpu-hours 0.4 \
  --run-id "$RUN_ID"
