#!/bin/bash
#SBATCH --job-name=chk2-fail
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
# Check 2-D (W&B), 2026-09-29: negative control. Criteria fixed before submitting; evaluated by
# checks/check2_wandb/check.py.
# The run of check 1-D (checks/check1_slurm/fail.sbatch) with W&B on: B=256 on data/test_small runs out of
# data at step 8 of 20 and train.py raises inside the training loop.
# Criteria: as 1-D (sacct FAILED, ExitCode not 0:0; one ledger record, status failed, failure_reason
#           containing "exhausted"), the W&B criteria common to all check-2 runs, and W&B state failed;
#           W&B summary status failed; train/loss at step 1 and every 10th step up to the ledger's steps_done.
# Same fixed settings as checks/check2_wandb/single.sbatch except --data-dir and --max-steps.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)"; exit 1; }
OUT=$PROJECT/checks/check2_wandb
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), commit $(git rev-parse HEAD 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PROJECT/envs/soap/bin/python scripts/train.py \
  --optimizer adamw --lr 1e-3 --warmup-steps 20 --global-batch 256 --micro-batch 32 \
  --role test --seed 5 --seed-role test --horizon-ot 0 --wandb-group check2-wandb \
  --ledger "$OUT/runs.jsonl" --ckpt-dir "$OUT/ckpt" \
  --data-dir "$PROJECT/data/test_small" \
  --max-steps 20 --measure-skip 20 --est-gpu-hours 0.1 --cap-gpu-hours 0.3 \
  --run-id "chk2_fail_${SLURM_JOB_ID}"
