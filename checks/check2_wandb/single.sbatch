#!/bin/bash
#SBATCH --job-name=chk2-single
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Check 2-A (W&B), 2026-09-29. Criteria fixed before submitting; evaluated by checks/check2_wandb/check.py.
# The run of check 1-A (checks/check1_slurm/single.sbatch) with W&B on.
# Criteria: as 1-A (sacct COMPLETED, ExitCode 0:0, time limit 00:30:00; one ledger record, status complete,
#           steps_done 300, H100, expected commit), the W&B criteria common to all check-2 runs (check.py), and
#           W&B state finished; W&B summary status complete; train/loss at steps 1, 10, 20, ..., 300 (31 points);
#           train/loss at step 1 and step 300 = the ledger's first_train_loss and final_train_loss
#           (relative difference <= 1e-9).
# Fixed for every check-2 run: the check-1 settings (adamw, lr 1e-3, warmup 20, B=256, micro-batch 32, seed 5,
# test role, bf16 + compile, train.bin in memory). The one change from check 1: W&B on (group check2-wandb,
# job_type test, working files in $PROJECT/wandb). Ledger and checkpoints under $PROJECT/checks/check2_wandb.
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
  --max-steps 300 --measure-skip 20 --est-gpu-hours 0.15 --cap-gpu-hours 0.4 \
  --run-id "chk2_single_${SLURM_JOB_ID}"
