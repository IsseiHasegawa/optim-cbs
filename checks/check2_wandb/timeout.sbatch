#!/bin/bash
#SBATCH --job-name=chk2-timeout
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
# Check 2-E (W&B), 2026-09-29. Criteria fixed before submitting; evaluated by checks/check2_wandb/check.py.
# The run of check 1-C part 1 (checks/check1_slurm/timeout_seg1.sbatch) with W&B on: the Slurm time limit stops
# the run (8000 steps need ~32 min; limit 15 min; --cap-gpu-hours 1.0 is above the limit on purpose).
# Question: what does W&B show for a run that Slurm kills? From check 1-C (diagnostics 47260249, 47264184):
# at the limit bash ends on SIGTERM and train.py is killed at once, so train.py writes no ledger record and
# does not call run.finish(). Expected in W&B: the run stays "running" until W&B marks it "crashed" (how long
# W&B waits is not known), and its history stops midway.
# Criteria: sacct JobName chk2-timeout, State TIMEOUT, time limit 00:15:00; the W&B criteria common to all
#           check-2 runs that do not need a ledger record; W&B state crashed (while it is still "running" the
#           checker reports WAIT); W&B summary has no status (train.py's final block did not run);
#           train/loss at step 1 and every 10th step up to its last logged step, and that step < 8000.
# Recorded, not criteria: the number of ledger records for this job (0 expected), the last checkpoint step.
# Same fixed settings as checks/check2_wandb/single.sbatch.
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
  --max-steps 8000 --measure-skip 20 --save-every 500 --est-gpu-hours 0.6 --cap-gpu-hours 1.0 \
  --run-id "chk2_timeout_${SLURM_JOB_ID}"
