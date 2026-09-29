#!/bin/bash
#SBATCH --job-name=chk2-cap-seg1
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
# Check 2-C (W&B), 2026-09-29, part 1 of 2. Criteria fixed before submitting; evaluated by
# checks/check2_wandb/check.py.
# The run of check 1-C2 part 1 (checks/check1_slurm/cap_seg1.sbatch) with W&B on: train.py stops itself after
# 10 min (--cap-gpu-hours 0.1667) under a 15-min time limit, saves a checkpoint at the stop step and writes
# its ledger record (status stopped_cap).
# Criteria: as 1-C2 part 1 (sacct COMPLETED, ExitCode 0:0, elapsed < 15 min; one ledger record, status
#           stopped_cap, steps_done < 8000, expected commit; checkpoint at the stop step is the last one), the
#           W&B criteria common to all check-2 runs, and W&B state finished; W&B summary status stopped_cap;
#           train/loss at step 1 and every 10th step up to the stop step.
# Submit together with part 2 (Terminal 1, in ~/soap-cbs):
#   K3=$(sbatch --parsable checks/check2_wandb/cap_seg1.sbatch)
#   K4=$(sbatch --parsable --dependency=afterany:$K3 --export=ALL,SEG1_JOB=$K3 checks/check2_wandb/cap_seg2.sbatch)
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
  --max-steps 8000 --measure-skip 20 --save-every 500 --est-gpu-hours 0.6 --cap-gpu-hours 0.1667 \
  --run-id "chk2_cap_seg1_${SLURM_JOB_ID}"
