#!/bin/bash
#SBATCH --job-name=chk2-cap-seg2
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x-%j.out
# Check 2-C (W&B), 2026-09-29, part 2 of 2. Criteria fixed before submitting; evaluated by
# checks/check2_wandb/check.py.
# The run of check 1-C2 part 2 (checks/check1_slurm/cap_seg2.sbatch) with W&B on: a new job continues the run
# of cap_seg1.sbatch from its last checkpoint to 8000 steps. It is a new W&B run (its own name).
# Criteria: as 1-C2 part 2 (sacct COMPLETED, ExitCode 0:0, started after part 1 ended; one ledger record,
#           status complete, steps_done 8000, parent_checkpoint = part 1's last checkpoint, only the remaining
#           steps run), the W&B criteria common to all check-2 runs, and W&B state finished; W&B summary status
#           complete; W&B config resume = part 1's last checkpoint (its path contains part 1's run name);
#           train/loss at every 10th step after the resume step up to 8000; part 2's first logged step is after
#           part 1's last logged step; parts 1 and 2 together have train/loss at step 1 and every 10th step
#           from 10 to 8000, each exactly once.
# Submit with part 1 (see checks/check2_wandb/cap_seg1.sbatch).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)"; exit 1; }
: "${SEG1_JOB:?submit with --export=ALL,SEG1_JOB=<job id of part 1>}"
OUT=$PROJECT/checks/check2_wandb
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
SEG1_DIR=$OUT/ckpt/chk2_cap_seg1_${SEG1_JOB}
LAST=$(ls -1 "$SEG1_DIR"/step_*.pt 2>/dev/null | sort | tail -n 1 || true)
if [ -z "$LAST" ]; then
  echo "no checkpoint in $SEG1_DIR; nothing to resume"
  exit 1
fi
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), commit $(git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "resuming from $LAST"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PROJECT/envs/soap/bin/python scripts/train.py \
  --optimizer adamw --lr 1e-3 --warmup-steps 20 --global-batch 256 --micro-batch 32 \
  --role test --seed 5 --seed-role test --horizon-ot 0 --wandb-group check2-wandb \
  --ledger "$OUT/runs.jsonl" --ckpt-dir "$OUT/ckpt" \
  --max-steps 8000 --measure-skip 20 --save-every 500 --est-gpu-hours 0.6 --cap-gpu-hours 0.75 \
  --save-final --resume "$LAST" \
  --run-id "chk2_cap_seg2_${SLURM_JOB_ID}"
