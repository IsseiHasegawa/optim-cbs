#!/bin/bash
#SBATCH --job-name=chk3-prod
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:40:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x-%A_%a.out
# Check 3-C (re-run, production setting), 2026-09-29. Criteria fixed before submitting; evaluated by
# checks/check3_repro/check.py.
# Question: with the setting of the real runs (bf16 + compile), how much do 4 runs of the same run differ?
# This is a measurement: there is no pass/fail on the size of the spread.
# Length: 2560 steps = 671,088,640 tokens = 1.003 x 20P (P = 33,460,992), i.e. the 1x horizon at B=256, rounded up
# so that the val loss (every 256 steps, 256 dev sequences) is computed 10 times and 3-E can stop at exactly half.
# Criteria (validity of the measurement): 4 tasks; each sacct COMPLETED, ExitCode 0:0, time limit 00:40:00; one ledger
#   record each, status complete, steps_done 2560, H100, expected commit; the 4 ledger records have the same
#   settings; W&B config precision bf16 and compile true; final val loss recorded for all 4.
# Recorded (the result): final val loss (step 2560) of the 4 runs, mean, SD, max - min; val loss at every 256 steps
#   and train loss at every 10 steps across the 4 runs; tokens/s. The 4 final val losses define the range used by 3-E.
# Same fixed settings as checks/check3_repro/det_repeat.sbatch (adamw), in the production setting.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)"; exit 1; }
OUT=$PROJECT/checks/check3_repro
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
echo "job $SLURM_JOB_ID (array $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID) on $(hostname), commit $(git rev-parse HEAD 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PROJECT/envs/soap/bin/python scripts/train.py \
  --optimizer adamw --lr 1e-3 --warmup-steps 20 --global-batch 256 --micro-batch 32 \
  --role test --seed 5 --seed-role test --horizon-ot 0 --wandb-group check3-repro \
  --ledger "$OUT/runs.jsonl" --ckpt-dir "$OUT/ckpt" \
  --max-steps 2560 --eval-every 256 --measure-skip 20 --est-gpu-hours 0.3 --cap-gpu-hours 0.5 \
  --run-id "chk3_prod_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
