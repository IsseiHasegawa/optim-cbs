#!/bin/bash
#SBATCH --job-name=chk1-timeout-seg1
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
# Check 1-C (SLURM), 2026-09-28, part 1 of 2. Criteria fixed before submitting; evaluated by
# checks/check1_slurm/check.py.
# A run stopped by the Slurm time limit. 8000 steps take ~32 min at the measured ~0.24 s/step
# (H100, adamw, B=256; 9/25 throughput), so the 15-min limit stops the run even if it is twice as fast.
# A checkpoint is saved every 500 steps (~2 min). --cap-gpu-hours 1.0 is above the time limit on purpose.
# Criteria: sacct JobName chk1-timeout-seg1, State TIMEOUT, time limit 00:15:00; exactly one ledger record
#           with this job id, status failed, failure_reason containing SIGTERM, steps_done < 8000;
#           at least one step_*.pt checkpoint.
# Submit together with part 2 (Terminal 1, in ~/soap-cbs):
#   J3=$(sbatch --parsable checks/check1_slurm/timeout_seg1.sbatch)
#   J4=$(sbatch --parsable --dependency=afterany:$J3 --export=ALL,SEG1_JOB=$J3 checks/check1_slurm/timeout_seg2.sbatch)
# Same fixed settings as checks/check1_slurm/single.sbatch.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)"; exit 1; }
OUT=$PROJECT/checks/check1_slurm
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), commit $(git rev-parse HEAD 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PROJECT/envs/soap/bin/python scripts/train.py \
  --optimizer adamw --lr 1e-3 --warmup-steps 20 --global-batch 256 --micro-batch 32 \
  --role test --seed 5 --seed-role test --horizon-ot 0 --no-wandb \
  --ledger "$OUT/runs.jsonl" --ckpt-dir "$OUT/ckpt" \
  --max-steps 8000 --measure-skip 20 --save-every 500 --est-gpu-hours 0.6 --cap-gpu-hours 1.0 \
  --run-id "chk1_timeout_seg1_${SLURM_JOB_ID}"
