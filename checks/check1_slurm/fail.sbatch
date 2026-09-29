#!/bin/bash
#SBATCH --job-name=chk1-fail
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
# Check 1-D (SLURM), 2026-09-28: negative control. Criteria fixed before submitting; evaluated by
# checks/check1_slurm/check.py.
# B=256 on data/test_small (train.bin 4,025,240 bytes = 1,965 sequences of 1024 tokens) runs out of data
# at step 8 of 20; train.py refuses to repeat data and raises inside the training loop.
# Criteria: sacct JobName chk1-fail, State FAILED, ExitCode not 0:0; exactly one ledger record with this
#           job id, status failed, failure_reason containing "exhausted"; and the 1-A criteria, applied to
#           this job, report FAIL (i.e. the checker is able to fail a job).
# Same fixed settings as checks/check1_slurm/single.sbatch except --data-dir and --max-steps.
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
  --data-dir "$PROJECT/data/test_small" \
  --max-steps 20 --measure-skip 20 --est-gpu-hours 0.1 --cap-gpu-hours 0.3 \
  --run-id "chk1_fail_${SLURM_JOB_ID}"
