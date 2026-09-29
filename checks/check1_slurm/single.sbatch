#!/bin/bash
#SBATCH --job-name=chk1-single
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Check 1 (SLURM), 2026-09-28. Criteria fixed before submitting; evaluated by checks/check1_slurm/check.py.
# 1-A: one production-style run (bf16 + compile, train.bin in memory, micro-batch 32) in one Slurm job on
#      one H100. Criteria: sacct JobName chk1-single, State COMPLETED, ExitCode 0:0, partition GPU-shared,
#      time limit 00:30:00; exactly one ledger record with this job id: status complete, steps_done 300,
#      gpu_model contains H100, protocol_revision = the expected commit and not dirty.
# 1-E: the same file submitted with  --time=08:00:00 --job-name=chk1-longtime  (a time limit long enough
#      for the longest 8x run with evaluation). Same criteria, with time limit 08:00:00. The run itself is
#      as short as 1-A (SU are charged for the time used, not the time requested).
# Fixed for every check-1 run: adamw, lr 1e-3, warmup 20, B=256, micro-batch 32, seed 5 (test role),
# W&B off (W&B is check 2), ledger and checkpoints under $PROJECT/checks/check1_slurm (not the main ledger).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)"; exit 1; }
OUT=$PROJECT/checks/check1_slurm
RUN_ID="${SLURM_JOB_NAME//-/_}_${SLURM_JOB_ID}"
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), commit $(git rev-parse HEAD 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PROJECT/envs/soap/bin/python scripts/train.py \
  --optimizer adamw --lr 1e-3 --warmup-steps 20 --global-batch 256 --micro-batch 32 \
  --role test --seed 5 --seed-role test --horizon-ot 0 --no-wandb \
  --ledger "$OUT/runs.jsonl" --ckpt-dir "$OUT/ckpt" \
  --max-steps 300 --measure-skip 20 --est-gpu-hours 0.15 --cap-gpu-hours 0.4 \
  --run-id "$RUN_ID"
