#!/bin/bash
#SBATCH --job-name=chk3-det-seg1
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:30:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x-%A_%a.out
# Check 3-D (resume, deterministic setting), 2026-09-29, part 1 of 2. Criteria fixed before submitting; evaluated by
# checks/check3_repro/check.py.
# Question: does a run that is stopped and continued in a new job end exactly like the run that was not stopped
# (3-B run a)? Tasks: 0 adamw, 1 soap. Part 1 runs the 3-B run to step 55 and saves a checkpoint (final.pt).
# Step 55 is not a multiple of the SOAP basis refresh interval (10 steps), so the checkpoint is taken between two
# refreshes: the resumed run must restore both the current basis and the statistics collected since the last one.
# Criteria: both tasks sacct COMPLETED, ExitCode 0:0, time limit 00:30:00; one ledger record each, status complete,
#           steps_done 55, expected commit; final.pt exists.
# Submit together with part 2 (Terminal 1, in ~/soap-cbs):
#   L4=$(sbatch --parsable checks/check3_repro/det_seg1.sbatch)
#   L5=$(sbatch --parsable --dependency=afterany:$L4 --export=ALL,SEG1_JOB=$L4 checks/check3_repro/det_seg2.sbatch)
# Same settings as checks/check3_repro/det_repeat.sbatch except --max-steps 55, the run id, and the GPU-hour
# estimate and cap (bookkeeping; the cap only stops a run that runs over time).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)"; exit 1; }
OPTS=(adamw soap)
LRS=(1e-3 3e-3)
OPT=${OPTS[$SLURM_ARRAY_TASK_ID]}
LR=${LRS[$SLURM_ARRAY_TASK_ID]}
OUT=$PROJECT/checks/check3_repro
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
export CUBLAS_WORKSPACE_CONFIG=:4096:8  # needed for deterministic cuBLAS (train.py also sets it)
echo "job $SLURM_JOB_ID (array $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID: $OPT) on $(hostname), commit $(git rev-parse HEAD 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PROJECT/envs/soap/bin/python scripts/train.py \
  --optimizer "$OPT" --lr "$LR" --warmup-steps 20 --global-batch 256 --micro-batch 32 \
  --role test --seed 5 --seed-role test --horizon-ot 0 --wandb-group check3-repro \
  --ledger "$OUT/runs.jsonl" --ckpt-dir "$OUT/ckpt" \
  --precision fp32 --deterministic --no-compile \
  --max-steps 55 --measure-skip 20 --save-final --est-gpu-hours 0.15 --cap-gpu-hours 0.3333 \
  --run-id "chk3_detseg1_${OPT}_${SLURM_ARRAY_JOB_ID}"
