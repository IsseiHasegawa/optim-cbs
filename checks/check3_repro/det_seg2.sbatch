#!/bin/bash
#SBATCH --job-name=chk3-det-seg2
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:30:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x-%A_%a.out
# Check 3-D (resume, deterministic setting), 2026-09-29, part 2 of 2. Criteria fixed before submitting; evaluated by
# checks/check3_repro/check.py.
# A new job continues the run of det_seg1.sbatch (same task: 0 adamw, 1 soap) from its final.pt (step 55) to step 100.
# Criteria: both tasks sacct COMPLETED, ExitCode 0:0, time limit 00:30:00, started after part 1 ended; one ledger
#   record each, status complete, steps_done 100, parent_checkpoint = part 1's final.pt, only the remaining steps
#   run in this job (measured_steps + 20 = 100 - 55), expected commit; the checkpoint was saved with fp32,
#   deterministic, no compile; its final weights and optimizer state are identical to 3-B run a of the same
#   optimizer (max abs difference 0.0, same structure), with the same step, data cursor and tokens_seen.
# Submit with part 1 (see checks/check3_repro/det_seg1.sbatch).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)"; exit 1; }
: "${SEG1_JOB:?submit with --export=ALL,SEG1_JOB=<array job id of part 1>}"
OPTS=(adamw soap)
LRS=(1e-3 3e-3)
OPT=${OPTS[$SLURM_ARRAY_TASK_ID]}
LR=${LRS[$SLURM_ARRAY_TASK_ID]}
OUT=$PROJECT/checks/check3_repro
CKPT=$OUT/ckpt/chk3_detseg1_${OPT}_${SEG1_JOB}/final.pt
[ -f "$CKPT" ] || { echo "no checkpoint $CKPT; nothing to resume"; exit 1; }
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
export CUBLAS_WORKSPACE_CONFIG=:4096:8  # needed for deterministic cuBLAS (train.py also sets it)
echo "job $SLURM_JOB_ID (array $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID: $OPT) on $(hostname), commit $(git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "resuming from $CKPT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PROJECT/envs/soap/bin/python scripts/train.py \
  --optimizer "$OPT" --lr "$LR" --warmup-steps 20 --global-batch 256 --micro-batch 32 \
  --role test --seed 5 --seed-role test --horizon-ot 0 --wandb-group check3-repro \
  --ledger "$OUT/runs.jsonl" --ckpt-dir "$OUT/ckpt" \
  --precision fp32 --deterministic --no-compile \
  --max-steps 100 --measure-skip 20 --save-final --est-gpu-hours 0.15 --cap-gpu-hours 0.3333 \
  --resume "$CKPT" \
  --run-id "chk3_detseg2_${OPT}_${SLURM_ARRAY_JOB_ID}"
