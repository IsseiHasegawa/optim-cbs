#!/bin/bash
#SBATCH --job-name=chk3-det
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:40:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x-%A_%a.out
# Check 3-B (re-run, deterministic setting), 2026-09-29. Criteria fixed before submitting; evaluated by
# checks/check3_repro/check.py.
# Question: with the deterministic setting, does the same run give exactly the same result when it is run twice in
# separate jobs? Tasks: 0 adamw a, 1 adamw b, 2 soap a, 3 soap b (a and b are the same run).
# Deterministic setting (as protocol sec. 6.1 on 2026-09-25, job 47052690): fp32, --deterministic, no compile.
# Here with the real data, B=256 and 100 steps. The speed of this setting at B=256 has not been measured.
# Criteria per optimizer: both tasks sacct COMPLETED, ExitCode 0:0, time limit 00:40:00; one ledger record each,
#   status complete, steps_done 100, H100, expected commit; the checkpoints were saved with fp32, deterministic,
#   no compile; a and b have identical final weights and optimizer state (max abs difference 0.0, same structure)
#   and the same step, data cursor and tokens_seen.
# Recorded, not criteria: step time and tokens/s of this setting, RNG state, W&B train/loss of a vs b.
# Fixed for every check-3 run: adamw lr 1e-3 / soap lr 3e-3 (as in the 9/25 correctness and throughput jobs; other
# optimizer settings are train.py defaults), warmup 20, B=256, micro-batch 32, seed 5 (test role), data in memory,
# H100, W&B on (group check3-repro, files in $PROJECT/wandb), ledger and checkpoints under $PROJECT/checks/check3_repro.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)"; exit 1; }
OPTS=(adamw adamw soap soap)
REPS=(a b a b)
LRS=(1e-3 1e-3 3e-3 3e-3)
OPT=${OPTS[$SLURM_ARRAY_TASK_ID]}
REP=${REPS[$SLURM_ARRAY_TASK_ID]}
LR=${LRS[$SLURM_ARRAY_TASK_ID]}
OUT=$PROJECT/checks/check3_repro
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
export CUBLAS_WORKSPACE_CONFIG=:4096:8  # needed for deterministic cuBLAS (train.py also sets it)
echo "job $SLURM_JOB_ID (array $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID: $OPT $REP) on $(hostname), commit $(git rev-parse HEAD 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PROJECT/envs/soap/bin/python scripts/train.py \
  --optimizer "$OPT" --lr "$LR" --warmup-steps 20 --global-batch 256 --micro-batch 32 \
  --role test --seed 5 --seed-role test --horizon-ot 0 --wandb-group check3-repro \
  --ledger "$OUT/runs.jsonl" --ckpt-dir "$OUT/ckpt" \
  --precision fp32 --deterministic --no-compile \
  --max-steps 100 --measure-skip 20 --save-final --est-gpu-hours 0.25 --cap-gpu-hours 0.5 \
  --run-id "chk3_det_${OPT}_${REP}_${SLURM_ARRAY_JOB_ID}"
