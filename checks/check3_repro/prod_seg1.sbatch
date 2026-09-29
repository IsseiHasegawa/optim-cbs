#!/bin/bash
#SBATCH --job-name=chk3-prod-seg1
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Check 3-E (resume, production setting), 2026-09-29, part 1 of 2. Criteria fixed before submitting; evaluated by
# checks/check3_repro/check.py.
# Question: does a run that is stopped and continued in a new job end within the spread of the 4 runs of 3-C that
# were not stopped? Part 1 runs the 3-C run to step 1280 (half) and saves a checkpoint (final.pt).
# Criteria: sacct COMPLETED, ExitCode 0:0, time limit 00:30:00; one ledger record, status complete, steps_done 1280,
#           expected commit; final.pt exists.
# Submit together with part 2 (Terminal 1, in ~/soap-cbs):
#   L6=$(sbatch --parsable checks/check3_repro/prod_seg1.sbatch)
#   L7=$(sbatch --parsable --dependency=afterany:$L6 --export=ALL,SEG1_JOB=$L6 checks/check3_repro/prod_seg2.sbatch)
# Same settings as checks/check3_repro/prod_repeat.sbatch except --max-steps 1280, --save-final, the run id, and
# the GPU-hour estimate and cap (bookkeeping; the cap only stops a run that runs over time).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)"; exit 1; }
OUT=$PROJECT/checks/check3_repro
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), commit $(git rev-parse HEAD 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PROJECT/envs/soap/bin/python scripts/train.py \
  --optimizer adamw --lr 1e-3 --warmup-steps 20 --global-batch 256 --micro-batch 32 \
  --role test --seed 5 --seed-role test --horizon-ot 0 --wandb-group check3-repro \
  --ledger "$OUT/runs.jsonl" --ckpt-dir "$OUT/ckpt" \
  --max-steps 1280 --eval-every 256 --measure-skip 20 --save-final --est-gpu-hours 0.2 --cap-gpu-hours 0.3333 \
  --run-id "chk3_prodseg1_${SLURM_JOB_ID}"
