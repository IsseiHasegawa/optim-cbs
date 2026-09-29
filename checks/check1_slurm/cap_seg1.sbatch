#!/bin/bash
#SBATCH --job-name=chk1-cap-seg1
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
# Check 1-C2 (SLURM), 2026-09-29, part 1 of 2. Criteria fixed before submitting; evaluated by
# checks/check1_slurm/check.py.
# Why: in 1-C (job 47259563) the Slurm time limit stopped the run with no chance to write its ledger record
# (diagnostic job 47260249: the child process got no usable SIGTERM). Decision (plan A): train.py must stop
# itself before the Slurm limit. train.py already does this with --cap-gpu-hours: when the time since the
# process started exceeds the cap, it saves a checkpoint at that step, writes the ledger (status stopped_cap)
# and exits normally.
# The only change from timeout_seg1.sbatch: --cap-gpu-hours 0.1667 (10 min) instead of 1.0, under the same
# 15-min time limit (5 min of margin). Everything else is the same (8000 steps, a checkpoint every 500 steps).
# Criteria: sacct JobName chk1-cap-seg1, State COMPLETED, ExitCode 0:0, time limit 00:15:00, elapsed < 15 min;
#           exactly one ledger record with this job id: status stopped_cap, steps_done < 8000, expected commit;
#           a checkpoint at the stop step (step_<steps_done>.pt) that is the last checkpoint (no steps lost).
# Submit together with part 2 (Terminal 1, in ~/soap-cbs):
#   J7=$(sbatch --parsable checks/check1_slurm/cap_seg1.sbatch)
#   J8=$(sbatch --parsable --dependency=afterany:$J7 --export=ALL,SEG1_JOB=$J7 checks/check1_slurm/cap_seg2.sbatch)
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
  --max-steps 8000 --measure-skip 20 --save-every 500 --est-gpu-hours 0.6 --cap-gpu-hours 0.1667 \
  --run-id "chk1_cap_seg1_${SLURM_JOB_ID}"
