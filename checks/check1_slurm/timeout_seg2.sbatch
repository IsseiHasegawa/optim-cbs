#!/bin/bash
#SBATCH --job-name=chk1-timeout-seg2
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x-%j.out
# Check 1-C (SLURM), 2026-09-28, part 2 of 2. Criteria fixed before submitting; evaluated by
# checks/check1_slurm/check.py.
# Starts after part 1 has ended (--dependency=afterany), takes part 1's last checkpoint and continues the
# same run to 8000 steps in a new job. The run arguments are those of part 1 except --run-id, --resume,
# --save-final and --cap-gpu-hours (0.75, below this job's 50-min limit, so the run stops itself first).
# Criteria: sacct JobName chk1-timeout-seg2, State COMPLETED, ExitCode 0:0, time limit 00:50:00, started
#           after part 1 ended; exactly one ledger record with this job id: status complete, steps_done 8000,
#           tokens_seen 8000*256*1024, parent_checkpoint = part 1's last checkpoint, and the steps run in this
#           job (measured_steps + 20) = 8000 - (step of that checkpoint).
# Whether the continued run matches an uninterrupted run is part of check 3, not of this check.
# Submit with part 1 (see checks/check1_slurm/timeout_seg1.sbatch).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)"; exit 1; }
: "${SEG1_JOB:?submit with --export=ALL,SEG1_JOB=<job id of part 1>}"
OUT=$PROJECT/checks/check1_slurm
SEG1_DIR=$OUT/ckpt/chk1_timeout_seg1_${SEG1_JOB}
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
  --role test --seed 5 --seed-role test --horizon-ot 0 --no-wandb \
  --ledger "$OUT/runs.jsonl" --ckpt-dir "$OUT/ckpt" \
  --max-steps 8000 --measure-skip 20 --save-every 500 --est-gpu-hours 0.6 --cap-gpu-hours 0.75 \
  --save-final --resume "$LAST" \
  --run-id "chk1_timeout_seg2_${SLURM_JOB_ID}"
