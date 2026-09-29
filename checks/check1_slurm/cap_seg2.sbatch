#!/bin/bash
#SBATCH --job-name=chk1-cap-seg2
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x-%j.out
# Check 1-C2 (SLURM), 2026-09-29, part 2 of 2. Criteria fixed before submitting; evaluated by
# checks/check1_slurm/check.py.
# Same as timeout_seg2.sbatch, except that it continues the run of cap_seg1.sbatch (checkpoint directory
# chk1_cap_seg1_<job id of part 1>) and has its own job name and run id.
# Criteria: sacct JobName chk1-cap-seg2, State COMPLETED, ExitCode 0:0, time limit 00:50:00, started after
#           part 1 ended; exactly one ledger record with this job id: status complete, steps_done 8000,
#           tokens_seen 8000*256*1024, parent_checkpoint = part 1's last checkpoint, and the steps run in this
#           job (measured_steps + 20) = 8000 - (step of that checkpoint).
# Submit with part 1 (see checks/check1_slurm/cap_seg1.sbatch).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)"; exit 1; }
: "${SEG1_JOB:?submit with --export=ALL,SEG1_JOB=<job id of part 1>}"
OUT=$PROJECT/checks/check1_slurm
SEG1_DIR=$OUT/ckpt/chk1_cap_seg1_${SEG1_JOB}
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
  --run-id "chk1_cap_seg2_${SLURM_JOB_ID}"
