#!/bin/bash
#SBATCH --job-name=chk3-prod-seg2
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Check 3-E (resume, production setting), 2026-09-29, part 2 of 2. Criteria fixed before submitting; evaluated by
# checks/check3_repro/check.py.
# A new job continues the run of prod_seg1.sbatch from its final.pt (step 1280) to step 2560.
# Criteria: sacct COMPLETED, ExitCode 0:0, time limit 00:30:00, started after part 1 ended; one ledger record, status
#   complete, steps_done 2560, tokens_seen 2560 x 256 x 1024, parent_checkpoint = part 1's final.pt, only the
#   remaining steps run in this job (measured_steps + 20 = 2560 - 1280), expected commit; and the final val loss
#   (step 2560) lies in the 95% prediction interval of the 4 final val losses of 3-C: mean +/- 3.558 x SD
#   (t 0.975 with 3 degrees of freedom = 3.182, times sqrt(1 + 1/4)). Not "between the min and max of the 4": a 5th
#   run of the same kind falls outside the range of 4 with probability 2/5 even when nothing is wrong.
#   This criterion only detects large deviations; the exact test of resuming is 3-D.
# Submit with part 1 (see checks/check3_repro/prod_seg1.sbatch).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)"; exit 1; }
: "${SEG1_JOB:?submit with --export=ALL,SEG1_JOB=<job id of part 1>}"
OUT=$PROJECT/checks/check3_repro
CKPT=$OUT/ckpt/chk3_prodseg1_${SEG1_JOB}/final.pt
[ -f "$CKPT" ] || { echo "no checkpoint $CKPT; nothing to resume"; exit 1; }
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), commit $(git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "resuming from $CKPT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PROJECT/envs/soap/bin/python scripts/train.py \
  --optimizer adamw --lr 1e-3 --warmup-steps 20 --global-batch 256 --micro-batch 32 \
  --role test --seed 5 --seed-role test --horizon-ot 0 --wandb-group check3-repro \
  --ledger "$OUT/runs.jsonl" --ckpt-dir "$OUT/ckpt" \
  --max-steps 2560 --eval-every 256 --measure-skip 20 --est-gpu-hours 0.2 --cap-gpu-hours 0.3333 \
  --resume "$CKPT" \
  --run-id "chk3_prodseg2_${SLURM_JOB_ID}"
