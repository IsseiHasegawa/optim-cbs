#!/bin/bash
#SBATCH --job-name=throughput-v2
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=01:30:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x-%A_%a.out
# Protocol sec. 6.2 re-measure (2026-09-25). The 9/24 run (throughput.sbatch, job 46992506) measured random
# reads of train.bin on Ocean, not the GPU, and is not used. Changes: data in memory (default since 07432df),
# micro-batch min(B, 32) (chosen with job 47063515), one checkpoint save per run (time; size listed at the end),
# 220 steps with the first 20 excluded -> 200 measured steps for every batch size.
# Pass criteria fixed in advance: all 15 runs complete with 200 measured steps; SOAP runs show ~20 basis
# refreshes; checkpoint and eval times recorded. A cell that fails is re-measured alone.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
OPTS=(adamw soap muon)
LRS=(1e-3 3e-3 0.02)
OPT=${OPTS[$SLURM_ARRAY_TASK_ID]}
LR=${LRS[$SLURM_ARRAY_TASK_ID]}
CKPT=$PROJECT/throughput_ckpt/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
for B in 16 64 256 1024 4096; do
  MB=$(( B < 32 ? B : 32 ))
  $PROJECT/envs/soap/bin/python scripts/train.py \
    --optimizer $OPT --lr $LR --warmup-steps 20 \
    --global-batch $B --micro-batch $MB --max-steps 220 --measure-skip 20 \
    --role pilot --seed 101 --seed-role development --horizon-ot 0 \
    --est-gpu-hours 0.3 --cap-gpu-hours 1.0 --wandb-group pilot-a1-throughput-v2 \
    --save-final --ckpt-dir $CKPT --run-id tp2_${OPT}_B${B} \
    || echo "run $OPT B=$B failed (recorded in the ledger); continuing"
done
echo "checkpoint sizes (bytes):"
du -b $CKPT/*/final.pt || true
