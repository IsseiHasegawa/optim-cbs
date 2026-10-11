#!/bin/bash
#SBATCH --job-name=throughput
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=03:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x-%A_%a.out
# Stage A-1, protocol sec. 6.2: time and memory for one optimizer (array index) at batch sizes
# 16, 64, 256, 1024, 4096 sequences of 1024 tokens. 220 steps each; the first 20 are excluded
# from the statistics. BF16 + torch.compile, i.e. the settings intended for the real runs.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
OPTS=(adamw soap muon)
LRS=(1e-3 3e-3 0.02)
OPT=${OPTS[$SLURM_ARRAY_TASK_ID]}
LR=${LRS[$SLURM_ARRAY_TASK_ID]}
for B in 16 64 256 1024 4096; do
  MB=$(( B < 32 ? B : 32 ))
  $PROJECT/envs/soap/bin/python scripts/train.py \
    --optimizer $OPT --lr $LR --warmup-steps 20 \
    --global-batch $B --micro-batch $MB --max-steps 220 --measure-skip 20 \
    --role pilot --seed 101 --seed-role development --horizon-ot 0 \
    --est-gpu-hours 0.6 --cap-gpu-hours 1.5 --wandb-group pilot-a1-throughput \
    || echo "run $OPT B=$B failed (recorded in the ledger); continuing"
done
