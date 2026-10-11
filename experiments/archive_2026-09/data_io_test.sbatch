#!/bin/bash
#SBATCH --job-name=data-io-test
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
# Cause check (2026-09-25): the same short run twice, changing only how train.bin is read.
# 1) memmap as in job 46992506, 2) whole file in RAM. Seed 2 = sequences not read by earlier runs.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
for MODE in --no-data-in-memory --data-in-memory; do
  $PROJECT/envs/soap/bin/python scripts/train.py \
    --optimizer adamw --lr 1e-3 --warmup-steps 20 \
    --global-batch 1024 --micro-batch 32 --max-steps 40 --measure-skip 20 \
    --role test --seed 2 --seed-role test --horizon-ot 0 \
    --est-gpu-hours 0.3 --cap-gpu-hours 0.5 --wandb-group data-io-test $MODE
done
