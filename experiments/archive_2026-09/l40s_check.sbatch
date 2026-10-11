#!/bin/bash
#SBATCH --job-name=l40s-check
#SBATCH --partition=GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# L40S spot check (2026-09-25): the same run as mb_test_adamw_B1024_mb32 of job 47063515 on an H100
# (adamw, B=1024, micro-batch 32, 60 steps with 20 not measured, seed 3, bf16 + compile, data in memory),
# which gave 0.959 s/step and 1,094,162 tok/s. L40S costs 1 SU per GPU-hour, H100 2 SU.
# Rule fixed in advance: consider more L40S measurements only if L40S tokens/s >= 50% of the H100 value;
# otherwise use H100 only.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PROJECT/envs/soap/bin/python scripts/train.py \
  --optimizer adamw --lr 1e-3 --warmup-steps 20 --role test --seed 3 --seed-role test --horizon-ot 0 \
  --global-batch 1024 --micro-batch 32 --max-steps 60 --measure-skip 20 \
  --est-gpu-hours 0.2 --cap-gpu-hours 0.4 --wandb-group l40s-check --run-id l40s_check_adamw_B1024_mb32
