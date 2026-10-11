#!/bin/bash
#SBATCH --job-name=gpu-smoke
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi
# Use W&B online if the compute node can reach it; otherwise log offline and sync later.
if curl -s -m 10 -o /dev/null https://api.wandb.ai; then
  echo "W&B: online"
else
  echo "W&B: offline (run 'wandb sync' on the login node afterwards)"
  export WANDB_MODE=offline
fi
$PROJECT/envs/soap/bin/python scripts/gpu_smoke_test.py
