#!/bin/bash
#SBATCH --job-name=correctness
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Stage A-1, protocol sec. 6.1: save/resume and gradient-accumulation checks for AdamW, SOAP, Muon.
# Full-size model (protocol sec. 4.1), FP32, deterministic. Uses the small test data set.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
$PROJECT/envs/soap/bin/python scripts/check_correctness.py \
  --out-dir $PROJECT/correctness/$SLURM_JOB_ID \
  --optimizers adamw soap muon --lrs 1e-3 3e-3 0.02 \
  --k 10 --global-batch 16 --micro-batch 16 \
  --data-dir $PROJECT/data/test_small
