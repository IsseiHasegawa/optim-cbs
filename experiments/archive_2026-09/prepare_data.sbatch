#!/bin/bash
#SBATCH --job-name=prepare-data
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# CPU-only work (download + tokenization). A V100 slot is requested only because this allocation
# has no CPU partition; V100 is charged 1 SU per hour (H100 would be 2).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME=$PROJECT/.cache/huggingface
export TIKTOKEN_CACHE_DIR=$PROJECT/.cache/tiktoken
$PROJECT/envs/soap/bin/python scripts/prepare_data.py --out-dir $PROJECT/data/fineweb_edu_gpt2
