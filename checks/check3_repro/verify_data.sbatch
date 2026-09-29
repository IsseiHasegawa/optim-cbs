#!/bin/bash
#SBATCH --job-name=chk3-data
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
# Check 3-A (data), 2026-09-29. Criteria fixed before submitting; evaluated by checks/check3_repro/check.py.
# Question: does a GPU node read the data that was recorded when the data set was made (scripts/prepare_data.py)?
# On the GPU node, verify_data.py computes the sha256 of train.bin and dev.bin (the files train.py reads) and
# compares them with manifest.json. No GPU work; reading 11 GB takes about 1-2 min.
# Criteria: sacct State COMPLETED, ExitCode 0:0; train.bin and dev.bin sha256 = manifest; every check-3 run records
#           data_manifest_hash = the sha256 of manifest.json measured here; the production-setting runs that start
#           from step 0 (3-C and 3-E part 1) have exactly the same train loss at step 1 (same initial weights and
#           the same first batch). The last two are evaluated with the other check-3 jobs.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)"; exit 1; }
OUT=$PROJECT/checks/check3_repro
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), commit $(git rev-parse HEAD 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PROJECT/envs/soap/bin/python checks/check3_repro/verify_data.py --out "$OUT/data_check_${SLURM_JOB_ID}.json"
