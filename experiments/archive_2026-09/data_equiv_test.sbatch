#!/bin/bash
#SBATCH --job-name=data-equiv-test
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
# Follow-up to job 47051000 (2026-09-25): memmap and in-memory runs had the same first loss (10.9201)
# but final losses 7.466 vs 7.622. Run-to-run noise (bf16 + compile) or different data?
# 1) bf16 + compile, in-memory, twice: spread between runs with identical data.
# 2) fp32 + deterministic, memmap vs in-memory: final weights must be identical if the data are.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
COMMON="--optimizer adamw --lr 1e-3 --warmup-steps 20 --role test --seed 2 --seed-role test --horizon-ot 0 --est-gpu-hours 0.2 --cap-gpu-hours 0.4 --wandb-group data-equiv-test"
for REP in a b; do
  $PROJECT/envs/soap/bin/python scripts/train.py $COMMON \
    --global-batch 1024 --micro-batch 32 --max-steps 40 --measure-skip 20 \
    --data-in-memory --run-id equiv_bf16_mem_$REP
done
for MODE in no-data-in-memory data-in-memory; do
  $PROJECT/envs/soap/bin/python scripts/train.py $COMMON \
    --global-batch 256 --micro-batch 32 --max-steps 20 --measure-skip 0 \
    --precision fp32 --deterministic --no-compile --save-final \
    --ckpt-dir $PROJECT/equiv_ckpt/$SLURM_JOB_ID --run-id equiv_fp32_det_$MODE --$MODE
done
