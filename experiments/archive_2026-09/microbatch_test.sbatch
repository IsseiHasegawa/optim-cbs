#!/bin/bash
#SBATCH --job-name=microbatch-test
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
# Before protocol sec. 6.2 (2026-09-25):
# (1) choose the micro-batch size: adamw, B=1024, micro-batch 32/64/128, bf16 + compile, data in memory,
#     60 steps (first 20 not measured). Rule fixed in advance: take the larger micro-batch while tokens/s
#     rises by >= 5%, but not if peak reserved memory exceeds 70 GB.
# (2) check 90591e0 / 08e16fb / 872c749 on a GPU: import_s and startup_s, su_per_gpu_hour = 2 on H100,
#     and a run stopped by SIGTERM (timeout, 300 s) recorded in the ledger as failed.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
COMMON="--optimizer adamw --lr 1e-3 --warmup-steps 20 --role test --seed 3 --seed-role test --horizon-ot 0 --wandb-group microbatch-test"
for MB in 32 64 128; do
  $PROJECT/envs/soap/bin/python scripts/train.py $COMMON \
    --global-batch 1024 --micro-batch $MB --max-steps 60 --measure-skip 20 \
    --est-gpu-hours 0.1 --cap-gpu-hours 0.3 --run-id mb_test_adamw_B1024_mb$MB \
    || echo "micro-batch $MB failed (recorded in the ledger); continuing"
done
timeout -s TERM 300 $PROJECT/envs/soap/bin/python scripts/train.py $COMMON \
  --global-batch 1024 --micro-batch 32 --max-steps 1000 --measure-skip 20 \
  --est-gpu-hours 0.1 --cap-gpu-hours 0.3 --run-id sigterm_test_adamw_B1024 \
  || echo "sigterm test: exit code $? (124 = stopped by timeout, as intended)"
