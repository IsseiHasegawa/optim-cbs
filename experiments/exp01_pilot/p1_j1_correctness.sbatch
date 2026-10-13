#!/bin/bash
#SBATCH --job-name=exp01-P1-J1
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=01:15:00
#SBATCH --output=logs/%x-%j.out
# exp01 pilot P1, job J1: check 1-A (protocol sec. 6.1), pre-registered in experiments/exp01_pilot/README.md
# (commit cad85c0); spec 1-2 sec. 3.2. check_correctness.py makes 5 child runs per optimizer for 4 optimizers
# (role test, FP32, deterministic, no compile; ledger records in the default ledger). Each child is capped at
# 0.05 GPU-hours, so the 20 caps sum to 1.0 h, below --time: a child killed by Slurm would stay "running" in the
# ledger. The job's exit code is check_correctness.py's: 0 = all checks passed, 1 = a check failed.
# DRY_RUN=1 prints the command instead of running it, to review it before submitting.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
PY=$PROJECT/envs/soap/bin/python
DATA=$PROJECT/data/test_small
GROUP=exp01-pilot-P1-r1
OUT=$PROJECT/exp01/P1/j1_$SLURM_JOB_ID

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job $SLURM_JOB_ID on $(hostname), commit $COMMIT"
[ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# The P1 record must name one clean commit; the children (role test) would accept a dirty tree.
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
# Otherwise only the KL-SOAP children would fail, after the 15 runs of the other optimizers (train.py checks the hash).
if [ ! -f third_party/kl_opt.py ]; then
    echo "ERROR: third_party/kl_opt.py missing; fetch it with: $PY scripts/fetch_kl_opt.py" >&2
    exit 1
fi
if [ -e "$OUT" ]; then
    echo "ERROR: $OUT already exists; refusing to overwrite" >&2
    exit 1
fi

CMD=("$PY" scripts/check_correctness.py --out-dir "$OUT"
     --optimizers adamw soap muon klsoap --lrs 1e-3 3e-3 0.02 3e-3
     --k 15 --global-batch 16 --micro-batch 16 --child-cap-gpu-hours 0.05
     --data-dir "$DATA" --experiment exp01 --wandb-group "$GROUP")
if [ -n "${DRY_RUN:-}" ]; then
    printf 'DRY_RUN:'; printf ' %q' "${CMD[@]}"; echo
    echo "DRY_RUN: nothing was run"
else
    "${CMD[@]}"
fi
