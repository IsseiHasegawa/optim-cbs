#!/bin/bash
#SBATCH --job-name=exp01-P1b-S2-J1
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=01:15:00
#SBATCH --output=logs/%x-%j.out
# exp01 pilot P1b stage 2 (README "P1b: setup", pre-registered in commit e553ca9; spec 1-7 sec. 3.2): growth of a
# controlled tiny difference. SOAP and KL-SOAP, run A (micro-batch 16) and run B (micro-batch 8): the only difference
# is the summation order of the accumulated gradient. FP32, deterministic, no compile, otherwise as stage 1 B0
# (LR 3e-3); checkpoints every 5 steps (steps 5, ..., 95, and final.pt at 100) and the training loss at every step.
# Per-run cap 0.25 GPU-hours; 4 x 0.25 = 1.0 h, below --time.
# A failed run does not stop the job. Each run prints "run <n> <run-tag> <optimizer> exit <code>"; the job exits 1
# if any failed.
# DRY_RUN=1 prints the commands instead of running them, to review them before submitting.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
PY=$PROJECT/envs/soap/bin/python
DATA=$PROJECT/data/test_small
GROUP=exp01-pilot-P1b-s2-r1

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job $SLURM_JOB_ID on $(hostname), commit $COMMIT"
[ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# The P1b record must name one clean commit (train.py also refuses a dirty tree for role pilot).
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
# Otherwise only the KL-SOAP runs would fail, after the 2 SOAP runs (train.py checks the hash).
if [ ! -f third_party/kl_opt.py ]; then
    echo "ERROR: third_party/kl_opt.py missing; fetch it with: $PY scripts/fetch_kl_opt.py" >&2
    exit 1
fi

COMMON=(--experiment exp01 --role pilot --seed 101 --seed-role development --wandb-group "$GROUP"
        --data-dir "$DATA" --global-batch 16 --max-steps 100 --horizon-ot 1 --eval-divisions 2000
        --warmup-steps 20 --save-final --est-gpu-hours 0.05 --cap-gpu-hours 0.25 --lr 3e-3
        --precision fp32 --deterministic --no-compile --save-every 5 --log-every 1)
N=0
FAILED=0
run() {  # run <optimizer> <run-tag> <micro-batch>
    local opt=$1 tag=$2 micro=$3
    N=$((N + 1))
    local cmd=("$PY" scripts/train.py --optimizer "$opt" --run-tag "$tag" --micro-batch "$micro" "${COMMON[@]}")
    if [ -n "${DRY_RUN:-}" ]; then
        printf 'DRY_RUN:'; printf ' %q' "${cmd[@]}"; echo
        return 0
    fi
    local code=0
    "${cmd[@]}" || code=$?
    echo "run $N $tag $opt exit $code"
    [ "$code" -eq 0 ] || FAILED=1
}

run soap A 16
run soap B 8
run klsoap A 16
run klsoap B 8
[ -z "${DRY_RUN:-}" ] || echo "DRY_RUN: nothing was run"
exit $FAILED
