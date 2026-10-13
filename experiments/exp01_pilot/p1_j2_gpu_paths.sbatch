#!/bin/bash
#SBATCH --job-name=exp01-P1-J2
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=02:45:00
#SBATCH --output=logs/%x-%j.out
# exp01 pilot P1, job J2: checks 1-B (production path), 1-C (r1/r2 repeats on one node) and 1-D (diagnostic
# overhead, nodiag runs), pre-registered in experiments/exp01_pilot/README.md (commit cad85c0); spec 1-2 sec. 3.3.
# 10 train.py runs, role pilot; precision, compile, TF32, diagnostics, evaluation subset, ledger and checkpoint
# directories are train.py defaults. Each run is capped at 0.25 GPU-hours (a cold first run can take ~0.14 h before
# training); the 10 caps sum to 2.5 h, below --time.
# A failed run does not stop the job: each run is independent, and one failing method must not hide the GPU-path
# results of the others. Each run prints "run <n> <run-tag> <optimizer> exit <code>"; the job exits 1 if any failed.
# DRY_RUN=1 prints the commands instead of running them, to review them before submitting.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
PY=$PROJECT/envs/soap/bin/python
DATA=$PROJECT/data/test_small
GROUP=exp01-pilot-P1-r1

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job $SLURM_JOB_ID on $(hostname), commit $COMMIT"
[ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# The P1 record must name one clean commit (train.py also refuses a dirty tree for role pilot).
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
# Otherwise only the KL-SOAP runs would fail, after the 7 runs of the other optimizers (train.py checks the hash).
if [ ! -f third_party/kl_opt.py ]; then
    echo "ERROR: third_party/kl_opt.py missing; fetch it with: $PY scripts/fetch_kl_opt.py" >&2
    exit 1
fi

COMMON=(--experiment exp01 --role pilot --seed 101 --seed-role development --wandb-group "$GROUP"
        --data-dir "$DATA" --global-batch 16 --micro-batch 16 --max-steps 100 --horizon-ot 1 --eval-divisions 2000
        --warmup-steps 20 --save-final --cap-gpu-hours 0.25 --est-gpu-hours 0.05)
N=0
FAILED=0
run() {  # run <optimizer> <lr> <run-tag> [extra train.py arguments]
    local opt=$1 lr=$2 tag=$3
    shift 3
    N=$((N + 1))
    local cmd=("$PY" scripts/train.py --optimizer "$opt" --lr "$lr" --run-tag "$tag" "${COMMON[@]}" "$@")
    if [ -n "${DRY_RUN:-}" ]; then
        printf 'DRY_RUN:'; printf ' %q' "${cmd[@]}"; echo
        return 0
    fi
    local code=0
    "${cmd[@]}" || code=$?
    echo "run $N $tag $opt exit $code"
    [ "$code" -eq 0 ] || FAILED=1
}

# Order decided in the README (2026-10-13).
run adamw 1e-3 r1
run adamw 1e-3 nodiag --diag-every 0
run adamw 1e-3 r2
run soap 3e-3 r1
run soap 3e-3 r2
run muon 0.02 r1
run muon 0.02 r2
run klsoap 3e-3 r1
run klsoap 3e-3 nodiag --diag-every 0
run klsoap 3e-3 r2
[ -z "${DRY_RUN:-}" ] || echo "DRY_RUN: nothing was run"
exit $FAILED
