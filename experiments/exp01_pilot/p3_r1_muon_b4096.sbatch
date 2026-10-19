#!/bin/bash
#SBATCH --job-name=exp01-P3-r1-muon-B4096
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=02:22:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
# exp01 pilot P3 (centre LR), round 1, job 9 of 12: Muon at B = 4096 (aux LR = --lr x 0.015, the default),
# the five LRs and the repeat at the P2 LR.
# README "P3: setup", pre-registered in commit 9ea08ac, with its clarifications P3-C1 to P3-C8 (commit cbf6ef2, made
# before any P3 job); spec 3-1 sec. 3 and 6a.
# 6 train.py runs over the 1x horizon (S = 160 updates; no --max-steps), role pilot, schedule W = 20, f = 0.10,
# m = 0; precision, compile, TF32, K = 5, evaluation subset, ledger and checkpoint directories are train.py defaults.
# Per-run caps 0.56 (the first run starts cold) and 5 x 0.31 GPU-hours: 2.11 h, + 15 min = --time
# (spec 3-1 sec. 3.2).
# --no-requeue: a requeued job keeps its id, so every run would stop on its existing ledger file.
# A failed run does not stop the job: each run is independent, and one failing LR must not hide the others.
# Each run prints "run <n> <run-tag> <optimizer> exit <code>"; the job exits 1 if any failed.
# DRY_RUN=1 prints the commands instead of running them, to review them before submitting.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
PY=$PROJECT/envs/soap/bin/python
GROUP=exp01-pilot-P3-r1

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job ${SLURM_JOB_ID:-<jobid>} on $(hostname), commit $COMMIT"
[ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# The P3 record must name one clean commit (train.py also refuses a dirty tree for role pilot).
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
# The same check in all P3 jobs (train.py checks the hash of kl_opt.py for KL-SOAP runs).
if [ ! -f third_party/kl_opt.py ]; then
    echo "ERROR: third_party/kl_opt.py missing; fetch it with: $PY scripts/fetch_kl_opt.py" >&2
    exit 1
fi

COMMON=(--experiment exp01 --role pilot --seed 101 --seed-role development --wandb-group "$GROUP"
        --data-dir "$PROJECT/data/fineweb_edu_gpt2_7B" --horizon-ot 1 --eval-divisions 200 --warmup-steps 20
        --decay-frac 0.10 --final-lr-frac 0 --save-final)
N=0
FAILED=0
run() {  # run <optimizer> <lr> <global batch> <run-tag, or -> <cap GPU-hours> <est GPU-hours> [extra train.py args]
    local opt=$1 lr=$2 batch=$3 tag=$4 cap=$5 est=$6
    shift 6
    N=$((N + 1))
    local micro=$((batch < 32 ? batch : 32))  # README: micro-batch min(B, 32)
    local cmd=("$PY" scripts/train.py --optimizer "$opt" --lr "$lr" --global-batch "$batch" --micro-batch "$micro"
               --cap-gpu-hours "$cap" --est-gpu-hours "$est")
    [ "$tag" = - ] || cmd+=(--run-tag "$tag")
    cmd+=("${COMMON[@]}" "$@")
    if [ -n "${DRY_RUN:-}" ]; then
        printf 'DRY_RUN:'; printf ' %q' "${cmd[@]}"; echo
        return 0
    fi
    local code=0
    "${cmd[@]}" || code=$?
    echo "run $N $tag $opt exit $code"
    [ "$code" -eq 0 ] || FAILED=1
}

# The five LRs ascending, then the repeat at the P2 LR (README "Runs (round 1)"; spec 3-1 sec. 3.1-4, 3.1-5).
run muon 0.002 4096 lr0.002 0.56 0.38
run muon 0.006 4096 lr0.006 0.31 0.21
run muon 0.02 4096 lr0.02 0.31 0.21
run muon 0.06 4096 lr0.06 0.31 0.21
run muon 0.2 4096 lr0.2 0.31 0.21
run muon 0.02 4096 lr0.02_r2 0.31 0.21
[ -z "${DRY_RUN:-}" ] || echo "DRY_RUN: nothing was run"
exit $FAILED
