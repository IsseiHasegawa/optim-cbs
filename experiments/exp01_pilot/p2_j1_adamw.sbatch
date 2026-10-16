#!/bin/bash
#SBATCH --job-name=exp01-P2-J1-adamw
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=02:09:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
# exp01 pilot P2 (time and memory), job J1 of 4: AdamW at B = 16 ... 4096 with the K check at B = 16 (r1, nodiag, r2),
# then the evaluation measurement. README "P2: setup", pre-registered in commit f248f57, with its clarifications
# C1-C10 (made before any P2 job); spec 2-1 sec. 3.
# 7 train.py runs of 220 steps, role pilot; precision, compile, TF32, K = 5, evaluation subset, ledger and checkpoint
# directories are train.py defaults. Per-run caps 0.3 (the first run compiles cold), 0.1, 0.1, 0.1, 0.15, 0.25, 0.6
# GPU-hours and 0.3 h allotted to the evaluation measurement: 1.9 h, + 15 min = --time.
# --no-requeue: a requeued job keeps its id, so every run would stop on its existing ledger file.
# A failed run does not stop the job: each run is independent, and one failing batch size must not hide the others.
# Each run prints "run <n> <run-tag, or - if untagged> <optimizer> exit <code>"; the evaluation measurement prints
# "eval exit <code>" or "eval skipped: final.pt missing"; the job exits 1 if any of them failed.
# DRY_RUN=1 prints the commands instead of running them, to review them before submitting.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
PY=$PROJECT/envs/soap/bin/python
GROUP=exp01-pilot-P2-r1

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job ${SLURM_JOB_ID:-<jobid>} on $(hostname), commit $COMMIT"
[ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# The P2 record must name one clean commit (train.py also refuses a dirty tree for role pilot).
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
# The same check in all four P2 jobs (train.py checks the hash of kl_opt.py for KL-SOAP runs).
if [ ! -f third_party/kl_opt.py ]; then
    echo "ERROR: third_party/kl_opt.py missing; fetch it with: $PY scripts/fetch_kl_opt.py" >&2
    exit 1
fi

COMMON=(--experiment exp01 --role pilot --seed 101 --seed-role development --wandb-group "$GROUP"
        --data-dir "$PROJECT/data/fineweb_edu_gpt2_7B" --horizon-ot 8 --eval-divisions 200 --warmup-steps 20
        --max-steps 220 --save-final)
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

# Order decided in the README (2026-10-15): the nodiag run sits between r1 and r2, as in P1.
run adamw 1e-3 16 r1 0.3 0.12
run adamw 1e-3 16 nodiag 0.1 0.02 --diag-every 0
run adamw 1e-3 16 r2 0.1 0.02
run adamw 1e-3 64 - 0.1 0.03
run adamw 1e-3 256 - 0.15 0.05
run adamw 1e-3 1024 - 0.25 0.1
run adamw 1e-3 4096 - 0.6 0.3

# Evaluation measurement (README D2, C4, C5) on the final.pt of run 6 (B = 1024). eval_checkpoint.py has no cap
# argument; the job's --time bounds it. The first 256 and the first all of each setting are warm-ups (C4).
RID=${GROUP}_adamw_B1024_ot8_s101_j${SLURM_JOB_ID:-<jobid>}
CKPT=$PROJECT/checkpoints/$RID/final.pt
EVAL=("$PY" scripts/eval_checkpoint.py "$CKPT" --sizes 256 256 1024 2048 all all --precisions bf16 fp32
      --compile both --out "$PROJECT/exp01/P2/eval_checkpoint_${SLURM_JOB_ID:-<jobid>}.jsonl" --wandb-group "$GROUP")
if [ -n "${DRY_RUN:-}" ]; then
    printf 'DRY_RUN:'; printf ' %q' "${EVAL[@]}"; echo
elif [ ! -f "$CKPT" ]; then
    echo "eval skipped: final.pt missing"
    FAILED=1
else
    mkdir -p "$PROJECT/exp01/P2"
    code=0
    "${EVAL[@]}" || code=$?
    echo "eval exit $code"
    [ "$code" -eq 0 ] || FAILED=1
fi
[ -z "${DRY_RUN:-}" ] || echo "DRY_RUN: nothing was run"
exit $FAILED
