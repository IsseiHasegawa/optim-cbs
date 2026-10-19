#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
# exp01 pilot P3 (centre LR), round 2: the runs of one method listed in experiments/exp01_pilot/p3_round2_runs.tsv
# (written by p3_check.py --round 1 and committed before the round-2 submission). README "P3: setup", "Round 2",
# pre-registered in commit 9ea08ac, with its clarifications P3-C1 to P3-C8 (commit cbf6ef2, made before any P3 job);
# spec 3-1 sec. 4.2 and 6a-h.
# Submitted by p3_submit.sh 2 as
#   sbatch --job-name exp01-P3-r2-<method> --time <sum of the run caps + 15 min> p3_r2.sbatch <method>
# The analysis tells the rounds apart by the job name, so the job refuses any other name (6a-h); a direct sbatch
# without --time would also stop after the 1-hour default.
# Each row gives --optimizer --lr --global-batch --micro-batch --cap-gpu-hours --est-gpu-hours --run-tag, and the
# centre runs (save_every > 0) also --save-every N; settings otherwise as round 1, W&B group exp01-pilot-P3-r1 (the job
# id keeps the run_ids apart). Rows run in file order; the log line number n is the row's position among the method's
# rows.
# scripts/ and third_party/ must be as at the round-1 commit (P3-C6): git diff --stat is printed and must be empty.
# --no-requeue: a requeued job keeps its id, so every run would stop on its existing ledger file.
# A failed run does not stop the job: each run is independent, and one failing run must not hide the others.
# Each run prints "run <n> <run-tag> <optimizer> exit <code>"; the job exits 1 if any failed.
# DRY_RUN=1 prints the commands instead of running them, to review them before submitting.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
[ $# -eq 1 ] || { echo "usage: sbatch --job-name exp01-P3-r2-<method> --time <hh:mm:ss> $0 <method>" >&2; exit 1; }
METHOD=$1
if [ -z "${DRY_RUN:-}" ] && [ "${SLURM_JOB_NAME:-}" != "exp01-P3-r2-$METHOD" ]; then
    echo "ERROR: job name '${SLURM_JOB_NAME:-}' is not exp01-P3-r2-$METHOD; submit with p3_submit.sh 2" >&2
    exit 1
fi
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
PY=$PROJECT/envs/soap/bin/python
GROUP=exp01-pilot-P3-r1
TSV=experiments/exp01_pilot/p3_round2_runs.tsv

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

# The run list (spec 3-1 sec. 4.1): header lines start with #, then tab-separated rows
# method, B, lr, tag, save_every, est, cap, reason.
if [ ! -f "$TSV" ]; then
    echo "ERROR: $TSV missing (written by p3_check.py --round 1, then committed)" >&2
    exit 1
fi
ROUND1=$(sed -n 's/^# round1_commit //p' "$TSV")
if ! [[ $ROUND1 =~ ^[0-9a-f]{40}$ ]]; then
    echo "ERROR: $TSV needs exactly one line '# round1_commit <40 hex>'" >&2
    exit 1
fi
BAD=$(awk -F'\t' '!/^#/ && NF > 0 && (NF != 8 || $5 !~ /^[0-9]+$/) { printf " %d", NR }' "$TSV")
if [ -n "$BAD" ]; then
    echo "ERROR: $TSV: malformed row at line(s)$BAD" >&2
    exit 1
fi
ROWS=()
while IFS= read -r line; do
    ROWS+=("$line")
done < <(awk -F'\t' -v m="$METHOD" '!/^#/ && $1 == m' "$TSV")
if [ ${#ROWS[@]} -eq 0 ]; then
    echo "ERROR: $TSV has no row for $METHOD" >&2
    exit 1
fi
# P3-C6: no change to scripts/ or third_party/ between the round-1 and the round-2 submission (kl_opt.py is gitignored;
# train.py checks its hash). An unknown round-1 commit makes git fail, which stops the job (set -e).
DIFF=$(git --no-optional-locks diff --stat "$ROUND1" HEAD -- scripts third_party)
echo "git diff --stat $ROUND1 HEAD -- scripts third_party: ${DIFF:-(empty)}"
if [ -n "$DIFF" ]; then
    echo "ERROR: scripts/ or third_party/ changed since the round-1 commit $ROUND1 (P3-C6); refusing to run" >&2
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

# In file order: B ascending, and within a B centre, edge, noise (README "Round 2"; spec 3-1 sec. 4.1).
for row in "${ROWS[@]}"; do
    IFS=$'\t' read -r m batch lr tag save est cap reason <<< "$row"
    if [ "$save" -gt 0 ]; then
        run "$m" "$lr" "$batch" "$tag" "$cap" "$est" --save-every "$save"
    else
        run "$m" "$lr" "$batch" "$tag" "$cap" "$est"
    fi
done
[ -z "${DRY_RUN:-}" ] || echo "DRY_RUN: nothing was run"
exit $FAILED
