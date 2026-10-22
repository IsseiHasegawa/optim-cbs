#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
# exp01 pilot P3-C7 job 3 (P3C7-C2): README "P3-C7 job 3 (P3C7-C2): where the KL-SOAP resume difference arises:
# setup", pre-registered in commit 47d96d2 (merge 7fcc492); spec 3-18 sec. 3.2, with the implementation-plan review of
# 2026-10-22. Submitted by p3c7_j3_submit.sh as
#   sbatch --job-name exp01-P3C7-j3 --time 01:09:00 p3c7_j3.sbatch <job 1 id>
# The KL-SOAP runs Z, Y0, Y1, Y3, S1, S3 (their order and train.py commands from p3c7_j3_runs.py runs, argv), then
# p3c7_j3_compare.py. Before anything runs (each check stops the job): a clean tree and kl_opt.py present (exit 1);
# scripts/ and third_party/ equal to f54abb7, p3c7_runs.py, p3c7_compare.py and p3c7_check.py equal to 5aa8058, and
# job 1's four KL-SOAP checkpoints unchanged (exit 2): the checksum file must have the SHA-256 of notebook 2026-10-22,
# and its four KL-SOAP lines (p3c7_j3_runs.py sums) pass sha256sum -c in $PROJECT/exp01/P3C7/ckpt, where the file was
# written. Then the line "checks passed: ...". Printed for the record: the job's TORCH* and TRITON* environment, sorted
# ("environ begin", one "environ NAME=VALUE" per variable, "environ end"), and a one-line Python check without and with
# the S environment ("env default: automatic_dynamic_shapes <value>", "env S: automatic_dynamic_shapes <value>"). Each
# run as in p3c7.sbatch: "cmd <n> <tag> <the command, printf %q>", then "run <n> <tag> klsoap exit <code>"; a run whose
# resume source is missing prints "run <n> <tag> klsoap skipped: no <path>" instead. A failed run does not stop the
# job. Then "cmd compare <command>" and "compare exit <code>". The job exits 1 if a run failed or was skipped or the
# comparison did not exit 0. --no-requeue: a requeued job keeps its id, so its runs would stop on the existing ledger
# files. DRY_RUN=1 prints the checksum, the env checks and the commands; it runs none of them and creates no file or
# directory (without job 1's id: the placeholder <job1id>). logs/ is gitignored, so this log does not make the tree
# dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
usage() {
    echo "usage: sbatch --job-name exp01-P3C7-j3 --time 01:09:00 $0 <job 1 id>" >&2
    exit 1
}
[ $# -le 1 ] || usage
JOB1=${1:-}
if [ -z "$JOB1" ] && [ -n "${DRY_RUN:-}" ]; then
    JOB1="<job1id>"
fi
[[ $JOB1 =~ ^[1-9][0-9]*$ ]] || { [ -n "${DRY_RUN:-}" ] && [ "$JOB1" = "<job1id>" ]; } || usage
NAME=exp01-P3C7-j3
if [ -z "${DRY_RUN:-}" ] && [ "${SLURM_JOB_NAME:-}" != "$NAME" ]; then
    echo "ERROR: job name '${SLURM_JOB_NAME:-}' is not $NAME; submit with p3c7_j3_submit.sh" >&2
    exit 1
fi
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
PY=$PROJECT/envs/soap/bin/python
DIR=experiments/exp01_pilot
OUT=$PROJECT/exp01/P3C7
JOBID=${SLURM_JOB_ID:-<jobid>}
SUMS=$OUT/sha256_job1_ckpt_before_job2.txt
ENV_S=TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES=0
ENV_CHECK='import sys, torch._dynamo.config as c; print(sys.argv[1] + ": automatic_dynamic_shapes", c.automatic_dynamic_shapes)'

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job $JOBID on $(hostname), commit $COMMIT"
[ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# The record must name one clean commit (train.py also refuses a dirty tree for role pilot).
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
if [ ! -f third_party/kl_opt.py ]; then
    echo "ERROR: third_party/kl_opt.py missing; fetch it with: $PY scripts/fetch_kl_opt.py" >&2
    exit 1
fi
if ! git --no-optional-locks diff --quiet f54abb7 -- scripts third_party; then
    echo "ERROR: scripts/ or third_party/ differ from f54abb7; refusing to run" >&2
    exit 2
fi
if ! git --no-optional-locks diff --quiet 5aa8058 -- "$DIR/p3c7_runs.py" "$DIR/p3c7_compare.py" "$DIR/p3c7_check.py"; then
    echo "ERROR: p3c7_runs.py, p3c7_compare.py or p3c7_check.py differ from 5aa8058; refusing to run" >&2
    exit 2
fi
if [ -n "${DRY_RUN:-}" ]; then
    printf 'DRY_RUN: checksum:'; printf ' %q' "$PY" "$DIR/p3c7_j3_runs.py" sums "$JOB1" "$SUMS"
    printf ' | (cd %q && sha256sum -c -)\n' "$OUT/ckpt"
else
    if ! KL=$("$PY" "$DIR/p3c7_j3_runs.py" sums "$JOB1" "$SUMS"); then
        echo "ERROR: $SUMS: job 1's KL-SOAP lines cannot be taken (see above); refusing to run" >&2
        exit 2
    fi
    if ! ( cd "$OUT/ckpt" && printf '%s\n' "$KL" | sha256sum -c - ); then
        echo "ERROR: job 1's KL-SOAP checkpoints differ from $SUMS; refusing to run" >&2
        exit 2
    fi
    echo "checks passed: tree clean, kl_opt.py present, scripts/ and third_party/ equal to f54abb7, p3c7_runs.py" \
         "p3c7_compare.py p3c7_check.py equal to 5aa8058, job 1's four KL-SOAP checkpoints unchanged"
    mkdir -p "$WANDB_DIR" "$OUT"
fi

# For the record (README "Validity": Y and S need neither TORCH_COMPILE_JOB_ID nor TORCH_COMPILE_STICKY_PGO_KEY; S
# needs automatic_dynamic_shapes False with the S environment and True without it).
echo "environ begin"
env | LC_ALL=C sort | grep -E '^(TORCH|TRITON)' | sed 's/^/environ /' || true
echo "environ end"
if [ -n "${DRY_RUN:-}" ]; then
    printf 'DRY_RUN: env check:'; printf ' %q' "$PY" -c "$ENV_CHECK" "env default"; echo
    printf 'DRY_RUN: env check:'; printf ' %q' env "$ENV_S" "$PY" -c "$ENV_CHECK" "env S"; echo
else
    # A failed check is written to the log; the job goes on (S is then not read).
    "$PY" -c "$ENV_CHECK" "env default" < /dev/null || echo "env default: check failed (exit $?)"
    env "$ENV_S" "$PY" -c "$ENV_CHECK" "env S" < /dev/null || echo "env S: check failed (exit $?)"
fi

# One line per run: n, tag, resume source or -, environment or - (paths under $PROJECT).
if ! RUNS=$("$PY" "$DIR/p3c7_j3_runs.py" runs "$JOBID" "$JOB1"); then
    echo "ERROR: p3c7_j3_runs.py runs failed" >&2
    exit 1
fi
LINES=()
while IFS= read -r line; do
    LINES+=("$line")
done <<< "$RUNS"
FAILED=0
for line in "${LINES[@]}"; do
    IFS=$'\t' read -r n tag resume environment <<< "$line"
    if ! ARGV=$("$PY" "$DIR/p3c7_j3_runs.py" argv "$n" "$JOBID" "$JOB1"); then
        echo "ERROR: p3c7_j3_runs.py argv $n failed" >&2
        exit 1
    fi
    cmd=()
    while IFS= read -r arg; do
        cmd+=("$arg")
    done <<< "$ARGV"
    if [ -n "${DRY_RUN:-}" ]; then
        printf 'DRY_RUN:'; printf ' %q' "${cmd[@]}"; echo
        continue
    fi
    if [ "$resume" != - ] && [ ! -f "$resume" ]; then
        echo "run $n $tag klsoap skipped: no $resume"
        FAILED=1
        continue
    fi
    printf 'cmd %s %s' "$n" "$tag"; printf ' %q' "${cmd[@]}"; echo
    code=0
    "${cmd[@]}" < /dev/null || code=$?
    echo "run $n $tag klsoap exit $code"
    [ "$code" -eq 0 ] || FAILED=1
done

ccmd=("$PY" "$DIR/p3c7_j3_compare.py" "$JOBID" "$JOB1")
if [ -n "${DRY_RUN:-}" ]; then
    printf 'DRY_RUN:'; printf ' %q' "${ccmd[@]}"; echo
    echo "DRY_RUN: nothing was run"
else
    printf 'cmd compare'; printf ' %q' "${ccmd[@]}"; echo
    code=0
    "${ccmd[@]}" < /dev/null || code=$?
    echo "compare exit $code"
    [ "$code" -eq 0 ] || FAILED=1
fi
exit $FAILED
