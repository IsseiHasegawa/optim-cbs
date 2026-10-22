#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
# exp01 pilot P3-C7 check, with save/resume in the decay: README "P3-C7 GPU check, with save/resume in the decay:
# setup", pre-registered in commit 3526e94 (merge 3d0ff90); spec 3-9 sec. 3.2, with the implementation-plan review of
# sec. 9. Submitted by p3c7_submit.sh as
#   sbatch --job-name exp01-P3C7-j<job> --time <hh:mm:00> p3c7.sbatch <job> [<job 1 id>]
# job 0: one run of 40 updates per method (tag J0); job 1: R0, R1, R2, R3 per method, then p3c7_compare.py; job 2
# (job 1's id as argument: R4 resumes job 1's R1, and the comparison reads job 1's R0 and R1): R4, R5 per method, then
# p3c7_compare.py. The runs, their order and their train.py commands come from p3c7_runs.py (runs, argv).
# Before each run "cmd <n> <tag> <the train.py command, printf %q>", after it "run <n> <tag> <method> exit <code>"; a
# run whose resume source is missing prints "run <n> <tag> <method> skipped: no <path>" instead. A failed run does not
# stop the job. Jobs 1 and 2 end with "cmd compare <command>" and "compare exit <code>". The job exits 1 if a run
# failed or was skipped or the comparison did not exit 0. scripts/ and third_party/ must equal f54abb7: checked before
# anything runs (exit 2). --no-requeue: a requeued job keeps its id, so its runs would stop on the existing ledger
# files. DRY_RUN=1 prints the commands; it runs nothing and creates no file or directory (job 2 without job 1's id:
# the placeholder <job1id>). logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
usage() {
    echo "usage: sbatch --job-name exp01-P3C7-j<job> --time <hh:mm:00> $0 0 | 1 | 2 <job 1 id>" >&2
    exit 1
}
[ $# -ge 1 ] && [ $# -le 2 ] || usage
JOB=$1 JOB1=${2:-}
case $JOB in
    0|1) [ -z "$JOB1" ] || usage ;;
    2) if [ -z "$JOB1" ] && [ -n "${DRY_RUN:-}" ]; then
           JOB1="<job1id>"
       fi
       [[ $JOB1 =~ ^[1-9][0-9]*$ ]] || [ "$JOB1" = "<job1id>" ] || usage ;;
    *) usage ;;
esac
NAME=exp01-P3C7-j$JOB
if [ -z "${DRY_RUN:-}" ] && [ "${SLURM_JOB_NAME:-}" != "$NAME" ]; then
    echo "ERROR: job name '${SLURM_JOB_NAME:-}' is not $NAME; submit with p3c7_submit.sh" >&2
    exit 1
fi
if [ -z "${DRY_RUN:-}" ] && [ "$JOB1" = "<job1id>" ]; then
    echo "ERROR: job 2 needs job 1's id" >&2
    exit 1
fi
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
PY=$PROJECT/envs/soap/bin/python
DIR=experiments/exp01_pilot
OUT=$PROJECT/exp01/P3C7
JOBID=${SLURM_JOB_ID:-<jobid>}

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
# The same check in all training jobs (train.py checks the hash of kl_opt.py for KL-SOAP runs).
if [ ! -f third_party/kl_opt.py ]; then
    echo "ERROR: third_party/kl_opt.py missing; fetch it with: $PY scripts/fetch_kl_opt.py" >&2
    exit 1
fi
if ! git --no-optional-locks diff --quiet f54abb7 -- scripts third_party; then
    echo "ERROR: scripts/ or third_party/ differ from f54abb7; refusing to run" >&2
    exit 2
fi
[ -n "${DRY_RUN:-}" ] || mkdir -p "$WANDB_DIR" "$OUT"

# One line per run: n, tag, method, resume source or - (paths under $PROJECT).
if ! RUNS=$("$PY" "$DIR/p3c7_runs.py" runs "$JOB" "$JOBID" ${JOB1:+"$JOB1"}); then
    echo "ERROR: p3c7_runs.py runs $JOB failed" >&2
    exit 1
fi
LINES=()
while IFS= read -r line; do
    LINES+=("$line")
done <<< "$RUNS"
FAILED=0
for line in "${LINES[@]}"; do
    IFS=$'\t' read -r n tag method resume <<< "$line"
    if ! ARGV=$("$PY" "$DIR/p3c7_runs.py" argv "$JOB" "$n" "$JOBID" ${JOB1:+"$JOB1"}); then
        echo "ERROR: p3c7_runs.py argv $JOB $n failed" >&2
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
        echo "run $n $tag $method skipped: no $resume"
        FAILED=1
        continue
    fi
    printf 'cmd %s %s' "$n" "$tag"; printf ' %q' "${cmd[@]}"; echo
    code=0
    "${cmd[@]}" < /dev/null || code=$?
    echo "run $n $tag $method exit $code"
    [ "$code" -eq 0 ] || FAILED=1
done

if [ "$JOB" != 0 ]; then
    ccmd=("$PY" "$DIR/p3c7_compare.py" "$JOB" "$JOBID" ${JOB1:+"$JOB1"})
    if [ -n "${DRY_RUN:-}" ]; then
        printf 'DRY_RUN:'; printf ' %q' "${ccmd[@]}"; echo
    else
        printf 'cmd compare'; printf ' %q' "${ccmd[@]}"; echo
        code=0
        "${ccmd[@]}" < /dev/null || code=$?
        echo "compare exit $code"
        [ "$code" -eq 0 ] || FAILED=1
    fi
fi
[ -z "${DRY_RUN:-}" ] || echo "DRY_RUN: nothing was run"
exit $FAILED
