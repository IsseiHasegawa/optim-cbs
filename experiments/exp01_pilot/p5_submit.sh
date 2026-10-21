#!/bin/bash
# exp01 pilot P5: submits the P5 jobs from a Bridges-2 login node (spec 5-1 sec. 4, with sec. 10).
#   bash experiments/exp01_pilot/p5_submit.sh first                        the 8 first runs (README 1208)
#   bash experiments/exp01_pilot/p5_submit.sh u8x <U>                      U at 8x, only after p5_check.py --stage 1
#                                                                          said "U at 8x: due, U = <U>"
#   bash experiments/exp01_pilot/p5_submit.sh re <method> <B> FLAG         a rerun, after the user's approval
#   bash experiments/exp01_pilot/p5_submit.sh s1 <run_id> FLAG             the step-1 evaluation alone of a B = 256
#                                                                          run, after the user's approval
#   FLAG = --u8x-due <U> (stage 1 said "U at 8x: due, U = <U>") or --u8x-not-due
# Before anything is submitted it prints HEAD and refuses (exit 1) if the tree is not clean, if scripts/ or
# third_party/ differ from f54abb7, or if an exp01- job is in the queue in any state (squeue --me; running, pending,
# configuring, completing, ...: the user's decision, spec 5-1 sec. 11). It does not fetch or pull: every P5 job runs
# from the commit of the first P5 submission (README 1220, 1300).
# The budget rules (pilot 125 SU, P5 34 SU, spec 5-1 sec. 4) are computed by p5_runs.py budget from sacct; each term
# is printed and a refusal submits nothing. first and u8x skip a job whose name is already in sacct (spec 5-1 sec. 10).
# Prints "<job-name> <job id>" per submitted job and stops at the first sbatch that fails (the jobs already submitted
# stay queued). DRY_RUN=1 prints the sbatch commands instead of running them (the checks and the budget still apply).
# Run from the repository root (~/soap-cbs): the jobs run there, and Slurm writes their logs to logs/.
set -euo pipefail
usage() {
    echo "usage: [DRY_RUN=1] bash experiments/exp01_pilot/p5_submit.sh first | u8x <U> |" \
         "re <method> <B> (--u8x-due <U> | --u8x-not-due) | s1 <run_id> (--u8x-due <U> | --u8x-not-due)" >&2
    exit 1
}
[ $# -ge 1 ] || usage
[ -f scripts/train.py ] || { echo "run from the repository root (~/soap-cbs)" >&2; exit 1; }
# Slurm does not create the directory of --output=logs/%x-%j.out; a job whose log cannot be written loses it.
[ -d logs ] || { echo "logs/ is missing at the repository root; create it with: mkdir logs" >&2; exit 1; }
DIR=experiments/exp01_pilot
PY=$PROJECT/envs/soap/bin/python
flag_ok() {  # flag_ok <arguments after the run>: exactly --u8x-not-due, or --u8x-due <number>
    { [ $# -eq 1 ] && [ "$1" = --u8x-not-due ]; } ||
        { [ $# -eq 2 ] && [ "$1" = --u8x-due ] && [[ $2 =~ ^[1-9][0-9]*$ ]]; }
}
case $1 in  # nothing else reaches p5_runs.py (an option there would change the rows and --time)
    first) [ $# -eq 1 ] || usage ;;
    u8x) { [ $# -eq 2 ] && [[ $2 =~ ^[1-9][0-9]*$ ]]; } || usage ;;  # no leading zero ("U = 01024")
    re) { [ $# -ge 4 ] && [[ $2 =~ ^[a-z]+$ ]] && [[ $3 =~ ^[1-9][0-9]*$ ]] && flag_ok "${@:4}"; } || usage ;;
    s1) { [ $# -ge 3 ] && [[ $2 =~ ^exp01-pilot-P5_[A-Za-z0-9._-]+$ ]] && flag_ok "${@:3}"; } || usage ;;
    *) usage ;;
esac

checks() {
    echo "HEAD $(git --no-optional-locks log -1 --format='%H %cd')"
    local status queue
    status=$(git --no-optional-locks status --porcelain)
    if [ -n "$status" ]; then
        echo "ERROR: working tree is not clean; nothing is submitted" >&2
        echo "$status" >&2
        exit 1
    fi
    if ! git --no-optional-locks diff --quiet f54abb7 -- scripts third_party; then
        echo "ERROR: scripts/ or third_party/ differ from f54abb7 (README 1199); nothing is submitted" >&2
        exit 1
    fi
    queue=$(squeue --me -o "%.10i %.24j %.8T %.10M")  # no user column (presentation recording, notebook 2026-10-20)
    echo "$queue"
    if echo "$queue" | awk 'NR > 1 && $2 ~ /^exp01-/ { found = 1 } END { exit !found }'; then
        echo "ERROR: an exp01- job is in the queue (any state); nothing is submitted" >&2
        exit 1
    fi
}

submit() {  # submit <job name> <sbatch arguments...>
    local name=$1
    shift
    if [ -n "${DRY_RUN:-}" ]; then
        printf 'DRY_RUN:'; printf ' %q' sbatch "$@"; echo
        return 0
    fi
    local out
    # stdin from /dev/null: the job list is read from stdin by the loop below.
    out=$(sbatch "$@" < /dev/null) || { echo "ERROR: sbatch failed for $name; nothing more is submitted" >&2; exit 1; }
    if [[ $out =~ ^Submitted\ batch\ job\ ([0-9]+) ]]; then
        echo "$name ${BASH_REMATCH[1]}"
    else
        echo "ERROR: $name: unexpected sbatch output '$out' (the job may be queued); nothing more is submitted" >&2
        exit 1
    fi
}

checks
# Every state counts (a cancelled or resubmitted job used SU too; spec 5-1 sec. 4).
if ! SACCT=$(sacct -X -P -n -S 2026-10-20 -o JobID,JobName,State,Elapsed); then
    echo "ERROR: sacct failed; nothing is submitted" >&2
    exit 1
fi
code=0
PLAN=$(printf '%s\n' "$SACCT" | "$PY" "$DIR/p5_runs.py" budget "$@") || code=$?
printf '%s\n' "$PLAN" | grep -v '^submit ' || true
case $1 in
    first) echo "storage: ~85 GB of P5 checkpoints on Ocean (README 1339); check the free space with projects" ;;
    u8x) echo "REMINDER: submit only after p5_check.py --stage 1 said 'U at 8x: due, U = $2'; stage 2 checks the" \
              "runs' B against U. If this refuses on budget, record u8x_budget = refused in p5_user_decisions.tsv"
         echo "storage: ~42.5 GB more checkpoints on Ocean (README 1339); check the free space with projects" ;;
    re|s1) echo "REMINDER: only after the user's approval, recorded in the notebook and in p5_user_decisions.tsv" \
                "(rerun_<run_id> or s1_<run_id> = approved)" ;;
esac
if [ "$code" -ne 0 ]; then
    echo "ERROR: p5_runs.py budget refused (see above); nothing is submitted" >&2
    exit 1
fi
while read -r word name wall args; do
    [ "$word" = submit ] || continue
    read -r -a a <<< "$args"
    submit "$name" --job-name "$name" --time "$wall" "$DIR/p5_train.sbatch" "${a[@]}"
done <<< "$PLAN"
[ -z "${DRY_RUN:-}" ] || echo "DRY_RUN: nothing was submitted"
