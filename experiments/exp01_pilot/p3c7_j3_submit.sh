#!/bin/bash
# exp01 pilot P3-C7 job 3 (P3C7-C2): submits job 3 from a Bridges-2 login node (spec 3-18 sec. 3.3, with the
# implementation-plan review of 2026-10-22).
#   bash experiments/exp01_pilot/p3c7_j3_submit.sh [<job 1 id>]   job 1's id from sacct (given explicitly when sacct has
#                                                                 several job-1 rows)
# Before anything is submitted it prints HEAD and refuses (exit 1) if the tree is not clean, if scripts/ or
# third_party/ differ from f54abb7, if p3c7_runs.py, p3c7_compare.py or p3c7_check.py differ from 5aa8058, if any exp01-
# job is in the queue in any state, or if the final P5 verdict results/p5_verdict.json is not committed with stage 2 and
# verdict COMPLETE or FAIL (p3c7_runs.py p5). It does not fetch or pull. Job 1's id comes from sacct (p3c7_runs.py job1)
# and job 1 must have ended; DRY_RUN goes on with the placeholder <job1id> when sacct has no job-1 row. The budget (pilot
# rule 125 SU, spec 3-18 sec. 4) is computed by p3c7_j3_runs.py budget from sacct; each term is printed and a refusal
# submits nothing. DRY_RUN=1 prints the sbatch command instead of running it (the checks and the budget still apply).
# Run from the repository root (~/soap-cbs): the job runs there, and Slurm writes its log to logs/.
set -euo pipefail
usage() {
    echo "usage: [DRY_RUN=1] bash experiments/exp01_pilot/p3c7_j3_submit.sh [<job 1 id>]" >&2
    exit 1
}
[ $# -le 1 ] || usage
GIVEN=${1:-}
[ -z "$GIVEN" ] || [[ $GIVEN =~ ^[1-9][0-9]*$ ]] || usage
[ -f scripts/train.py ] || { echo "run from the repository root (~/soap-cbs)" >&2; exit 1; }
# Slurm does not create the directory of --output=logs/%x-%j.out; a job whose log cannot be written loses it.
[ -d logs ] || { echo "logs/ is missing at the repository root; create it with: mkdir logs" >&2; exit 1; }
DIR=experiments/exp01_pilot
PY=$PROJECT/envs/soap/bin/python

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
        echo "ERROR: scripts/ or third_party/ differ from f54abb7; nothing is submitted" >&2
        exit 1
    fi
    if ! git --no-optional-locks diff --quiet 5aa8058 -- "$DIR/p3c7_runs.py" "$DIR/p3c7_compare.py" "$DIR/p3c7_check.py"; then
        echo "ERROR: p3c7_runs.py, p3c7_compare.py or p3c7_check.py differ from 5aa8058; nothing is submitted" >&2
        exit 1
    fi
    queue=$(squeue --me -o "%.10i %.24j %.8T %.10M")  # no user column (presentation recording, notebook 2026-10-20)
    echo "$queue"
    if echo "$queue" | awk 'NR > 1 && $2 ~ /^exp01-/ { found = 1 } END { exit !found }'; then
        echo "ERROR: an exp01- job is in the queue (any state); nothing is submitted" >&2
        exit 1
    fi
    if ! "$PY" "$DIR/p3c7_runs.py" p5; then
        echo "ERROR: the final P5 verdict is not committed (see above); nothing is submitted" >&2
        exit 1
    fi
}

checks
# Every state counts (a cancelled or resubmitted job used SU too; spec 3-18 sec. 4).
if ! SACCT=$(sacct -X -P -n -S 2026-10-20 -o JobID,JobName,State,Elapsed); then
    echo "ERROR: sacct failed; nothing is submitted" >&2
    exit 1
fi
if J1=$(printf '%s\n' "$SACCT" | "$PY" "$DIR/p3c7_runs.py" job1 ${GIVEN:+"$GIVEN"}); then
    echo "job 1: $J1"
elif [ -n "${DRY_RUN:-}" ] && [ -z "$GIVEN" ] && ! grep -q '|exp01-P3C7-j1|' <<< "$SACCT"; then
    J1="<job1id>"
    echo "DRY_RUN: no exp01-P3C7-j1 job in sacct; job 1's id is shown as $J1"
else
    echo "ERROR: job 1's id (see above); nothing is submitted" >&2
    exit 1
fi
code=0
PLAN=$(printf '%s\n' "$SACCT" | "$PY" "$DIR/p3c7_j3_runs.py" budget) || code=$?
printf '%s\n' "$PLAN" | grep -v '^submit ' || true
echo "REMINDER: job 3 only after P3C7-C2 is committed and the user has allowed it"
if [ "$code" -ne 0 ]; then
    echo "ERROR: p3c7_j3_runs.py budget refused (see above); nothing is submitted" >&2
    exit 1
fi
read -r word name wall rest <<< "$(printf '%s\n' "$PLAN" | grep '^submit ')"
if [ "$word" != submit ] || [ "$name" != exp01-P3C7-j3 ] || ! [[ $wall =~ ^[0-9]{2}:[0-9]{2}:00$ ]] || [ -n "$rest" ]; then
    echo "ERROR: p3c7_j3_runs.py budget gave no submit line for job 3; nothing is submitted" >&2
    exit 1
fi
cmd=(sbatch --job-name "$name" --time "$wall" "$DIR/p3c7_j3.sbatch" "$J1")
if [ -n "${DRY_RUN:-}" ]; then
    printf 'DRY_RUN:'; printf ' %q' "${cmd[@]}"; echo
    echo "DRY_RUN: nothing was submitted"
    exit 0
fi
out=$("${cmd[@]}" < /dev/null) || { echo "ERROR: sbatch failed for $name" >&2; exit 1; }
if [[ $out =~ ^Submitted\ batch\ job\ ([0-9]+) ]]; then
    echo "$name ${BASH_REMATCH[1]}"
else
    echo "ERROR: $name: unexpected sbatch output '$out' (the job may be queued)" >&2
    exit 1
fi
