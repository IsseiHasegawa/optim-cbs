#!/bin/bash
# exp02 probe 9A: submits the cost and variance jobs from a Bridges-2 login node (spec 9-1 sec. 4.7, 6 and 13).
#   [DRY_RUN=1] bash experiments/exp02_probe/probe_9a_submit.sh [<method> ...]   (no method: all four)
# Before anything is submitted it prints HEAD and refuses (exit 1) if the tree is not clean, if scripts/ or third_party/
# differ from f54abb7, if experiments/exp01_pilot/p3c7_runs.py (the source of the GPU T2 arguments) differs from
# 5aa8058, if any exp02- job is in the queue in any state, if a checkpoint of a listed method (probe_9a_runs.py
# checkpoints) is absent, or if probe_9a.py --check-only fails for a listed method's process 2 or process 1 (spec 9-1
# sec. 14 S2: the checks that need no GPU, on this login node). It prints the estimate, the cap and the --time of each
# job and the row
# total: the SU of every sacct row since 2026-10-22 whose JobName starts with exp02- (elapsed x 2, every state) plus the
# caps of the planned jobs, which must be <= 360 SU (protocol sec. 13.1 "Checkpoint と state 介入"); otherwise it
# refuses. Budget layer 1 (spent + running caps + planned caps + reserve 295 SU <= remaining, from projects) is checked
# in the chat before the submission. It does not fetch or pull. DRY_RUN=1 prints the sbatch commands instead of running
# them (the checks and the total still apply). Run from the repository root (~/soap-cbs): the jobs run there, and Slurm
# writes their logs to logs/.
set -euo pipefail
usage() {
    echo "usage: [DRY_RUN=1] bash experiments/exp02_probe/probe_9a_submit.sh [adamw|soap|muon|klsoap ...]" >&2
    exit 1
}
METHODS=("$@")
[ ${#METHODS[@]} -gt 0 ] || METHODS=(adamw soap muon klsoap)
SEEN=" "
for m in "${METHODS[@]}"; do
    case "$m" in adamw | soap | muon | klsoap) ;; *) usage ;; esac
    [[ $SEEN != *" $m "* ]] || usage
    SEEN="$SEEN$m "
done
[ -f scripts/train.py ] || { echo "run from the repository root (~/soap-cbs)" >&2; exit 1; }
# Slurm does not create the directory of --output=logs/%x-%j.out; a job whose log cannot be written loses it.
[ -d logs ] || { echo "logs/ is missing at the repository root; create it with: mkdir logs" >&2; exit 1; }
DIR=experiments/exp02_probe
PY=$PROJECT/envs/soap/bin/python
SACCT_START=2026-10-22  # probe_9a_runs.SACCT_START

echo "HEAD $(git --no-optional-locks log -1 --format='%H %cd')"
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; nothing is submitted" >&2
    echo "$STATUS" >&2
    exit 1
fi
if ! git --no-optional-locks diff --quiet f54abb7 -- scripts third_party; then
    echo "ERROR: scripts/ or third_party/ differ from f54abb7; nothing is submitted" >&2
    exit 1
fi
if ! git --no-optional-locks diff --quiet 5aa8058 -- experiments/exp01_pilot/p3c7_runs.py; then
    echo "ERROR: experiments/exp01_pilot/p3c7_runs.py differs from 5aa8058; nothing is submitted" >&2
    exit 1
fi
QUEUE=$(squeue --me -o "%.10i %.24j %.8T %.10M")  # no user column (presentation recording, notebook 2026-10-20)
echo "$QUEUE"
if echo "$QUEUE" | awk 'NR > 1 && $2 ~ /^exp02-/ { found = 1 } END { exit !found }'; then
    echo "ERROR: an exp02- job is in the queue (any state); nothing is submitted" >&2
    exit 1
fi
for m in "${METHODS[@]}"; do
    if ! CKPTS=$("$PY" "$DIR/probe_9a_runs.py" checkpoints "$m"); then
        echo "ERROR: probe_9a_runs.py checkpoints $m failed; nothing is submitted" >&2
        exit 1
    fi
    while IFS= read -r path; do
        if [ ! -f "$path" ]; then
            echo "ERROR: checkpoint $path is missing; nothing is submitted" >&2
            exit 1
        fi
        echo "checkpoint $m $path"
    done <<< "$CKPTS"
done
# The checks of probe_9a.py that need no GPU, with the job's own arguments (DRY_RUN too).
for m in "${METHODS[@]}"; do
    for p in 2 1; do
        if ! ARGV=$("$PY" "$DIR/probe_9a_runs.py" checkargv "$p" "$m"); then
            echo "ERROR: probe_9a_runs.py checkargv $p $m failed; nothing is submitted" >&2
            exit 1
        fi
        CHECK=()
        while IFS= read -r arg; do
            CHECK+=("$arg")
        done <<< "$ARGV"
        printf 'check %s process %s:' "$m" "$p"; printf ' %q' "${CHECK[@]}"; echo
        if ! "${CHECK[@]}" < /dev/null; then
            echo "ERROR: probe_9a.py --check-only failed for $m process $p (see above); nothing is submitted" >&2
            exit 1
        fi
    done
done
# Every state counts (a cancelled or resubmitted job used SU too).
if ! SACCT=$(sacct -X -P -n -S "$SACCT_START" -o JobID,JobName,State,Elapsed); then
    echo "ERROR: sacct failed; nothing is submitted" >&2
    exit 1
fi
code=0
PLAN=$(printf '%s\n' "$SACCT" | "$PY" "$DIR/probe_9a_runs.py" plan "${METHODS[@]}" 2>&1) || code=$?
printf '%s\n' "$PLAN" | grep -v '^submit ' || true
echo "REMINDER: budget layer 1 (spent + running caps + planned caps + reserve 295 SU <= remaining, from projects)" \
     "is checked in the chat before the submission"
if [ "$code" -ne 0 ]; then
    echo "ERROR: probe_9a_runs.py plan refused (see above); nothing is submitted" >&2
    exit 1
fi
CMDS=()
while read -r word name wall rest; do
    m=${name#exp02-probe-9A-}
    if [ "$word" != submit ] || [ "$name" != "exp02-probe-9A-$m" ] || [[ $SEEN != *" $m "* ]] \
            || ! [[ $wall =~ ^[0-9]{2}:[0-9]{2}:00$ ]] || [ -n "$rest" ]; then
        echo "ERROR: probe_9a_runs.py plan gave a malformed submit line; nothing is submitted" >&2
        exit 1
    fi
    CMDS+=("$name $wall $m")
done < <(printf '%s\n' "$PLAN" | grep '^submit ')
if [ ${#CMDS[@]} -ne ${#METHODS[@]} ]; then
    echo "ERROR: probe_9a_runs.py plan gave ${#CMDS[@]} submit lines for ${#METHODS[@]} methods; nothing is submitted" >&2
    exit 1
fi
FAILED=0
for c in "${CMDS[@]}"; do
    read -r name wall m <<< "$c"
    cmd=(sbatch --job-name "$name" --time "$wall" "$DIR/probe_9a.sbatch" "$m")
    if [ -n "${DRY_RUN:-}" ]; then
        printf 'DRY_RUN:'; printf ' %q' "${cmd[@]}"; echo
        continue
    fi
    if ! out=$("${cmd[@]}" < /dev/null); then
        echo "ERROR: sbatch failed for $name" >&2
        FAILED=1
        continue
    fi
    if [[ $out =~ ^Submitted\ batch\ job\ ([0-9]+) ]]; then
        echo "$name ${BASH_REMATCH[1]}"
    else
        echo "ERROR: $name: unexpected sbatch output '$out' (the job may be queued)" >&2
        FAILED=1
    fi
done
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: nothing was submitted"
fi
exit $FAILED
