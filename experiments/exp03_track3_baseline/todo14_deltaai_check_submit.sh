#!/bin/bash
# exp03 TODO14 (Figure C, todo/todo14.md sec. 11), spec 16-2 sec. 7: submits the DeltaAI check job
# todo14_deltaai_check.sbatch from a DeltaAI login node, in the root of ~/soap-cbs-figc:
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo14_deltaai_check_submit.sh main|rerun_a
#   main     job exp03-todo14-dcheck,    seed 0, --time=12:45:00, CAP_MIN=765
#   rerun_a  job exp03-todo14-dcheck-r1, seed 1, --time=03:15:00, CAP_MIN=195 (only after the user's approval and the
#            budget check of D6, when check 4 of main is unconfirmed; spec 16-2 sec. 3-6)
# Refused (exit 2, nothing submitted): the current folder is not the root of $HOME/soap-cbs-figc, or not clean, or
# HEAD is not in origin/main; uname -m is not aarch64; PROJECT is not set; this shell has a variable the job refuses
# (E1's R7: TORCHDYNAMO_*, TORCH_COMPILE_*, TORCHINDUCTOR_*, NVIDIA_TF32_OVERRIDE, WANDB_MODE, PYTHONPATH) or one the
# job would read as its input through --export=ALL (SWEEP_*, MUONH_*, PROBE_*, CMP_*, CUBLAS_WORKSPACE_CONFIG,
# TRITON_CACHE_DIR (spec 16-2 revision 1), SUBMIT_COMMIT, CAP_MIN, DCHECK_*); a job of the same name is in the queue;
# WANT_PY does not run.
# Shown before the answer (D6): HEAD, squeue --me, the bjyc-dtai-gh line of accounts, the GPU hours E1 used (sacct from
# 2026-12-01, jobs named exp03-todo13-*), the GPU hours Figure C used on DeltaAI (sacct from 2026-12-05, jobs named
# exp03-todo14-*), the sum of the time limits of Figure C's running and waiting jobs, this job's --time, the left side
# L = max(0, 300 - E1 used) + Figure C used + Figure C's limits + this --time (GPU hours), and the sbatch line. The tool
# does not compare L with the remaining hours (the form of accounts is not checked, E16): the user pastes the DRY_RUN
# output into the chat, where L <= remaining is checked. No loss value is shown. DRY_RUN=1 stops there and submits
# nothing; otherwise one line is read and only "yes" submits.
set -uo pipefail
# --- the DeltaAI table (spec 16-2 sec. 7; the job holds the same Python and arch) ---
WANT_TREE=soap-cbs-figc
WANT_ARCH=aarch64
WANT_PY=/projects/bjyc/ihasegawa/envs/soap/bin/python
ACCOUNT=bjyc-dtai-gh
E1_SINCE=2026-12-01
FIGC_SINCE=2026-12-05
E1_HOURS=300
# --- end of the DeltaAI table ---
JOB=experiments/exp03_track3_baseline/todo14_deltaai_check.sbatch
say() {
    echo "figc dcheck submit: $*"
}
fail() {
    echo "figc dcheck submit: ERROR: $*; nothing is submitted" >&2
    exit 2
}
[ $# -eq 1 ] || fail "usage: todo14_deltaai_check_submit.sh main|rerun_a"
SET=$1
case "$SET" in
    main) NAME=exp03-todo14-dcheck SEED=0 TIME=12:45:00 CAP_MIN=765 ;;
    rerun_a) NAME=exp03-todo14-dcheck-r1 SEED=1 TIME=03:15:00 CAP_MIN=195 ;;
    *) fail "usage: todo14_deltaai_check_submit.sh main|rerun_a (not '$SET')" ;;
esac

# 1. the tree
TOP=$(git rev-parse --show-toplevel 2> /dev/null) || fail "the current folder is not in a git repository"
WANT=$(cd "$HOME/$WANT_TREE" 2> /dev/null && pwd -P || true)
[ -n "$WANT" ] && [ "$(pwd -P)" = "$WANT" ] && [ "$(cd "$TOP" && pwd -P)" = "$WANT" ] \
    || fail "the current folder is not the root of \$HOME/$WANT_TREE"
STATUS=$(git --no-optional-locks status --porcelain 2> /dev/null) || fail "git status fails"
[ -z "$STATUS" ] || fail "the working tree is not clean"
HEAD=$(git --no-optional-locks rev-parse HEAD 2> /dev/null) || fail "git rev-parse HEAD fails"
[[ $HEAD =~ ^[0-9a-f]{40}$ ]] || fail "HEAD is not a full commit hash"
git --no-optional-locks merge-base --is-ancestor "$HEAD" origin/main 2> /dev/null \
    || fail "HEAD $HEAD is not in origin/main (only reviewed and merged code is submitted)"
say "tree: the root of \$HOME/$WANT_TREE, clean, HEAD $HEAD (in origin/main)"
# 2. the cluster
GOT_ARCH=$(uname -m 2> /dev/null || true)
[ "$GOT_ARCH" = "$WANT_ARCH" ] || fail "uname -m is '$GOT_ARCH', not $WANT_ARCH"
say "uname -m $GOT_ARCH"
[ -n "${PROJECT:-}" ] || fail "PROJECT is not set"
# 3. the variables of this shell that --export=ALL would pass on
REFUSED='^(TORCHDYNAMO_|TORCH_COMPILE_|TORCHINDUCTOR_|NVIDIA_TF32_OVERRIDE$|WANDB_MODE$|PYTHONPATH$'
REFUSED+='|SWEEP_|MUONH_|PROBE_|CMP_|CUBLAS_WORKSPACE_CONFIG$|TRITON_CACHE_DIR$|SUBMIT_COMMIT$|CAP_MIN$|DCHECK_)'
LEFT=$(compgen -e | grep -E "$REFUSED" || true)
[ -z "$LEFT" ] || fail "this shell has $(echo $LEFT), which --export=ALL would pass on to the job; unset it"
say "the variables the job refuses or reads: none in this shell"
[ -x "$WANT_PY" ] && "$WANT_PY" -c "" > /dev/null 2>&1 || fail "$WANT_PY does not run"

# 4. the queue
QUEUE=$(squeue --me -h -o "%j %l" 2> /dev/null) || fail "squeue --me cannot be read"
seconds() {  # Slurm time [D-][H:]MM:SS in seconds, or nothing
    if [[ $1 =~ ^(([0-9]+)-)?(([0-9]+):)?([0-9]+):([0-9]{2})$ ]]; then
        echo $(( 10#${BASH_REMATCH[2]:-0} * 86400 + 10#${BASH_REMATCH[4]:-0} * 3600 + 10#${BASH_REMATCH[5]} * 60
                 + 10#${BASH_REMATCH[6]} ))
    fi
}
QUEUED_S=0
QUEUED_N=0
while read -r qname qlimit; do
    [ -n "$qname" ] || continue
    [ "$qname" != "$NAME" ] || fail "a job named $NAME is in the queue"
    case "$qname" in
        exp03-todo14-*)
            s=$(seconds "$qlimit")
            [ -n "$s" ] || fail "the time limit '$qlimit' of $qname cannot be read"
            QUEUED_S=$((QUEUED_S + s))
            QUEUED_N=$((QUEUED_N + 1)) ;;
    esac
done <<< "$QUEUE"

# 5. what is shown before the answer (D6)
echo "HEAD $HEAD"
echo "squeue --me:"
squeue --me 2>&1 | sed 's/^/  /'
echo "accounts ($ACCOUNT):"
ACC=$(accounts 2>&1 | grep -F -- "$ACCOUNT" || true)
echo "  ${ACC:-the line of $ACCOUNT is not shown}"
used() {  # <since> <job name prefix>: "<jobs> <seconds>" of the jobs of that name in sacct from that day
    local rows
    rows=$(sacct -X -n -P -S "$1" -o JobName,ElapsedRaw 2> /dev/null) || return 1
    printf '%s\n' "$rows" | awk -F'|' -v p="$2" 'index($1, p) == 1 { n++; s += $2 } END { printf "%d %d\n", n, s }'
}
E1_USED=$(used "$E1_SINCE" exp03-todo13-) || fail "sacct cannot be read"
FIGC_USED=$(used "$FIGC_SINCE" exp03-todo14-) || fail "sacct cannot be read"
read -r E1_N E1_S <<< "$E1_USED"
read -r FIGC_N FIGC_S <<< "$FIGC_USED"
TIME_S=$(seconds "$TIME")
D6_AWK='{ e1 = $1 / 3600; fc = $2 / 3600; q = $3 / 3600; t = $4 / 3600; keep = $5 - e1; if (keep < 0) keep = 0
          printf "D6: L = max(0, %d - %.2f) + %.2f + %.2f + %.2f = %.2f GPU hours\n", $5, e1, fc, q, t, keep + fc + q + t }'
printf 'E1 used (sacct from %s, jobs named exp03-todo13-*): %d jobs, %.2f GPU hours\n' "$E1_SINCE" "$E1_N" \
    "$(awk -v s="$E1_S" 'BEGIN { printf "%.6f", s / 3600 }')"
printf 'Figure C used on DeltaAI (sacct from %s, jobs named exp03-todo14-*): %d jobs, %.2f GPU hours\n' "$FIGC_SINCE" \
    "$FIGC_N" "$(awk -v s="$FIGC_S" 'BEGIN { printf "%.6f", s / 3600 }')"
printf "Figure C's running and waiting jobs (squeue --me, exp03-todo14-*): %d jobs, time limits %.2f GPU hours\n" \
    "$QUEUED_N" "$(awk -v s="$QUEUED_S" 'BEGIN { printf "%.6f", s / 3600 }')"
printf 'this job: --time=%s, %.2f GPU hours\n' "$TIME" "$(awk -v s="$TIME_S" 'BEGIN { printf "%.6f", s / 3600 }')"
echo "$E1_S $FIGC_S $QUEUED_S $TIME_S $E1_HOURS" | awk "$D6_AWK"
echo "D6: compare L with the remaining hours of the $ACCOUNT line above (spec 16-2 sec. 7, E16); E1's $E1_HOURS hours are kept"
EXPORT="ALL,SUBMIT_COMMIT=$HEAD,CAP_MIN=$CAP_MIN,DCHECK_SET=$SET,DCHECK_SEED=$SEED"
# not named LINES or COLUMNS: bash 5 writes the terminal's size into them (checkwinsize; spec 15-1 rev. 2)
SB_LINE=$(printf '%q ' --job-name="$NAME" --time="$TIME" --comment="$HEAD figc dcheck $SET" \
    --output=logs/%x-%j.out --export="$EXPORT" "$JOB")
SB_LINE=${SB_LINE% }
PREFIX=
[ -z "${DRY_RUN:-}" ] || PREFIX="DRY_RUN: "
echo "${PREFIX}sbatch $SB_LINE"
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: nothing was submitted"
    exit 0
fi
printf 'submit the job above? type yes: '
read -r ANSWER || ANSWER=
[ "$ANSWER" = yes ] || { echo "not submitted"; exit 0; }
[ -d logs ] || mkdir logs || fail "logs cannot be made"
eval "ARGS=($SB_LINE)"
sbatch "${ARGS[@]}" || { echo "figc dcheck submit: ERROR: sbatch failed" >&2; exit 2; }
