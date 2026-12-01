#!/bin/bash
# exp03 TODO13 (E1, todo/todo13.md), spec 15-1 sec. 6: submits E1's jobs of todo13_deltaai_train.sbatch from a DeltaAI
# login node (Terminal 5), in the root of ~/soap-cbs-e1. Spec 15-1 has one mode:
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo13_deltaai_submit.sh dcheck
#   dcheck   the DeltaAI check of todo13 sec. 13, one run per job, seed 0, --time=03:00:00, CAP_MIN=180:
#              chkrec   muonh rec   B 524,288   K 3,250
#              chkdref  muonh dang  B 2,097,152 K 813
# Refused for the whole mode (exit 2, nothing submitted): the current folder is not the root of $HOME/soap-cbs-e1, or
# not clean, or HEAD is not in origin/main; uname -m is not aarch64; PROJECT is not set; this shell has a variable the
# job refuses (R7: TORCHDYNAMO_*, TORCH_COMPILE_*, TORCHINDUCTOR_*, NVIDIA_TF32_OVERRIDE, WANDB_MODE, PYTHONPATH) or one
# the job would read as its input through --export=ALL (SWEEP_*, PROBE_*, CMP_*, T12_*, CUBLAS_WORKSPACE_CONFIG,
# RETRY_OF, SUBMIT_COMMIT, CAP_MIN); the tools cannot read the queue or the ledgers.
# Refused for one test (that test is not submitted, the other may be): a job of its name is in the queue; it has a
# counted run (scripts/track3_e1_dcheck.py, spec 15-1 sec. 7); it has 3 runs, valid and invalid (U12); the ledger's
# train-precheck refuses it. A test with a valid ledger and no counted run is submitted as a retry of its latest valid
# run (RETRY_OF; train-precheck decides whether that run may be retried).
# Shown before the answer: HEAD, squeue --me, the bjyc-dtai-gh line of accounts, the GPU hours E1 used (the sum of the
# elapsed time of the jobs whose name starts with exp03-todo13-, sacct from 2026-12-01) and the sbatch lines. No loss
# value is shown. DRY_RUN=1 stops there and submits nothing; otherwise one line is read and only "yes" submits.
set -uo pipefail
# --- the DeltaAI table (spec 15-1 sec. 4 and 6; the training job holds the same Python and arch) ---
WANT_TREE=soap-cbs-e1
WANT_ARCH=aarch64
WANT_PY=/projects/bjyc/ihasegawa/envs/soap/bin/python
ACCOUNT=bjyc-dtai-gh
E1_SINCE=2026-12-01
# --- end of the DeltaAI table ---
JOB=experiments/exp03_track3_baseline/todo13_deltaai_train.sbatch
TIME=03:00:00
CAP_MIN=180
say() {
    echo "e1 submit: $*"
}
fail() {
    echo "e1 submit: ERROR: $*; nothing is submitted" >&2
    exit 2
}
[ $# -eq 1 ] && [ "${1:-}" = dcheck ] || fail "usage: todo13_deltaai_submit.sh dcheck (spec 15-1 has only dcheck)"
# <test> <setting> <batch tokens> <steps>; method muonh, seed 0
ROWS=("chkrec rec 524288 3250" "chkdref dang 2097152 813")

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
LEDGER_DIR=$PROJECT/ledger/e1/runs
# 3. the variables of this shell that --export=ALL would pass on
REFUSED='^(TORCHDYNAMO_|TORCH_COMPILE_|TORCHINDUCTOR_|NVIDIA_TF32_OVERRIDE$|WANDB_MODE$|PYTHONPATH$'
REFUSED+='|SWEEP_|PROBE_|CMP_|T12_|CUBLAS_WORKSPACE_CONFIG$|RETRY_OF$|SUBMIT_COMMIT$|CAP_MIN$)'
LEFT=$(compgen -e | grep -E "$REFUSED" || true)
[ -z "$LEFT" ] || fail "this shell has $(echo $LEFT), which --export=ALL would pass on to the job; unset it"
say "the variables the job refuses or reads: none in this shell"
[ -x "$WANT_PY" ] || fail "$WANT_PY does not run"

# 4. the queue and the ledgers' state
QUEUE=$(squeue --me -h -o "%j" 2> /dev/null) || fail "squeue --me cannot be read"
STATE=$("$WANT_PY" scripts/track3_e1_dcheck.py status --ledger-dir "$LEDGER_DIR" 2>&1) \
    || fail "scripts/track3_e1_dcheck.py status: $(echo "$STATE" | tail -n 1)"
FIELD_AWK='$1 == t { for (i = 2; i <= NF; i++) if (index($i, k) == 1) print substr($i, length(k) + 1) }'
field() {  # the value of key=<value> in the status line of a test
    printf '%s\n' "$STATE" | awk -v t="test=$1" -v k="$2=" "$FIELD_AWK"
}
# not named LINES: bash 5 writes the terminal's height into LINES and COLUMNS (checkwinsize; spec 15-1 rev. 2)
SUB_LINES=()
for row in "${ROWS[@]}"; do
    read -r T SET B K <<< "$row"
    NAME=exp03-todo13-$T
    if printf '%s\n' "$QUEUE" | grep -qx -- "$NAME"; then
        say "$T: not submitted: a job named $NAME is in the queue"
        continue
    fi
    RUNS=$(field "$T" runs)
    COUNTED=$(field "$T" counted)
    LATEST=$(field "$T" latest_valid_job)
    [[ $RUNS =~ ^[0-9]+$ ]] && [[ $COUNTED =~ ^(yes|no)$ ]] && [[ $LATEST =~ ^(-|[0-9]+)$ ]] \
        || fail "the status of $T cannot be read"
    if [ "$COUNTED" = yes ]; then
        say "$T: not submitted: it has a counted run (spec 15-1 sec. 7)"
        continue
    fi
    if [ "$RUNS" -ge 3 ]; then
        say "$T: not submitted: it has $RUNS runs, valid and invalid; at most 3 (U12)"
        continue
    fi
    RETRY=
    [ "$LATEST" = - ] || RETRY=$LATEST
    PRE=$("$WANT_PY" scripts/track3_e1_ledger.py train-precheck --stage 3 --test "$T" --method muonh --setting "$SET" \
        --seed 0 --batch-tokens "$B" --train-steps "$K" --record-matrix 1 --ledger-dir "$LEDGER_DIR" \
        --retry-of-job "$RETRY" 2>&1)
    if [ $? -ne 0 ]; then
        say "$T: not submitted: train-precheck: $(echo "$PRE" | tail -n 1)"
        continue
    fi
    say "$T: $(echo "$PRE" | tail -n 1)"
    EXPORT="ALL,T12_STAGE=3,T12_TEST=$T,CMP_METHOD=muonh,CMP_SETTING=$SET,CMP_SEED=0,CMP_RECORD_MATRIX=1,T12_B=$B"
    EXPORT+=",T12_K=$K,CAP_MIN=$CAP_MIN,SUBMIT_COMMIT=$HEAD,RETRY_OF=$RETRY"
    L=$(printf '%q ' --job-name="$NAME" --time="$TIME" --comment="$HEAD muonh B$B $T" --output=logs/%x-%j.out \
        --export="$EXPORT" "$JOB")
    SUB_LINES+=("${L% }")
done

# 5. what is shown before the answer
echo "HEAD $HEAD"
echo "squeue --me:"
squeue --me 2>&1 | sed 's/^/  /'
echo "accounts ($ACCOUNT):"
ACC=$(accounts 2>&1 | grep -F -- "$ACCOUNT" || true)
echo "  ${ACC:-the line of $ACCOUNT is not shown}"
USED=$(sacct -X -n -P -S "$E1_SINCE" -o JobName,ElapsedRaw 2> /dev/null) || fail "sacct cannot be read"
USED_AWK='$1 ~ /^exp03-todo13-/ { n++; s += $2 } END { printf "E1 used (sacct from %s, jobs named exp03-todo13-*): '
USED_AWK+='%d jobs, %.2f GPU hours\n", since, n, s / 3600 }'
printf '%s\n' "$USED" | awk -F'|' -v since="$E1_SINCE" "$USED_AWK"
if [ ${#SUB_LINES[@]} -eq 0 ]; then
    say "no test to submit"
    exit 0
fi
PREFIX=
[ -z "${DRY_RUN:-}" ] || PREFIX="DRY_RUN: "
for L in "${SUB_LINES[@]}"; do
    echo "${PREFIX}sbatch $L"
done
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: nothing was submitted"
    exit 0
fi
printf 'submit the jobs above? type yes: '
read -r ANSWER || ANSWER=
[ "$ANSWER" = yes ] || { echo "not submitted"; exit 0; }
[ -d logs ] || mkdir logs || fail "logs cannot be made"
for L in "${SUB_LINES[@]}"; do
    eval "ARGS=($L)"
    sbatch "${ARGS[@]}" || { echo "e1 submit: ERROR: sbatch failed; nothing more is submitted" >&2; exit 2; }
done
