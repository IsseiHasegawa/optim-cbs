#!/bin/bash
# exp03 TODO12 stage 3-1 case C (todo/todo12.md revisions 7 and 8): submits the 20 jobs of case C on Anvil AI from an
# Anvil login node (spec 14-5 sec. 6).
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_s31_anvil_submit.sh <mode> --s2-verdict \
#       experiments/exp03_track3_baseline/results/todo12_s2_check.json
#   all            the 20 points of scripts/track3_cmp_s31_anvil.py plan-all in their order (the 4 checks, then the 8
#                  conditions in U16's order, A first); refused if a valid ledger of case C exists or a job of case C is
#                  in the queue
#   missing        the points with no counted run and no queued job (plan-missing), out of what sec. 6-1 leaves out
#   retry <jobid>  that job's point again with the same settings, only if plan-retry and
#                  track3_cmp_ledger_anvil.py train-precheck --retry-of-job accept it
# Every job is todo12_anvil_train.sbatch with T12_STAGE=3, T12_TEST, CMP_METHOD, CMP_SETTING (rec for anvrec, else
# dang), CMP_SEED=0, CMP_RECORD_MATRIX=1, T12_B, T12_K, CAP_MIN=180, SUBMIT_COMMIT=HEAD, RETRY_OF, CMP_MU and
# CMP_LR_MULT when the plan line gives them, the job name exp03-todo12-s3-<test>, --time=03:00:00 and
# --comment="<HEAD> <method> B<B> <test>".
# Always refused (DRY_RUN too; sec. 6-2): another ClusterName than track3_cmp_ledger_anvil.py train-cluster (anvil); a
# tree that is not $HOME/soap-cbs-muoncmp, not clean, or without logs/; a job running or waiting from this tree that is
# not a TODO12 stage 3 training job whose --comment starts with HEAD; SWEEP_*, PROBE_*, CMP_*, T12_*,
# CUBLAS_WORKSPACE_CONFIG, TORCHDYNAMO_*, TORCH_COMPILE_*, TORCHINDUCTOR_*, NVIDIA_TF32_OVERRIDE, WANDB_MODE,
# PYTHONPATH, RETRY_OF, SUBMIT_COMMIT or CAP_MIN in this shell; the 27 files of revision 7 (7) changed since c3e6025
# or the 4 frozen files since the first submission's commit (frozen-check); no directory $PROJECT/wandb; stage 2's
# verdict untracked, changed or with no pair to go on (U13, V5); THRESHOLD_CONFIRMED of track3_cmp_s31.py not True
# (V1); the replicas or the status of 2026-11-07 made again from them not the record (rebuild-check); the last
# submission passed (deadlines, after the automatic extension; read again after the answer); the cap of 180 SU passed
# (cost; the watch of 38 SU only gives a WARNING).
# Before submitting it prints git status, HEAD, the queue, the ledgers of case C, the 20 points' states (status: no
# loss value; the time rule), the last submission and the cutoff, myquota, the SU (cost), stage 2's verdict and
# THRESHOLD, then asks for "yes" (echo yes | answers it). After the answer it reads the deadlines, the queue and the
# ledgers again and does not submit a point that now has a queued job or a counted run or is left out. The reserve and
# the remaining SU are compared by the user (CLAUDE.md 4.4). DRY_RUN=1 prints the checks and the sbatch commands and
# submits nothing. Run from the repository root (~/soap-cbs-muoncmp); do not pull there while a job of case C waits or
# runs.
set -euo pipefail
usage() {
    echo "usage: [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_s31_anvil_submit.sh all | missing |" \
         "retry <jobid> --s2-verdict <stage 2's verdict JSON>" >&2
    exit 1
}
fail() {
    echo "ERROR: $*; nothing is submitted" >&2
    exit 1
}
[ -f scripts/track3_cmp_ledger.py ] || { echo "run from the repository root (~/soap-cbs-muoncmp)" >&2; exit 1; }
MODE=${1:-}
RETRY_JOB=
case "$MODE" in
    all | missing) shift ;;
    retry)
        [ $# -ge 2 ] && [[ $2 =~ ^[0-9]+$ ]] || usage
        RETRY_JOB=$2
        shift 2 ;;
    *) usage ;;
esac
[ $# -eq 2 ] && [ "$1" = --s2-verdict ] && [ -n "$2" ] || usage
S2_VERDICT=$2
# Read before this script sets any variable of its own (CAP_MIN below is not exported)
REFUSED='^(SWEEP_|PROBE_|CMP_|T12_|CUBLAS_WORKSPACE_CONFIG$|TORCHDYNAMO_|TORCH_COMPILE_|TORCHINDUCTOR_'
REFUSED+='|NVIDIA_TF32_OVERRIDE$|WANDB_MODE$|PYTHONPATH$|RETRY_OF$|SUBMIT_COMMIT$|CAP_MIN$)'
LEFT=$(compgen -e | grep -E "$REFUSED" || true)
[ -z "$LEFT" ] || fail "this shell has $(echo $LEFT), which --export=ALL would pass to the jobs; unset them"
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/soap-cbs-muoncmp" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    fail "the repository is $TOP, not \$HOME/soap-cbs-muoncmp; TODO12 jobs are submitted only from there"
fi
# Slurm does not create the directory of --output=logs/%x-%j.out; a job whose log cannot be written loses it.
[ -d logs ] || fail "logs/ is missing at the repository root; create it with: mkdir logs"
[ -d "${PROJECT:-}/wandb" ] || fail "\$PROJECT/wandb is not a directory; create it with: mkdir -p \$PROJECT/wandb"
DIR=experiments/exp03_track3_baseline
PY=$PROJECT/envs/soap/bin/python
LEDGER_DIR=$PROJECT/ledger/runs
JOB_PREFIX=exp03-todo12-s3-
CASE_NAME='^exp03-todo12-s3-(lr95p1|lr95p2|lr95n1|lr95n2|lr975n1|lr975n2|lr929p1|lr929p2|dref|anvrec)$'
LEDGER=("$PY" scripts/track3_cmp_ledger_anvil.py)
CASE=("$PY" scripts/track3_cmp_s31_anvil.py)
S31=("$PY" scripts/track3_cmp_s31.py)
identity() {  # identity <plan line>: sets ID (the arguments of track3_cmp_ledger_anvil.py train-*) and the line's fields
    read -r M B K T SET MU LRM <<< "$1"
    ID=(--stage 3 --test "$T" --method "$M" --setting "$SET" --seed 0 --batch-tokens "$B" --train-steps "$K"
        --record-matrix 1)
    [ "$MU" = - ] || ID+=(--mu "$MU")
    [ "$LRM" = - ] || ID+=(--lr-mult "$LRM")
}
plan() {  # plan: the lines of the mode's plan now (the notes go to stderr)
    case "$MODE" in
        all | missing) "${CASE[@]}" plan-missing --ledger-dir "$LEDGER_DIR" ;;
        retry) "${CASE[@]}" plan-retry --ledger-dir "$LEDGER_DIR" --job "$RETRY_JOB" ;;
    esac
}
passed() {  # passed: True or False, the last submission against now (deadlines, after the automatic extension)
    printf '%s\n' "$1" | awk '$1 == "LAST_SUBMISSION_PASSED" { print $2 }'
}

# R18 (spec 14-3): the cluster train-start will expect, against this cluster's name (DRY_RUN too)
WANT_CLUSTER=$("${LEDGER[@]}" train-cluster) || fail "track3_cmp_ledger_anvil.py train-cluster failed"
GOT_CLUSTER=$(scontrol show config 2> /dev/null \
    | awk -F= '$1 ~ /^ClusterName[ \t]*$/ { gsub(/[ \t]/, "", $2); print $2 }') || GOT_CLUSTER=
[ -n "$GOT_CLUSTER" ] || fail "scontrol show config gave no ClusterName; the cluster cannot be checked"
[ "$GOT_CLUSTER" = "$WANT_CLUSTER" ] || fail "ClusterName is $GOT_CLUSTER, not $WANT_CLUSTER (spec 14-5 sec. 6-2)"
echo "cluster $GOT_CLUSTER (scontrol show config) = track3_cmp_ledger_anvil.py train-cluster"

HEAD=$(git --no-optional-locks rev-parse HEAD)
echo "HEAD (SUBMIT_COMMIT) $HEAD $(git --no-optional-locks log -1 --format=%cd)"
echo "git status:"
STATUS=$(git --no-optional-locks status --porcelain)
echo "${STATUS:-  (clean)}"
[ -z "$STATUS" ] || fail "working tree is not clean"
echo "queue (squeue -u $USER -h -o \"%i %j %Z %k\"; stream K's jobs included, 12 GPUs per user):"
QUEUE=$(squeue -u "$USER" -h -o "%i %j %Z %k")
echo "${QUEUE:-  (empty)}"
echo "the GPUs of this user's jobs (at most 12 at once, stream K's included; shown only):"
echo "  squeue -u $USER -h -o \"%i %j %T %b %C\" (gres, CPUs):"
GPUS=$(squeue -u "$USER" -h -o "%i %j %T %b %C" 2>&1) || GPUS="(squeue failed: $GPUS)"
echo "${GPUS:-  (none)}" | sed 's/^/  /'
echo "  squeue -u $USER -h -O JobID,tres-alloc:80 (the TRES allocated; %b may be N/A):"
TRES=$(squeue -u "$USER" -h -O JobID,tres-alloc:80 2>&1) || TRES="(squeue failed: $TRES)"
echo "${TRES:-  (none)}" | sed 's/^/  /'
others() {
    printf '%s\n' "$QUEUE" | awk -v a="$PWD" -v b="$(pwd -P)" -v p="$JOB_PREFIX" -v h="$HEAD" '
        NF && ($3 == a || $3 == b) {
            if (index($2, p) != 1) print "  " $1 " " $2 ": not a TODO12 stage 3 training job"
            else if ($4 != h) print "  " $1 " " $2 ": submitted from commit " $4 ", not HEAD"
        }'
}
OTHERS=$(others)
if [ -n "$OTHERS" ]; then
    echo "$OTHERS" >&2
    fail "jobs are running or waiting from this tree that this submission must not join"
fi
# Revision 7 (7), spec 14-5 sec. 2: the 27 files since c3e6025 and the 4 frozen files since the first submission
"${CASE[@]}" frozen-check --ledger-dir "$LEDGER_DIR" || fail "the files of the jobs and the choice changed"

# V1: the threshold confirmed (todo12.md revision 5); CAP_MIN and TIME of case C (revision 7 (6))
S31_CONSTS=$("${S31[@]}" consts) || fail "track3_cmp_s31.py consts failed"
CONFIRMED=$(printf '%s\n' "$S31_CONSTS" | awk '$1 == "THRESHOLD_CONFIRMED" { print $2 }')
THRESHOLD=$(printf '%s\n' "$S31_CONSTS" | awk '$1 == "THRESHOLD" { print $2 }')
echo "THRESHOLD $THRESHOLD (THRESHOLD_CONFIRMED $CONFIRMED, scripts/track3_cmp_s31.py; V1)"
[ "$CONFIRMED" = True ] || fail "THRESHOLD_CONFIRMED is $CONFIRMED in scripts/track3_cmp_s31.py (V1)"
CONSTS=$("${CASE[@]}" consts) || fail "track3_cmp_s31_anvil.py consts failed"
CAP_MIN=$(printf '%s\n' "$CONSTS" | awk '$1 == "CAP_MIN" { print $2 }')
TIME=$(printf '%s\n' "$CONSTS" | awk '$1 == "TIME" { print $2 }')
[ "$CAP_MIN" = 180 ] && [ "$TIME" = 03:00:00 ] || fail "track3_cmp_s31_anvil.py consts gave CAP_MIN '$CAP_MIN' and TIME '$TIME'"
# V5, U13
S2=$("${S31[@]}" check-s2 --verdict "$S2_VERDICT") || fail "stage 2's verdict $S2_VERDICT is refused (V5)"
PAIRS=$(printf '%s\n' "$S2" | awk '$1 == "pairs" { print $2 }')
S2_SHA=$(printf '%s\n' "$S2" | awk '$1 == "sha256" { print $2 }')
echo "stage 2's verdict $S2_VERDICT (SHA-256 $S2_SHA): to_stage3 for pair(s) $PAIRS"
# Sec. 7-2 and 7-3: the replicas against their lists and the status of 2026-11-07 made again
echo "the replicas and the status of 2026-11-07 (track3_cmp_s31_anvil.py rebuild-check; no value):"
"${CASE[@]}" rebuild-check --ledger-dir "$LEDGER_DIR" | sed 's/^/  /' || fail "rebuild-check failed"
# Revision 7 (6): the last submission, after the automatic extension
DL=$("${CASE[@]}" deadlines --ledger-dir "$LEDGER_DIR") || fail "track3_cmp_s31_anvil.py deadlines failed"
echo "$DL"
[ "$(passed "$DL")" = False ] || fail "the last submission has passed (revision 7 (6))"
echo "ledgers of case C (validity, job, method, B, test, status, run_id):"
LIST=$("${CASE[@]}" ledgers --ledger-dir "$LEDGER_DIR") || fail "the ledgers of case C cannot be read"
echo "${LIST:-  (none)}"
echo "the 20 points (track3_cmp_s31_anvil.py status; no loss value):"
ST=$("${CASE[@]}" status --ledger-dir "$LEDGER_DIR") || fail "track3_cmp_s31_anvil.py status failed"
printf '%s\n' "$ST" | sed 's/^/  /'
echo "myquota (the files of \$PROJECT; revision 7 (6)):"
myquota 2>&1 | sed 's/^/  /' || echo "  WARNING: myquota failed; check the files of \$PROJECT by hand"

case "$MODE" in
    all)
        ! printf '%s\n' "$LIST" | awk '$1 == "valid" { f = 1 } END { exit !f }' \
            || fail "valid ledgers of case C exist; use missing or retry <jobid>"
        ! printf '%s\n' "$QUEUE" | awk -v r="$CASE_NAME" '$2 ~ r { f = 1 } END { exit !f }' \
            || fail "a job of case C is in the queue" ;;
    retry)
        echo "REMINDER: retry only a run that did not run to its end (time limit, node failure, a moved tree); never" \
             "because of its values (U12)." ;;
esac
PLAN_TEXT=$(plan) || fail "track3_cmp_s31_anvil.py could not make the plan of $MODE"
if [ "$MODE" = all ]; then
    ALL_TEXT=$("${CASE[@]}" plan-all --ledger-dir "$LEDGER_DIR")
    [ "$PLAN_TEXT" = "$ALL_TEXT" ] || fail "plan-missing is not plan-all with no run and no queued job of case C"
fi
PLAN=()
if [ -n "$PLAN_TEXT" ]; then
    while IFS= read -r line; do
        PLAN+=("$line")
    done <<< "$PLAN_TEXT"
fi
if [ "$MODE" = retry ]; then
    identity "${PLAN[0]}"
    echo "ledger check (track3_cmp_ledger_anvil.py train-precheck --retry-of-job $RETRY_JOB):"
    "${LEDGER[@]}" train-precheck "${ID[@]}" --ledger-dir "$LEDGER_DIR" --retry-of-job "$RETRY_JOB" \
        || fail "job $RETRY_JOB cannot be retried"
fi
if [ ${#PLAN[@]} -eq 0 ]; then
    echo "nothing to submit"
    exit 0
fi
# Sec. 6-4: the SU (sacct; 1 SU per GPU hour), the watch of 38 SU (a WARNING) and the cap of 180 SU (refused)
COST=$(printf '%s\n' "${PLAN[@]}" | "${CASE[@]}" cost --ledger-dir "$LEDGER_DIR") || fail "track3_cmp_s31_anvil.py cost failed"
echo "$COST"
[ "$(printf '%s\n' "$COST" | awk '$1 == "CAP_OK" { print $2 }')" = True ] \
    || fail "the cap of 180 SU would be passed (revision 7 (6)); it is changed only by a revision (revision 8 (8))"
if [ "$(printf '%s\n' "$COST" | awk '$1 == "WATCH_PASSED" { print $2 }')" != False ]; then
    echo "WARNING: the use may pass the watch of 38 SU; ask the user before the next submission (revision 7 (6))"
fi
cat <<'EOF'
REMINDER: compare spent + running caps + planned caps + reserve with the remaining SU (CLAUDE.md 4.4; mybalance)
REMINDER: GPUs in use (stream K's included) against 12 per user; claude/mentor_messages.md; the user's last check
REMINDER: do not pull in ~/soap-cbs-muoncmp while a job of case C waits or runs; run status 30-60 min after the first job starts
EOF

ARGVS=()  # one sbatch command per job, its words joined by a newline (the comment has spaces)
SHOWN=()
RETRY_OF_JOB=
[ "$MODE" != retry ] || RETRY_OF_JOB=$RETRY_JOB
for p in "${PLAN[@]}"; do
    identity "$p"
    RID=$("${LEDGER[@]}" train-run-id "${ID[@]}" --job-id "<jobid>")
    ENV_TEXT=$("${LEDGER[@]}" train-env "${ID[@]}" --run-dir "<jobdir>/run" --job-id "<jobid>" --project "$PROJECT")
    got_mu=$(printf '%s\n' "$ENV_TEXT" | sed -n 's/^CMP_MU=//p')
    got_lr=$(printf '%s\n' "$ENV_TEXT" | sed -n 's/^CMP_LR_MULT=//p')
    [ "${got_mu:--}" = "$MU" ] && [ "${got_lr:--}" = "$LRM" ] \
        || fail "train-env prints CMP_MU '${got_mu}' and CMP_LR_MULT '${got_lr}' for the plan line '$p'"
    echo "$M B$B K$K $T $SET: run $RID${RETRY_OF_JOB:+, retry of job $RETRY_OF_JOB}"
    COMMENT="$HEAD $M B$B $T"
    EXPORT="ALL,T12_STAGE=3,T12_TEST=$T,CMP_METHOD=$M,CMP_SETTING=$SET,CMP_SEED=0,CMP_RECORD_MATRIX=1,T12_B=$B"
    EXPORT+=",T12_K=$K,CAP_MIN=$CAP_MIN,SUBMIT_COMMIT=$HEAD,RETRY_OF=$RETRY_OF_JOB"
    [ "$MU" = - ] || EXPORT+=",CMP_MU=$MU"
    [ "$LRM" = - ] || EXPORT+=",CMP_LR_MULT=$LRM"
    NAME=$JOB_PREFIX$T
    SHOWN+=("sbatch --job-name=$NAME --time=$TIME --comment=\"$COMMENT\" --export=$EXPORT $DIR/todo12_anvil_train.sbatch")
    echo "to submit: ${SHOWN[${#SHOWN[@]} - 1]}"
    ARGVS+=("sbatch
--job-name=$NAME
--time=$TIME
--comment=$COMMENT
--export=$EXPORT
$DIR/todo12_anvil_train.sbatch")
done
if [ -n "${DRY_RUN:-}" ]; then
    for c in "${SHOWN[@]}"; do
        echo "DRY_RUN: $c"
    done
    echo "DRY_RUN: nothing was submitted"
    exit 0
fi
read -r -p "submit ${#ARGVS[@]} job(s)? type yes: " answer
if [ "$answer" != yes ]; then
    echo "nothing was submitted"
    exit 1
fi
# After the answer: the deadlines, the queue and the ledgers again (the original R3 and R20)
DL=$("${CASE[@]}" deadlines --ledger-dir "$LEDGER_DIR") || fail "track3_cmp_s31_anvil.py deadlines failed after the answer"
[ "$(passed "$DL")" = False ] || fail "after the answer, the last submission has passed (revision 7 (6))"
QUEUE=$(squeue -u "$USER" -h -o "%i %j %Z %k")
OTHERS=$(others)
if [ -n "$OTHERS" ]; then
    echo "$OTHERS" >&2
    fail "after the answer, jobs are running or waiting from this tree that this submission must not join"
fi
AGAIN=$(plan) || fail "track3_cmp_s31_anvil.py could not make the plan of $MODE again after the answer"
FAILED=0
for i in "${!ARGVS[@]}"; do
    argv=()
    while IFS= read -r word; do
        argv+=("$word")
    done <<< "${ARGVS[$i]}"
    p=${PLAN[$i]}
    identity "$p"
    if ! printf '%s\n' "$AGAIN" | grep -qxF -- "$p"; then
        echo "ERROR: $p: not in the plan of $MODE now (a job of the point is queued, it has a counted run, or it is" \
             "left out now; see the notes above); not submitted" >&2
        FAILED=1
        continue
    fi
    if [ "$MODE" = retry ] && ! "${LEDGER[@]}" train-precheck "${ID[@]}" --ledger-dir "$LEDGER_DIR" \
            --retry-of-job "$RETRY_JOB" > /dev/null; then
        echo "ERROR: $p: the retry of job $RETRY_JOB no longer passes train-precheck; not submitted" >&2
        FAILED=1
        continue
    fi
    if ! out=$("${argv[@]}" < /dev/null); then
        echo "ERROR: sbatch failed for $p (the others are still submitted; missing submits it later)" >&2
        FAILED=1
        continue
    fi
    if [[ $out =~ Submitted\ batch\ job\ ([0-9]+) ]]; then  # a line of the output (a site may print more)
        echo "$M B$B $T ${BASH_REMATCH[1]}"
    else
        echo "ERROR: unexpected sbatch output '$out' for $p (the job may be queued)" >&2
        FAILED=1
    fi
done
exit $FAILED
