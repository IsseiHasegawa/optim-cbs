#!/bin/bash
# exp03 TODO12 stage 3-1 (todo/todo12.md, "段階3-1"): submits the training jobs of the lr check with Dang et al.'s
# settings from a Bridges-2 login node (spec 14-4 sec. 8).
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_s31_submit.sh <mode> --s2-verdict \
#       experiments/exp03_track3_baseline/results/todo12_s2_check.json
#   all            the first 3 points of every condition and the 2 dref runs of the pairs whose to_stage3 is true, in
#                  the order of U16 (scripts/track3_cmp_s31.py plan-all: 74 jobs with both pairs); refused if a valid
#                  stage 3-1 ledger exists or a stage 3-1 job is in the queue
#   ext            every outer point of plan-ext (D5: all of them, none chosen)
#   missing        the points of plan-all with no counted run and no queued job of the same condition and point
#                  (plan-missing; none of a condition that needs a rerun until its runs are marked invalid under D3,
#                  then all its points again); outer points only with ext
#   retry <jobid>  that job's stage 3-1 run again with the same settings, only if plan-retry and track3_cmp_ledger.py
#                  train-precheck --retry-of-job (the condition's generation, spec 14-4 sec. 6) accept it
# Every job is todo12_train.sbatch with T12_STAGE=3, T12_TEST=<test>, CMP_METHOD, CMP_SETTING=dang, CMP_SEED=0,
# CMP_RECORD_MATRIX=1, T12_B, T12_K, CAP_MIN=150, SUBMIT_COMMIT=HEAD, RETRY_OF, and CMP_MU for beta 0.975 and 0.929 and
# CMP_LR_MULT for a point other than the centre (the strings train-env prints), the job name exp03-todo12-s3-<test>,
# --time=02:30:00 and --comment="<HEAD> <method> B<B> <test>", which tells its condition and point.
# Always refused (DRY_RUN too), as stage 2's script: another ClusterName than EXPECTED_CLUSTER (scontrol show config;
# spec 14-3 R18); SWEEP_*, PROBE_*, CMP_*, T12_*, CUBLAS_WORKSPACE_CONFIG, TORCHDYNAMO_*, TORCH_COMPILE_*,
# TORCHINDUCTOR_*, NVIDIA_TF32_OVERRIDE, WANDB_MODE, PYTHONPATH, RETRY_OF, SUBMIT_COMMIT or CAP_MIN in this shell (R7);
# a tree that is not clean or not $HOME/soap-cbs-muoncmp; no logs/; a job running or waiting from this tree (squeue -u
# $USER -h -o "%i %j %Z %k") that is not a TODO12 stage 3 training job (exp03-todo12-s3-*) whose --comment starts with
# HEAD (after E1's switch, 3-2 and 3-3 run from this tree with the same commit). Also refused: stage 2's verdict
# (--s2-verdict) untracked, changed or with no pair to go on (V5); ext, missing and retry after DEADLINE (V6); the
# conditions blocked by their generation and the stopped pairs (spec 14-4 sec. 6 and 7). While THRESHOLD_CONFIRMED of
# scripts/track3_cmp_s31.py is False nothing is submitted (V1); DRY_RUN shows the refusal and goes on.
# Before submitting it prints git status, HEAD, the queue, the stage 3-1 ledgers and each condition's state (status; no
# loss value), the SU of the TODO12 jobs so far (sacct rows since 2026-11-03 whose JobName starts with exp03-todo12-),
# the stage 3-1 jobs so far and now with their caps (5 SU each) against stage 3-1's cap of 108 jobs and 540 SU (E6),
# stage 3-1's SU used (sacct), what is left of the expected SU of its jobs in the queue (squeue -u $USER -h -o
# "%i|%j|%T|%k") and this submission's expected SU against the watch of 300 SU (D5; spec 14-4 revision 1, R2), the
# pairs and the verdict's SHA-256, THRESHOLD and whether it is confirmed, then asks for "yes" (echo yes | answers it).
# After the answer it reads the deadline again (ext, missing and retry are refused once it has passed: revision 1, R3),
# then the queue and the ledgers (jobs from this tree as above), and does not submit a job whose point now has a
# queued job or a counted run, whose condition is now blocked or needs a rerun or whose pair is now stopped (for retry:
# whose train-precheck --retry-of-job no longer passes), as stage 2's R3 and R20.
# The reserve and the remaining SU are compared by the user (CLAUDE.md 4.4); this script does not compare them.
# DRY_RUN=1 prints the checks and the sbatch commands and submits nothing. Run from the repository root
# (~/soap-cbs-muoncmp). Do not pull there while a stage 3-1 job is running or waiting.
set -euo pipefail
usage() {
    echo "usage: [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_s31_submit.sh all | ext | missing |" \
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
    all | ext | missing) shift ;;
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
DIR=experiments/exp03_track3_baseline
PY=$PROJECT/envs/soap/bin/python
LEDGER_DIR=$PROJECT/ledger/runs
SACCT_START=2026-11-03
# spec 14-4 sec. 5 and 8, todo12.md stage 3-1 (U5, U8, U15, U17, E6); CAP_MIN and TIME are track3_cmp_s31.py's
STAGE=3 SETTING=dang SEED=0 RECORD=1
JOB_PREFIX=exp03-todo12-s3-
S31_NAME='^exp03-todo12-s3-(lr(95|975|929)(c|n1|p1|n2|p2)|dref)$'  # track3_cmp_ledger.is_s31_test
JOB_CAP_SU=5  # 2.5 h x 2 SU per H100 hour
STAGE_CAP_JOBS=108 STAGE_CAP_SU=540 WATCH_SU=300  # E6: 74 runs, 24 outer points, 10 retries; D5's watch
LEDGER=("$PY" scripts/track3_cmp_ledger.py)
S31=("$PY" scripts/track3_cmp_s31.py)
identity() {  # identity <plan line>: sets ID (the arguments of track3_cmp_ledger.py train-*) and the line's fields
    read -r M B K T MU LRM <<< "$1"
    ID=(--stage "$STAGE" --test "$T" --method "$M" --setting "$SETTING" --seed "$SEED" --batch-tokens "$B"
        --train-steps "$K" --record-matrix "$RECORD")
    [ "$MU" = - ] || ID+=(--mu "$MU")
    [ "$LRM" = - ] || ID+=(--lr-mult "$LRM")
}
plan() {  # plan: the lines of the mode's plan now (the notes go to stderr)
    case "$MODE" in
        all | missing) "${S31[@]}" plan-missing --ledger-dir "$LEDGER_DIR" --pairs "$PAIRS" ;;
        ext) "${S31[@]}" plan-ext --ledger-dir "$LEDGER_DIR" --pairs "$PAIRS" ;;
        retry) "${S31[@]}" plan-retry --ledger-dir "$LEDGER_DIR" --pairs "$PAIRS" --job "$RETRY_JOB" ;;
    esac
}

# R18 (spec 14-3): the cluster train-start will expect, against this cluster's name (DRY_RUN too)
WANT_CLUSTER=$("${LEDGER[@]}" train-cluster) || fail "track3_cmp_ledger.py train-cluster failed"
GOT_CLUSTER=$(scontrol show config 2> /dev/null \
    | awk -F= '$1 ~ /^ClusterName[ \t]*$/ { gsub(/[ \t]/, "", $2); print $2 }') || GOT_CLUSTER=
[ -n "$GOT_CLUSTER" ] || fail "scontrol show config gave no ClusterName; the cluster cannot be checked (spec 14-3 R18)"
[ "$GOT_CLUSTER" = "$WANT_CLUSTER" ] \
    || fail "ClusterName is $GOT_CLUSTER, not $WANT_CLUSTER (EXPECTED_CLUSTER, spec 14-3 R10 and R18); revise the spec"
echo "cluster $GOT_CLUSTER (scontrol show config) = EXPECTED_CLUSTER"

HEAD=$(git --no-optional-locks rev-parse HEAD)
echo "HEAD (SUBMIT_COMMIT) $HEAD $(git --no-optional-locks log -1 --format=%cd)"
echo "git status:"
STATUS=$(git --no-optional-locks status --porcelain)
echo "${STATUS:-  (clean)}"
[ -z "$STATUS" ] || fail "working tree is not clean"
echo "queue (squeue -u $USER -h -o \"%i %j %Z %k\"):"
QUEUE=$(squeue -u "$USER" -h -o "%i %j %Z %k")
echo "${QUEUE:-  (empty)}"
# The fields are id, name, work dir and the comment's words, the first of which is the commit the job was submitted
# from (stage 3-1: <HEAD> <method> B<B> <test>).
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

# V1: the threshold is confirmed with the user just before submitting, in its own commit
CONSTS=$("${S31[@]}" consts) || fail "track3_cmp_s31.py consts failed"
const() { printf '%s\n' "$CONSTS" | awk -v k="$1" '$1 == k { print $2 }'; }
THRESHOLD=$(const THRESHOLD)
CONFIRMED=$(const THRESHOLD_CONFIRMED)
DEADLINE=$(const DEADLINE)
PASSED=$(const DEADLINE_PASSED)
CAP_MIN=$(const CAP_MIN)
TIME=$(const TIME)
[[ $CAP_MIN =~ ^[1-9][0-9]*$ ]] && [[ $TIME =~ ^[0-9]+:[0-9]{2}:[0-9]{2}$ ]] \
    || fail "track3_cmp_s31.py consts gave CAP_MIN '$CAP_MIN' and TIME '$TIME'"
echo "THRESHOLD $THRESHOLD (THRESHOLD_CONFIRMED $CONFIRMED, scripts/track3_cmp_s31.py; V1)"
REFUSE_NOTE=
if [ "$CONFIRMED" != True ]; then
    if [ -n "${DRY_RUN:-}" ]; then
        REFUSE_NOTE="THRESHOLD_CONFIRMED is $CONFIRMED: a submission without DRY_RUN is refused until the user"
        REFUSE_NOTE+=" confirms the threshold in a commit (V1)"
        echo "REFUSED (DRY_RUN goes on): $REFUSE_NOTE"
    else
        fail "THRESHOLD_CONFIRMED is $CONFIRMED in scripts/track3_cmp_s31.py; the threshold is confirmed with the user" \
             "just before submitting, in its own commit (V1)"
    fi
fi
# V5, U13: only the pairs stage 2's committed verdict sends on
S2=$("${S31[@]}" check-s2 --verdict "$S2_VERDICT") || fail "stage 2's verdict $S2_VERDICT is refused (V5)"
PAIRS=$(printf '%s\n' "$S2" | awk '$1 == "pairs" { print $2 }')
S2_SHA=$(printf '%s\n' "$S2" | awk '$1 == "sha256" { print $2 }')
echo "stage 2's verdict $S2_VERDICT (SHA-256 $S2_SHA): to_stage3 for pair(s) $PAIRS"
# V6: after the deadline only all is not refused (it is refused anyway once a stage 3-1 ledger exists)
echo "deadline $DEADLINE (passed: $PASSED)"
if [ "$MODE" != all ] && [ "$PASSED" != False ]; then
    fail "$MODE is refused after the deadline $DEADLINE (V6, U11)"
fi
echo "stage 3-1 ledgers (track3_cmp_s31.py ledgers: validity, job, method, B, test, status, run_id):"
LIST=$("${S31[@]}" ledgers --ledger-dir "$LEDGER_DIR") || fail "the stage 3-1 ledgers cannot be read"
echo "${LIST:-  (none)}"
echo "stage 3-1 states (track3_cmp_s31.py status; no loss value):"
"${S31[@]}" status --ledger-dir "$LEDGER_DIR" --pairs "$PAIRS" | sed 's/^/  /' \
    || fail "track3_cmp_s31.py status failed"

case "$MODE" in
    all)
        ! printf '%s\n' "$LIST" | awk '$1 == "valid" { f = 1 } END { exit !f }' \
            || fail "valid stage 3-1 ledgers exist; use missing, ext or retry <jobid>"
        ! printf '%s\n' "$QUEUE" | awk -v r="$S31_NAME" '$2 ~ r { f = 1 } END { exit !f }' \
            || fail "a stage 3-1 job is in the queue" ;;
    retry)
        echo "REMINDER: retry only a run that did not run to its end (time limit, node failure, a moved tree); never" \
             "because of its values (U12)." ;;
esac
PLAN_TEXT=$(plan) || fail "track3_cmp_s31.py could not make the plan of $MODE"
if [ "$MODE" = all ]; then
    ALL_TEXT=$("${S31[@]}" plan-all --pairs "$PAIRS")
    [ "$PLAN_TEXT" = "$ALL_TEXT" ] || fail "plan-missing is not plan-all with no stage 3-1 run and no queued job"
fi
PLAN=()
if [ -n "$PLAN_TEXT" ]; then
    while IFS= read -r line; do
        PLAN+=("$line")
    done <<< "$PLAN_TEXT"
fi
if [ "$MODE" = retry ]; then
    identity "${PLAN[0]}"
    echo "ledger check (track3_cmp_ledger.py train-precheck --retry-of-job $RETRY_JOB):"
    "${LEDGER[@]}" train-precheck "${ID[@]}" --ledger-dir "$LEDGER_DIR" --retry-of-job "$RETRY_JOB" \
        || fail "job $RETRY_JOB cannot be retried"
fi
if [ ${#PLAN[@]} -eq 0 ]; then
    echo "nothing to submit"
    exit 0
fi

# Every state counts (a cancelled or resubmitted job used SU too).
SACCT=$(sacct -X -P -n -S "$SACCT_START" --format=JobID,JobName,Elapsed,AllocTRES) || fail "sacct failed"
SU_AWK='
    function su(elapsed, tres,    n, a, s, g, kv, gpus, rate) {
        n = split(elapsed, a, /[-:]/); s = (n == 4) ? a[1] * 86400 + a[2] * 3600 + a[3] * 60 + a[4] : a[1] * 3600 + a[2] * 60 + a[3]
        rate = 0; gpus = 0; unknown = 0
        if (match(tres, /gres\/gpu:[a-z0-9]+-?[0-9]*=[0-9]+/)) {
            g = substr(tres, RSTART, RLENGTH); split(g, kv, "="); gpus = kv[2]
            rate = (g ~ /h100/) ? 2 : 1
        } else if (match(tres, /gres\/gpu=[0-9]+/)) {  # no GPU type: counted at the H100 rate, the higher one
            g = substr(tres, RSTART, RLENGTH); split(g, kv, "="); gpus = kv[2]; rate = 2; unknown = 1
        }
        return s / 3600 * gpus * rate
    }'
echo "TODO12 jobs so far (sacct since $SACCT_START, JobName exp03-todo12-*):"
printf '%s\n' "$SACCT" | awk -F'|' "$SU_AWK"'
    $2 ~ /^exp03-todo12-/ {
        x = su($3, $4); total += x
        printf "  %s %s %s %.2f SU%s\n", $1, $2, $3, x, unknown ? " (GPU type unknown: H100 rate)" : ""
    }
    END { printf "  spent: %.2f SU\n", total }'
BEFORE=$(printf '%s\n' "$SACCT" | awk -F'|' -v r="$S31_NAME" '$2 ~ r { c++ } END { print c + 0 }')
USED=$(printf '%s\n' "$SACCT" | awk -F'|' -v r="$S31_NAME" "$SU_AWK"'$2 ~ r { t += su($3, $4) } END { printf "%.2f", t }')
NOW=${#PLAN[@]}
echo "stage 3-1 jobs to submit now: $NOW, caps $((NOW * JOB_CAP_SU)) SU ($NOW x 2.5 h x 2 SU)"
echo "stage 3-1 jobs so far (sacct, JobName of a stage 3-1 test): $BEFORE, caps $((BEFORE * JOB_CAP_SU)) SU; with this" \
     "submission $((BEFORE + NOW)) of $STAGE_CAP_JOBS jobs and $(((BEFORE + NOW) * JOB_CAP_SU)) SU of stage 3-1's cap of" \
     "$STAGE_CAP_SU SU (E6)"
if [ $((BEFORE + NOW)) -gt "$STAGE_CAP_JOBS" ] || [ $(((BEFORE + NOW) * JOB_CAP_SU)) -gt "$STAGE_CAP_SU" ]; then
    echo "WARNING: more than stage 3-1's cap of $STAGE_CAP_JOBS jobs and $STAGE_CAP_SU SU; ask the user before" \
         "submitting (E6)"
fi
# D5's watch compares the use with the cost expected (todo12.md stage 3-1 "費用" [guess], per run by its K: 1/4x 2.5 SU,
# 1x 2.35, 4x with K 1,275 3.5, dref 2.4; 5, the cap, for another K), not with the caps: 74 caps alone (370 SU) pass
# 300 SU. Spec 14-4 revision 1, R2: the sum of stage 3-1's use so far (sacct), what is left of the expected use of its
# jobs in the queue (a PENDING job in full, a started one minus its time so far in sacct, not below 0) and this
# submission's expected use. A queued job's K is its test's (dref 813) at the B of its --comment.
EST_AWK='function est(k) { return (k == 13000) ? 2.5 : (k == 3250) ? 2.35 : (k == 1275) ? 3.5 : (k == 813) ? 2.4 : 5 }'
EST=$(printf '%s\n' "${PLAN[@]}" | awk "$EST_AWK"'{ t += est($3) } END { printf "%.2f", t }')
QSTATE=$(squeue -u "$USER" -h -o "%i|%j|%T|%k")
# sacct's rows (S|) and the queue's (Q|) in one awk: a started job's time so far is its sacct row's
QROWS=$({ printf '%s\n' "$SACCT" | sed 's/^/S|/'; printf '%s\n' "$QSTATE" | sed 's/^/Q|/'; } \
    | awk -F'|' -v r="$S31_NAME" -v p="$JOB_PREFIX" "$SU_AWK $EST_AWK"'
    $1 == "S" { so_far[$2] = su($4, $5); next }
    $1 == "Q" && $3 ~ r {
        t = substr($3, length(p) + 1); split($5, w, " "); b = w[3]; sub(/^B/, "", b)
        k = (t == "dref") ? 813 : (b == "131072") ? 13000 : (b == "524288") ? 3250 : (b == "2097152") ? 1275 : 0
        x = est(k); s = ($4 == "PENDING") ? 0 : so_far[$2] + 0; left = (x > s) ? x - s : 0; sum += left
        printf "  %s %s %s B%s K%s: expected %.2f, so far %.2f (sacct), left %.2f SU%s\n", $2, $3, $4, b, k, x, s, left,
            (k == 0) ? " (K unknown: the cap)" : ""
    }
    END { printf "LEFT %.2f\n", sum }')
QLEFT=$(printf '%s\n' "$QROWS" | awk '$1 == "LEFT" { print $2 }')
echo "stage 3-1 jobs in the queue (squeue -u $USER -h -o \"%i|%j|%T|%k\") and what is left of their expected use:"
printf '%s\n' "$QROWS" | grep -v '^LEFT ' || echo "  (none)"
echo "stage 3-1 SU against D5's watch [guess]: used so far $USED (sacct; running jobs their time so far) + left of" \
     "the queued jobs $QLEFT + this submission $EST = $(awk -v u="$USED" -v q="$QLEFT" -v e="$EST" \
     'BEGIN { printf "%.2f", u + q + e }') SU, against the watch of $WATCH_SU SU (spec 14-4 revision 1, R2)"
if awk -v u="$USED" -v q="$QLEFT" -v e="$EST" -v w="$WATCH_SU" 'BEGIN { exit !(u + q + e > w) }'; then
    echo "WARNING: stage 3-1's use may pass $WATCH_SU SU: propose cutting from the end of U16's order (muon2's rest," \
         "then muon1's rest, ...) and ask the user before submitting (D5)"
fi
cat <<'EOF'
cost (spec 14-4 sec. 12, todo12.md stage 3-1) [guess]: about 2.1-2.35 SU per 1x run, 2.5 at 1/4x, 3.5 at 4x (K 1,275),
2.4 per dref run; about 200 SU for the 74, about 65 more with all 24 outer points
REMINDER: compare spent + running caps + planned caps + reserve with the remaining SU (CLAUDE.md 4.4; sacct, projects lags)
REMINDER: check stream K's plans through the user (plan A: these jobs go first) and claude/mentor_messages.md
REMINDER: do not pull in ~/soap-cbs-muoncmp while a stage 3-1 job is running or waiting
REMINDER: 3-2 and 3-3 are submitted only by E1's switch, once scripts/track3_cmp_s31.py switch-check exits 0
EOF

ARGVS=()  # one sbatch command per job, its words joined by a newline (the comment has spaces)
SHOWN=()  # the same, as it is shown
RETRY_OF_JOB=
[ "$MODE" != retry ] || RETRY_OF_JOB=$RETRY_JOB
for p in "${PLAN[@]}"; do
    identity "$p"
    RID=$("${LEDGER[@]}" train-run-id "${ID[@]}" --job-id "<jobid>")
    ENV_TEXT=$("${LEDGER[@]}" train-env "${ID[@]}" --run-dir "<jobdir>/run" --job-id "<jobid>" --project "$PROJECT")
    # CMP_MU and CMP_LR_MULT go to the job as the strings train-env prints, so that the job's identity is this line's
    got_mu=$(printf '%s\n' "$ENV_TEXT" | sed -n 's/^CMP_MU=//p')
    got_lr=$(printf '%s\n' "$ENV_TEXT" | sed -n 's/^CMP_LR_MULT=//p')
    [ "${got_mu:--}" = "$MU" ] && [ "${got_lr:--}" = "$LRM" ] \
        || fail "train-env prints CMP_MU '${got_mu}' and CMP_LR_MULT '${got_lr}' for the plan line '$p'"
    echo "$M B$B K$K $T: run $RID${RETRY_OF_JOB:+, retry of job $RETRY_OF_JOB}; the run's environment:" \
         "$(printf '%s ' $ENV_TEXT)"
    COMMENT="$HEAD $M B$B $T"
    EXPORT="ALL,T12_STAGE=$STAGE,T12_TEST=$T,CMP_METHOD=$M,CMP_SETTING=$SETTING,CMP_SEED=$SEED"
    EXPORT+=",CMP_RECORD_MATRIX=$RECORD,T12_B=$B,T12_K=$K,CAP_MIN=$CAP_MIN,SUBMIT_COMMIT=$HEAD,RETRY_OF=$RETRY_OF_JOB"
    [ "$MU" = - ] || EXPORT+=",CMP_MU=$MU"
    [ "$LRM" = - ] || EXPORT+=",CMP_LR_MULT=$LRM"
    NAME=$JOB_PREFIX$T
    SHOWN+=("sbatch --job-name=$NAME --time=$TIME --comment=\"$COMMENT\" --export=$EXPORT $DIR/todo12_train.sbatch")
    echo "to submit: ${SHOWN[${#SHOWN[@]} - 1]}"
    ARGVS+=("sbatch
--job-name=$NAME
--time=$TIME
--comment=$COMMENT
--export=$EXPORT
$DIR/todo12_train.sbatch")
done
if [ -n "${DRY_RUN:-}" ]; then
    for c in "${SHOWN[@]}"; do
        echo "DRY_RUN: $c"
    done
    echo "DRY_RUN: nothing was submitted${REFUSE_NOTE:+ (and without DRY_RUN nothing would be: $REFUSE_NOTE)}"
    exit 0
fi
read -r -p "submit ${#ARGVS[@]} job(s)? type yes: " answer
if [ "$answer" != yes ]; then
    echo "nothing was submitted"
    exit 1
fi
# V6 again after the answer (spec 14-4 revision 1, R3): the deadline may have passed while the script waited
CONSTS=$("${S31[@]}" consts) || fail "track3_cmp_s31.py consts failed after the answer"
PASSED=$(const DEADLINE_PASSED)
if [ "$MODE" != all ] && [ "$PASSED" != False ]; then
    fail "after the answer, the deadline $DEADLINE has passed (DEADLINE_PASSED $PASSED); $MODE is refused (V6, U11)"
fi
# As stage 2's R3 and R20: the queue, the ledgers, the generations and the stopped pairs again, after the answer
QUEUE=$(squeue -u "$USER" -h -o "%i %j %Z %k")
OTHERS=$(others)
if [ -n "$OTHERS" ]; then
    echo "$OTHERS" >&2
    fail "after the answer, jobs are running or waiting from this tree that this submission must not join"
fi
AGAIN=$(plan) || fail "track3_cmp_s31.py could not make the plan of $MODE again after the answer"
FAILED=0
for i in "${!ARGVS[@]}"; do
    argv=()
    while IFS= read -r word; do
        argv+=("$word")
    done <<< "${ARGVS[$i]}"
    p=${PLAN[$i]}
    identity "$p"
    if ! printf '%s\n' "$AGAIN" | grep -qxF -- "$p"; then
        echo "ERROR: $p: not in the plan of $MODE now (a job of the point is queued, it has a counted run, its" \
             "condition is blocked or its pair stopped; see the notes above); not submitted" >&2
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
    if [[ $out =~ ^Submitted\ batch\ job\ ([0-9]+) ]]; then
        echo "$M B$B $T ${BASH_REMATCH[1]}"
    else
        echo "ERROR: unexpected sbatch output '$out' for $p (the job may be queued)" >&2
        FAILED=1
    fi
done
exit $FAILED
