#!/bin/bash
# exp03 TODO12 stage 2 (todo/todo12.md, "段階2"): submits the training jobs from a Bridges-2 login node (spec 14-3
# sec. 7).
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_s2_submit.sh all            the 6 runs as 6 jobs: muonw
#                                                                                       seeds 0, 1, 2, then muonh
#                                                                                       seeds 0, 1, 2
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_s2_submit.sh retry <jobid>  that job's run again with
#                                                                                       the same settings, only if
#                                                                                       track3_cmp_ledger.py
#                                                                                       train-precheck --retry-of-job
#                                                                                       accepts it
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_s2_submit.sh missing        those of the 6 with no valid
#                                                                                       ledger and no queued job of
#                                                                                       the same method and seed
#                                                                                       (told by --comment), and none
#                                                                                       of a method train-blocked
#                                                                                       names (spec 14-3 revision 3,
#                                                                                       R14)
# Every job is todo12_train.sbatch with T12_STAGE=2, T12_TEST=repro, CMP_SETTING=rec, CMP_RECORD_MATRIX=1,
# T12_B=524288, T12_K=3250, no saves, CAP_MIN=150, the job name exp03-todo12-s2-repro, --time=02:30:00 and
# --comment="<HEAD> <method> s<seed>". all is refused if a valid stage 2 ledger exists or a stage 2 job is in the
# queue; retry and missing are refused if a job of the same method and seed is in the queue.
# Always refused (DRY_RUN too): SWEEP_*, PROBE_*, CMP_*, T12_*, CUBLAS_WORKSPACE_CONFIG, TORCHDYNAMO_*, TORCH_COMPILE_*,
# TORCHINDUCTOR_*, NVIDIA_TF32_OVERRIDE, WANDB_MODE, PYTHONPATH, RETRY_OF, SUBMIT_COMMIT or CAP_MIN in this shell
# (--export=ALL would pass them to the job; R7); a tree that is not clean or not $HOME/soap-cbs-muoncmp; no logs/; a
# job running or waiting from this tree (squeue -u $USER -h -o "%i %j %Z %k") that is not a TODO12 stage 2 training
# job, or whose --comment names another commit than HEAD (the 6 jobs run from one commit; spec 14-3 sec. 3 and 7).
# Before submitting it prints git status, HEAD (SUBMIT_COMMIT), the queue, the stage 2 ledgers, the SU of the TODO12
# jobs so far (sacct rows since 2026-11-03 whose JobName starts with exp03-todo12-: elapsed x GPUs x 2 on H100, x 1
# on V100 and L40S), the jobs to submit with their caps (all: 6 x 2.5 h x 2 SU = 30 SU) and the caps of the stage 2
# jobs so far against stage 2's cap of 45 SU (todo12.md stage 2, "費用"), then asks for "yes" (echo yes | answers it).
# After the answer it reads the queue and the ledgers again (R3) and does not submit a job whose method and seed now
# have a job in the queue or a valid ledger (for retry: whose train-precheck --retry-of-job no longer passes), nor one
# whose method train-blocked names (R20; retry is refused for such a method before the answer too).
# Before anything, the cluster's ClusterName (scontrol show config) must be EXPECTED_CLUSTER of track3_cmp_ledger.py
# (R18; DRY_RUN too).
# The reserve and the remaining SU are compared by the user (CLAUDE.md 4.4); this script does not compare them.
# DRY_RUN=1 prints the checks and the sbatch commands and submits nothing. Run from the repository root
# (~/soap-cbs-muoncmp). Do not pull there while a stage 2 job is running or waiting. Stage 3 is not submitted here.
set -euo pipefail
usage() {
    echo "usage: [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_s2_submit.sh all | missing | retry <jobid>" >&2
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
    all | missing) [ $# -eq 1 ] || usage ;;
    retry)
        [ $# -eq 2 ] && [[ $2 =~ ^[0-9]+$ ]] || usage
        RETRY_JOB=$2 ;;
    *) usage ;;
esac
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
# spec 14-3 sec. 7 and todo12.md stage 2 (T5-T9, T12, T15)
STAGE=2 TEST=repro SETTING=rec RECORD=1 B=524288 K=3250 CAP_MIN=150 TIME=02:30:00
JOB_NAME=exp03-todo12-s2-repro
JOB_CAP_SU=5  # 2.5 h x 2 SU per H100 hour
STAGE_CAP_SU=45  # todo12.md stage 2 "費用": the 6 runs and up to 3 retries
LEDGER=("$PY" scripts/track3_cmp_ledger.py)
identity() {  # identity <method> <seed>: sets ID, the arguments of track3_cmp_ledger.py train-*
    ID=(--stage "$STAGE" --test "$TEST" --method "$1" --setting "$SETTING" --seed "$2" --batch-tokens "$B"
        --train-steps "$K" --record-matrix "$RECORD")
}
blocked_why() {  # blocked_why <method>: why train-blocked names the method (R14, R16), or nothing
    printf '%s\n' "$BLOCKED" | awk -v m="$1" '$1 == m { $1 = ""; print substr($0, 2) }'
}

# R18: the cluster train-start will expect, against this cluster's name (DRY_RUN too)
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
# The fields are id, name, work dir and the comment's words: <HEAD> <method> s<seed>.
OTHERS=$(printf '%s\n' "$QUEUE" | awk -v a="$PWD" -v b="$(pwd -P)" -v n="$JOB_NAME" -v h="$HEAD" '
    NF && ($3 == a || $3 == b) {
        if ($2 != n) print "  " $1 " " $2 ": not a TODO12 stage 2 training job"
        else if ($4 != h) print "  " $1 " " $2 ": submitted from commit " $4 ", not HEAD"
    }')
if [ -n "$OTHERS" ]; then
    echo "$OTHERS" >&2
    fail "jobs are running or waiting from this tree that this submission must not join"
fi
queued() {  # queued <method> <seed>: a stage 2 job of that method and seed is in the queue (its --comment)
    printf '%s\n' "$QUEUE" | awk -v n="$JOB_NAME" -v m="$1" -v s="s$2" '$2 == n && $5 == m && $6 == s { f = 1 }
        END { exit !f }'
}
LIST=$("${LEDGER[@]}" train-list --stage "$STAGE" --test "$TEST" --ledger-dir "$LEDGER_DIR")
echo "stage 2 ledgers (track3_cmp_ledger.py train-list: validity, job, method, seed, status, run_id):"
echo "${LIST:-  (none)}"
VALID=$(printf '%s\n' "$LIST" | awk '$1 == "valid"')

# One entry per job to submit: <method> <seed> <RETRY_OF or ->
PLAN=()
case "$MODE" in
    all)
        [ -z "$VALID" ] || fail "valid stage 2 ledgers exist; use missing or retry <jobid>"
        ! printf '%s\n' "$QUEUE" | awk -v n="$JOB_NAME" '$2 == n { f = 1 } END { exit !f }' \
            || fail "a $JOB_NAME job is in the queue"
        for m in muonw muonh; do
            for s in 0 1 2; do
                PLAN+=("$m $s -")
            done
        done ;;
    missing)
        BLOCKED=$("${LEDGER[@]}" train-blocked --stage "$STAGE" --test "$TEST" --ledger-dir "$LEDGER_DIR")
        for m in muonw muonh; do
            why=$(blocked_why "$m")
            if [ -n "$why" ]; then
                echo "$m: no seed submitted: $why"
                continue
            fi
            for s in 0 1 2; do
                if printf '%s\n' "$VALID" | awk -v m="$m" -v s="$s" '$3 == m && $4 == s { f = 1 } END { exit !f }'; then
                    echo "$m seed $s: a valid ledger exists; not submitted (a run that did not end: retry <jobid>)"
                elif queued "$m" "$s"; then
                    echo "$m seed $s: a job is in the queue; not submitted"
                else
                    PLAN+=("$m $s -")
                fi
            done
        done ;;
    retry)
        found=$(printf '%s\n' "$VALID" | awk -v j="$RETRY_JOB" '$2 == j')
        [ "$(printf '%s' "$found" | grep -c . || true)" = 1 ] \
            || fail "job $RETRY_JOB has no valid stage 2 ledger (or more than one)"
        read -r _ _ m s _ _ <<< "$found"
        ! queued "$m" "$s" || fail "a $JOB_NAME job of $m seed $s is in the queue"
        BLOCKED=$("${LEDGER[@]}" train-blocked --stage "$STAGE" --test "$TEST" --ledger-dir "$LEDGER_DIR")
        why=$(blocked_why "$m")
        [ -z "$why" ] || fail "$m: no seed is retried: $why (spec 14-3 R20)"
        identity "$m" "$s"
        echo "ledger check (track3_cmp_ledger.py train-precheck --retry-of-job $RETRY_JOB):"
        "${LEDGER[@]}" train-precheck "${ID[@]}" --ledger-dir "$LEDGER_DIR" --retry-of-job "$RETRY_JOB" \
            || fail "job $RETRY_JOB cannot be retried"
        echo "REMINDER: retry only a run that did not run to its end (time limit, node failure, a moved tree); never" \
             "because of its values (T11)."
        PLAN+=("$m $s $RETRY_JOB") ;;
esac
if [ ${#PLAN[@]} -eq 0 ]; then
    echo "nothing to submit"
    exit 0
fi

# Every state counts (a cancelled or resubmitted job used SU too).
SACCT=$(sacct -X -P -n -S "$SACCT_START" --format=JobID,JobName,Elapsed,AllocTRES) || fail "sacct failed"
echo "TODO12 jobs so far (sacct since $SACCT_START, JobName exp03-todo12-*):"
printf '%s\n' "$SACCT" | awk -F'|' '
    $2 ~ /^exp03-todo12-/ {
        n = split($3, a, /[-:]/); s = (n == 4) ? a[1] * 86400 + a[2] * 3600 + a[3] * 60 + a[4] : a[1] * 3600 + a[2] * 60 + a[3]
        rate = 0; gpus = 0; note = ""
        if (match($4, /gres\/gpu:[a-z0-9]+-?[0-9]*=[0-9]+/)) {
            g = substr($4, RSTART, RLENGTH); split(g, kv, "="); gpus = kv[2]
            rate = (g ~ /h100/) ? 2 : 1
        } else if (match($4, /gres\/gpu=[0-9]+/)) {  # no GPU type: counted at the H100 rate, the higher one
            g = substr($4, RSTART, RLENGTH); split(g, kv, "="); gpus = kv[2]; rate = 2; note = " (GPU type unknown: H100 rate)"
        }
        su = s / 3600 * gpus * rate; total += su
        printf "  %s %s %s %.2f SU%s\n", $1, $2, $3, su, note
    }
    END { printf "  spent: %.2f SU\n", total }'
BEFORE=$(printf '%s\n' "$SACCT" | awk -F'|' -v n="$JOB_NAME" '$2 == n { c++ } END { print c + 0 }')
NOW=${#PLAN[@]}
echo "stage 2 jobs to submit now: $NOW, caps $((NOW * JOB_CAP_SU)) SU ($NOW x 2.5 h x 2 SU)"
echo "stage 2 jobs so far (sacct, JobName $JOB_NAME): $BEFORE, caps $((BEFORE * JOB_CAP_SU)) SU; with this" \
     "submission $(((BEFORE + NOW) * JOB_CAP_SU)) SU of stage 2's cap of $STAGE_CAP_SU SU (todo12.md stage 2)"
if [ $(((BEFORE + NOW) * JOB_CAP_SU)) -gt "$STAGE_CAP_SU" ]; then
    echo "WARNING: more than stage 2's cap of $STAGE_CAP_SU SU; ask the user before submitting (todo12.md stage 2)"
fi
cat <<'EOF'
cost (spec 14-3 sec. 12, todo12.md stage 2) [guess]: about 1:05-1:15 and 2.2-2.5 SU per run, 13-15 SU for the 6
REMINDER: compare spent + running caps + planned caps + reserve with the remaining SU (sacct; projects lags)
REMINDER: check stream K's plans through the user (plan A: these jobs go first) and claude/mentor_messages.md
REMINDER: do not pull in ~/soap-cbs-muoncmp while a stage 2 job is running or waiting
EOF

ARGVS=()  # one sbatch command per job, its words joined by a newline (the comment has spaces)
SHOWN=()  # the same, as it is shown
for p in "${PLAN[@]}"; do
    read -r m s retry <<< "$p"
    [ "$retry" = - ] && retry=
    identity "$m" "$s"
    RID=$("${LEDGER[@]}" train-run-id "${ID[@]}" --job-id "<jobid>")
    ENV_TEXT=$("${LEDGER[@]}" train-env "${ID[@]}" --run-dir "<jobdir>/run" --job-id "<jobid>" --project "$PROJECT")
    echo "$m seed $s: run $RID${retry:+, retry of job $retry}; the run's environment: $(printf '%s ' $ENV_TEXT)"
    COMMENT="$HEAD $m s$s"
    EXPORT="ALL,T12_STAGE=$STAGE,T12_TEST=$TEST,CMP_METHOD=$m,CMP_SETTING=$SETTING,CMP_SEED=$s"
    EXPORT+=",CMP_RECORD_MATRIX=$RECORD,T12_B=$B,T12_K=$K,CAP_MIN=$CAP_MIN,SUBMIT_COMMIT=$HEAD,RETRY_OF=$retry"
    SHOWN+=("sbatch --job-name=$JOB_NAME --time=$TIME --comment=\"$COMMENT\" --export=$EXPORT $DIR/todo12_train.sbatch")
    echo "to submit: ${SHOWN[${#SHOWN[@]} - 1]}"
    ARGVS+=("sbatch
--job-name=$JOB_NAME
--time=$TIME
--comment=$COMMENT
--export=$EXPORT
$DIR/todo12_train.sbatch")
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
# R3: the queue and the ledgers again, after the answer: another submission may have come in while this one waited
QUEUE=$(squeue -u "$USER" -h -o "%i %j %Z %k")
LIST=$("${LEDGER[@]}" train-list --stage "$STAGE" --test "$TEST" --ledger-dir "$LEDGER_DIR")
VALID=$(printf '%s\n' "$LIST" | awk '$1 == "valid"')
BLOCKED=$("${LEDGER[@]}" train-blocked --stage "$STAGE" --test "$TEST" --ledger-dir "$LEDGER_DIR")
FAILED=0
for i in "${!ARGVS[@]}"; do
    argv=()
    while IFS= read -r word; do
        argv+=("$word")
    done <<< "${ARGVS[$i]}"
    read -r m s retry <<< "${PLAN[$i]}"
    why=$(blocked_why "$m")
    if [ -n "$why" ]; then
        echo "ERROR: $m seed $s: train-blocked names $m now: $why; not submitted (spec 14-3 R20)" >&2
        FAILED=1
        continue
    fi
    if queued "$m" "$s"; then
        echo "ERROR: $m seed $s: a $JOB_NAME job of it is in the queue now; not submitted" >&2
        FAILED=1
        continue
    fi
    if [ "$retry" = - ]; then
        if printf '%s\n' "$VALID" | awk -v m="$m" -v s="$s" '$3 == m && $4 == s { f = 1 } END { exit !f }'; then
            echo "ERROR: $m seed $s: a valid ledger of it exists now; not submitted" >&2
            FAILED=1
            continue
        fi
    else
        identity "$m" "$s"
        if ! "${LEDGER[@]}" train-precheck "${ID[@]}" --ledger-dir "$LEDGER_DIR" --retry-of-job "$retry" > /dev/null; then
            echo "ERROR: $m seed $s: the retry of job $retry no longer passes train-precheck; not submitted" >&2
            FAILED=1
            continue
        fi
    fi
    if ! out=$("${argv[@]}" < /dev/null); then
        echo "ERROR: sbatch failed for $m seed $s (the others are still submitted; missing submits it later)" >&2
        FAILED=1
        continue
    fi
    if [[ $out =~ ^Submitted\ batch\ job\ ([0-9]+) ]]; then
        echo "$m s$s ${BASH_REMATCH[1]}"
    else
        echo "ERROR: unexpected sbatch output '$out' for $m seed $s (the job may be queued)" >&2
        FAILED=1
    fi
done
exit $FAILED
