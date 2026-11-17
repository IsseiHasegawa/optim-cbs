#!/bin/bash
# exp03 TODO12 stages 3-2 and 3-3 (todo/todo12.md "段階3-2・3-3", spec 14-6 sec. 11): submits the outer jobs
# (todo12_s33_anvil_job.sbatch) from an Anvil login node, in the root of ~/soap-cbs-t12s33.
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_s33_anvil_submit.sh all | resume <label> | check
#   all             the six jobs w1, h1, w2, h2, w3, h3 in this order, --time=48:00:00, the job name t12s33-<label>;
#                   refused unless the ledgers of 3-3 hold no run (count-runs) and no t12s33 job is in the queue
#   resume <label>  one job t12s33-<label>r<n>, n the largest of the label's records plus 1, which goes on with the
#                   label's points (the driver, sec. 9-6); refused while a job of the label is in the queue, without a
#                   record of the label, while a run stops the label's pair, or while the label has a stop no unstop
#                   record releases (resume-summary's 「止めで終えた・解除待ち」 or "label stop"; unstop with the tool
#                   first)
#   check           the check job t12s33-check (sec. 12), --time=01:00:00; refused while a t12s33 job is in the queue
# Every job gets --comment="<HEAD> t12s33 <label>" (check: "<HEAD> t12s33 check") and
# --export=ALL,T12S33_MODE=<mode>,T12S33_LABEL=<label>,T12S33_RESUME_N=<n>,SUBMIT_COMMIT=<HEAD>.
# Always refused (DRY_RUN too): a cluster other than anvil (scontrol show config); a tree that is not
# $HOME/soap-cbs-t12s33, not clean, or without logs/; the 27 files, the 4 frozen files or the files of sec. 0 changed
# (track3_cmp_t12s33_plan.py frozen-check; the first submission's commit from sacct); SWEEP_*, PROBE_*, CMP_*, T12_*,
# T12S33_*, CUBLAS_WORKSPACE_CONFIG, TORCHDYNAMO_*, TORCH_COMPILE_*, TORCHINDUCTOR_*, NVIDIA_TF32_OVERRIDE, WANDB_MODE,
# PYTHONPATH, RETRY_OF, SUBMIT_COMMIT, CAP_MIN or JOB_T0 in this shell; no directory $PROJECT/wandb; a name or comment
# holding "|"; the time after 2026-11-25 23:59 EST.
# Before submitting it prints HEAD, the queue (GPUs in use), for all the dry plan of the 60 points' first runs, for
# resume each point's number and kind of going on only (no K), myquota, mybalance and status, then asks for "yes"
# (echo yes | answers it); after the answer it reads the time and the queue again. DRY_RUN=1 prints the sbatch
# commands and runs the copy todo12_s33_anvil_run.sh in DRY_RUN for the first run of each job (all, check: its output
# shown) with the driver's environment of that run (track3_cmp_t12s33_driver.py dry-env); for resume the copy's output
# goes to a file in the record folder, and only its exit code and whether its last line is "DRY_RUN: nothing was run"
# are shown. Nothing is submitted with DRY_RUN. Do not pull in ~/soap-cbs-t12s33 while a t12s33 job waits or runs.
set -euo pipefail
usage() {
    echo "usage: [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_s33_anvil_submit.sh all | resume <label> |" \
         "check" >&2
    exit 1
}
fail() {
    echo "ERROR: $*; nothing is submitted" >&2
    exit 1
}
[ -f scripts/track3_cmp_ledger.py ] || { echo "run from the repository root (~/soap-cbs-t12s33)" >&2; exit 1; }
MODE=${1:-}
LABEL=
case "$MODE" in
    all | check) [ $# -eq 1 ] || usage ;;
    resume) [ $# -eq 2 ] && [[ $2 =~ ^[wh][123]$ ]] || usage
            LABEL=$2 ;;
    *) usage ;;
esac
# Read before this script sets any variable of its own
REFUSED='^(SWEEP_|PROBE_|CMP_|T12_|T12S33_|CUBLAS_WORKSPACE_CONFIG$|TORCHDYNAMO_|TORCH_COMPILE_|TORCHINDUCTOR_'
REFUSED+='|NVIDIA_TF32_OVERRIDE$|WANDB_MODE$|PYTHONPATH$|RETRY_OF$|SUBMIT_COMMIT$|CAP_MIN$|JOB_T0$)'
LEFT=$(compgen -e | grep -E "$REFUSED" || true)
[ -z "$LEFT" ] || fail "this shell has $(echo $LEFT), which --export=ALL would pass to the jobs; unset them"
GOT_CLUSTER=$(scontrol show config 2> /dev/null \
    | awk -F= '$1 ~ /^ClusterName[ \t]*$/ { gsub(/[ \t]/, "", $2); print $2 }') || GOT_CLUSTER=
[ "$GOT_CLUSTER" = anvil ] || fail "ClusterName is '$GOT_CLUSTER', not anvil (scontrol show config)"
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/soap-cbs-t12s33" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    fail "the repository is $TOP, not \$HOME/soap-cbs-t12s33; the 3-3 jobs are submitted only from there"
fi
[ -d logs ] || fail "logs/ is missing at the repository root; create it with: mkdir logs"
[ -d "${PROJECT:-}/wandb" ] || fail "\$PROJECT/wandb is not a directory; create it with: mkdir -p \$PROJECT/wandb"
DIR=experiments/exp03_track3_baseline
PY=$PROJECT/envs/soap/bin/python
TOOL=("$PY" scripts/track3_cmp_t12s33.py)
DRIVER=("$PY" scripts/track3_cmp_t12s33_driver.py)
PLAN_DIR=$PROJECT/ledger/t12s33_plan
LABELS=(w1 h1 w2 h2 w3 h3)
STATUS=$(git --no-optional-locks status --porcelain)
[ -z "$STATUS" ] || fail "working tree is not clean"
HEAD=$(git --no-optional-locks rev-parse HEAD)
echo "HEAD (SUBMIT_COMMIT) $HEAD $(git --no-optional-locks log -1 --format=%cd)"
echo "frozen files (track3_cmp_t12s33_plan.py frozen-check):"
"$PY" scripts/track3_cmp_t12s33_plan.py frozen-check | sed 's/^/  /' || fail "frozen-check failed"
CUTOFF=$("$PY" -c 'import sys; sys.path.insert(0, "scripts"); import track3_cmp_t12s33_plan as PL
print(int(PL.CUTOFF.timestamp()))')
past_cutoff() {
    [ "$(date +%s)" -gt "$CUTOFF" ]
}
! past_cutoff || fail "it is after 2026-11-25 23:59 EST (todo12.md 764)"
queued() {  # queued: the names of this user's t12s33 jobs in the queue
    squeue -u "$USER" -h -o "%j" | awk '/^t12s33-/ { print }'
}
check_queue() {
    local names
    names=$(queued) || fail "squeue failed"
    case "$MODE" in
        all | check) [ -z "$names" ] || fail "a t12s33 job is in the queue ($(echo $names))" ;;
        resume) ! printf '%s\n' "$names" | grep -Eq "^t12s33-${LABEL}(r[1-9][0-9]?)?$" \
                    || fail "a job of $LABEL is in the queue" ;;
    esac
}
check_queue
echo "queue (squeue -u $USER -h -o \"%i %j %T %b\"; 12 GPUs per user):"
GPUS=$(squeue -u "$USER" -h -o "%i %j %T %b" 2>&1) || GPUS="(squeue failed)"
echo "${GPUS:-  (empty)}" | sed 's/^/  /'
echo "  GPUs in the gres of these jobs: $(printf '%s\n' "$GPUS" | grep -oE 'gpu(:[A-Za-z0-9_]+)?:[0-9]+' \
    | awk -F: '{ s += $NF } END { print s + 0 }')"
# The jobs to submit: (name label mode n time)
JOBS=()
case "$MODE" in
    all)
        N_RUNS=$("${TOOL[@]}" count-runs) || fail "count-runs failed"
        [ "$N_RUNS" = 0 ] || fail "the ledgers of 3-3 hold $N_RUNS runs; all is for the first submission only"
        for l in "${LABELS[@]}"; do
            JOBS+=("t12s33-$l $l all 0 48:00:00")
        done
        echo "the first runs of the 60 points (track3_cmp_t12s33.py dry-plan):"
        "${TOOL[@]}" dry-plan | sed 's/^/  /' || fail "dry-plan failed" ;;
    resume)
        RECS=$(ls "$PLAN_DIR" 2> /dev/null | grep -E "^t12s33-${LABEL}(r[1-9][0-9]?)?_j[0-9]+\.jsonl$" || true)
        [ -n "$RECS" ] || fail "no record of $LABEL in $PLAN_DIR; resume goes on with a label that ran"
        LAST=$(printf '%s\n' "$RECS" | sed -E "s/^t12s33-${LABEL}(r([1-9][0-9]?))?_j.*/\\2/" | sed 's/^$/0/' | sort -n \
               | tail -n 1)
        N=$((LAST + 1))
        PAIR=${LABEL:0:1}
        STOP=$("${TOOL[@]}" pair-stop --pair "$PAIR") || fail "pair-stop failed"
        [ "$STOP" = no ] || fail "a run stops pair $PAIR; release it with track3_cmp_t12s33.py unstop first"
        JOBS+=("t12s33-${LABEL}r$N $LABEL resume $N 48:00:00")
        echo "the points of $LABEL and how the resume goes on with them (track3_cmp_t12s33_driver.py resume-summary):"
        SUMMARY=$("${DRIVER[@]}" resume-summary --label "$LABEL") || fail "resume-summary failed"
        printf '%s\n' "$SUMMARY" | sed 's/^/  /'
        # A stop not released (a point waiting for unstop, or a run of classes 2, 5, 9 of the label): the driver
        # would not start, so the job is not submitted (2026-11-16 decision, spec 14-6 sec. 20-1 2)
        if printf '%s\n' "$SUMMARY" | grep -Eq '止めで終えた・解除待ち|^label stop:'; then
            fail "$LABEL has a stop that no unstop record releases; release it with track3_cmp_t12s33.py unstop first"
        fi ;;
    check)
        JOBS+=("t12s33-check check check 0 01:00:00") ;;
esac
for j in "${JOBS[@]}"; do
    [[ $j != *"|"* ]] || fail "a name holds |"
done
echo "myquota:"
myquota 2>&1 | sed 's/^/  /' || echo "  (myquota failed)"
echo "mybalance:"
mybalance 2>&1 | sed 's/^/  /' || echo "  (mybalance failed)"
echo "status (track3_cmp_t12s33.py status):"
"${TOOL[@]}" status 2>&1 | sed 's/^/  /' || echo "  (status failed)"

sbatch_line() {  # sbatch_line <name> <label> <mode> <n> <time>: the sbatch arguments
    ARGS=(--job-name="$1" --time="$5" --comment="$HEAD t12s33 $2"
          --export="ALL,T12S33_MODE=$3,T12S33_LABEL=$2,T12S33_RESUME_N=$4,SUBMIT_COMMIT=$HEAD"
          "$DIR/todo12_s33_anvil_job.sbatch")
}
dry_copy() {  # dry_copy <label> <mode> <n> <out file or ->: the copy in DRY_RUN for the job's first run
    local envs=() code=0 tmp
    tmp=$(mktemp)
    "${DRIVER[@]}" dry-env --mode "$2" --label "$1" --resume-n "$3" > "$tmp" || { rm -f "$tmp"; return 1; }
    while IFS= read -r -d '' kv; do
        envs+=("$kv")
    done < "$tmp"
    rm -f "$tmp"
    [ ${#envs[@]} -gt 0 ] || return 1
    if [ "$4" = - ]; then
        env -i "${envs[@]}" SLURM_SUBMIT_DIR="$PWD" DRY_RUN=1 bash "$DIR/todo12_s33_anvil_run.sh" 2>&1 || code=$?
    else
        env -i "${envs[@]}" SLURM_SUBMIT_DIR="$PWD" DRY_RUN=1 bash "$DIR/todo12_s33_anvil_run.sh" > "$4" 2>&1 \
            || code=$?
    fi
    return $code
}
if [ -n "${DRY_RUN:-}" ]; then
    for j in "${JOBS[@]}"; do
        read -r NAME L M N T <<< "$j"
        sbatch_line "$NAME" "$L" "$M" "$N" "$T"
        printf 'DRY_RUN: sbatch'; printf ' %q' "${ARGS[@]}"; echo
        if [ "$M" = resume ]; then
            OUT=$PLAN_DIR/dry_run_${NAME}_$(date +%Y%m%dT%H%M%S).out
            code=0
            dry_copy "$L" "$M" "$N" "$OUT" || code=$?
            LASTLINE=$(tail -n 1 "$OUT" 2> /dev/null || true)
            echo "DRY_RUN: the copy for $NAME: exit $code, last line 'DRY_RUN: nothing was run':" \
                 "$([ "$LASTLINE" = "DRY_RUN: nothing was run" ] && echo yes || echo no) (output in the record folder)"
        else
            echo "DRY_RUN: the copy for the first run of $NAME:"
            code=0
            dry_copy "$L" "$M" "$N" - | sed 's/^/    /' || code=$?
            echo "DRY_RUN: the copy for $NAME: exit $code"
        fi
    done
    echo "DRY_RUN: nothing was submitted"
    exit 0
fi
printf 'submit %s job(s) (' "${#JOBS[@]}"; for j in "${JOBS[@]}"; do printf ' %s' "${j%% *}"; done
printf ' )? type yes: '
read -r ANSWER || ANSWER=
[ "$ANSWER" = yes ] || { echo "not submitted"; exit 0; }
# After the answer: the time and the queue again
! past_cutoff || fail "it is after 2026-11-25 23:59 EST now (todo12.md 764)"
check_queue
for j in "${JOBS[@]}"; do
    read -r NAME L M N T <<< "$j"
    sbatch_line "$NAME" "$L" "$M" "$N" "$T"
    printf 'sbatch'; printf ' %q' "${ARGS[@]}"; echo
    sbatch "${ARGS[@]}"
done
