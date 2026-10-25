#!/bin/bash
# exp03 TODO2 (todo/todo2.md): submits the jobs from a Bridges-2 login node (spec 10-2 sec. 9.5).
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo2_submit.sh data                 data up to 103 train files
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo2_submit.sh det                  orig, new, e25 (det mode)
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo2_submit.sh diag --ref-job <id>  only if det did not agree
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo2_submit.sh full                 B_full, only if
#                                                                                         todo2_check.py --gate-full
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo2_submit.sh retry det | full | diag --ref-job <id>
# Before submitting it prints git status, the queue, the SU of the TODO2 jobs so far (sacct rows since 2026-10-25
# whose JobName starts with exp03-todo2-: elapsed x GPUs x 2 on H100, x 1 on V100 and L40S), the caps of the jobs it
# would submit and the cost table, then asks for "yes". The reserve and the remaining SU are compared by the user
# (CLAUDE.md 4.4); this script does not compare them. It refuses if the tree is not clean, if a TODO2 job of the same
# stage is in the queue, if det, diag or full would duplicate runs that already have ledgers (use retry), and, for
# full, if a det job is in the queue or the condition does not hold. retry is only for a job that did not run to its
# end (its latest ledgers are not all complete), never because of its values. A job whose ledgers were marked invalid
# (scripts/track3_sweep_ledger.py invalidate, spec 10-2 revision 2, R11) is not counted: if every ledger of the stage is
# invalid, det, diag or full submits a new job (not a retry).
# DRY_RUN=1 prints the checks and the sbatch commands and submits nothing.
# Run from the repository root (~/soap-cbs): the jobs run there, and Slurm writes their logs to logs/.
# Do not pull on Bridges-2 until every TODO2 job has ended: a job reads the repository files when it starts.
set -euo pipefail
usage() {
    echo "usage: [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo2_submit.sh data | det |" \
         "diag --ref-job <jobid> | full | retry det | retry full | retry diag --ref-job <jobid>" >&2
    exit 1
}
STAGE=${1:-}
[ -f scripts/track3_sweep_ledger.py ] || { echo "run from the repository root (~/soap-cbs)" >&2; exit 1; }
# Slurm does not create the directory of --output=logs/%x-%j.out; a job whose log cannot be written loses it.
[ -d logs ] || { echo "logs/ is missing at the repository root; create it with: mkdir logs" >&2; exit 1; }
DIR=experiments/exp03_track3_baseline
PY=$PROJECT/envs/soap/bin/python
LEDGER_DIR=$PROJECT/ledger/runs
SACCT_START=2026-10-25

RETRY=0
if [ "$STAGE" = retry ]; then
    RETRY=1
    shift
    STAGE=${1:-}
    case "$STAGE" in det | full | diag) ;; *) usage ;; esac
fi
REF_JOB=
case "$STAGE" in
    data) [ "$RETRY" = 0 ] && [ $# -eq 1 ] || usage ;;
    det | full) [ $# -eq 1 ] || usage ;;
    diag)
        [ $# -eq 3 ] && [ "$2" = --ref-job ] && [[ $3 =~ ^[0-9]+$ ]] || usage
        REF_JOB=$3 ;;
    *) usage ;;
esac
case "$STAGE" in
    data) NAME=exp03-todo2-data JOB_ARGS=todo2_fetch_data.sbatch ;;
    det) NAME=exp03-todo2-det JOB_ARGS="todo2_det.sbatch det" ;;
    diag) NAME=exp03-todo2-diag JOB_ARGS="todo2_det.sbatch diag --ref-job $REF_JOB" ;;
    full) NAME=exp03-todo2-full JOB_ARGS=todo2_full.sbatch ;;
esac

echo "HEAD $(git --no-optional-locks log -1 --format='%H %cd')"
echo "git status:"
STATUS=$(git --no-optional-locks status --porcelain)
echo "${STATUS:-  (clean)}"
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; nothing is submitted" >&2
    exit 1
fi
echo "queue (squeue -u $USER):"
QUEUE=$(squeue -u "$USER" -h -o "%i %j %T %M %l")
echo "${QUEUE:-  (empty)}"
queued() {  # queued <job name pattern>: a matching job is in the queue, in any state
    printf '%s\n' "$QUEUE" | awk -v p="$1" '$2 ~ p { found = 1 } END { exit !found }'
}
latest() {  # latest <stage>: "<job> <run_id> complete|incomplete <statuses>", exit 2 if none
    "$PY" scripts/track3_sweep_ledger.py latest --stage "$1" --ledger-dir "$LEDGER_DIR"
}
! queued "^$NAME\$" || { echo "ERROR: a $NAME job is in the queue; nothing is submitted" >&2; exit 1; }
RETRY_OF=-
if [ "$STAGE" = diag ]; then
    REF=$PROJECT/runs/exp03/exp03-todo2-det_j$REF_JOB/orig_det
    [ -d "$REF/probe" ] || { echo "ERROR: $REF/probe is missing (orig of the det job $REF_JOB); nothing is submitted" >&2; exit 1; }
    echo "REMINDER: diag is for a det job that did not agree; isolate the cause in the chat first (todo2.md)."
fi
if [ "$STAGE" = full ]; then
    # A det job in the queue stops it too: the gate reads the latest det job's comparisons.
    ! queued '^exp03-todo2-det$' || { echo "ERROR: a det job is in the queue; nothing is submitted" >&2; exit 1; }
    echo "condition to submit B_full (todo2_check.py --gate-full):"
    if ! "$PY" "$DIR/todo2_check.py" --gate-full --ledger-dir "$LEDGER_DIR"; then
        echo "ERROR: the condition to submit B_full does not hold; nothing is submitted" >&2
        exit 1
    fi
fi
if [ "$STAGE" != data ]; then
    code=0
    out=$(latest "$STAGE") || code=$?
    if [ "$RETRY" = 0 ]; then
        if [ "$code" -ne 2 ]; then
            echo "ERROR: $STAGE ledgers exist ($out); use: todo2_submit.sh retry $STAGE" >&2
            exit 1
        fi
        echo "ledger check: $out"
    else
        if [ "$code" -ne 0 ]; then
            echo "ERROR: no earlier $STAGE job to retry ($out); nothing is submitted" >&2
            exit 1
        fi
        echo "latest: $out"
        read -r job _ state _ <<< "$out"
        if [ "$state" = complete ]; then
            echo "ERROR: the latest $STAGE job $job is complete; there is nothing to retry" >&2
            exit 1
        fi
        RETRY_OF=$job
        echo "REMINDER: retry only a job that did not run to its end (time limit, node failure); never because of" \
             "its values (todo2.md)."
    fi
fi
# One line per job to submit: <job name> <time or -> <CAP_H or -> <RETRY_OF or -> <sbatch file> <args...>
if [ "$STAGE" = data ]; then
    PLAN=("$NAME - - - $JOB_ARGS")  # the time is in the sbatch header
else
    PLAN=("$NAME 02:00:00 2 $RETRY_OF $JOB_ARGS")
fi

# Every state counts (a cancelled or resubmitted job used SU too).
if ! SACCT=$(sacct -X -P -n -S "$SACCT_START" --format=JobID,JobName,Elapsed,AllocTRES); then
    echo "ERROR: sacct failed; nothing is submitted" >&2
    exit 1
fi
echo "TODO2 jobs so far (sacct since $SACCT_START, JobName exp03-todo2-*):"
printf '%s\n' "$SACCT" | awk -F'|' '
    $2 ~ /^exp03-todo2-/ {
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
CAPS=0
for p in "${PLAN[@]}"; do
    read -r name time cap rest <<< "$p"
    case "$name" in
        exp03-todo2-data) CAPS=$(awk -v c="$CAPS" 'BEGIN { printf "%.2f", c + 1 }') ;;
        *) CAPS=$(awk -v c="$CAPS" -v h="$cap" 'BEGIN { printf "%.2f", c + 2 * h }') ;;
    esac
done
echo "caps of the jobs to submit now: $CAPS SU"
cat <<'EOF'
cost caps (spec 10-2 sec. 12, todo2.md):
  data (V100)                       1 job   1 h   1 SU (expected under 0.1)
  det: orig, new, e25 (H100)        1 job   2 h   4 SU (expected about 1.6)
  full: B_full (H100)               1 job   2 h   4 SU (expected about 2.4)
  diag: origrep, new0 (H100)        0-1     2 h   4 SU (only if det did not agree; expected about 1)
  total                                           13 SU (expected about 4-5)
  reserve: decided by the user (CLAUDE.md 4.4 item 3)
REMINDER: compare spent + running caps + planned caps + reserve with the remaining SU (sacct; projects lags)
REMINDER: do not pull on Bridges-2 until every TODO2 job has ended (a job reads the repository when it starts)
EOF

CMDS=()
for p in "${PLAN[@]}"; do
    read -r name time cap retry file args <<< "$p"
    cmd="sbatch --job-name=$name"
    [ "$time" = - ] || cmd="$cmd --time=$time"
    if [ "$cap" != - ]; then
        [ "$retry" = - ] && retry=
        cmd="$cmd --export=ALL,CAP_H=$cap,RETRY_OF=$retry"
    fi
    CMDS+=("$cmd $DIR/$file${args:+ $args}")
done
for c in "${CMDS[@]}"; do
    echo "to submit: $c"
done
if [ -n "${DRY_RUN:-}" ]; then
    for c in "${CMDS[@]}"; do
        echo "DRY_RUN: $c"
    done
    echo "DRY_RUN: nothing was submitted"
    exit 0
fi
read -r -p "submit ${#CMDS[@]} job(s)? type yes: " answer
if [ "$answer" != yes ]; then
    echo "nothing was submitted"
    exit 1
fi
FAILED=0
for c in "${CMDS[@]}"; do
    read -r -a argv <<< "$c"
    if ! out=$("${argv[@]}" < /dev/null); then
        echo "ERROR: sbatch failed: $c" >&2
        FAILED=1
        continue
    fi
    if [[ $out =~ ^Submitted\ batch\ job\ ([0-9]+) ]]; then
        echo "${argv[1]#--job-name=} ${BASH_REMATCH[1]}"
    else
        echo "ERROR: unexpected sbatch output '$out' (the job may be queued): $c" >&2
        FAILED=1
    fi
done
exit $FAILED
