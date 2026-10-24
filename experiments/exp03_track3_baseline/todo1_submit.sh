#!/bin/bash
# exp03 TODO1 (todo/todo1.md): submits the jobs from a Bridges-2 login node (spec 10-1 sec. 7).
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo1_submit.sh data
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo1_submit.sh muonw
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo1_submit.sh klsoap        (only if todo1_check.py --gate holds)
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo1_submit.sh retry muonw12
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo1_submit.sh retry klsoaph19 <7|8|9>
# Before submitting it prints git status, the queue, the SU of the TODO1 jobs so far (sacct rows since 2026-10-24
# whose JobName starts with exp03-todo1-: elapsed x GPUs x 2 on H100, x 1 on V100 and L40S), the caps of the jobs it
# would submit and the cost table, then asks for "yes". The reserve and the remaining SU are compared by the user
# (CLAUDE.md 4.4); this script does not compare them. It refuses if the tree is not clean, if a TODO1 job of the same
# stage is in the queue, if muonw or klsoap would duplicate runs that already have ledgers (use retry), and, for klsoap,
# if the condition to go on does not hold. DRY_RUN=1 prints the checks and the sbatch commands and submits nothing.
# Run from the repository root (~/soap-cbs): the jobs run there, and Slurm writes their logs to logs/.
# Do not pull on Bridges-2 until every TODO1 job has ended: a job reads the repository files when it starts.
set -euo pipefail
usage() {
    echo "usage: [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo1_submit.sh data | muonw | klsoap |" \
         "retry muonw12 | retry klsoaph19 <7|8|9>" >&2
    exit 1
}
STAGE=${1:-}
[ -f scripts/track3_ledger.py ] || { echo "run from the repository root (~/soap-cbs)" >&2; exit 1; }
# Slurm does not create the directory of --output=logs/%x-%j.out; a job whose log cannot be written loses it.
[ -d logs ] || { echo "logs/ is missing at the repository root; create it with: mkdir logs" >&2; exit 1; }
DIR=experiments/exp03_track3_baseline
PY=$PROJECT/envs/soap/bin/python
LEDGER_DIR=$PROJECT/ledger/runs
SACCT_START=2026-10-24

# One line per job to submit: <job name> <time or -> <CAP_H or -> <RETRY_OF or -> <sbatch file> <args...>
PLAN=()
case "$STAGE" in
    data) [ $# -eq 1 ] || usage; PLAN=("exp03-todo1-data - - - todo1_fetch_data.sbatch") ;;
    muonw) [ $# -eq 1 ] || usage; PLAN=("exp03-todo1-muonw12 05:00:00 5 - todo1_train.sbatch muonw12") ;;
    klsoap)
        [ $# -eq 1 ] || usage
        for s in 7 8 9; do
            PLAN+=("exp03-todo1-klsoaph19-s$s 04:00:00 4 - todo1_train.sbatch klsoaph19 $s")
        done ;;
    retry)
        case "${2:-}" in
            muonw12) [ $# -eq 2 ] || usage ;;
            klsoaph19) [ $# -eq 3 ] || usage; case "$3" in 7 | 8 | 9) ;; *) usage ;; esac ;;
            *) usage ;;
        esac ;;
    *) usage ;;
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
latest() {  # latest <record> [<seed>]: "<job> <run_id of trial 1> complete|incomplete <statuses>", exit 2 if none
    if [ $# -eq 2 ]; then
        "$PY" scripts/track3_ledger.py latest --record "$1" --seed "$2" --ledger-dir "$LEDGER_DIR"
    else
        "$PY" scripts/track3_ledger.py latest --record "$1" --ledger-dir "$LEDGER_DIR"
    fi
}

case "$STAGE" in
    data)
        ! queued '^exp03-todo1-data$' || { echo "ERROR: a data job is in the queue; nothing is submitted" >&2; exit 1; } ;;
    muonw)
        ! queued '^exp03-todo1-muonw12$' || { echo "ERROR: a muonw12 job is in the queue; nothing is submitted" >&2; exit 1; }
        code=0
        out=$(latest muonw12) || code=$?
        if [ "$code" -ne 2 ]; then
            echo "ERROR: muonw12 ledgers exist ($out); use: todo1_submit.sh retry muonw12" >&2
            exit 1
        fi ;;
    klsoap)
        ! queued '^exp03-todo1-klsoaph19-' || { echo "ERROR: a klsoaph19 job is in the queue; nothing is submitted" >&2; exit 1; }
        for s in 7 8 9; do
            code=0
            out=$(latest klsoaph19 "$s") || code=$?
            if [ "$code" -ne 2 ]; then
                echo "ERROR: klsoaph19 seed $s ledgers exist ($out); use: todo1_submit.sh retry klsoaph19 $s" >&2
                exit 1
            fi
        done
        echo "condition to go on (todo1_check.py --gate):"
        if ! "$PY" "$DIR/todo1_check.py" --gate --ledger-dir "$LEDGER_DIR"; then
            echo "ERROR: the condition to go on to KL-SOAP-H does not hold; nothing is submitted." \
                 "Follow the investigation order of todo/todo1.md" >&2
            exit 1
        fi ;;
    retry)
        RECORD=$2
        if [ "$RECORD" = muonw12 ]; then
            NAME=exp03-todo1-muonw12 TIME=05:00:00 CAP=5 ARGS=muonw12
            code=0
            out=$(latest muonw12) || code=$?
        else
            NAME=exp03-todo1-klsoaph19-s$3 TIME=04:00:00 CAP=4 ARGS="klsoaph19 $3"
            code=0
            out=$(latest klsoaph19 "$3") || code=$?
        fi
        if [ "$code" -ne 0 ]; then
            echo "ERROR: no earlier run to retry ($out); nothing is submitted" >&2
            exit 1
        fi
        echo "latest: $out"
        read -r job first state statuses <<< "$out"
        if [ "$state" = complete ]; then
            echo "ERROR: the latest $NAME job $job is complete; there is nothing to retry" >&2
            exit 1
        fi
        if queued "^$NAME\$"; then
            echo "ERROR: a $NAME job is in the queue; nothing is submitted" >&2
            exit 1
        fi
        echo "REMINDER: retry only a job that did not run to its end (time limit, node failure); never because of" \
             "its val loss (Track 3 rule 5, todo1.md)."
        PLAN=("$NAME $TIME $CAP $first todo1_train.sbatch $ARGS") ;;
esac

# Every state counts (a cancelled or resubmitted job used SU too).
if ! SACCT=$(sacct -X -P -n -S "$SACCT_START" --format=JobID,JobName,Elapsed,AllocTRES); then
    echo "ERROR: sacct failed; nothing is submitted" >&2
    exit 1
fi
echo "TODO1 jobs so far (sacct since $SACCT_START, JobName exp03-todo1-*):"
printf '%s\n' "$SACCT" | awk -F'|' '
    $2 ~ /^exp03-todo1-/ {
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
        exp03-todo1-data) CAPS=$(awk -v c="$CAPS" 'BEGIN { printf "%.2f", c + 0.75 }') ;;
        *) CAPS=$(awk -v c="$CAPS" -v h="$cap" 'BEGIN { printf "%.2f", c + 2 * h }') ;;
    esac
done
echo "caps of the jobs to submit now: $CAPS SU"
cat <<'EOF'
cost caps (spec 10-1 sec. 7, todo1.md):
  data (V100)                1 job   0.75 h   0.75 SU
  muonw12 (H100, 3 trials)   1 job   5 h     10 SU
  klsoaph19 (H100)           3 jobs  4 h     24 SU
  total                                       34.75 SU (todo1.md limit 43 SU)
  reserve: decided by the user (CLAUDE.md 4.4 item 3)
REMINDER: compare spent + running caps + planned caps + reserve with the remaining SU (sacct; projects lags)
REMINDER: do not pull on Bridges-2 until every TODO1 job has ended (a job reads the repository when it starts)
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
