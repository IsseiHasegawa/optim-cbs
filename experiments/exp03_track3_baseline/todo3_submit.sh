#!/bin/bash
# exp03 TODO3 (todo/todo3.md): submits the runs from a Bridges-2 login node (spec 10-3 sec. 7).
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo3_submit.sh round1         the 5 first runs, only if there
#                                                                                   is no valid TODO3 ledger
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo3_submit.sh next           the next K of each batch, as
#                                                                                   scripts/track3_sweep_plan.py says
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo3_submit.sh retry <jobid>  the same B and K again, only
#                                                                                   for a run that did not end
# Each run is one job of todo3_run.sbatch named exp03-todo3-B<batch tokens>, with --time=<CAP_H>:00:00, CAP_H =
# ceil((1.3 T + 900) / 3600) h (scripts/track3_sweep_ledger.py cap-h; more than 48 h is refused). A batch with a TODO3
# job in the queue is not submitted. next writes the queue (squeue -u $USER -h -o "%i %j %T %M %l") to a temporary
# file for the plan and submits only the plan's next K; without DRY_RUN the plan's JSON is kept, never overwritten, as
# $PROJECT/runs/exp03/todo3_plans/plan_<UTC time>_<job ids submitted, joined by ->.json. retry is only for a run that
# did not run to its end (time limit, node failure), never because of its values (track3_sweep_ledger.py precheck
# checks that it is the latest valid run of its B and K and is not complete). Invalid ledgers (track3_sweep_ledger.py
# invalidate) are not counted.
# Before submitting it prints git status, the queue, the SU of the TODO3 jobs so far (sacct rows since 2026-10-25
# whose JobName starts with exp03-todo3-: elapsed x GPUs x 2 on H100, x 1 on V100 and L40S), the caps of the jobs it
# would submit and the cost table, then asks for "yes" (echo yes | answers it). The reserve and the remaining SU are
# compared by the user (CLAUDE.md 4.4); this script does not compare them.
# DRY_RUN=1 prints the checks and the sbatch commands and submits nothing.
# Run from the repository root (~/soap-cbs): the jobs run there, and Slurm writes their logs to logs/.
# Do not pull in ~/soap-cbs until every TODO3 job has ended: a job reads the repository files when it starts.
set -euo pipefail
usage() {
    echo "usage: [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo3_submit.sh round1 | next | retry <jobid>" >&2
    exit 1
}
STAGE=${1:-}
[ -f scripts/track3_sweep_ledger.py ] || { echo "run from the repository root (~/soap-cbs)" >&2; exit 1; }
# Slurm does not create the directory of --output=logs/%x-%j.out; a job whose log cannot be written loses it.
[ -d logs ] || { echo "logs/ is missing at the repository root; create it with: mkdir logs" >&2; exit 1; }
DIR=experiments/exp03_track3_baseline
PY=$PROJECT/envs/soap/bin/python
LEDGER_DIR=$PROJECT/ledger/runs
DATA_DIR=$PROJECT/data/track3/fineweb10B
SACCT_START=2026-10-25
RETRY_JOB=
case "$STAGE" in
    round1 | next) [ $# -eq 1 ] || usage ;;
    retry)
        [ $# -eq 2 ] && [[ $2 =~ ^[0-9]+$ ]] || usage
        RETRY_JOB=$2 ;;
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
cap_h() {
    "$PY" scripts/track3_sweep_ledger.py cap-h --batch-tokens "$1" --train-steps "$2"
}

# One line per job to submit: <batch tokens> <K> <CAP_H> <RETRY_OF or ->
PLAN=()
case "$STAGE" in
    round1)
        ! queued '^exp03-todo3-' || { echo "ERROR: a TODO3 job is in the queue; nothing is submitted" >&2; exit 1; }
        code=0
        out=$("$PY" scripts/track3_sweep_ledger.py latest --todo todo3 --ledger-dir "$LEDGER_DIR") || code=$?
        if [ "$code" -ne 2 ]; then
            echo "ERROR: TODO3 ledgers exist ($out); round1 is only for the first runs, use: todo3_submit.sh next" >&2
            exit 1
        fi
        echo "ledger check: $out"
        # Spec 10-3 sec. 5.2 and 7: K1(b) = round25(3,225 / b) for 1/4x, 1/2x, 2x, 4x, and 1x at 3,000
        for bk in "131072 12900" "262144 6450" "524288 3000" "1048576 1600" "2097152 800"; do
            read -r b k <<< "$bk"
            PLAN+=("$b $k $(cap_h "$b" "$k") -")
        done ;;
    next)
        QFILE=$(mktemp)
        OUT=$(mktemp)
        trap 'rm -f "$QFILE" "$OUT"' EXIT
        printf '%s\n' "$QUEUE" > "$QFILE"
        echo "plan (scripts/track3_sweep_plan.py):"
        if ! "$PY" scripts/track3_sweep_plan.py --ledger-dir "$LEDGER_DIR" --data-dir "$DATA_DIR" --queue "$QFILE" \
                --out "$OUT"; then
            echo "ERROR: the plan failed; nothing is submitted" >&2
            exit 1
        fi
        SUBMIT=$("$PY" -c 'import json, sys
for s in json.load(open(sys.argv[1]))["submit"]:
    print(s["batch_tokens"], s["train_steps"], s["cap_h"])' "$OUT")
        while read -r b k h; do
            [ -n "$b" ] || continue
            if queued "^exp03-todo3-B$b\$"; then
                echo "B $b: a job is in the queue; not submitted"
                continue
            fi
            PLAN+=("$b $k $h -")
        done <<< "$SUBMIT" ;;
    retry)
        shopt -s nullglob
        found=("$LEDGER_DIR"/exp03-step4-todo3_muon36_B*_K*_j"$RETRY_JOB".json)
        shopt -u nullglob
        [ ${#found[@]} -eq 1 ] || { echo "ERROR: ${#found[@]} TODO3 ledgers of job $RETRY_JOB in $LEDGER_DIR (1 expected); nothing is submitted" >&2; exit 1; }
        [[ $(basename "${found[0]}") =~ _B([0-9]+)_K([0-9]+)_j ]]
        b=${BASH_REMATCH[1]} k=${BASH_REMATCH[2]}
        ! queued "^exp03-todo3-B$b\$" || { echo "ERROR: a job exp03-todo3-B$b is in the queue; nothing is submitted" >&2; exit 1; }
        if ! "$PY" scripts/track3_sweep_ledger.py precheck --batch-tokens "$b" --train-steps "$k" \
                --retry-of-job "$RETRY_JOB" --ledger-dir "$LEDGER_DIR"; then
            echo "ERROR: job $RETRY_JOB cannot be retried; nothing is submitted" >&2
            exit 1
        fi
        echo "REMINDER: retry only a run that did not run to its end (time limit, node failure); never because of" \
             "its values (todo3.md)."
        PLAN+=("$b $k $(cap_h "$b" "$k") $RETRY_JOB") ;;
esac
if [ ${#PLAN[@]} -eq 0 ]; then
    echo "nothing to submit"
    exit 0
fi
for p in "${PLAN[@]}"; do
    read -r b k h _ <<< "$p"
    [ "$h" -le 48 ] || { echo "ERROR: B $b K $k needs CAP_H $h h, more than 48 h; nothing is submitted" >&2; exit 1; }
done

# Every state counts (a cancelled or resubmitted job used SU too).
if ! SACCT=$(sacct -X -P -n -S "$SACCT_START" --format=JobID,JobName,Elapsed,AllocTRES); then
    echo "ERROR: sacct failed; nothing is submitted" >&2
    exit 1
fi
echo "TODO3 jobs so far (sacct since $SACCT_START, JobName exp03-todo3-*):"
printf '%s\n' "$SACCT" | awk -F'|' '
    $2 ~ /^exp03-todo3-/ {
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
    read -r _ _ h _ <<< "$p"
    CAPS=$((CAPS + 2 * h))  # H100: 2 SU per hour
done
echo "caps of the jobs to submit now: $CAPS SU"
cat <<'EOF'
cost (spec 10-3 sec. 12, todo3.md):
  round1: 5 jobs (H100), caps 22 SU (1/4x 3 h, the others 2 h); expected about 11-12 SU
  TODO3 in all: expected about 27-35 SU; the worst case the rules allow about 235 SU (a K_max run about 12-24 SU)
  reserve: decided by the user (CLAUDE.md 4.4 item 3)
REMINDER: compare spent + running caps + planned caps + reserve with the remaining SU (sacct; projects lags)
REMINDER: do not pull in ~/soap-cbs until every TODO3 job has ended (a job reads the repository when it starts)
EOF

CMDS=()
for p in "${PLAN[@]}"; do
    read -r b k h retry <<< "$p"
    [ "$retry" = - ] && retry=
    CMDS+=("sbatch --job-name=exp03-todo3-B$b --time=$(printf '%02d' "$h"):00:00 --export=ALL,TODO3_B=$b,TODO3_K=$k,CAP_H=$h,RETRY_OF=$retry $DIR/todo3_run.sbatch")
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
IDS=()
for c in "${CMDS[@]}"; do
    read -r -a argv <<< "$c"
    if ! out=$("${argv[@]}" < /dev/null); then
        echo "ERROR: sbatch failed: $c" >&2
        FAILED=1
        continue
    fi
    if [[ $out =~ ^Submitted\ batch\ job\ ([0-9]+) ]]; then
        IDS+=("${BASH_REMATCH[1]}")
        echo "${argv[1]#--job-name=} ${BASH_REMATCH[1]}"
    else
        echo "ERROR: unexpected sbatch output '$out' (the job may be queued): $c" >&2
        FAILED=1
    fi
done
# The plan that chose these K is kept as the record of the rule (spec 10-3 sec. 7), only for jobs that were submitted.
if [ "$STAGE" = next ] && [ ${#IDS[@]} -gt 0 ]; then
    PLANS=$PROJECT/runs/exp03/todo3_plans
    mkdir -p "$PLANS"
    KEEP=$PLANS/plan_$(date -u +%Y%m%dT%H%M%SZ)_$(IFS=-; echo "${IDS[*]}").json
    if (set -o noclobber; cat "$OUT" > "$KEEP") 2> /dev/null; then
        echo "plan kept: $KEEP"
    else
        echo "ERROR: $KEEP exists; the plan is not kept and nothing is overwritten" >&2
        FAILED=1
    fi
fi
exit $FAILED
