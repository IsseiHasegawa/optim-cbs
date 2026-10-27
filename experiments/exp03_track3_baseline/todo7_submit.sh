#!/bin/bash
# exp03 TODO7 (todo/todo7.md): submits the GNS probe jobs from a Bridges-2 login node (spec 10-6 sec. 5).
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo7_submit.sh pilot               1x (job 49883652), step 3250,
#                                                                                         val loss twice, fp32 check
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo7_submit.sh run <parent job>    the 8 saved steps of a TODO8
#                                                                                         first run, only after a pilot
#                                                                                         that passed
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo7_submit.sh retry <jobid>       the same parent and mode
#                                                                                         again, all its steps, only
#                                                                                         for a job that did not end
# Each job is one job of todo7_probe.sbatch named exp03-todo7-B<parent batch tokens>, --time=<CAP_H>:00:00: the pilot
# 1 h; a run ceil((8 x 1.3 x T_pilot + 900) / 3600) h, T_pilot the pilot's main time (track3_gns_ledger.py cap-h).
# run needs the latest valid pilot to be complete with |val loss - the parent's final val loss| <= 5e-4, a main time
# <= 900 s and no stop (track3_gns_ledger.py pilot-gate); 1x's step 3250 is then measured again by its run, whose
# value the analysis uses. retry is only for a job that did not run to its end (time limit, node failure), never
# because of its values. The repository must be $HOME/soap-cbs-probe (the third tree, pull only): checked here, with
# no variable to skip it. Cost (todo7.md): the SU of the TODO7 jobs so far (sacct since 2026-10-26, JobName
# exp03-todo7-*: elapsed x GPUs x 2 on H100, x 1 on V100 and L40S) + the time limits of the TODO7 jobs in the queue x
# 2 SU + the jobs to submit x CAP_H x 2 SU must be at most 20 SU, or nothing is submitted.
# Prints the checks, then asks for "yes" (echo yes | answers it). DRY_RUN=1 prints them and submits nothing.
set -euo pipefail
usage() {
    echo "usage: [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo7_submit.sh pilot | run <parent job> | retry <jobid>" >&2
    exit 1
}
STAGE=${1:-}
[ -f scripts/track3_gns_ledger.py ] || { echo "run from the repository root (~/soap-cbs-probe)" >&2; exit 1; }
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/soap-cbs-probe" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    echo "ERROR: the repository is $TOP, not \$HOME/soap-cbs-probe; TODO7 jobs are submitted only from there" >&2
    exit 1
fi
[ -d logs ] || { echo "logs/ is missing at the repository root; create it with: mkdir logs" >&2; exit 1; }
DIR=experiments/exp03_track3_baseline
PY=$PROJECT/envs/soap/bin/python
LEDGER_DIR=$PROJECT/ledger/runs
MANIFEST=$PROJECT/data/track3/manifest_103.json
SACCT_START=2026-10-26
LIMIT_SU=20
PILOT_PARENT=49883652
ARG=
case "$STAGE" in
    pilot) [ $# -eq 1 ] || usage ;;
    run | retry)
        [ $# -eq 2 ] && [[ $2 =~ ^[0-9]+$ ]] || usage
        ARG=$2 ;;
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
gns() {
    "$PY" scripts/track3_gns_ledger.py "$@" --ledger-dir "$LEDGER_DIR"
}

RETRY=
case "$STAGE" in
    pilot)
        MODE=pilot
        PARENT=$PILOT_PARENT ;;
    run)
        MODE=run
        PARENT=$ARG
        echo "pilot gate (scripts/track3_gns_ledger.py pilot-gate):"
        if ! gns pilot-gate; then
            echo "ERROR: the pilot does not allow a run; nothing is submitted" >&2
            exit 1
        fi ;;
    retry)
        shopt -s nullglob
        found=("$LEDGER_DIR"/exp03-step4-todo7_gns_muonw_B*_K*_j"$ARG".json "$LEDGER_DIR"/exp03-step4-todo7_gns_muonw_B*_K*_j"$ARG"_pilot.json)
        shopt -u nullglob
        [ ${#found[@]} -eq 1 ] || { echo "ERROR: ${#found[@]} TODO7 ledgers of job $ARG in $LEDGER_DIR (1 expected); nothing is submitted" >&2; exit 1; }
        read -r MODE PARENT <<< "$("$PY" -c 'import json, sys
r = json.load(open(sys.argv[1]))
print(r["mode"], r["parent_job_id"])' "${found[0]}")"
        RETRY=$ARG
        echo "REMINDER: retry only a job that did not run to its end (time limit, node failure); never because of" \
             "its values (todo7.md)." ;;
esac
CAP_H=$(gns cap-h --mode "$MODE")
PARENT_LINE=$(gns parent --parent-job "$PARENT")  # assigned first: a parent that is not there stops here
read -r PARENT_RID B K SAVE_DIR SAVE_STEPS <<< "$PARENT_LINE"
echo "$MODE of $PARENT_RID (job $PARENT), B $B, K $K, steps $([ "$MODE" = pilot ] && echo 3250 || echo "$SAVE_STEPS"), CAP_H $CAP_H h"
echo "precheck (scripts/track3_gns_ledger.py precheck):"
if ! gns precheck --mode "$MODE" --parent-job "$PARENT" --manifest "$MANIFEST" --retry-of-job "$RETRY"; then
    echo "ERROR: the check before the job failed; nothing is submitted" >&2
    exit 1
fi
if queued "^exp03-todo7-B$B\$"; then
    echo "ERROR: a job exp03-todo7-B$B is in the queue; nothing is submitted" >&2
    exit 1
fi

# Cost (todo7.md): every state of the TODO7 jobs counts (a cancelled job used SU too).
if ! SACCT=$(sacct -X -P -n -S "$SACCT_START" --format=JobID,JobName,Elapsed,AllocTRES); then
    echo "ERROR: sacct failed; nothing is submitted" >&2
    exit 1
fi
SPENT=$(printf '%s\n' "$SACCT" | awk -F'|' '
    $2 ~ /^exp03-todo7-/ {
        n = split($3, a, /[-:]/); s = (n == 4) ? a[1] * 86400 + a[2] * 3600 + a[3] * 60 + a[4] : a[1] * 3600 + a[2] * 60 + a[3]
        rate = 0; gpus = 0
        if (match($4, /gres\/gpu:[a-z0-9]+-?[0-9]*=[0-9]+/)) {
            g = substr($4, RSTART, RLENGTH); split(g, kv, "="); gpus = kv[2]; rate = (g ~ /h100/) ? 2 : 1
        } else if (match($4, /gres\/gpu=[0-9]+/)) {  # no GPU type: counted at the H100 rate, the higher one
            g = substr($4, RSTART, RLENGTH); split(g, kv, "="); gpus = kv[2]; rate = 2
        }
        total += s / 3600 * gpus * rate
    }
    END { printf "%.2f", total }')
RUNNING=$(printf '%s\n' "$QUEUE" | awk '
    $2 ~ /^exp03-todo7-/ {
        n = split($5, a, /[-:]/); h = (n == 4) ? a[1] * 24 + a[2] + a[3] / 60 : a[1] + a[2] / 60
        total += h * 2
    }
    END { printf "%.2f", total }')
NEW=$((CAP_H * 2))
TOTAL=$(awk -v a="$SPENT" -v b="$RUNNING" -v c="$NEW" 'BEGIN { printf "%.2f", a + b + c }')
echo "cost: spent $SPENT SU (sacct, JobName exp03-todo7-*) + queued caps $RUNNING SU + this job $NEW SU = $TOTAL SU (limit $LIMIT_SU)"
if awk -v t="$TOTAL" -v l="$LIMIT_SU" 'BEGIN { exit !(t > l) }'; then
    echo "ERROR: $TOTAL SU is above the TODO7 limit of $LIMIT_SU SU; nothing is submitted" >&2
    exit 1
fi
cat <<'EOF'
REMINDER: compare spent + running caps + planned caps + reserve with the remaining SU (CLAUDE.md 4.4; sacct)
REMINDER: TODO7 jobs run from ~/soap-cbs-probe; do not pull there while one of them is running or waiting
EOF

CMD="sbatch --job-name=exp03-todo7-B$B --time=$(printf '%02d' "$CAP_H"):00:00 --export=ALL,TODO7_MODE=$MODE,TODO7_PARENT_JOB=$PARENT,CAP_H=$CAP_H,RETRY_OF=$RETRY $DIR/todo7_probe.sbatch"
echo "to submit: $CMD"
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: $CMD"
    echo "DRY_RUN: nothing was submitted"
    exit 0
fi
read -r -p "submit 1 job? type yes: " answer
if [ "$answer" != yes ]; then
    echo "nothing was submitted"
    exit 1
fi
read -r -a argv <<< "$CMD"
if ! out=$("${argv[@]}" < /dev/null); then
    echo "ERROR: sbatch failed: $CMD" >&2
    exit 1
fi
if [[ $out =~ ^Submitted\ batch\ job\ ([0-9]+) ]]; then
    echo "exp03-todo7-B$B ${BASH_REMATCH[1]}"
else
    echo "ERROR: unexpected sbatch output '$out' (the job may be queued): $CMD" >&2
    exit 1
fi
