#!/bin/bash
# exp03 TODO11 (todo/todo11.md): submits the 4.2 check from a Bridges-2 login node (spec 13-3 sec. 6).
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/check42_submit.sh run            both points in one job
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/check42_submit.sh retry <jobid>  again, both points, only for a
#                                                                                      job that did not end
# The job is check42.sbatch named exp03-check42, --time=01:00:00. retry is only for a job that did not run to its end
# (time limit, node failure), never because of its values, and never for a job a stop condition stopped (its cause is
# looked into and decided in the chat). The repository must be $HOME/soap-cbs-probe (the third tree, pull only):
# checked here, with no variable to skip it. Cost (spec 13-3 sec. 6): the SU of the check42 jobs so far (sacct since
# 2026-10-28, JobName exp03-check42: elapsed x GPUs x 2 on H100, x 1 on V100 and L40S) + the time limits of the check42
# jobs in the queue x 2 SU + this job's 1 h x 2 SU must be at most 4 SU, or nothing is submitted.
# Prints the checks, then asks for "yes" (echo yes | answers it). DRY_RUN=1 prints them and submits nothing.
set -euo pipefail
usage() {
    echo "usage: [DRY_RUN=1] bash experiments/exp03_track3_baseline/check42_submit.sh run | retry <jobid>" >&2
    exit 1
}
STAGE=${1:-}
[ -f scripts/track3_check42_ledger.py ] || { echo "run from the repository root (~/soap-cbs-probe)" >&2; exit 1; }
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/soap-cbs-probe" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    echo "ERROR: the repository is $TOP, not \$HOME/soap-cbs-probe; check42 jobs are submitted only from there" >&2
    exit 1
fi
[ -d logs ] || { echo "logs/ is missing at the repository root; create it with: mkdir logs" >&2; exit 1; }
DIR=experiments/exp03_track3_baseline
PY=$PROJECT/envs/soap/bin/python
LEDGER_DIR=$PROJECT/ledger/runs
MANIFEST=$PROJECT/data/track3/manifest_103.json
SACCT_START=2026-10-28
LIMIT_SU=4
JOB_NAME=exp03-check42
ARG=
case "$STAGE" in
    run) [ $# -eq 1 ] || usage ;;
    retry)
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
led() {
    "$PY" scripts/track3_check42_ledger.py "$@"
}

RETRY=
if [ "$STAGE" = retry ]; then
    [ -f "$LEDGER_DIR/exp03-step5-check42_muonw_j$ARG.json" ] \
        || { echo "ERROR: no check42 ledger of job $ARG in $LEDGER_DIR; nothing is submitted" >&2; exit 1; }
    RETRY=$ARG
    echo "REMINDER: retry only a job that did not run to its end (time limit, node failure); never because of its" \
         "values, never a stopped job (todo11.md)."
fi
CAP_H=$(led cap-h)
echo "the 4.2 check: P1 (1x j=7, step 2844, job 49883652) and P2 (4x j=1, step 102, job 49883655), CAP_H $CAP_H h"
echo "precheck (scripts/track3_check42_ledger.py precheck):"
if ! led precheck --manifest "$MANIFEST" --retry-of-job "$RETRY" --ledger-dir "$LEDGER_DIR"; then
    echo "ERROR: the check before the job failed; nothing is submitted" >&2
    exit 1
fi
if queued "^$JOB_NAME\$"; then
    echo "ERROR: a job $JOB_NAME is in the queue; nothing is submitted" >&2
    exit 1
fi

# Cost (spec 13-3 sec. 6): every state of the check42 jobs counts (a cancelled job used SU too).
if ! SACCT=$(sacct -X -P -n -S "$SACCT_START" --format=JobID,JobName,Elapsed,AllocTRES); then
    echo "ERROR: sacct failed; nothing is submitted" >&2
    exit 1
fi
SPENT=$(printf '%s\n' "$SACCT" | awk -F'|' -v name="$JOB_NAME" '
    $2 == name {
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
RUNNING=$(printf '%s\n' "$QUEUE" | awk -v name="$JOB_NAME" '
    $2 == name {
        n = split($5, a, /[-:]/); h = (n == 4) ? a[1] * 24 + a[2] + a[3] / 60 : a[1] + a[2] / 60
        total += h * 2
    }
    END { printf "%.2f", total }')
NEW=$((CAP_H * 2))
TOTAL=$(awk -v a="$SPENT" -v b="$RUNNING" -v c="$NEW" 'BEGIN { printf "%.2f", a + b + c }')
echo "cost: spent $SPENT SU (sacct, JobName $JOB_NAME) + queued caps $RUNNING SU + this job $NEW SU = $TOTAL SU (limit $LIMIT_SU)"
if awk -v t="$TOTAL" -v l="$LIMIT_SU" 'BEGIN { exit !(t > l) }'; then
    echo "ERROR: $TOTAL SU is above the check42 limit of $LIMIT_SU SU; nothing is submitted" >&2
    exit 1
fi
cat <<'EOF'
REMINDER: compare spent + running caps + planned caps + reserve with the remaining SU (CLAUDE.md 4.4; sacct)
REMINDER: check42 jobs run from ~/soap-cbs-probe; do not pull there while one of them or a TODO7 job is running or waiting
EOF

CMD="sbatch --job-name=$JOB_NAME --time=$(printf '%02d' "$CAP_H"):00:00 --export=ALL,CAP_H=$CAP_H,RETRY_OF=$RETRY $DIR/check42.sbatch"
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
    echo "$JOB_NAME ${BASH_REMATCH[1]}"
else
    echo "ERROR: unexpected sbatch output '$out' (the job may be queued): $CMD" >&2
    exit 1
fi
