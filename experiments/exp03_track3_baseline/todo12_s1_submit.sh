#!/bin/bash
# exp03 TODO12 stage 1 (todo/todo12.md): submits the check job from a Bridges-2 login node (spec 14-1 sec. 8).
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_s1_submit.sh                the stage 1 check job
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_s1_submit.sh retry <jobid>  again, only for a job that
#                                                                                       did not complete
# The job is todo12_s1_check.sbatch named exp03-todo12-s1-check, --time=<CAP_H>:00:00. Refused if the tree is not
# clean, if the repository is not $HOME/soap-cbs-muoncmp (the TODO12 tree, pull only; no variable skips the check), if
# a TODO12 stage 1 job is in the queue, or if a valid stage 1 ledger exists (scripts/track3_cmp_ledger.py s1-precheck).
# retry is only for the latest valid stage 1 job that did not complete (time limit, node failure), never because of
# its values. Before submitting it prints git status, the queue, the settings of the 17 sub-runs, CAP_H, the SU of the
# TODO12 jobs so far (sacct rows since 2026-11-02 whose JobName starts with exp03-todo12-: elapsed x GPUs x 2 on H100,
# x 1 on V100 and L40S) and the thresholds of the analysis, then asks for "yes" (echo yes | answers it). The reserve and
# the remaining SU are compared by the user (CLAUDE.md 4.4); this script does not compare them.
# It also refuses while THRESHOLDS_CONFIRMED is False in scripts/track3_cmp_s1_check.py (spec 14-1 revision 1, R6):
# the thresholds are confirmed with the user just before the job and committed first; once they are confirmed, it
# refuses if B7_LIMIT is not a number (revision 2, R14).
# DRY_RUN=1 prints the same, says when it would refuse for the thresholds, and submits nothing.
set -euo pipefail
usage() {
    echo "usage: [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_s1_submit.sh [retry <jobid>]" >&2
    exit 1
}
[ -f scripts/track3_cmp_ledger.py ] || { echo "run from the repository root (~/soap-cbs-muoncmp)" >&2; exit 1; }
RETRY=
case "${1:-}" in
    "") [ $# -eq 0 ] || usage ;;
    retry)
        [ $# -eq 2 ] && [[ $2 =~ ^[0-9]+$ ]] || usage
        RETRY=$2 ;;
    *) usage ;;
esac
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/soap-cbs-muoncmp" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    echo "ERROR: the repository is $TOP, not \$HOME/soap-cbs-muoncmp; TODO12 jobs are submitted only from there" >&2
    exit 1
fi
# Slurm does not create the directory of --output=logs/%x-%j.out; a job whose log cannot be written loses it.
[ -d logs ] || { echo "logs/ is missing at the repository root; create it with: mkdir logs" >&2; exit 1; }
DIR=experiments/exp03_track3_baseline
PY=$PROJECT/envs/soap/bin/python
LEDGER_DIR=$PROJECT/ledger/runs
SACCT_START=2026-11-02
JOB_NAME=exp03-todo12-s1-check
LEDGER=("$PY" scripts/track3_cmp_ledger.py)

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
if printf '%s\n' "$QUEUE" | awk -v n="$JOB_NAME" '$2 == n { found = 1 } END { exit !found }'; then
    echo "ERROR: a $JOB_NAME job is in the queue; nothing is submitted" >&2
    exit 1
fi
echo "ledger check (scripts/track3_cmp_ledger.py s1-precheck):"
if ! "${LEDGER[@]}" s1-precheck --ledger-dir "$LEDGER_DIR" --retry-of-job "$RETRY"; then
    echo "ERROR: the ledger check failed; nothing is submitted" >&2
    exit 1
fi
if [ -n "$RETRY" ]; then
    echo "REMINDER: retry only a job that did not run to its end (time limit, node failure); never because of its" \
         "values (todo12.md)."
fi
CAP_H=$("${LEDGER[@]}" cap-h)
echo "CAP_H $CAP_H h (spec 14-1 sec. 8; expected about 2.3-3 h, sec. 14)"
echo "the 17 sub-runs (scripts/track3_cmp_ledger.py s1-env; <jobid> is the job's id, run dir <jobdir>/<sub-run>):"
for s in $("${LEDGER[@]}" s1-plan); do
    ENV_TEXT=$("${LEDGER[@]}" s1-env --sub-run "$s" --run-dir "<jobdir>/$s" --job-id "<jobid>" --project "$PROJECT")
    echo "  $s: $(printf '%s ' $ENV_TEXT)"
done
THRESHOLDS=$("$PY" scripts/track3_cmp_s1_check.py thresholds)
echo "thresholds of the analysis (scripts/track3_cmp_s1_check.py thresholds):"
echo "  $THRESHOLDS"
# prints unconfirmed (R6), b7 (confirmed, but B7_LIMIT is not a number: R14) or nothing
THRESHOLDS_STATE=$("$PY" -c 'import json, math, sys
t = json.loads(sys.argv[1])
b7 = t.get("b7_limit")
if t.get("confirmed") is not True:
    print("unconfirmed")
elif isinstance(b7, bool) or not isinstance(b7, (int, float)) or not math.isfinite(b7):
    print("b7")' "$THRESHOLDS")
case "$THRESHOLDS_STATE" in
    "") ;;
    unconfirmed)
        if [ -n "${DRY_RUN:-}" ]; then
            echo "DRY_RUN: THRESHOLDS_CONFIRMED is False in scripts/track3_cmp_s1_check.py; without DRY_RUN this" \
                 "would refuse to submit (spec 14-1 R6)"
        else
            echo "ERROR: the thresholds of the analysis are not confirmed (THRESHOLDS_CONFIRMED is False in" \
                 "scripts/track3_cmp_s1_check.py); confirm them with the user, commit them and pull; nothing is" \
                 "submitted (spec 14-1 R6)" >&2
            exit 1
        fi ;;
    b7)
        if [ -n "${DRY_RUN:-}" ]; then
            echo "DRY_RUN: B7_LIMIT is not a number in scripts/track3_cmp_s1_check.py; without DRY_RUN this would" \
                 "refuse to submit (spec 14-1 R14)"
        else
            echo "ERROR: the thresholds are confirmed but B7_LIMIT is not a number in scripts/track3_cmp_s1_check.py;" \
                 "nothing is submitted (spec 14-1 R14)" >&2
            exit 1
        fi ;;
    *)
        echo "ERROR: the thresholds of the analysis cannot be read ($THRESHOLDS_STATE); nothing is submitted" >&2
        exit 1 ;;
esac

# Every state counts (a cancelled or resubmitted job used SU too).
if ! SACCT=$(sacct -X -P -n -S "$SACCT_START" --format=JobID,JobName,Elapsed,AllocTRES); then
    echo "ERROR: sacct failed; nothing is submitted" >&2
    exit 1
fi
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
echo "cap of the job to submit now: $((CAP_H * 2)) SU (H100, $CAP_H h)"
# the cap of the cost line comes from CAP_H at 2 SU per H100 hour (spec 14-1 revision 3, R28)
echo "cost (spec 14-1 sec. 14, todo12.md) [guess]: about 2.3-3 h, about 5 SU; cap $CAP_H h, $((CAP_H * 2)) SU;" \
     "Ocean about 57 GB of saves"
cat <<'EOF'
REMINDER: compare spent + running caps + planned caps + reserve with the remaining SU (sacct; projects lags)
REMINDER: before submitting, check the Ocean allocation left with projects (the job checks only df's free space)
REMINDER: TODO12 jobs run from ~/soap-cbs-muoncmp; do not pull there while one of them is running or waiting
EOF

CMD="sbatch --job-name=$JOB_NAME --time=$(printf '%02d' "$CAP_H"):00:00 --export=ALL,CAP_H=$CAP_H,RETRY_OF=$RETRY $DIR/todo12_s1_check.sbatch"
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
