#!/bin/bash
# exp03 stream M, the time job (todo/todo9.md "段階2の準備：時間の専用job", spec 11-3a sec. 7): submits
# todo9_time.sbatch from a Bridges-2 login node.
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo9_time_submit.sh
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo9_time_submit.sh retry <jobid>
#       a rerun, only when the table of job <jobid> did not meet todo9.md's conditions and the user decided to run
#       again; the precheck requires it to name the latest time job, and refuses while a job (not invalid) has its five
#       runs complete and a table: make its ledgers invalid with the reason first (decision 23)
# The job is named exp03-todo9-time with --time=<CAP_H>:00:00, CAP_H = scripts/track3_muonh_time_ledger.py cap-h (3 h,
# decision 23). Checked before it is submitted: the repository is $HOME/soap-cbs-muonh (the fourth tree, pull only;
# no variable skips this), clean, third_party/modded_nanogpt matches SHA256SUMS; no job of $USER at all is in the
# queue (stream K included: the time job runs alone, decision 13); the ledger's precheck (no running stage-0 or time
# ledger, no table yet); the cost: the SU of the time jobs so far (sacct since 2026-10-29, JobName starting with
# exp03-todo9-time: elapsed x GPUs x 2 on H100, x 1 on V100 and L40S) + this job's cap x 2 SU must be at most 12 SU,
# and this job's cap at most 6 SU, or nothing is submitted.
# Prints the checks and the expected time, then asks for "yes" (echo yes | answers it). DRY_RUN=1 prints the checks,
# the sbatch command, the cap and the cost, and submits nothing.
# Do not pull in ~/soap-cbs-muonh while a stream M job is running or waiting: a job reads the repository when it starts.
set -euo pipefail
usage() {
    echo "usage: [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo9_time_submit.sh [retry <jobid>]" >&2
    exit 1
}
[ -f scripts/track3_muonh_time_ledger.py ] || { echo "run from the repository root (~/soap-cbs-muonh)" >&2; exit 1; }
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/soap-cbs-muonh" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    echo "ERROR: the repository is $TOP, not \$HOME/soap-cbs-muonh; stream M jobs are submitted only from there" >&2
    exit 1
fi
RETRY=
case $# in
    0) ;;
    2) [ "$1" = retry ] && [[ $2 =~ ^[0-9]+$ ]] || usage
       RETRY=$2 ;;
    *) usage ;;
esac
# Slurm does not create the directory of --output=logs/%x-%j.out; a job whose log cannot be written loses it.
[ -d logs ] || { echo "logs/ is missing at the repository root; create it with: mkdir logs" >&2; exit 1; }
DIR=experiments/exp03_track3_baseline
PY=$PROJECT/envs/soap/bin/python
LEDGER_DIR=$PROJECT/ledger/runs
SACCT_START=2026-10-29
JOB_NAME=exp03-todo9-time
JOB_LIMIT_SU=6
LIMIT_SU=12
led() {
    "$PY" scripts/track3_muonh_time_ledger.py "$@"
}

echo "HEAD $(git --no-optional-locks log -1 --format='%H %cd')"
echo "git status:"
STATUS=$(git --no-optional-locks status --porcelain)
echo "${STATUS:-  (clean)}"
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; nothing is submitted" >&2
    exit 1
fi
sha256sum -c third_party/modded_nanogpt/SHA256SUMS \
    || { echo "ERROR: third_party/modded_nanogpt differs from SHA256SUMS; nothing is submitted" >&2; exit 1; }
echo "queue (squeue -u $USER):"
QUEUE=$(squeue -u "$USER" -h -o "%i %j %T %M %l")
echo "${QUEUE:-  (empty)}"
if [ -n "$QUEUE" ]; then
    echo "ERROR: jobs of $USER are in the queue; the time job runs alone (decision 13, stream K included), nothing is" \
         "submitted" >&2
    exit 1
fi
echo "precheck (scripts/track3_muonh_time_ledger.py precheck):"
if ! led precheck --retry-of "$RETRY" --ledger-dir "$LEDGER_DIR"; then
    echo "ERROR: the check before the job failed; nothing is submitted" >&2
    exit 1
fi
[ -z "$RETRY" ] || echo "REMINDER: a rerun only when the table did not meet todo9.md's conditions, decided by the" \
                         "user; never because of its values"

# Cost: every state of the time jobs counts (a cancelled job used SU too).
if ! SACCT=$(sacct -X -P -n -S "$SACCT_START" --format=JobID,JobName,Elapsed,AllocTRES); then
    echo "ERROR: sacct failed; nothing is submitted" >&2
    exit 1
fi
echo "time jobs so far (sacct since $SACCT_START, JobName $JOB_NAME*):"
printf '%s\n' "$SACCT" | awk -F'|' -v p="$JOB_NAME" '
    index($2, p) == 1 { printf "  %s %s %s %s\n", $1, $2, $3, $4; n++ }
    END { if (!n) print "  (none)" }'
SPENT=$(printf '%s\n' "$SACCT" | awk -F'|' -v p="$JOB_NAME" '
    index($2, p) == 1 {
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
H=$(led cap-h)
NEW=$((2 * H))  # H100: 2 SU per hour
TOTAL=$(awk -v a="$SPENT" -v c="$NEW" 'BEGIN { printf "%.2f", a + c }')
echo "cost: spent $SPENT SU (sacct, JobName $JOB_NAME*) + this job $NEW SU = $TOTAL SU (limit $LIMIT_SU; a job" \
     "at most $JOB_LIMIT_SU)"
if [ "$NEW" -gt "$JOB_LIMIT_SU" ]; then
    echo "ERROR: this job's cap is $NEW SU, above $JOB_LIMIT_SU SU; nothing is submitted" >&2
    exit 1
fi
if awk -v t="$TOTAL" -v l="$LIMIT_SU" 'BEGIN { exit !(t > l) }'; then
    echo "ERROR: $TOTAL SU is above the limit of $LIMIT_SU SU (reruns included); nothing is submitted" >&2
    exit 1
fi
cat <<'EOF'
expected (spec 11-3a sec. 4) [guess, from stage 0's runs]: T about 80-88 minutes, about 2.7-2.9 SU: training 5 x 240
  steps about 34 min, compile about 3 min, 18 probes about 19 min, outside the clock (start, 2 evals, ledger,
  blind_check, close, 5.1, 5.2) about 20-25 min, the table and W&B about 3-5 min; cap 3 h (6 SU), 12 SU with the
  reruns (decision 23)
REMINDER: compare spent + running caps + planned caps + reserve with the remaining SU (CLAUDE.md 4.4 item 3; sacct,
  projects lags); this script does not compare them
REMINDER: submit no other job (stream K included) until this one ends; stage 2 waits for it (decision 13)
REMINDER: a run stopped with scancel is closed by hand: track3_muonh_time_ledger.py finish --run-id <run_id>
  --ledger-dir $PROJECT/ledger/runs --stopped
REMINDER: do not pull in ~/soap-cbs-muonh while a stream M job is running or waiting
EOF
CMD="sbatch --job-name=$JOB_NAME --time=$(printf '%02d' "$H"):00:00 --export=ALL,CAP_H=$H,RETRY_OF=$RETRY"
CMD="$CMD $DIR/todo9_time.sbatch"
echo "to submit: $CMD"
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: $CMD"
    echo "DRY_RUN: nothing was submitted"
    exit 0
fi
read -r -p "submit the time job? type yes: " answer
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
