#!/bin/bash
# exp03 stream M stage 3 (todo/todo9.md stage 3): submits the check job exp03-todo9-s3-check from a Bridges-2 login node
# (spec 11-4a sec. 7.3). One job of todo9_s3_check.sbatch runs every sub-run of sec. 7.1.
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo9_s3_check_submit.sh
# Checks first: the repository is $HOME/soap-cbs-s3 (the sixth tree, a separate clone, pull only; decision 93), the tree
# is clean, third_party/modded_nanogpt matches SHA256SUMS, logs/ exists, no job of the same name is in the queue and the
# ledger's precheck (no running check ledger). Then the cost (decision 99): the job's --time is the ledger's cap-h, its
# SU twice that (H100); the SU of the stage-3 jobs so far (sacct since 2026-10-30, JobName starting with
# exp03-todo9-s3-: elapsed x GPUs x 2 on H100, x 1 on V100 and L40S) + the caps of those in the queue + this job's cap
# must be at most 200 SU. Prints the checks, then asks for "yes" (echo yes | answers it). DRY_RUN=1 prints the sbatch
# command and the cost and submits nothing.
# Do not pull in ~/soap-cbs-s3 while a stage-3 job is running or waiting: a job reads the repository when it starts.
set -euo pipefail
[ $# -eq 0 ] || { echo "usage: [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo9_s3_check_submit.sh" >&2; exit 1; }
[ -f scripts/track3_muonh_s3_ledger.py ] || { echo "run from the repository root (~/soap-cbs-s3)" >&2; exit 1; }
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/soap-cbs-s3" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    echo "ERROR: the repository is $TOP, not \$HOME/soap-cbs-s3; stage 3 jobs are submitted only from there" >&2
    exit 1
fi
# Slurm does not create the directory of --output=logs/%x-%j.out; a job whose log cannot be written loses it.
[ -d logs ] || { echo "logs/ is missing at the repository root; create it with: mkdir logs" >&2; exit 1; }
DIR=experiments/exp03_track3_baseline
PY=$PROJECT/envs/soap/bin/python
LEDGER_DIR=$PROJECT/ledger/runs
SACCT_START=2026-10-30
LIMIT_SU=200
PREFIX=exp03-todo9-s3-
led() {
    "$PY" scripts/track3_muonh_s3_ledger.py "$@"
}

# 1. the checks
echo "HEAD $(git --no-optional-locks log -1 --format='%H %cd')"
echo "git status:"
STATUS=$(git --no-optional-locks status --porcelain)
echo "${STATUS:-  (clean)}"
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; nothing is submitted" >&2
    exit 1
fi
sha256sum -c third_party/modded_nanogpt/SHA256SUMS > /dev/null \
    || { echo "ERROR: third_party/modded_nanogpt differs from SHA256SUMS; nothing is submitted" >&2; exit 1; }
echo "third_party/modded_nanogpt matches SHA256SUMS"
NAME=$(led job-name)
H=$(led cap-h)
echo "queue (squeue -u $USER):"
QUEUE=$(squeue -u "$USER" -h -o "%i %j %T %M %l")
echo "${QUEUE:-  (empty)}"
if printf '%s\n' "$QUEUE" | awk -v n="$NAME" '$2 == n { found = 1 } END { exit !found }'; then
    echo "ERROR: a job $NAME is in the queue; nothing is submitted" >&2
    exit 1
fi
echo "precheck $NAME:"
led precheck --ledger-dir "$LEDGER_DIR" || { echo "ERROR: the check before $NAME failed; nothing is submitted" >&2; exit 1; }
NEW=$((2 * H))  # H100: 2 SU per hour

# 2. the cost: every state of the jobs counts (a cancelled job used SU too)
if ! SACCT=$(sacct -X -P -n -S "$SACCT_START" --format=JobID,JobName,Elapsed,AllocTRES); then
    echo "ERROR: sacct failed; nothing is submitted" >&2
    exit 1
fi
SPENT=$(printf '%s\n' "$SACCT" | awk -F'|' -v p="$PREFIX" '
    function su(elapsed, tres,    a, n, s, g, kv, rate, gpus) {
        n = split(elapsed, a, /[-:]/)
        s = (n == 4) ? a[1] * 86400 + a[2] * 3600 + a[3] * 60 + a[4] : a[1] * 3600 + a[2] * 60 + a[3]
        rate = 0; gpus = 0
        if (match(tres, /gres\/gpu:[a-z0-9]+-?[0-9]*=[0-9]+/)) {
            g = substr(tres, RSTART, RLENGTH); split(g, kv, "="); gpus = kv[2]; rate = (g ~ /h100/) ? 2 : 1
        } else if (match(tres, /gres\/gpu=[0-9]+/)) {  # no GPU type: counted at the H100 rate, the higher one
            g = substr(tres, RSTART, RLENGTH); split(g, kv, "="); gpus = kv[2]; rate = 2
        }
        return s / 3600 * gpus * rate
    }
    index($2, p) == 1 { t += su($3, $4) }
    END { printf "%.2f", t }')
QUEUED=$(printf '%s\n' "$QUEUE" | awk -v p="$PREFIX" '
    index($2, p) == 1 { n = split($5, a, /[-:]/); h = (n == 4) ? a[1] * 24 + a[2] + a[3] / 60 : a[1] + a[2] / 60
                        t += h * 2 }
    END { printf "%.2f", t }')
TOTAL=$(awk -v a="$SPENT" -v b="$QUEUED" -v c="$NEW" 'BEGIN { printf "%.2f", a + b + c }')
echo "cost of stage 3: spent $SPENT SU (sacct, JobName $PREFIX*) + queued caps $QUEUED SU + this job $NEW SU =" \
     "$TOTAL SU (limit $LIMIT_SU, decision 99)"
if awk -v t="$TOTAL" -v l="$LIMIT_SU" 'BEGIN { exit !(t > l) }'; then
    echo "ERROR: $TOTAL SU is above the stage-3 limit of $LIMIT_SU SU (decision 99); nothing is submitted" >&2
    exit 1
fi
CMD="sbatch --job-name=$NAME --time=$(printf '%02d' "$H"):00:00 --export=ALL,CAP_H=$H $DIR/todo9_s3_check.sbatch"
cat <<'EOF'
REMINDER: compare spent + running caps + planned caps + reserve with the remaining SU (CLAUDE.md 4.4 item 3; sacct,
  projects lags); this script does not compare them
REMINDER: a run stopped with scancel is closed by hand before anything else:
  track3_muonh_s3_ledger.py finish --run-id <run_id> --ledger-dir $PROJECT/ledger/runs --stopped
REMINDER: do not pull in ~/soap-cbs-s3 while a stage-3 job is running or waiting; stage 2 stays in ~/soap-cbs-muonh
EOF
echo "to submit: $CMD (cap $H h, $NEW SU)"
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
    echo "$NAME ${BASH_REMATCH[1]}"
else
    echo "ERROR: unexpected sbatch output '$out' (the job may be queued): $CMD" >&2
    exit 1
fi
