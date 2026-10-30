#!/bin/bash
# exp03 stream K stage 0 (todo/todo10.md stage 0): submits the jobs from a Bridges-2 login node (spec 12-2 sec. 12.5).
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo10_submit.sh s0
#       dang, rec19, det and timing at once, then recheck with --dependency=afterany:<det's id>
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo10_submit.sh recheck
#       recheck alone, afterany on a det job in the queue if there is one; when a stopped (or failed) recheck is in the
#       ledgers, submit it with retry <that job id> instead (the precheck refuses a new one)
#   [DRY_RUN=1] [DIAGNOSTIC=1] bash experiments/exp03_track3_baseline/todo10_submit.sh retry <jobid>
#       that job's unit again, only for a run failed, stopped or invalid (or never started), and for det only as
#       todo10.md's rule 3b allows (once, after a comparison undetermined for a reason that is not a value); with
#       DIAGNOSTIC=1 a second run for diagnosis, of any run, marked as not used for the verdicts
# Each job is named exp03-todo10-s0-<unit> (dang, rec19, det, recheck, timing) with --time=<CAP_H>:00:00, CAP_H from
# scripts/track3_klsoap_ledger.py cap-h (spec 12-2 sec. 6: 5, 4, 3, 1 and 3 h). recheck depends on det with afterany,
# not afterok: det ends with exit 0 also when its comparison fails, and a det job that fails would leave an afterok job
# waiting for ever; the recheck's own precheck decides whether it computes. If det's comparison fails, the user cancels
# dang and rec19 (scancel; timing is not stopped), closes their ledgers (track3_klsoap_ledger.py finish --run-id <id>
# --stopped) and marks them invalid (invalidate <run_id> --reason ...).
# The repository must be $HOME/soap-cbs-klsoap (the fifth tree, pull only): checked here, with no variable to skip it,
# and again in each job; it must be clean, have logs/, and HEAD's todo10.md must hold the stage-0 section ("## 段階0："),
# read whole before grep (a git show piped into grep -q fails with SIGPIPE under pipefail once the file outgrows the
# pipe; stream M's todo9_s2_submit.sh lines 96-99). A unit with a job of its name in the queue is not submitted. The
# ledger's precheck of each unit runs here too; the recheck's without its parent (--no-parent) when a det job is to come
# before it.
# Space (stream K decision 5-3): the free space under $PROJECT (df) must be more than the saves of the jobs to submit
# (dang 20 GB, det 22.5 GB) and of stream K's jobs with saves in the queue, or nothing is submitted.
# Cost (spec 12-2 sec. 6 and 12.5): the SU of the stage-0 jobs so far (sacct since 2026-10-30, JobName starting with
# exp03-todo10-s0-: elapsed x GPUs x 2 on H100, x 1 on V100 and L40S) + the time limits of those in the queue x 2 SU +
# the time limits of the jobs to submit x 2 SU must be at most 40 SU, or nothing is submitted. Stream M's jobs in the
# queue (exp03-todo9-*) are shown with their state, time limit and SU (rules 9 and 10 between the streams, S10).
# Prints the checks, then asks for "yes" (echo yes | answers it). DRY_RUN=1 prints the checks, the sbatch commands, the
# caps and the cost, and submits nothing.
# Do not pull in ~/soap-cbs-klsoap while a stream K job is running or waiting: a job reads the repository when it
# starts.
set -euo pipefail
usage() {
    echo "usage: [DRY_RUN=1] [DIAGNOSTIC=1] bash experiments/exp03_track3_baseline/todo10_submit.sh" \
         "s0 | recheck | retry <jobid>" >&2
    exit 1
}
STAGE=${1:-}
[ -f scripts/track3_klsoap_ledger.py ] || { echo "run from the repository root (~/soap-cbs-klsoap)" >&2; exit 1; }
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/soap-cbs-klsoap" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    echo "ERROR: the repository is $TOP, not \$HOME/soap-cbs-klsoap; stream K jobs are submitted only from there" >&2
    exit 1
fi
# Slurm does not create the directory of --output=logs/%x-%j.out; a job whose log cannot be written loses it.
[ -d logs ] || { echo "logs/ is missing at the repository root; create it with: mkdir logs" >&2; exit 1; }
DIR=experiments/exp03_track3_baseline
PY=$PROJECT/envs/soap/bin/python
LEDGER_DIR=$PROJECT/ledger/runs
SACCT_START=2026-10-30
LIMIT_SU=40
PREFIX=exp03-todo10-s0-
STREAM_M=exp03-todo9-
DIAGNOSTIC=${DIAGNOSTIC:-}
ARG=
case "$STAGE" in
    s0 | recheck) [ $# -eq 1 ] || usage ;;
    retry)
        [ $# -eq 2 ] && [[ $2 =~ ^[0-9]+$ ]] || usage
        ARG=$2 ;;
    *) usage ;;
esac
if [ -n "$DIAGNOSTIC" ] && { [ "$DIAGNOSTIC" != 1 ] || [ "$STAGE" != retry ]; }; then
    echo "ERROR: DIAGNOSTIC=1 goes only with retry <jobid>" >&2
    exit 1
fi

echo "HEAD $(git --no-optional-locks log -1 --format='%H %cd')"
echo "git status:"
STATUS=$(git --no-optional-locks status --porcelain)
echo "${STATUS:-  (clean)}"
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; nothing is submitted" >&2
    exit 1
fi
# Read whole first: grep -q stops at the first match, and under pipefail a git show piped into it then fails with
# SIGPIPE once todo10.md outgrows the pipe.
if ! TODO10_HEAD=$(git --no-optional-locks show "HEAD:$DIR/todo/todo10.md") \
        || ! grep -q '^## 段階0：' <<< "$TODO10_HEAD"; then
    echo "ERROR: HEAD's todo10.md has no stage-0 section (## 段階0：); nothing is submitted" >&2
    exit 1
fi
echo "HEAD's todo10.md has the stage-0 section"
echo "queue (squeue -u $USER):"
QUEUE=$(squeue -u "$USER" -h -o "%i %j %T %M %l")
echo "${QUEUE:-  (empty)}"
queued() {  # queued <job name>: a job of that name is in the queue, in any state
    printf '%s\n' "$QUEUE" | awk -v n="$1" '$2 == n { found = 1 } END { exit !found }'
}
led() {
    "$PY" scripts/track3_klsoap_ledger.py "$@"
}

UNITS=()
RETRY=
case "$STAGE" in
    s0) UNITS=(dang rec19 det timing recheck) ;;
    recheck) UNITS=(recheck) ;;
    retry)
        shopt -s nullglob
        found=("$LEDGER_DIR"/exp03-step5-klsoap-s0_*_j"$ARG".json)
        shopt -u nullglob
        if [ ${#found[@]} -eq 0 ]; then
            echo "ERROR: no stage-0 ledger of job $ARG in $LEDGER_DIR; nothing is submitted" >&2
            exit 1
        fi
        unit=
        for f in "${found[@]}"; do
            role=$(basename "$f" | sed -E 's/^exp03-step5-klsoap-s0_([a-z0-9-]+)_B.*/\1/')
            case "$role" in det-orig1 | det-orig2 | det-orig3 | det-copy) u=det ;; *) u=$role ;; esac
            [ -z "$unit" ] || [ "$unit" = "$u" ] || { echo "ERROR: job $ARG has ledgers of $unit and $u" >&2; exit 1; }
            unit=$u
        done
        UNITS=("$unit")
        RETRY=$ARG
        if [ -n "$DIAGNOSTIC" ]; then
            echo "a second run for diagnosis of job $ARG ($unit): its ledgers are marked diagnostic and never used" \
                 "for the verdicts"
        else
            echo "REMINDER: retry only a run that is failed, stopped or invalid (time limit, node failure, a run"
            echo "  stopped after det failed), and det only once after a comparison undetermined for a reason that is not a"
            echo "  value (todo10.md rule 3b); never because of its values."
        fi ;;
esac
DIAG=()
[ -z "$DIAGNOSTIC" ] || DIAG=(--diagnostic)
for u in "${UNITS[@]}"; do
    if queued "$PREFIX$u"; then
        echo "ERROR: a job $PREFIX$u is in the queue; nothing is submitted" >&2
        exit 1
    fi
done
DET_QUEUED=$(printf '%s\n' "$QUEUE" | awk -v n="${PREFIX}det" '$2 == n { id = $1 } END { print id }')
for u in "${UNITS[@]}"; do
    NO_PARENT=()
    if [ "$u" = recheck ] && { [ "$STAGE" = s0 ] || [ -n "$DET_QUEUED" ]; }; then
        # all but the parent here; the recheck's job checks its parent after det ends
        NO_PARENT=(--no-parent)
    fi
    echo "precheck $u (scripts/track3_klsoap_ledger.py precheck${NO_PARENT[@]+ ${NO_PARENT[*]}}):"
    if ! led precheck --unit "$u" --retry-of "$RETRY" ${DIAG[@]+"${DIAG[@]}"} ${NO_PARENT[@]+"${NO_PARENT[@]}"} \
            --ledger-dir "$LEDGER_DIR"; then
        echo "ERROR: the check before $u failed; nothing is submitted" >&2
        exit 1
    fi
done

# Space (stream K decision 5-3): the saves of these jobs and of stream K's jobs with saves in the queue.
save_bytes() {  # save_bytes <unit>: the saves of its job under $PROJECT
    case "$1" in
        dang) echo 20000000000 ;;  # 8 smallest sets x 2.5 GB
        det) echo 22500000000 ;;  # det-copy: 3 x (5.0 + 2.5) GB; the observation saves are on $LOCAL
        *) echo 0 ;;
    esac
}
NEED_NEW=0
for u in "${UNITS[@]}"; do
    NEED_NEW=$((NEED_NEW + $(save_bytes "$u")))
done
NEED_QUEUED=0
for u in dang det; do
    n=$(printf '%s\n' "$QUEUE" | awk -v n="$PREFIX$u" '$2 == n { c++ } END { print c + 0 }')
    NEED_QUEUED=$((NEED_QUEUED + n * $(save_bytes "$u")))
done
AVAIL_KB=$(df -Pk "$PROJECT" | awk 'NR == 2 { print $4 }')
[[ $AVAIL_KB =~ ^[0-9]+$ ]] || { echo "ERROR: df -Pk $PROJECT gave no free space ('$AVAIL_KB')" >&2; exit 1; }
NEED=$((NEED_NEW + NEED_QUEUED))
echo "space: $((AVAIL_KB * 1024)) bytes free under $PROJECT (df); these jobs' saves $NEED_NEW + stream K's queued" \
     "jobs' saves $NEED_QUEUED = $NEED bytes"
if [ "$NEED" -gt 0 ] && [ $((AVAIL_KB * 1024)) -le "$NEED" ]; then
    echo "ERROR: not more free space under $PROJECT than the saves need; nothing is submitted" >&2
    exit 1
fi

# Cost: every state of the stage-0 jobs counts (a cancelled job used SU too).
if ! SACCT=$(sacct -X -P -n -S "$SACCT_START" --format=JobID,JobName,Elapsed,AllocTRES); then
    echo "ERROR: sacct failed; nothing is submitted" >&2
    exit 1
fi
echo "stage-0 jobs so far (sacct since $SACCT_START, JobName $PREFIX*):"
printf '%s\n' "$SACCT" | awk -F'|' -v p="$PREFIX" '
    index($2, p) == 1 { printf "  %s %s %s %s\n", $1, $2, $3, $4; n++ }
    END { if (!n) print "  (none)" }'
SPENT=$(printf '%s\n' "$SACCT" | awk -F'|' -v p="$PREFIX" '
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
queued_su() {  # queued_su <prefix>: the time limits of the queued jobs whose name starts with prefix, x 2 SU
    printf '%s\n' "$QUEUE" | awk -v p="$1" '
        index($2, p) == 1 {
            n = split($5, a, /[-:]/); h = (n == 4) ? a[1] * 24 + a[2] + a[3] / 60 : a[1] + a[2] / 60
            total += h * 2
        }
        END { printf "%.2f", total }'
}
RUNNING=$(queued_su "$PREFIX")
NEW=0
for u in "${UNITS[@]}"; do
    NEW=$((NEW + 2 * $(led cap-h --unit "$u")))  # H100: 2 SU per hour
done
TOTAL=$(awk -v a="$SPENT" -v b="$RUNNING" -v c="$NEW" 'BEGIN { printf "%.2f", a + b + c }')
echo "cost: spent $SPENT SU (sacct, JobName $PREFIX*) + queued caps $RUNNING SU + these jobs $NEW SU = $TOTAL SU" \
     "(limit $LIMIT_SU)"
if awk -v t="$TOTAL" -v l="$LIMIT_SU" 'BEGIN { exit !(t > l) }'; then
    echo "ERROR: $TOTAL SU is above the stage-0 limit of $LIMIT_SU SU; nothing is submitted" >&2
    exit 1
fi
echo "stream M's jobs in the queue (JobName $STREAM_M*; name, state, time limit; losses are not read):"
printf '%s\n' "$QUEUE" | awk -v p="$STREAM_M" 'index($2, p) == 1 { printf "  %s %s %s\n", $2, $3, $5; n++ }
    END { if (!n) print "  (none)" }'
echo "stream M's queued caps: $(queued_su "$STREAM_M") SU"
cat <<'EOF'
cost (spec 12-2 sec. 6, todo10.md): caps dang 5 h (10 SU), rec19 4 h (8 SU), det 3 h (6 SU), recheck 1 h (2 SU), timing
  3 h (6 SU), planned 32 SU in all; expected about 18 SU [guess]; the stage-0 limit, retries and second runs for
  diagnosis included, is 40 SU
REMINDER: compare spent + running caps + planned caps + reserve with the remaining SU (CLAUDE.md 4.4 item 3; sacct,
  projects lags); this script does not compare them
REMINDER: the SU and the Ocean space of both streams together are checked by the user before submitting (stream M's
  saves cannot be counted here; rules 9 and 10 between the streams)
REMINDER: run 1 saves 8 x about 2.1 GB under $PROJECT/checkpoints and det about 19 GB (det-copy's saves) under
  $PROJECT/runs/exp03; det's observation saves (about 120 GB) go to the node's local disk and are gone after the job
REMINDER: a run stopped with scancel is closed by hand before anything else:
  track3_klsoap_ledger.py finish --run-id <run_id> --ledger-dir $PROJECT/ledger/runs --stopped, then invalidate if it
  cannot be used; a failed or stopped run is submitted again only with todo10_submit.sh retry <jobid>
REMINDER: do not pull in ~/soap-cbs-klsoap while a stream K job is running or waiting
EOF

cmd_of() {  # cmd_of <unit> [<job id recheck depends on>]
    local u=$1 dep=${2:-} h script role=
    h=$(led cap-h --unit "$u")
    case "$u" in
        dang | rec19) script=todo10_s0_train.sbatch; role="TODO10_ROLE=$u," ;;
        det) script=todo10_s0_det.sbatch ;;
        recheck) script=todo10_s0_recheck.sbatch ;;
        timing) script=todo10_s0_timing.sbatch ;;
    esac
    echo "sbatch --job-name=$PREFIX$u --time=$(printf '%02d' "$h"):00:00${dep:+ --dependency=afterany:$dep}" \
         "--export=ALL,${role}CAP_H=$h,RETRY_OF=$RETRY,TODO10_DIAGNOSTIC=$DIAGNOSTIC $DIR/$script"
}
dep_of() {  # dep_of <unit> <det job id of this submission>: the job recheck waits for
    if [ "$1" != recheck ]; then
        echo ""
    elif [ "$STAGE" = s0 ]; then
        echo "$2"
    else
        echo "$DET_QUEUED"
    fi
}
for u in "${UNITS[@]}"; do
    echo "to submit: $(cmd_of "$u" "$(dep_of "$u" "<det jobid>")")"
done
if [ -n "${DRY_RUN:-}" ]; then
    for u in "${UNITS[@]}"; do
        echo "DRY_RUN: $(cmd_of "$u" "$(dep_of "$u" "<det jobid>")")"
    done
    echo "DRY_RUN: nothing was submitted"
    exit 0
fi
read -r -p "submit ${#UNITS[@]} job(s)? type yes: " answer
if [ "$answer" != yes ]; then
    echo "nothing was submitted"
    exit 1
fi
FAILED=0
DET_ID=
for u in "${UNITS[@]}"; do
    dep=$(dep_of "$u" "$DET_ID")
    if [ "$u" = recheck ] && [ "$STAGE" = s0 ] && [ -z "$dep" ]; then
        echo "ERROR: det was not submitted, so recheck is not submitted (submit it with: todo10_submit.sh recheck)" >&2
        FAILED=1
        continue
    fi
    c=$(cmd_of "$u" "$dep")
    read -r -a argv <<< "$c"
    if ! out=$("${argv[@]}" < /dev/null); then
        echo "ERROR: sbatch failed: $c" >&2
        FAILED=1
        continue
    fi
    if [[ $out =~ ^Submitted\ batch\ job\ ([0-9]+) ]]; then
        echo "$PREFIX$u ${BASH_REMATCH[1]}"
        [ "$u" != det ] || DET_ID=${BASH_REMATCH[1]}
        [ -z "$RETRY" ] || echo "  retry of job $RETRY: its ledgers stay as they are; the verdict reads the latest" \
                                "ledger of each role that is neither invalid nor diagnostic"
    else
        echo "ERROR: unexpected sbatch output '$out' (the job may be queued): $c" >&2
        FAILED=1
    fi
done
exit $FAILED
