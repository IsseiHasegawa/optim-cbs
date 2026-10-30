#!/bin/bash
# exp03 stream M stage 2 (todo/todo9.md "段階2：推定量の検証"): submits the jobs from a Bridges-2 login node (spec 11-3b
# sec. 8). One run is one job of todo9_s2_run.sbatch.
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo9_s2_submit.sh lr <level> <mult>
#       one 1x LR run (level 0929, 0950 or 0975; mult 0707, 1000 or 1414, and 0500 or 2000 only when the plan, made
#       here and kept in $PROJECT/runs/exp03/todo9_s2_plans/, says expand with that multiplier for the level, decision
#       31); lr 0950 1000 is refused: it is run 1 (decision 46-8)
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo9_s2_submit.sh plan <plan json>
#       the submit list of an output of scripts/track3_muonh_s2_plan.py, which must be under $PROJECT (pwd -P; the
#       jobs read it on a compute node, revision 1 item 6); refused if the stage-2 ledgers (or run 1's)
#       changed after it was made, if origin/main is not the one it was made from, or if it has sweep runs or batches
#       other than 1x while origin/main's todo9.md has no line starting with "### 段階2 commit 2："
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo9_s2_submit.sh rerun <run_id>
#       the rerun of the base level's selected LR run (the plan, made here, says selected) when more than 2 of its probe
#       points at an LR multiplier of at least 0.1 are invalid (decisions 14-4, 43-9); run 1's rerun is
#       exp03-todo9-s2-rerun1 and counts in stage 0's 20 SU with the stage-0 jobs (decision 17-3)
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo9_s2_submit.sh retry <jobid>
#       that job's run again with the same settings (precheck --retry-of), only for a run that failed or stopped
#       without diverging (a node failure, the time limit), never because of its values; with the job's plan and its
#       W&B deferral (its ledger's wandb_deferred), not decided again from origin/main, and the plan's checks of age
#       (the ledgers since, origin/main's hash) are not made (revision 1 item 1)
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo9_s2_submit.sh upload-deferred
#       the ledgers with wandb_deferred true to W&B, only after commit 3 (track3_muonh_s2_ledger.py upload-deferred)
# Every subcommand first checks: the repository is $HOME/soap-cbs-muonh (the fourth tree, pull only; no variable skips
# it), the tree is clean, third_party/modded_nanogpt matches SHA256SUMS, HEAD's todo9.md has stage 2's section (a line
# starting with "## 段階2：推定量の検証", commit 1), and git fetch origin works (else nothing is submitted); it shows
# origin/main and its commit marks. For the jobs: no job of the same name in the queue, the ledger's precheck, the
# date (decision 35: nothing after 2026-11-07 23:59 America/New_York), and the cost (decisions 34, 46-5): each job's
# --time is the ledger's cap-h, its SU twice that; the SU of the stage-2 jobs so far (sacct since 2026-10-28, JobName
# starting with exp03-todo9-s2- but exp03-todo9-s2-rerun1: elapsed x GPUs x 2 on H100, x 1 on V100 and L40S) + the caps
# of those in the queue + these jobs' caps must be at most 300 SU; run 1's rerun counts with the stage-0 jobs
# (exp03-todo9-s0-* and exp03-todo9-s2-rerun1) against 20 SU. A job with saves (an lr run but a rerun) is submitted
# only with more free space under $PROJECT (df) than 12 GB x (the jobs with saves submitted now + the stage-2 lr jobs
# in the queue; decision 43-13). While origin/main has no commit 3 heading, plan gives the sweep and repro jobs and
# every batch other than 1x TODO9_S2_DEFER_WANDB=1: they send nothing to W&B and copy no console into their Slurm log
# (decision 46-6); retry keeps its job's. Prints the checks, then asks for "yes" (echo yes | answers it). DRY_RUN=1
# prints the sbatch commands, the caps, the cost, the date, df and the commit marks, and submits nothing.
# Do not pull in ~/soap-cbs-muonh while a stream M job is running or waiting: a job reads the repository when it starts;
# commits 2 and 3 reach these checks through git fetch (decision 44).
set -euo pipefail
usage() {
    echo "usage: [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo9_s2_submit.sh lr <level> <mult> |" \
         "plan <plan json> | rerun <run_id> | retry <jobid> | upload-deferred" >&2
    exit 1
}
SUB=${1:-}
[ -f scripts/track3_muonh_s2_ledger.py ] || { echo "run from the repository root (~/soap-cbs-muonh)" >&2; exit 1; }
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/soap-cbs-muonh" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    echo "ERROR: the repository is $TOP, not \$HOME/soap-cbs-muonh; stream M jobs are submitted only from there" >&2
    exit 1
fi
# Slurm does not create the directory of --output=logs/%x-%j.out; a job whose log cannot be written loses it.
[ -d logs ] || { echo "logs/ is missing at the repository root; create it with: mkdir logs" >&2; exit 1; }
DIR=experiments/exp03_track3_baseline
PY=$PROJECT/envs/soap/bin/python
LEDGER_DIR=$PROJECT/ledger/runs
DATA_DIR=$PROJECT/data/track3/fineweb10B
PLANS=$PROJECT/runs/exp03/todo9_s2_plans
SACCT_START=2026-10-28
LIMIT_SU=300
S0_LIMIT_SU=20
DEADLINE=202611072359  # decision 35: 2026-11-07 23:59, America/New_York
SAVE_JOB_BYTES=12000000000  # decision 43-13
PREFIX=exp03-todo9-s2-
RERUN1=exp03-todo9-s2-rerun1
RUN1=exp03-step5-muonh-s0_dang_B524288_K3250_j49993242
B1=524288
K1=3250
ARG2=${2:-}
ARG3=${3:-}
case "$SUB" in
    lr) [ $# -eq 3 ] || usage ;;
    plan | rerun) [ $# -eq 2 ] || usage ;;
    retry) [ $# -eq 2 ] && [[ $ARG2 =~ ^[0-9]+$ ]] || usage ;;
    upload-deferred) [ $# -eq 1 ] || usage ;;
    *) usage ;;
esac
led() {
    "$PY" scripts/track3_muonh_s2_ledger.py "$@"
}

# 1. the checks of every subcommand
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
# Read whole first (revision 3): grep -q stops at the first match, and under pipefail a git show piped into it then
# fails with SIGPIPE once todo9.md outgrows the pipe.
if ! TODO9_HEAD=$(git --no-optional-locks show "HEAD:$DIR/todo/todo9.md") \
        || ! grep -q '^## 段階2：推定量の検証' <<< "$TODO9_HEAD"; then
    echo "ERROR: HEAD's todo9.md has no stage-2 section (commit 1); nothing is submitted" >&2
    exit 1
fi
echo "HEAD's todo9.md has the stage-2 section (commit 1)"
if ! git fetch origin; then
    echo "ERROR: git fetch origin failed; nothing is submitted" >&2
    exit 1
fi
read -r _ ORIGIN _ C2 _ C3 <<< "$(led marks --no-fetch)"
echo "origin/main $ORIGIN: commit 2 heading $C2, commit 3 heading $C3 (decisions 28, 44)"

if [ "$SUB" = upload-deferred ]; then
    if [ -n "${DRY_RUN:-}" ]; then
        led upload-deferred --ledger-dir "$LEDGER_DIR" --dry-run
        echo "DRY_RUN: nothing was sent"
        exit 0
    fi
    read -r -p "send the deferred runs to W&B (only after commit 3)? type yes: " answer
    [ "$answer" = yes ] || { echo "nothing was sent"; exit 1; }
    led upload-deferred --ledger-dir "$LEDGER_DIR"
    exit 0
fi

echo "queue (squeue -u $USER):"
QUEUE=$(squeue -u "$USER" -h -o "%i %j %T %M %l")
echo "${QUEUE:-  (empty)}"
queued() {  # queued <job name>: a job of that name is in the queue, in any state
    printf '%s\n' "$QUEUE" | awk -v n="$1" '$2 == n { found = 1 } END { exit !found }'
}
NOW=$(TZ=America/New_York date +%Y%m%d%H%M)
[[ $NOW =~ ^[0-9]{12}$ ]] || { echo "ERROR: the date gave '$NOW'" >&2; exit 1; }
if [ "$NOW" -gt "$DEADLINE" ]; then
    echo "ERROR: it is $NOW America/New_York, after the last submission of stage 2 (2026-11-07 23:59, decision 35);" \
         "nothing is submitted" >&2
    exit 1
fi
echo "date: $NOW America/New_York, before 2026-11-07 23:59 (decision 35)"
make_plan() {  # make_plan <name>: the plan now, kept in $PLANS (a temporary file under DRY_RUN); prints its path
    local q out
    q=$(mktemp)
    printf '%s\n' "$QUEUE" > "$q"
    if [ -n "${DRY_RUN:-}" ]; then
        out=$(mktemp -d)/$1.json
    else
        mkdir -p "$PLANS"
        out=$PLANS/plan_$(date -u +%Y%m%dT%H%M%SZ)_$1.json
    fi
    "$PY" scripts/track3_muonh_s2_plan.py --ledger-dir "$LEDGER_DIR" --data-dir "$DATA_DIR" --queue "$q" --out "$out" \
        >&2 || { rm -f "$q"; echo "ERROR: the plan could not be made; nothing is submitted" >&2; return 1; }
    rm -f "$q"
    echo "$out"
}

# 2. the jobs of the subcommand: role level mult batch K plan plan_sha256 defer rerun_of retry_of, "-" for none (read
# splits them on spaces, so no field is empty)
JOBS=()
add_job() {
    JOBS+=("$*")
}
late() {  # late <role> <batch>: W&B is deferred until commit 3 (decision 46-6)
    [ "$C3" = no ] && { [ "$1" != lr ] || [ "$2" != "$B1" ]; }
}
case "$SUB" in
    lr)
        LEVEL=$ARG2 MULT=$ARG3
        case "$LEVEL" in
            0929 | 0950 | 0975) ;;
            *) echo "ERROR: the level is 0929, 0950 or 0975, not '$LEVEL'" >&2; exit 1 ;;
        esac
        case "$MULT" in
            0500 | 0707 | 1000 | 1414 | 2000) ;;
            *) echo "ERROR: the multiplier is 0500, 0707, 1000, 1414 or 2000, not '$MULT'" >&2; exit 1 ;;
        esac
        if [ "$LEVEL$MULT" = 09501000 ]; then
            echo "ERROR: lr 0950 1000 is run 1 ($RUN1); it is not run again (decision 46-8)" >&2
            exit 1
        fi
        if [ "$MULT" = 0500 ] || [ "$MULT" = 2000 ]; then
            P=$(make_plan "lr${LEVEL}x$MULT")
            echo "plan: $P"
            read -r _ _ state _ outer < <(led plan-read --plan "$P" --ledger-dir "$LEDGER_DIR" --lr-level "$LEVEL" \
                                          | awk '/^lr /')
            if [ "${state:-}" != expand ] || [ "${outer:-}" != "$MULT" ]; then
                echo "ERROR: the plan says ${state:-nothing} (outer ${outer:-none}) for level $LEVEL, not expand to" \
                     "x$MULT; x0500 and x2000 run only then (decision 31, 46-8)" >&2
                exit 1
            fi
        fi
        add_job lr "$LEVEL" "$MULT" "$B1" "$K1" - - - - - ;;
    plan)
        [ -f "$ARG2" ] || { echo "ERROR: $ARG2 is not a file" >&2; exit 1; }
        PLAN=$(cd "$(dirname "$ARG2")" && pwd -P)/$(basename "$ARG2")
        [[ $PLAN =~ ^[A-Za-z0-9_./-]+$ ]] \
            || { echo "ERROR: the plan's path $PLAN has characters sbatch --export cannot carry" >&2; exit 1; }
        PROJECT_P=$(cd "$PROJECT" && pwd -P)
        case "$PLAN" in  # revision 1 item 6: the jobs read it on a compute node
            "$PROJECT_P"/*) ;;
            *) echo "ERROR: the plan $PLAN is not under \$PROJECT ($PROJECT_P), which the jobs read; nothing is" \
                    "submitted" >&2; exit 1 ;;
        esac
        READ=$(led plan-read --plan "$PLAN" --ledger-dir "$LEDGER_DIR") || { echo "ERROR: the plan is refused;" \
            "nothing is submitted" >&2; exit 1; }
        printf '%s\n' "$READ" | awk 'NR == 1'
        SHA=$(echo "$READ" | awk 'NR == 1 { print $2 }')
        while read -r w role level mult batch k _ _ defer; do
            [ "$w" = submit ] || continue
            add_job "$role" "$level" "$mult" "$batch" "$k" "$PLAN" "$SHA" "$([ "$defer" = 1 ] && echo 1 || echo -)" - -
        done <<< "$READ" ;;
    rerun)
        [[ $ARG2 =~ ^exp03-step5-muonh-s[02]_[A-Za-z0-9_-]+_j[0-9]+$ ]] \
            || { echo "ERROR: '$ARG2' is not a run_id" >&2; exit 1; }
        P=$(make_plan rerun)
        echo "plan: $P"
        READ=$(led plan-read --plan "$P" --ledger-dir "$LEDGER_DIR" --rerun "$ARG2") \
            || { echo "ERROR: $ARG2 is not rerun; nothing is submitted" >&2; exit 1; }
        echo "$READ" | grep -E '^(rerun|  )' || true
        MULT=$(printf '%s\n' "$READ" | awk '/^rerun / { print $3 }')  # not the indented line under it
        add_job lr 0950 "$MULT" "$B1" "$K1" - - - "$ARG2" - ;;
    retry)
        INFO=$(led job-info --job-id "$ARG2" --ledger-dir "$LEDGER_DIR") || exit 1
        read -r rid role level mult batch k status validity diverged rerun_of plan sha defer <<< "$INFO"
        echo "retry of job $ARG2: $rid ($status, $validity${diverged:+, $diverged}), with its plan and its W&B" \
             "deferral (wandb_deferred $([ "$defer" = 1 ] && echo true || echo false); revision 1 item 1)"
        if [ "$diverged" = diverged ]; then
            echo "ERROR: $rid diverged (a NaN or Inf val loss); it is not retried (decision 46-9)" >&2
            exit 1
        fi
        echo "REMINDER: retry only a run that did not run to its end (a node failure, the time limit), never because"
        echo "  of its values (todo9.md)."
        add_job "$role" "$level" "$mult" "$batch" "$k" "$plan" "$sha" "$defer" "$rerun_of" "$ARG2" ;;
esac
if [ ${#JOBS[@]} -eq 0 ]; then
    echo "the plan has no run to submit; nothing is submitted"
    exit 0
fi

# 3. per job: its name, cap, settings, queue and precheck
CMDS=()
NAMES=()
NEW_S2=0
NEW_S0=0
N_SAVES=0
for j in "${JOBS[@]}"; do
    read -r role level mult batch k plan sha defer rerun_of retry_of <<< "$j"
    [ "$plan" != - ] || plan=
    [ "$sha" != - ] || sha=
    [ "$rerun_of" != - ] || rerun_of=
    [ "$retry_of" != - ] || retry_of=
    [ "$defer" != - ] || defer=
    if [ "$SUB" = plan ]; then  # the deferral as origin/main says now; a retry keeps its job's (revision 1 item 1)
        defer=
        ! late "$role" "$batch" || defer=1
    fi
    ARGS=(--role "$role" --level "$level" --batch "$batch" --K "$k" --ledger-dir "$LEDGER_DIR" --mult "$mult")
    [ -z "$rerun_of" ] || ARGS+=(--rerun-of "$rerun_of")
    name=$(led job-name "${ARGS[@]}")
    [ -z "$plan" ] || ARGS+=(--plan "$plan")
    h=$(led cap-h --role "$role" --level "$level" --batch "$batch" --K "$k" ${rerun_of:+--rerun-of "$rerun_of"})
    if queued "$name"; then
        echo "ERROR: a job $name is in the queue; nothing is submitted" >&2
        exit 1
    fi
    echo "precheck $name:"
    if ! led precheck "${ARGS[@]}" --retry-of "$retry_of"; then
        echo "ERROR: the check before $name failed; nothing is submitted" >&2
        exit 1
    fi
    if [ "$name" = "$RERUN1" ]; then
        NEW_S0=$((NEW_S0 + 2 * h))  # H100: 2 SU per hour
    else
        NEW_S2=$((NEW_S2 + 2 * h))
    fi
    [ "$role" != lr ] || [ -n "$rerun_of" ] || N_SAVES=$((N_SAVES + 1))
    lr_mult=
    [ "$role" != lr ] || lr_mult=$mult
    export_=ALL,TODO9_S2_ROLE=$role,TODO9_S2_LEVEL=$level,TODO9_S2_MULT=$lr_mult,TODO9_S2_BATCH=$batch,TODO9_S2_K=$k
    export_=$export_,TODO9_S2_PLAN=$plan,TODO9_S2_PLAN_SHA256=$sha,TODO9_S2_DEFER_WANDB=$defer,CAP_H=$h
    export_=$export_,RETRY_OF=$retry_of,TODO9_S2_RERUN_OF=$rerun_of
    CMDS+=("sbatch --job-name=$name --time=$(printf '%02d' "$h"):00:00 --export=$export_ $DIR/todo9_s2_run.sbatch")
    NAMES+=("$name")
    echo "  $name: cap $h h ($((2 * h)) SU)${defer:+, W&B deferred until commit 3 and no console in its log}"
done

# 4. the cost: every state of the jobs counts (a cancelled job used SU too)
if ! SACCT=$(sacct -X -P -n -S "$SACCT_START" --format=JobID,JobName,Elapsed,AllocTRES); then
    echo "ERROR: sacct failed; nothing is submitted" >&2
    exit 1
fi
SU_AWK='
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
    function stage(name) {
        if (name == r) return "s0"
        if (index(name, p) == 1) return "s2"
        if (index(name, "exp03-todo9-s0-") == 1) return "s0"
        return ""
    }'
SPENT=$(printf '%s\n' "$SACCT" | awk -F'|' -v p="$PREFIX" -v r="$RERUN1" "$SU_AWK"'
    stage($2) != "" { t[stage($2)] += su($3, $4) }
    END { printf "%.2f %.2f", t["s2"], t["s0"] }')
read -r SPENT_S2 SPENT_S0 <<< "$SPENT"
QUEUED=$(printf '%s\n' "$QUEUE" | awk -v p="$PREFIX" -v r="$RERUN1" "$SU_AWK"'
    stage($2) != "" { n = split($5, a, /[-:]/); h = (n == 4) ? a[1] * 24 + a[2] + a[3] / 60 : a[1] + a[2] / 60
                      t[stage($2)] += h * 2 }
    END { printf "%.2f %.2f", t["s2"], t["s0"] }')
read -r QUEUED_S2 QUEUED_S0 <<< "$QUEUED"
TOTAL=$(awk -v a="$SPENT_S2" -v b="$QUEUED_S2" -v c="$NEW_S2" 'BEGIN { printf "%.2f", a + b + c }')
echo "cost of stage 2: spent $SPENT_S2 SU (sacct, JobName $PREFIX* but $RERUN1) + queued caps $QUEUED_S2 SU +" \
     "these jobs $NEW_S2 SU = $TOTAL SU (limit $LIMIT_SU)"
if awk -v t="$TOTAL" -v l="$LIMIT_SU" 'BEGIN { exit !(t > l) }'; then
    echo "ERROR: $TOTAL SU is above the stage-2 limit of $LIMIT_SU SU (decision 46-5); nothing is submitted" >&2
    exit 1
fi
if [ "$NEW_S0" -gt 0 ]; then
    TOTAL0=$(awk -v a="$SPENT_S0" -v b="$QUEUED_S0" -v c="$NEW_S0" 'BEGIN { printf "%.2f", a + b + c }')
    echo "cost of run 1's rerun with stage 0: spent $SPENT_S0 SU (exp03-todo9-s0-* and $RERUN1) + queued caps" \
         "$QUEUED_S0 SU + this job $NEW_S0 SU = $TOTAL0 SU (limit $S0_LIMIT_SU, decision 17-3)"
    if awk -v t="$TOTAL0" -v l="$S0_LIMIT_SU" 'BEGIN { exit !(t > l) }'; then
        echo "ERROR: $TOTAL0 SU is above stage 0's limit of $S0_LIMIT_SU SU; nothing is submitted" >&2
        exit 1
    fi
fi

# 5. Ocean (decision 43-13): the jobs with saves
if [ "$N_SAVES" -gt 0 ]; then
    N_QUEUED_SAVES=$(printf '%s\n' "$QUEUE" | awk -v p="${PREFIX}lr-" 'index($2, p) == 1 { n++ } END { print n + 0 }')
    NEED=$(((N_SAVES + N_QUEUED_SAVES) * SAVE_JOB_BYTES))
    AVAIL_KB=$(df -Pk "$PROJECT" | awk 'NR == 2 { print $4 }')
    [[ $AVAIL_KB =~ ^[0-9]+$ ]] || { echo "ERROR: df -Pk $PROJECT gave no free space ('$AVAIL_KB')" >&2; exit 1; }
    if [ $((AVAIL_KB * 1024)) -le "$NEED" ]; then
        echo "ERROR: $((AVAIL_KB * 1024)) bytes free under $PROJECT (df); $N_SAVES job(s) with saves now and" \
             "$N_QUEUED_SAVES lr job(s) in the queue need more than $NEED; nothing is submitted" >&2
        exit 1
    fi
    echo "free under $PROJECT: $((AVAIL_KB * 1024)) bytes (df) > $NEED bytes ($N_SAVES now + $N_QUEUED_SAVES lr" \
         "job(s) in the queue, 12 GB each)"
fi
cat <<'EOF'
REMINDER: compare spent + running caps + planned caps + reserve with the remaining SU (CLAUDE.md 4.4 item 3; sacct,
  projects lags); this script does not compare them
REMINDER: before commit 3, see the runs only with track3_muonh_s2_ledger.py status (decision 46-6): not their console,
  Slurm log, ledger or W&B
REMINDER: a run stopped with scancel is closed by hand before anything else:
  track3_muonh_s2_ledger.py finish --run-id <run_id> --ledger-dir $PROJECT/ledger/runs --stopped
REMINDER: do not pull in ~/soap-cbs-muonh while a stream M job is running or waiting
EOF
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
for i in "${!CMDS[@]}"; do
    c=${CMDS[$i]}
    read -r -a argv <<< "$c"
    if ! out=$("${argv[@]}" < /dev/null); then
        echo "ERROR: sbatch failed: $c" >&2
        FAILED=1
        continue
    fi
    if [[ $out =~ ^Submitted\ batch\ job\ ([0-9]+) ]]; then
        echo "${NAMES[$i]} ${BASH_REMATCH[1]}"
    else
        echo "ERROR: unexpected sbatch output '$out' (the job may be queued): $c" >&2
        FAILED=1
    fi
done
exit $FAILED
