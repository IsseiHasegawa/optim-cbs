#!/bin/bash
# --- expected values (spec 11-4c sec. 7) ---
# Only these values are used for the checks; the tests rewrite only this block.
ANVIL_PROJECT=/anvil/projects/x-cis261753
WANT_CLUSTER=anvil
WANT_PIP_SHA=d14a0a46c1925978853a76c5d94a21e2b48553232c816b0fc0e52ca80f7899b0
# --- end of expected values ---
# exp03 stream M stage 3 on Anvil AI (todo/todo9.md stage 3), spec 11-4c sec. 7: submits the stage-3 runs the plan
# allows now, from the job clone's root (~/soap-cbs-s3, or ~/soap-cbs-s3-<first 7 digits of HEAD>) on a login node.
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo9_s3_anvil_submit.sh
#   bash experiments/exp03_track3_baseline/todo9_s3_anvil_submit.sh --record-cancel <jobid>   (after the user's scancel)
#   bash experiments/exp03_track3_baseline/todo9_s3_anvil_submit.sh --record-recover <jobid>  (a job not in the record)
#   bash experiments/exp03_track3_baseline/todo9_s3_anvil_submit.sh --record-ack <unit> "<reason>"  (revision 1 item 2:
#        the user settles a diverged or cannot_plan unit, <role>_mu<level> or fixed_mu<level>_B<batch>)
#   bash experiments/exp03_track3_baseline/todo9_s3_anvil_submit.sh --record-retry <label> "<reason>"  (revision 2 D-c:
#        a label stopped because two of its runs ended without a ledger may be submitted again)
# The outputs of squeue, sacct, scontrol and mybalance are read into a temporary directory; scripts/track3_muonh_s3_plan.py
# decide runs the plan of sec. 5 (--inputs $PROJECT/runs/exp03/s3_inputs.json; the plan is kept in s3_plans/), checks
# items 2-8 of sec. 7 (the code against the ledgers of jobs 49993242, 50033738 and 50088227 in the copy of Bridges-2,
# todo9.md's three sections, the date, R1's (0)-(iii), 180 SU, the balance, the plan's stop, jobs missing from the
# record), chooses the runs in the order of priority (the 6 GPUs of R1's (ii): deferred window, the next still tried;
# 180 SU or the balance: deferred su or balance and every later one su_below) and makes the jobs (priorities 1-2 job M,
# 3-6 job R, each at most 12 h, revision 2 D-a; the first ten fixed runs of a main level two jobs, -a and -b,
# revision 2 D-b), in the order M, 0929-a, 0929-b, 0975-a, 0975-b, R. Item 1 (the cluster, the tree, logs/, the shell's variables) is checked here. A refusal prints why
# and submits nothing; it is recorded (refused, with the codes and the runs submittable then) unless DRY_RUN or the
# cluster or $PROJECT is not Anvil's (nothing can be recorded there).
# Shown before the answer: HEAD, the checks, R1's jobs, the SU and the balance, each job's runs and --time, the runs
# not chosen and why, the plan's summary. Then "yes" is asked (echo yes | answers it); the deferred runs and the answer
# are recorded whatever it is; after yes the time, the queue and the SU are read again and nothing is submitted if the
# jobs would differ. Each job: its job file $PROJECT/runs/exp03/s3_jobs/<NN>.json (600, never overwritten) before
# sbatch --parsable --job-name=<name> --time=<CAP_H>:00:00 --comment="<HEAD> s3 <NN>"
# --export=ALL,S3_JOB_FILE=...,S3_JOB_SHA256=...,SUBMIT_COMMIT=<HEAD>,CAP_H=<h> todo9_s3_anvil.sbatch, then its line
# submitted in $PROJECT/runs/exp03/s3_submissions.jsonl. An output of sbatch that is not one line of the job id
# (digits, a ";<cluster>" after them allowed) stops the submit: whether the job is queued is not known, and the steps
# of --record-recover are printed (revision 1 item 4). Last, the AccrueTime of stream M's waiting jobs.
# A failing squeue or sacct, or a line of theirs that cannot be read, is refused as 6_unreadable; 6 is the 180 SU only
# (revision 1 item 3).
# DRY_RUN=1 runs the checks and the display, prints the sbatch commands and the job files, writes the first job's file
# to a temporary file and runs todo9_s3_anvil.sbatch on it with DRY_RUN=1; s3_jobs/ and the record are not written.
# --record-cancel, --record-recover, --record-ack and --record-retry write their line to the record with DRY_RUN=1 too
# (revision 4 item 5).
# Do not pull in the job clone while a stage-3 job is running or waiting (CLAUDE.md 10).
set -euo pipefail
usage() {
    echo "usage: [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo9_s3_anvil_submit.sh" \
         "[--record-cancel <jobid> | --record-recover <jobid> | --record-ack <unit> \"<reason>\" |" \
         "--record-retry <label> \"<reason>\"]" >&2
    exit 1
}
MODE=submit
JOBID=
case $# in
    0) ;;
    2) case "$1" in --record-cancel) MODE=cancel ;; --record-recover) MODE=recover ;; *) usage ;; esac
       [[ $2 =~ ^[0-9]+$ ]] || usage
       JOBID=$2 ;;
    3) case "$1" in
           --record-ack)
               [[ $2 =~ ^(adapt_up|adapt_s1|simple|rep_up|nocal_up|nocal_s1)_mu(0929|0950|0975)$|^fixed_mu(0929|0950|0975)_B[1-9][0-9]*$ ]] \
                   || usage
               MODE=ack ;;
           --record-retry)
               [[ $2 =~ ^(adapt_up|adapt_s1|simple|rep_up|nocal_up|nocal_s1)_mu(0929|0950|0975)_T[1-9][0-9]*$|^fixed_mu(0929|0950|0975)_B[1-9][0-9]*_K[1-9][0-9]*$ ]] \
                   || usage
               MODE=retry ;;
           *) usage ;;
       esac
       UNIT=$2 WHY=$3 ;;
    *) usage ;;
esac
[ -f scripts/track3_muonh_s3_plan.py ] || { echo "run from the job clone's root (~/soap-cbs-s3)" >&2; exit 1; }
DIR=experiments/exp03_track3_baseline
# $PROJECT and the cluster first: the record is Anvil's, so nothing is recorded anywhere else
if [ "${PROJECT:-}" != "$ANVIL_PROJECT" ]; then
    echo "ERROR: PROJECT is '${PROJECT:-}', not $ANVIL_PROJECT; nothing is submitted or recorded (item 1)" >&2
    exit 1
fi
CLUSTER=$(scontrol show config 2> /dev/null | awk -F= '$1 ~ /^ClusterName *$/ { gsub(/ /, "", $2); print $2 }')
if [ "$CLUSTER" != "$WANT_CLUSTER" ]; then
    echo "ERROR: the cluster is '$CLUSTER' (scontrol show config), not $WANT_CLUSTER; nothing is submitted or recorded" \
         "(item 1)" >&2
    exit 1
fi
PY=$PROJECT/envs/soap/bin/python
RUNS_DIR=$PROJECT/runs/exp03
SUBS=$RUNS_DIR/s3_submissions.jsonl
INPUTS=$RUNS_DIR/s3_inputs.json
JOBS_DIR=$RUNS_DIR/s3_jobs
NOCAL=$RUNS_DIR/s3_nocal_plan.json
LEDGER_DIR=$PROJECT/ledger/runs
DATA=$PROJECT/data/track3/fineweb10B
BACKUP=$PROJECT/bridges2_backup_2026-11/ledger/runs
S2_PLAN=$DIR/results/todo9_s2_plan_20261101T1354.json
PREFIX=exp03-todo9-s3-
plan() {
    "$PY" scripts/track3_muonh_s3_plan.py "$@"
}

if [ "$MODE" = cancel ]; then
    plan record --submissions "$SUBS" --what cancelled --job-id "$JOBID"
    exit 0
fi
if [ "$MODE" = recover ]; then
    LINE=$(sacct -j "$JOBID" -X -P -n --format=JobID,JobName%60,Comment%80,Submit,State | head -n 1)
    IFS='|' read -r _ NAME COMMENT _ _ <<< "$LINE"
    [ -n "${NAME:-}" ] || { echo "ERROR: sacct has no job $JOBID; nothing is recovered" >&2; exit 1; }
    plan record --submissions "$SUBS" --what recovered --job-id "$JOBID" --name "$NAME" --comment "$COMMENT" \
        --jobs-dir "$JOBS_DIR"
    exit 0
fi

# 1. item 1: the tree, logs/ and the shell's variables (recorded as a refusal with the plan's submittable runs)
REFUSE1=()
HEAD=$(git --no-optional-locks rev-parse HEAD)
TOP=$(git rev-parse --show-toplevel)
TOP_REAL=$(cd "$TOP" && pwd -P)
OK_TREE=
for d in "$HOME/soap-cbs-s3" "$HOME/soap-cbs-s3-${HEAD:0:7}"; do
    WANT=$(cd "$d" 2> /dev/null && pwd -P || true)
    [ -n "$WANT" ] && [ "$TOP_REAL" = "$WANT" ] && OK_TREE=1
done
[ -n "$OK_TREE" ] || REFUSE1+=("the repository is $TOP, not \$HOME/soap-cbs-s3 or \$HOME/soap-cbs-s3-${HEAD:0:7} (C1)")
STATUS=$(git --no-optional-locks status --porcelain)
[ -z "$STATUS" ] || REFUSE1+=("the working tree is not clean: $(printf '%s' "$STATUS" | tr '\n' ';')")
# Slurm does not create the directory of --output=logs/%x-%j.out; a job whose log cannot be written loses it.
[ -d logs ] || REFUSE1+=("logs/ is missing at the repository root (mkdir logs)")
LEFT=$(compgen -e | grep -E '^(SWEEP_|PROBE_|MUONH_|S3_|TORCH|CUBLAS_WORKSPACE_CONFIG$|WANDB_MODE$|PYTHONPATH$|SUBMIT_COMMIT$|CAP_H$)' \
    || true)
[ -z "$LEFT" ] || REFUSE1+=("the shell has $(echo $LEFT); unset them first")
echo "HEAD $(git --no-optional-locks log -1 --format='%H %cd')"
if [ ! -e "$NOCAL" ]; then
    if [ -n "${DRY_RUN:-}" ]; then
        echo "DRY_RUN: $NOCAL is missing; a submission writes it (sec. 2)"
    else
        mkdir -p "$RUNS_DIR"
        plan nocal-plan --out "$NOCAL"
    fi
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
gather() {  # gather <dir>: the outputs the decision reads; a command that fails is noted in <dir>/failed
    local d=$1 id
    mkdir -p "$d"
    : > "$d/failed"
    date -u +%Y-%m-%dT%H:%M:%S+00:00 > "$d/now"
    squeue -h -u "$USER" -o "%i %j %T" > "$d/queue" || echo "6_unreadable squeue -o '%i %j %T' failed" >> "$d/failed"
    squeue -h -u "$USER" -t PENDING -o "%i %j" > "$d/pending" \
        || echo "6_unreadable squeue -t PENDING failed" >> "$d/failed"
    : > "$d/accrue"
    while read -r id _; do
        [ -n "$id" ] || continue
        { echo "### $id"; scontrol show job "$id"; } >> "$d/accrue" \
            || echo "5 scontrol show job $id failed" >> "$d/failed"
    done < "$d/pending"
    squeue -h -u "$USER" -p ai -t PENDING,RUNNING,COMPLETING,CONFIGURING -O "JobID:20,Name:80,tres-alloc:300" \
        > "$d/gpus" || echo "6_unreadable squeue -O tres-alloc failed" >> "$d/failed"
    squeue -h -u "$USER" -o "%i %j %l" > "$d/limits" || echo "6_unreadable squeue -o '%i %j %l' failed" >> "$d/failed"
    sacct -X -P -n -S 2026-11-16 -u "$USER" --format=JobID,JobName%40,State,Start > "$d/r1" \
        || echo "6_unreadable sacct -S 2026-11-16 failed" >> "$d/failed"
    sacct -X -P -n -S 2026-11-17 -u "$USER" --format=JobID,JobName%40,State,Elapsed,AllocTRES > "$d/su" \
        || echo "6_unreadable sacct -S 2026-11-17 failed" >> "$d/failed"
    mybalance > "$d/balance" 2>&1 || : > "$d/balance"
}
SUMS=ok
sha256sum -c third_party/modded_nanogpt/SHA256SUMS > /dev/null 2>&1 || SUMS=failed
PIP_SHA=$("$PY" -m pip freeze | sha256sum | cut -d' ' -f1)
decide() {  # decide <dir>: writes <dir>/decision.json; the exit code is 1 if refused
    local d=$1 r f
    local args=(decide --ledger-dir "$LEDGER_DIR" --submissions "$SUBS" --queue "$d/queue" --sacct "$d/r1"
                --inputs "$INPUTS" --s2-plan "$S2_PLAN" --data-dir "$DATA" --now "$(cat "$d/now")"
                --plan-out "$d/plan.json" --decision "$d/decision.json" --repo "$PWD" --backup "$BACKUP"
                --head "$HEAD" --sums "$SUMS" --pip-sha "$PIP_SHA" --want-pip-sha "$WANT_PIP_SHA"
                --r1-sacct "$d/r1" --pending "$d/pending" --accrue "$d/accrue" --gpus "$d/gpus"
                --su-sacct "$d/su" --limits "$d/limits" --balance "$d/balance")
    for r in ${REFUSE1[@]+"${REFUSE1[@]}"}; do
        args+=(--refuse1 "$r")
    done
    while read -r f; do
        [ -n "$f" ] && args+=(--failed "$f")
    done < "$d/failed"
    plan "${args[@]}"
}
gather "$TMP/a"
if [ "$MODE" = ack ] || [ "$MODE" = retry ]; then
    # revision 1 item 2: the unit's state now must be diverged or cannot_plan; revision 2 D-c: the label's lost_twice
    if [ -s "$TMP/a/failed" ]; then
        echo "ERROR: $(tr '\n' ';' < "$TMP/a/failed"); nothing is recorded" >&2
        exit 1
    fi
    WHAT=(ack --unit "$UNIT")
    [ "$MODE" = ack ] || WHAT=(retry-ok --label "$UNIT")
    plan "${WHAT[@]}" --ledger-dir "$LEDGER_DIR" --submissions "$SUBS" --queue "$TMP/a/queue" --sacct "$TMP/a/r1" \
        --inputs "$INPUTS" --s2-plan "$S2_PLAN" --data-dir "$DATA" --now "$(cat "$TMP/a/now")" --why "$WHY"
    exit $?
fi
DCODE=0
decide "$TMP/a" || DCODE=$?
D=$TMP/a/decision.json
if [ ! -f "$D" ]; then
    echo "ERROR: the decision could not be made (exit $DCODE); nothing is submitted" >&2
    exit 1
fi
if [ "$DCODE" -ne 0 ]; then
    if [ -z "${DRY_RUN:-}" ]; then
        plan record --submissions "$SUBS" --what refused --decision "$D"
    fi
    echo "ERROR: refused (the REFUSED lines above); nothing is submitted" >&2
    exit 1
fi
N=$("$PY" -c 'import json, sys; print(len(json.load(open(sys.argv[1]))["jobs"]))' "$D")
if [ -n "${DRY_RUN:-}" ]; then
    plan show-jobs --decision "$D" --script "$DIR/todo9_s3_anvil.sbatch"
    read -r NAME CAPH JF SHA <<< "$(plan job-file --decision "$D" --index 0 --out "$TMP/job_dry.json")"
    echo "DRY_RUN: the first job's file $JF; todo9_s3_anvil.sbatch with DRY_RUN=1:"
    SCODE=0
    env DRY_RUN=1 CAP_H="$CAPH" S3_JOB_FILE="$JF" S3_JOB_SHA256="$SHA" SUBMIT_COMMIT="$HEAD" SLURM_SUBMIT_DIR="$PWD" \
        SLURM_JOB_NAME="${NAME/<NN>/00}" bash "$DIR/todo9_s3_anvil.sbatch" || SCODE=$?
    echo "DRY_RUN: todo9_s3_anvil.sbatch exit $SCODE; nothing was submitted or recorded"
    exit "$SCODE"
fi
cat <<'EOF'
REMINDER: a run whose job ended without closing its ledger is closed by hand before anything else:
  track3_muonh_s3_ledger.py run-finish --run-id <run_id> --ledger-dir $PROJECT/ledger/runs --stopped
REMINDER: do not pull in the job clone while a stage-3 job is running or waiting
EOF
read -r -p "submit $N jobs? type yes: " answer || answer=
plan record --submissions "$SUBS" --what deferred --decision "$D" --answer "$answer"
if [ "$answer" != yes ]; then
    echo "nothing was submitted"
    exit 1
fi
gather "$TMP/b"
decide "$TMP/b" > /dev/null || true
if ! plan same --a "$D" --b "$TMP/b/decision.json"; then
    echo "ERROR: the time, the queue or the SU changed after the answer; nothing is submitted (run again)" >&2
    exit 1
fi
for ((i = 0; i < N; i++)); do
    read -r NN NAME CAPH JF SHA <<< "$(plan job-file --decision "$D" --index "$i" --jobs-dir "$JOBS_DIR" \
                                       --submissions "$SUBS")"
    [ -n "${SHA:-}" ] || { echo "ERROR: the job file of job $((i + 1)) was not written; stopped" >&2; exit 1; }
    CMD=(sbatch --parsable --job-name="$NAME" --time="$CAPH:00:00" --comment="$HEAD s3 $NN"
         --export="ALL,S3_JOB_FILE=$JF,S3_JOB_SHA256=$SHA,SUBMIT_COMMIT=$HEAD,CAP_H=$CAPH" "$DIR/todo9_s3_anvil.sbatch")
    if ! out=$("${CMD[@]}" < /dev/null); then
        echo "ERROR: sbatch failed: ${CMD[*]} (its job file $JF is kept; the later jobs are not submitted)" >&2
        exit 1
    fi
    # Revision 1 item 4: --parsable prints the job id alone (";<cluster>" after it on a federation)
    if [[ $out =~ ^([0-9]+)(\;[A-Za-z0-9_.-]+)?$ ]]; then
        plan record --submissions "$SUBS" --what submitted --decision "$D" --index "$i" \
            --job-id "${BASH_REMATCH[1]}" --job-file "$JF" --nn "$NN" --name "$NAME"
        echo "$NAME ${BASH_REMATCH[1]} (job file $JF)"
    else
        echo "ERROR: sbatch printed '$out', not one line of the job id: whether $NAME is queued is not known; the" \
             "later jobs are not submitted. Look for it with squeue -u \$USER -n $NAME (and sacct); if it is there," \
             "record it with: bash $DIR/todo9_s3_anvil_submit.sh --record-recover <jobid> (its job file $JF," \
             "comment '$HEAD s3 $NN'); if it is not, run the submit again" >&2
        exit 1
    fi
done
echo "AccrueTime of stream M's waiting jobs:"
squeue -h -u "$USER" -t PENDING -o "%i %j" | while read -r id name; do
    case "$name" in "$PREFIX"*) echo "  $id $name $(scontrol show job "$id" | grep -o 'AccrueTime=[^ ]*' || true)" ;; esac
done
