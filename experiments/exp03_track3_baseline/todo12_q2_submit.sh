#!/bin/bash
# exp03 TODO12 Q2 (todo/todo12.md revision 12, "Q2の事前登録"), spec 14-7 part 2a sec. 2 and part 2b sec. 8-1: submits
# the jobs of Q2 (todo12_q2_job.sbatch) from a login node of DeltaAI or Anvil, in the root of ~/soap-cbs-q2.
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_q2_submit.sh <deltaai|anvil> check | check2 <job id>
#               | check3 | run
#   check          the job q2-check, --time=03:00:00: q2chk_muonw, q2chk_muon1, q2chk_muonh, q2chk_muon2
#   check2 <id>    the job q2-check2, --time=01:00:00, --dependency=afterany:<id> (the check job's id, digits only):
#                  q2chk_muonh measured again (the driver writes it to q2chk_muonh_r1)
#   check3         (deltaai only) the job q2-check3, --time=00:30:00, --parsable, Q2_GROUP and Q2_SKIP_J exported
#                  empty: q2chk_muonh measured again before the production (no gate); the submission is added to
#                  $PROJECT/q2/submit_log.jsonl (the tool's submit-log --submitted)
#   run            (deltaai only) the production: the tool's submit-plan decides, by the rules alone, which groups to
#                  submit (one job per group, named the group, --time=01:31:00, --parsable, Q2_GROUP and Q2_SKIP_J
#                  exported) and the state; after the yes, the clock is read again before each sbatch and nothing more
#                  is submitted after the deadline (2026-12-01T04:59Z); each job submitted is added to the submit
#                  record; when the state is settled or closed, the tool's submit-log --settle writes it once
# check3 and run (revision 1 of part 2b): DeltaAI is the place of Q2 (revision 12 item 14), so anvil is refused; unless
# DRY_RUN is set, the script holds the lock $PROJECT/q2/submit.lock (a folder made with mkdir) from its start to its
# end, and refuses when the lock is there already: two terminals must not submit the same group twice or write the
# settled row twice. A lock left by a script that was killed is removed by hand (rmdir) once no submission runs.
# Before submitting (exit 2 at the first that fails, its reason in one line without a number or a path): the current
# folder is the root of $HOME/soap-cbs-q2, clean, with a full HEAD; uname -m is the cluster's (aarch64 for deltaai,
# x86_64 for anvil; SLURM_CLUSTER_NAME, set only inside a job, is checked by the job); $PROJECT/q2/select/ of the
# cluster's PROJECT (the table below) holds the content of every group of the mode (run: submit-plan checks them); the
# table's Python runs; no variable the job refuses (its sec. 3-1: the lines below, the same as the job's) is in this
# shell's environment, which --export=ALL would pass on (revision 1: the job would stop only after waiting in the
# queue). DRY_RUN is this script's own and is not refused here.
# The sbatch line: the table's account, partition, GPU, CPUs and (DeltaAI) memory, [--parsable,] --job-name, --time,
# [--dependency,] --comment="<HEAD> q2 <mode>", --export=ALL,Q2_MODE=<mode>,Q2_CLUSTER=<cluster>,SUBMIT_COMMIT=<HEAD>
# [,Q2_GROUP=<group>,Q2_SKIP_J=<j or empty>] and --output=logs/%x-%j.out. DRY_RUN=1 prints the checks and the lines and
# submits and writes nothing; otherwise the lines are printed, one line is read (echo yes | answers it), and only "yes"
# submits (logs/ is made first if it is missing).
set -uo pipefail
# --- the cluster table (spec 14-7 part 2a sec. 1; todo12_q2_job.sbatch holds the same PROJECT and Python) ---
DELTAAI_ACCOUNT=bjyc-dtai-gh
DELTAAI_PARTITION=ghx4
DELTAAI_GPUS=1
DELTAAI_CPUS=16
DELTAAI_MEM=100g
DELTAAI_PROJECT=/work/hdd/bjyc/ihasegawa
DELTAAI_PY=/projects/bjyc/ihasegawa/envs/soap/bin/python
DELTAAI_ARCH=aarch64
ANVIL_ACCOUNT=cis261753-ai
ANVIL_PARTITION=ai
ANVIL_GPUS=1
ANVIL_CPUS=12
ANVIL_MEM=
ANVIL_PROJECT=/anvil/projects/x-cis261753
ANVIL_PY=/anvil/projects/x-cis261753/envs/soap/bin/python
ANVIL_ARCH=x86_64
WANT_TREE=soap-cbs-q2
# --- end of the cluster table ---
JOB=experiments/exp03_track3_baseline/todo12_q2_job.sbatch
say() {
    echo "q2 submit: $*"
}
fail() {
    echo "q2 submit: ERROR: $*; nothing is submitted" >&2
    exit 2
}
halt() {
    echo "q2 submit: ERROR: $*; nothing more is submitted" >&2
    exit 2
}
CLUSTER=${1:-}
MODE=${2:-}
case "$CLUSTER" in
    deltaai) ACCOUNT=$DELTAAI_ACCOUNT PARTITION=$DELTAAI_PARTITION GPUS=$DELTAAI_GPUS CPUS=$DELTAAI_CPUS
             MEM=$DELTAAI_MEM PROJECT_DIR=$DELTAAI_PROJECT PY=$DELTAAI_PY ARCH=$DELTAAI_ARCH ;;
    anvil) ACCOUNT=$ANVIL_ACCOUNT PARTITION=$ANVIL_PARTITION GPUS=$ANVIL_GPUS CPUS=$ANVIL_CPUS MEM=$ANVIL_MEM
           PROJECT_DIR=$ANVIL_PROJECT PY=$ANVIL_PY ARCH=$ANVIL_ARCH ;;
    *) fail "the cluster is not deltaai or anvil" ;;
esac
DEP=
case "$MODE" in
    check) [ $# -eq 2 ] || fail "check takes no job id"
           NAME=q2-check
           TIME=03:00:00
           RUN_GROUPS=(q2chk_muonw q2chk_muon1 q2chk_muonh q2chk_muon2) ;;
    check2) [ $# -eq 3 ] || fail "check2 needs the job id of the check job"
            [[ $3 =~ ^[0-9]+$ ]] || fail "the job id of the check job is not digits only"
            DEP=$3
            NAME=q2-check2
            TIME=01:00:00
            RUN_GROUPS=(q2chk_muonh) ;;
    check3) [ $# -eq 2 ] || fail "this mode takes no job id"
            [ "$CLUSTER" = deltaai ] || fail "this mode runs on deltaai only, the place of Q2"
            NAME=q2-check3
            TIME=00:30:00
            RUN_GROUPS=(q2chk_muonh) ;;
    run) [ $# -eq 2 ] || fail "run takes no other argument"
         [ "$CLUSTER" = deltaai ] || fail "this mode runs on deltaai only, the place of Q2"
         NAME=
         TIME=01:31:00
         RUN_GROUPS=() ;;
    *) fail "the mode is not one of the modes of this script" ;;
esac
# 0. the lock of the submissions (check3 and run, not DRY_RUN): mkdir is atomic, so of two scripts started together
# only one goes on; the trap removes the lock however this script ends (INT, TERM and HUP end it through exit)
if [ -z "${DRY_RUN:-}" ] && { [ "$MODE" = check3 ] || [ "$MODE" = run ]; }; then
    LOCK=$PROJECT_DIR/q2/submit.lock
    if ! mkdir "$LOCK" 2> /dev/null; then
        [ ! -e "$LOCK" ] || fail "another submission is in progress; if none is, remove \$PROJECT/q2/submit.lock"
        fail "the lock of the submissions cannot be made"
    fi
    trap 'rmdir -- "$LOCK" 2> /dev/null' EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM
fi
# 1. the tree
TOP=$(git rev-parse --show-toplevel 2> /dev/null) || fail "the current folder is not in a git repository"
WANT=$(cd "$HOME/$WANT_TREE" 2> /dev/null && pwd -P || true)
[ -n "$WANT" ] && [ "$(pwd -P)" = "$WANT" ] && [ "$(cd "$TOP" && pwd -P)" = "$WANT" ] \
    || fail "the current folder is not the root of the clone for Q2 in HOME"
STATUS=$(git --no-optional-locks status --porcelain 2> /dev/null) || fail "git status fails"
[ -z "$STATUS" ] || fail "the working tree is not clean"
HEAD=$(git --no-optional-locks rev-parse HEAD 2> /dev/null) || fail "git rev-parse HEAD fails"
[[ $HEAD =~ ^[0-9a-f]{40}$ ]] || fail "HEAD is not a full commit hash"
say "cluster $CLUSTER, mode $MODE"
say "tree: the root of \$HOME/$WANT_TREE, clean, HEAD $HEAD"
# 2. the cluster
GOT_ARCH=$(uname -m 2> /dev/null || true)
[ "$GOT_ARCH" = "$ARCH" ] || fail "uname -m is not the one of the cluster"
say "uname -m $GOT_ARCH: $CLUSTER"
# 3. the groups' content (run: the tool's submit-plan, below)
if [ "$MODE" = run ]; then
    say "the groups' content in \$PROJECT/q2/select: checked by the tool's submit-plan"
else
    for G in "${RUN_GROUPS[@]}"; do
        [ -f "$PROJECT_DIR/q2/select/$G.json" ] || fail "the content of a group of the mode is missing (the tool's status)"
    done
    say "the groups' content in \$PROJECT/q2/select: ${RUN_GROUPS[*]}"
fi
# 4. the Python
[ -x "$PY" ] && "$PY" -c pass > /dev/null 2>&1 || fail "the Python of the cluster table does not run"
say "the Python of the cluster table runs: yes"
# 5. the variables the job refuses
# --- the variables a job refuses (spec 14-7 part 2a sec. 3-1; todo12_q2_job.sbatch holds the same lines) ---
REFUSED='^(TORCHDYNAMO_|TORCH_COMPILE_|TORCHINDUCTOR_|TRITON_|NVIDIA_TF32_OVERRIDE$|CUBLAS_WORKSPACE_CONFIG$'
REFUSED+='|PYTHONPATH$|PYTHONHOME$)'
# --- end of the variables a job refuses ---
LEFT=$(compgen -e | grep -E "$REFUSED" || true)
[ -z "$LEFT" ] || fail "this shell has $(echo $LEFT), which the job refuses (--export=ALL passes it on); unset it"
say "the variables the job refuses: none in this shell"
TOOL=scripts/track3_cmp_q2.py
# Part 2b sec. 8-4: one submitted row of the submit record (mode, group, job id, time, skip)
log_submitted() {
    PROJECT="$PROJECT_DIR" "$PY" "$TOOL" submit-log --submitted --cluster "$CLUSTER" --mode "$1" --group "$2" \
        --job-id "$3" --commit "$HEAD" --time-limit "$4" --skip "$5"
}
# The submit-plan's deadline (2026-12-01T04:59Z, the tool's DEADLINE) in seconds since the epoch; run reads the clock
# again before each sbatch, since the answer may come after it
DEADLINE_EPOCH=1796101140
# The job id of sbatch --parsable's output (<id> or <id>;<cluster>), or nothing
parsed_id() {
    local id=${1%%;*}
    [[ $id =~ ^[0-9]+$ ]] && echo "$id"
}
if [ "$MODE" = run ]; then
    # Part 2b sec. 8-1 run, 1: the tool decides the groups and the state
    ERRF=$(mktemp) || fail "a temporary file cannot be made"
    PLAN=$(PROJECT="$PROJECT_DIR" "$PY" "$TOOL" submit-plan "$CLUSTER" 2> "$ERRF")
    PCODE=$?
    PERR=$(head -n 1 "$ERRF")
    rm -f -- "$ERRF"
    [ "$PCODE" -eq 0 ] || fail "submit-plan: ${PERR:-no message}"
    GROUP_RE='^(q2_(muonw|muon1|muonh|muon2)_(95|975|929)_s1|q2_muonh_95_s[23])$'
    SKIP_RE='^(-|[1-8])$'
    SUB_GROUPS=()
    SUB_SKIPS=()
    STATE=
    while IFS= read -r L; do
        case "$L" in
            "submit "*)
                read -r _ G S REST <<< "$L"
                [[ $G =~ $GROUP_RE && $S =~ $SKIP_RE && -z ${REST:-} ]] || fail "submit-plan gave a line out of form"
                SUB_GROUPS+=("$G")
                SUB_SKIPS+=("$S") ;;
            "state "*)
                STATE=${L#state } ;;
            "") ;;
            *) echo "$L" ;;
        esac
    done <<< "$PLAN"
    case "$STATE" in
        settled | closed | open) ;;
        *) fail "submit-plan gave no state" ;;
    esac
    say "state $STATE"
    # 2. one sbatch line per group
    run_args() {
        local skip=$2
        [ "$skip" != - ] || skip=
        ARGS=(--account="$ACCOUNT" --partition="$PARTITION" --gpus-per-node="$GPUS" --cpus-per-task="$CPUS")
        [ -z "$MEM" ] || ARGS+=(--mem="$MEM")
        ARGS+=(--parsable --job-name="$1" --time="$TIME" --comment="$HEAD q2 run"
               --export="ALL,Q2_MODE=run,Q2_CLUSTER=$CLUSTER,SUBMIT_COMMIT=$HEAD,Q2_GROUP=$1,Q2_SKIP_J=$skip"
               --output=logs/%x-%j.out "$JOB")
    }
    N=${#SUB_GROUPS[@]}
    PREFIX=
    [ -z "${DRY_RUN:-}" ] || PREFIX="DRY_RUN: "
    for ((i = 0; i < N; i++)); do
        run_args "${SUB_GROUPS[$i]}" "${SUB_SKIPS[$i]}"
        printf '%ssbatch' "$PREFIX"; printf ' %q' "${ARGS[@]}"; echo
    done
    # 3. DRY_RUN stops here: nothing submitted, nothing written
    if [ -n "${DRY_RUN:-}" ]; then
        echo "DRY_RUN: nothing was submitted"
        exit 0
    fi
    # 4. one yes for the groups, submitted in order, each recorded
    if [ "$N" -gt 0 ]; then
        printf 'submit the groups above? type yes: '
        read -r ANSWER || ANSWER=
        [ "$ANSWER" = yes ] || { echo "not submitted"; exit 0; }
        [ -d logs ] || mkdir logs || fail "logs cannot be made"
        for ((i = 0; i < N; i++)); do
            G=${SUB_GROUPS[$i]}
            NOW=$(date -u +%s 2> /dev/null) && [[ $NOW =~ ^[0-9]+$ ]] || halt "the clock cannot be read"
            [ "$NOW" -lt "$DEADLINE_EPOCH" ] || halt "the deadline has passed"
            run_args "$G" "${SUB_SKIPS[$i]}"
            OUT=$(sbatch "${ARGS[@]}") || halt "sbatch failed for $G"
            ID=$(parsed_id "$OUT") || halt "sbatch gave no job id for $G"
            say "$G submitted: job $ID"
            log_submitted run "$G" "$ID" "$TIME" "${SUB_SKIPS[$i]}" > /dev/null \
                || halt "the submission of $G could not be added to the submit record (job $ID is in the queue)"
        done
    else
        say "no group to submit"
    fi
    # 5. a settled or closed state is written once
    if [ "$STATE" = settled ] || [ "$STATE" = closed ]; then
        SETTLE=$(PROJECT="$PROJECT_DIR" "$PY" "$TOOL" submit-log --settle "$CLUSTER" 2>&1) \
            || halt "submit-log --settle: $(echo "$SETTLE" | head -n 1)"
        echo "$SETTLE"
    fi
    exit 0
fi
ARGS=(--account="$ACCOUNT" --partition="$PARTITION" --gpus-per-node="$GPUS" --cpus-per-task="$CPUS")
[ -z "$MEM" ] || ARGS+=(--mem="$MEM")
[ "$MODE" != check3 ] || ARGS+=(--parsable)
ARGS+=(--job-name="$NAME" --time="$TIME")
[ -z "$DEP" ] || ARGS+=(--dependency="afterany:$DEP")
EXPORT="ALL,Q2_MODE=$MODE,Q2_CLUSTER=$CLUSTER,SUBMIT_COMMIT=$HEAD"
# check3: a Q2_GROUP or Q2_SKIP_J left in this shell would reach the job through ALL and stop it after its wait
[ "$MODE" != check3 ] || EXPORT+=",Q2_GROUP=,Q2_SKIP_J="
ARGS+=(--comment="$HEAD q2 $MODE" --export="$EXPORT" --output=logs/%x-%j.out "$JOB")
if [ -n "${DRY_RUN:-}" ]; then
    printf 'DRY_RUN: sbatch'; printf ' %q' "${ARGS[@]}"; echo
    echo "DRY_RUN: nothing was submitted"
    exit 0
fi
printf 'sbatch'; printf ' %q' "${ARGS[@]}"; echo
printf 'submit %s? type yes: ' "$NAME"
read -r ANSWER || ANSWER=
[ "$ANSWER" = yes ] || { echo "not submitted"; exit 0; }
[ -d logs ] || mkdir logs || fail "logs cannot be made"
if [ "$MODE" != check3 ]; then
    sbatch "${ARGS[@]}"
    exit
fi
OUT=$(sbatch "${ARGS[@]}") || halt "sbatch failed"
ID=$(parsed_id "$OUT") || halt "sbatch gave no job id"
say "$NAME submitted: job $ID"
log_submitted check3 "${RUN_GROUPS[0]}" "$ID" "$TIME" - > /dev/null \
    || halt "the submission could not be added to the submit record (job $ID is in the queue)"
