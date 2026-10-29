#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# exp03 stream M, the time job (todo/todo9.md "段階2の準備：時間の専用job", spec 11-3a sec. 4 and 7, decision 13 and 23):
# five runs of the MuonH copy (scripts/track3_sweep37_tuned.py) one after the other on this one GPU, in the order
# 1x (524288), 1/4x (131072), 4x (2097152), 1/2x (262144, setting dang_interp), 2x (1048576), each K = 240 in the normal
# mode with SWEEP_RECORD=0, the evals at 0 and K only (SWEEP_EVAL_TOKENS = K x B), no saves, MUONH_TRAIN_CBS=off,
# MUONH_NS=off, MUONH_CBS_DETERMINISM=keep; the first three run the probe at steps 30,65,100,135,170,205
# (MUONH_PROBE=steps), the last two none (MUONH_PROBE=off, no MUONH_CBS_STEPS).
# Submit with experiments/exp03_track3_baseline/todo9_time_submit.sh from ~/soap-cbs-muonh only (checked here by
# comparing git rev-parse --show-toplevel with $HOME/soap-cbs-muonh, pwd -P); it passes --job-name=exp03-todo9-time,
# --time=<CAP_H>:00:00 and --export=ALL,CAP_H=<h>,RETRY_OF=<job id rerun, or empty>. CAP_H must be
# scripts/track3_muonh_time_ledger.py cap-h (3, decision 23). SWEEP_*, PROBE_* and MUONH_* variables of the submitting
# shell are dropped and CUBLAS_WORKSPACE_CONFIG is unset.
# The job runs alone on our side (decision 13): at its start no other job of $USER (stream K included) may be in the
# queue, or it stops having made nothing; at its end the jobs of $USER that ran meanwhile (sacct) go to the ledgers.
# Each run's directory is $PROJECT/runs/exp03/exp03-todo9-time_j<jobid>/<run_id>/ (logs/<uuid>.txt, data/fineweb10B ->
# $PROJECT/data/track3/fineweb10B, sweep/, console.txt, stderr.txt, gpu_memory.csv and gpu_clock.csv every second,
# blind_check.json, steps.json, probe_seconds.json, closed.tgz) with its own TORCHINDUCTOR_CACHE_DIR and
# TRITON_CACHE_DIR.
# Before anything is made (spec 11-3a revision 1 items 3 and 7): the job name is exp03-todo9-time (not checked under
# DRY_RUN); pkill is there (without it USR1 could not stop torchrun), and a missing sacct is only a warning (other_jobs
# is then not recorded and the ledgers say why); nvidia-smi answers the two queries of the samplers once each, without
# -l, with the query's number of fields and a number in every field after the timestamp (not asked under DRY_RUN).
# Each run (spec 11-3a sec. 7, revision 1): the ledger's start; the copy, its stdout written to <run dir>/console.txt
# and its stderr to <run dir>/stderr.txt with "> console.txt 2> stderr.txt &" (item 1: console.txt has one writer, so
# no other text lands between a line and its newline) and $! the subshell that execs torchrun (no tee: $! would be
# tee's and USR1 would not reach torchrun; no process substitution: it may still be writing after wait), then
# console.txt and stderr.txt are copied into this log in that order; the ledger's finish; blind_check (no
# --expect-steps; its exit is recorded, never a condition) and closed.tgz; the step times (sec. 5.1, console.txt only)
# and, after a probe run, the probe's seconds (sec. 5.2); their results into the run's ledger. The next run starts only
# if this one is complete with hparams_match true (item 6) and 5.1's exit 0 (and 5.2's exit 0 after a probe run);
# otherwise the reason goes to the ledger (add-note) and no later run starts. On USR1 (300 s before the time limit,
# item 2) the children of torchrun get SIGTERM, or torchrun itself while it has none, and nothing is sent while no copy
# runs; no later run starts, and a run whose ledger was started but whose copy was not is closed with finish
# --not-started (stopped).
# After the runs: the table of sec. 5.3 ($PROJECT/runs/exp03/exp03-todo9-time_j<jobid>/time_table.json) when all five
# went on, its path and SHA-256 written at once into every ledger in a record of their own (item 4); whether the
# working tree is still clean and the jobs of $USER that ran meanwhile (sacct), these two into every ledger; then the
# W&B upload of every run that has a ledger, with steps.json, probe_seconds.json and the table attached. The exit code
# is 0 only if the five runs are complete with torchrun exit 0, 5.1 and 5.2 exit 0 and the table was made and
# recorded. A failed W&B upload does not fail the job.
# DRY_RUN=1 CAP_H=<h> SLURM_SUBMIT_DIR=$PWD bash experiments/exp03_track3_baseline/todo9_time.sbatch runs the checks and
# prints the commands; it makes no ledger, no directory and runs nothing.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_muonh_time_ledger.py ] || { echo "submit from the repository root (~/soap-cbs-muonh)" >&2; exit 1; }
[ $# -eq 0 ] || { echo "usage: todo9_time.sbatch (settings in CAP_H and RETRY_OF)" >&2; exit 1; }
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/soap-cbs-muonh" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    echo "ERROR: the repository is $TOP, not \$HOME/soap-cbs-muonh; stream M jobs run only from there" >&2
    exit 1
fi
CAP_H=${CAP_H:-}
RETRY_OF=${RETRY_OF:-}
[[ $CAP_H =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: CAP_H must be the time limit in whole hours, not '$CAP_H'" >&2; exit 1; }
[ -z "$RETRY_OF" ] || [[ $RETRY_OF =~ ^[0-9]+$ ]] \
    || { echo "ERROR: RETRY_OF must be the job id of the job rerun, not '$RETRY_OF'" >&2; exit 1; }
for v in $(compgen -e); do
    case "$v" in SWEEP_* | PROBE_* | MUONH_*) unset "$v" ;; esac
done
unset CUBLAS_WORKSPACE_CONFIG
PY=$PROJECT/envs/soap/bin/python
TORCHRUN=$PROJECT/envs/soap/bin/torchrun
MANIFEST=$PROJECT/data/track3/manifest_103.json
LEDGER_DIR=$PROJECT/ledger/runs
JOB=${SLURM_JOB_ID:-}
JOB_NAME=exp03-todo9-time  # the name todo9_time_submit.sh gives
if [ -z "${DRY_RUN:-}" ] && [ "${SLURM_JOB_NAME:-}" != "$JOB_NAME" ]; then  # revision 1 item 7
    echo "ERROR: the job name is '${SLURM_JOB_NAME:-}', not $JOB_NAME (submit with todo9_time_submit.sh); nothing" \
         "is made" >&2
    exit 1
fi
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
ORDER="524288 131072 2097152 262144 1048576"  # spec 11-3a sec. 4 (decision 23); the ledger checks it
K=240
WARMUP=10
PROBE_STEPS=30,65,100,135,170,205
led() {
    "$PY" scripts/track3_muonh_time_ledger.py "$@"
}
WANT_H=$(led cap-h)
[ "$CAP_H" = "$WANT_H" ] || { echo "ERROR: CAP_H is $CAP_H, decision 23 gives $WANT_H" >&2; exit 1; }

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
JOB_START=$(date +%Y-%m-%dT%H:%M:%S)
echo "job ${JOB:-<jobid>} ($JOB_NAME) on $(hostname), commit $COMMIT, B in the order $ORDER, K $K, CAP_H $CAP_H h, rerun of ${RETRY_OF:--}"

# 1. checks before anything is made
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
sha256sum -c third_party/modded_nanogpt/SHA256SUMS || { echo "ERROR: third_party/modded_nanogpt differs from SHA256SUMS" >&2; exit 1; }
[ -f "$MANIFEST" ] || { echo "ERROR: $MANIFEST is missing" >&2; exit 1; }
[ -x "$TORCHRUN" ] || { echo "ERROR: $TORCHRUN is missing" >&2; exit 1; }
# Revision 1 item 7: the USR1 trap needs pkill; sacct only records the other jobs at the end.
command -v pkill > /dev/null \
    || { echo "ERROR: pkill is not found; USR1 could not stop torchrun, nothing is made" >&2; exit 1; }
HAVE_SACCT=1
if ! command -v sacct > /dev/null; then
    HAVE_SACCT=0
    echo "WARNING: sacct is not found; the jobs that ran meanwhile (other_jobs) will not be recorded" >&2
fi
OTHERS=$(squeue -u "$USER" -h -o "%i %j %T" | awk -v j="$JOB" '$1 != j')
if [ -n "$OTHERS" ]; then
    echo "ERROR: other jobs of $USER are in the queue; the time job runs alone (decision 13), nothing is made:" >&2
    echo "$OTHERS" >&2
    exit 1
fi
echo "no other job of $USER in the queue"
led precheck --retry-of "$RETRY_OF" --ledger-dir "$LEDGER_DIR" \
    || { echo "ERROR: the check before the runs failed; refusing to run" >&2; exit 1; }
seconds() {  # Slurm time [D-]H:MM:SS in seconds, or nothing
    if [[ $1 =~ ^(([0-9]+)-)?([0-9]+):([0-9]{2}):([0-9]{2})$ ]]; then
        echo $(( 10#${BASH_REMATCH[2]:-0} * 86400 + 10#${BASH_REMATCH[3]} * 3600 + 10#${BASH_REMATCH[4]} * 60
                 + 10#${BASH_REMATCH[5]} ))
    fi
}
if [ -n "$JOB" ]; then
    LIMIT=$(squeue -h -j "$JOB" -o %l)
    if [ "$(seconds "$LIMIT")" != "$((CAP_H * 3600))" ]; then
        echo "ERROR: the job's time limit is '$LIMIT', CAP_H is $CAP_H hours" >&2
        exit 1
    fi
    echo "time limit $LIMIT = CAP_H $CAP_H h"
elif [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: no SLURM_JOB_ID; the time limit is not checked"
else
    echo "ERROR: SLURM_JOB_ID is not set (submit with sbatch)" >&2
    exit 1
fi
# Revision 1 item 3: fields that cannot be read would leave the table without its records, and a table makes the
# precheck refuse the next job (decision 23), so they are asked once each before anything is made.
MEM_QUERY=timestamp,memory.used,memory.total,utilization.gpu  # the 4 fields track3_ledger.gpu_memory reads
CLOCK_QUERY=timestamp,clocks.sm,temperature.gpu,power.draw
smi_check() {  # smi_check <query>: one answer without -l, the query's number of fields, numbers after the timestamp
    local out n
    n=$(awk -F, '{ print NF }' <<< "$1")
    if ! out=$(nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits 2>&1) || ! awk -F, -v n="$n" '
        NF != n { bad = 1 }
        {
            for (i = 2; i <= NF; i++) {
                v = $i; gsub(/^[ \t]+|[ \t]+$/, "", v)
                if (v !~ /^-?[0-9]+(\.[0-9]+)?$/) bad = 1
            }
        }
        END { exit bad || NR == 0 }' <<< "$out"; then
        echo "ERROR: nvidia-smi --query-gpu=$1 did not give $n fields with numbers after the timestamp; nothing is" \
             "made. It gave:" >&2
        printf '%s\n' "$out" >&2
        exit 1
    fi
    echo "nvidia-smi --query-gpu=$1: $out"
}
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: nvidia-smi is not asked; the job asks --query-gpu=$MEM_QUERY and --query-gpu=$CLOCK_QUERY once" \
         "each and stops unless every field after the timestamp is a number"
else
    smi_check "$MEM_QUERY"
    smi_check "$CLOCK_QUERY"
fi
WORK=$PROJECT/runs/exp03/${JOB_NAME}_j${JOB:-<jobid>}
[ ! -e "$WORK" ] || { echo "ERROR: $WORK exists; refusing to run" >&2; exit 1; }
for b in $ORDER; do
    rid=$(led run-id --batch "$b" --job-id "${JOB:-<jobid>}")
    [ ! -e "$LEDGER_DIR/$rid.json" ] || { echo "ERROR: $LEDGER_DIR/$rid.json exists; refusing to run" >&2; exit 1; }
done

# 2. what the runs ran on
VERSIONS_PY='
import json, sys
import torch
def get(f):
    try:
        return f()
    except Exception as e:
        return f"unavailable: {type(e).__name__}"
def triton_version():
    import triton
    return triton.__version__
print(json.dumps(dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
                      cudnn=get(torch.backends.cudnn.version),
                      nccl=get(lambda: ".".join(map(str, torch.cuda.nccl.version()))),
                      triton=get(triton_version)), sort_keys=True))
'
VERSIONS=$("$PY" -c "$VERSIONS_PY")
echo "software $VERSIONS"
if [ -n "${DRY_RUN:-}" ]; then
    GPU_NAME="<nvidia-smi name>" GPU_MEM="<memory.total>" GPU_DRIVER="<driver_version>"
    echo "DRY_RUN: pip freeze sha256 $("$PY" -m pip freeze | sha256sum | cut -d' ' -f1) (not saved)"
else
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    IFS=, read -r GPU_NAME GPU_MEM GPU_DRIVER <<< "$(nvidia-smi --query-gpu=name,memory.total,driver_version \
        --format=csv,noheader | head -n 1)"
    GPU_NAME=$(echo "$GPU_NAME" | sed 's/^ *//; s/ *$//')
    GPU_MEM=$(echo "$GPU_MEM" | sed 's/^ *//; s/ *$//')
    GPU_DRIVER=$(echo "$GPU_DRIVER" | sed 's/^ *//; s/ *$//')
    mkdir -p "$WORK"
    "$PY" -m pip freeze > "$WORK/pip_freeze.txt"
    echo "pip freeze sha256 $(sha256sum "$WORK/pip_freeze.txt" | cut -d' ' -f1) ($WORK/pip_freeze.txt)"
fi

# 3. the settings of each run (spec 11-3a sec. 4; the ledger refuses others) and its commands
run_settings() {  # run_settings <B>: sets RID, RUN, PROBE (1 or 0) and ENV
    RID=$(led run-id --batch "$1" --job-id "${JOB:-<jobid>}")
    RUN=$WORK/$RID
    ENV=(SWEEP_BATCH_TOKENS="$1" SWEEP_TRAIN_STEPS=$K SWEEP_RECORD=0 SWEEP_EVAL_TOKENS=$((K * $1)))
    case "$1" in
        262144) ENV+=(MUONH_SETTING=dang_interp) ;;
        *) ENV+=(MUONH_SETTING=dang) ;;
    esac
    case "$1" in
        524288 | 131072 | 2097152) PROBE=1; ENV+=(MUONH_PROBE=steps MUONH_CBS_STEPS=$PROBE_STEPS) ;;
        *) PROBE=0; ENV+=(MUONH_PROBE=off) ;;
    esac
    ENV+=(MUONH_TRAIN_CBS=off MUONH_NS=off MUONH_CBS_DETERMINISM=keep TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache"
          TRITON_CACHE_DIR="$RUN/triton_cache")
}
run_cmds() {  # run_cmds <B>: sets START, STEPS and PROBE_CMD (after run_settings)
    START=("$PY" scripts/track3_muonh_time_ledger.py start --batch "$1" --job-id "${JOB:-<jobid>}"
           --ledger-dir "$LEDGER_DIR" --work-dir "$RUN" --commit "$COMMIT" --gpu-model "$GPU_NAME"
           --gpu-memory "$GPU_MEM" --gpu-driver "$GPU_DRIVER" --manifest "$MANIFEST" --versions "$VERSIONS"
           --pip-freeze "$WORK/pip_freeze.txt" --host "$(hostname)" --cap-h "$CAP_H" --retry-of "$RETRY_OF"
           --inductor-cache-dir "$RUN/inductor_cache" --triton-cache-dir "$RUN/triton_cache")
    for e in "${ENV[@]}"; do
        START+=(--env "$e")
    done
    STEPS=("$PY" scripts/track3_muonh_time.py steps "$RUN/console.txt" --K "$K" --warmup "$WARMUP")
    [ "$PROBE" = 0 ] || STEPS+=(--probe-steps "$PROBE_STEPS")
    STEPS+=(--out "$RUN/steps.json")
    PROBE_CMD=("$PY" scripts/track3_muonh_time.py probe "$RUN/sweep" --out "$RUN/probe_seconds.json")
}
# Nothing after the code's path: with no argument the code runs one trial (num_trials, #37 line 257).
CMD=("$TORCHRUN" --standalone --nproc_per_node=1 "$PWD/scripts/track3_sweep37_tuned.py")
# gpu_memory.csv has the 4 fields track3_ledger.gpu_memory reads; every second, since 1/4x trains about 70 s
GPU_MEM_LOG=(nvidia-smi --query-gpu=$MEM_QUERY --format=csv,noheader,nounits -l 1)
GPU_CLOCK_LOG=(nvidia-smi --query-gpu=$CLOCK_QUERY --format=csv,noheader,nounits -l 1)
TABLE=$WORK/time_table.json
TABLE_CMD=("$PY" scripts/track3_muonh_time.py table --out "$TABLE" --runs)
SACCT=(sacct -X -P -n -u "$USER" -s R -S "$JOB_START" -E now --format=JobID,JobName,State,Start,End,NodeList)
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is ${CUBLAS_WORKSPACE_CONFIG-not set}"
    i=0
    for b in $ORDER; do
        i=$((i + 1))
        run_settings "$b"
        run_cmds "$b"
        printf 'DRY_RUN: ledger %s (run %s of 5):' "$b" "$i"; printf ' %q' "${START[@]}"; echo
        echo "DRY_RUN: work dir $b: $RUN, data/fineweb10B -> $PROJECT/data/track3/fineweb10B"
        printf 'DRY_RUN: run %s: cd %q && env' "$b" "$RUN"; printf ' %q' "${ENV[@]}" "${CMD[@]}"
        echo " > $RUN/console.txt 2> $RUN/stderr.txt &"
        echo "DRY_RUN: gpu $b: ${GPU_MEM_LOG[*]} > $RUN/gpu_memory.csv; ${GPU_CLOCK_LOG[*]} > $RUN/gpu_clock.csv" \
             "(until torchrun ends)"
        echo "DRY_RUN: finish $b: $PY scripts/track3_muonh_time_ledger.py finish --run-id $RID --ledger-dir" \
             "$LEDGER_DIR --torchrun-exit <code>"
        echo "DRY_RUN: blind_check $b: $PY scripts/track3_muonh_blind_check.py $RUN/sweep --out $RUN/blind_check.json;" \
             "then close --run-id $RID"
        printf 'DRY_RUN: steps (sec. 5.1) %s:' "$b"; printf ' %q' "${STEPS[@]}"; echo
        if [ "$PROBE" = 1 ]; then
            printf 'DRY_RUN: probe (sec. 5.2) %s:' "$b"; printf ' %q' "${PROBE_CMD[@]}"; echo
            echo "DRY_RUN: record $b, then go on only if complete, hparams_match true, steps exit 0 and probe exit 0"
        else
            echo "DRY_RUN: record $b, then go on only if complete, hparams_match true and steps exit 0"
        fi
    done
    printf 'DRY_RUN: table (sec. 5.3):'; printf ' %q' "${TABLE_CMD[@]}"; echo " <the five run dirs>"
    echo "DRY_RUN: table record: $PY scripts/track3_muonh_time_ledger.py record --run-id <run_id> --ledger-dir" \
         "$LEDGER_DIR --time-table-path $TABLE for each of the five, right after the table"
    printf 'DRY_RUN: other jobs:'; printf ' %q' "${SACCT[@]}"; echo
    echo "DRY_RUN: W&B: $PY scripts/upload_track3_muonh_wandb.py <ledger> --attach steps.json [--attach" \
         "probe_seconds.json] [--attach $TABLE] for each run that has a ledger"
    echo "DRY_RUN: last, git status --porcelain must still be empty (written to the ledgers)"
    echo "DRY_RUN: nothing was run"
    exit 0
fi

# 4. the runs, one after the other; 5. the time limit
STOPPED=0
PID=
send_term() {  # revision 1 item 2: torchrun's children (the worker), or torchrun itself while it has none
    if [ -z "$PID" ]; then
        echo "USR1: no copy is running; nothing is sent"
    elif pkill -TERM -P "$PID"; then
        echo "USR1: SIGTERM sent to the children of torchrun ($PID)"
    else
        echo "USR1: torchrun ($PID) has no child; SIGTERM sent to torchrun"
        kill -TERM "$PID" 2> /dev/null || true
    fi
}
on_usr1() {
    STOPPED=1
    echo "USR1: the time limit is 300 s away"
    send_term
}
trap on_usr1 USR1
not_started() {  # not_started <B>: the ledger was started, the copy was not (revision 1 item 2)
    echo "ERROR: the time limit is near; the copy of B $1 is not started, its ledger is closed as stopped" >&2
    led finish --run-id "$RID" --ledger-dir "$LEDGER_DIR" --not-started \
        || echo "ERROR: track3_muonh_time_ledger.py finish --not-started failed; the ledger of B $1 may still say" \
                "running" >&2
    FAILED=1
}
MADE=()  # the run_ids that have a ledger
FAILED=0
WENT_ON=0  # the runs that met the condition to go on
for b in $ORDER; do
    if [ "$STOPPED" = 1 ]; then
        echo "ERROR: the time limit is near; B $b is not started" >&2
        FAILED=1
        break
    fi
    run_settings "$b"
    run_cmds "$b"
    # The run directory is made before the ledger, so that no ledger says running for a run that failed to set up;
    # the ledger reads the reserved shards' headers through its data link.
    mkdir -p "$RUN/data"
    ln -s "$PROJECT/data/track3/fineweb10B" "$RUN/data/fineweb10B"
    "${START[@]}" || { echo "ERROR: the ledger of B $b was not made; it is not run" >&2; FAILED=1; break; }
    MADE+=("$RID")
    if [ "$STOPPED" = 1 ]; then  # USR1 during the start
        not_started "$b"
        break
    fi
    "${GPU_MEM_LOG[@]}" > "$RUN/gpu_memory.csv" &
    MEM_PID=$!
    "${GPU_CLOCK_LOG[@]}" > "$RUN/gpu_clock.csv" &
    CLOCK_PID=$!
    if [ "$STOPPED" = 1 ]; then  # USR1 while the samplers were started
        kill "$MEM_PID" "$CLOCK_PID" 2> /dev/null || true
        wait "$MEM_PID" 2> /dev/null || true
        wait "$CLOCK_PID" 2> /dev/null || true
        not_started "$b"
        break
    fi
    (cd "$RUN" && exec env "${ENV[@]}" "${CMD[@]}") > "$RUN/console.txt" 2> "$RUN/stderr.txt" &
    PID=$!
    # A USR1 while the line above ran found PID empty and sent nothing; the copy is running now, so send it here.
    [ "$STOPPED" = 0 ] || send_term
    code=0
    wait "$PID" || code=$?
    if [ "$STOPPED" = 1 ]; then  # the trap ended the first wait; this one returns torchrun's own exit code
        code=0
        wait "$PID" || code=$?
    fi
    PID=
    # Stopped after torchrun in every case, the time limit included; a sampler that already died is not an error.
    kill "$MEM_PID" "$CLOCK_PID" 2> /dev/null || true
    wait "$MEM_PID" 2> /dev/null || true
    wait "$CLOCK_PID" 2> /dev/null || true
    echo "----- B $b: $RUN/console.txt"
    cat "$RUN/console.txt"
    echo "----- B $b: $RUN/stderr.txt"
    cat "$RUN/stderr.txt"
    echo "----- B $b: torchrun exit $code (stopped by the time limit: $STOPPED)"
    FINISH=("$PY" scripts/track3_muonh_time_ledger.py finish --run-id "$RID" --ledger-dir "$LEDGER_DIR"
            --torchrun-exit "$code")
    if [ "$STOPPED" = 1 ]; then
        FINISH+=(--stopped-cap)
    fi
    fcode=0
    RESULT=$("${FINISH[@]}") || fcode=$?
    echo "$RESULT"
    if [ "$fcode" -ne 0 ]; then
        echo "ERROR: track3_muonh_time_ledger.py finish failed (exit $fcode); the ledger of B $b may still say" \
             "running" >&2
        FAILED=1
        break
    fi
    read -r _ _ status _ hmatch <<< "$RESULT"  # run <run_id> <status> hparams_match <true|false|null>
    [ "$code" -eq 0 ] || FAILED=1  # the job's exit; the condition to go on is the ledger's status (sec. 6)
    bcode=0
    "$PY" scripts/track3_muonh_blind_check.py "$RUN/sweep" --out "$RUN/blind_check.json" || bcode=$?
    echo "track3_muonh_blind_check.py exit $bcode ($RUN/blind_check.json; recorded, not a condition)"
    led close --run-id "$RID" --ledger-dir "$LEDGER_DIR" \
        || echo "WARNING: closed.tgz of B $b was not made; make it before copying anything" >&2
    scode=0
    "${STEPS[@]}" || scode=$?
    REC=("$PY" scripts/track3_muonh_time_ledger.py record --run-id "$RID" --ledger-dir "$LEDGER_DIR"
         --blind-exit "$bcode" --steps-exit "$scode")
    [ ! -f "$RUN/blind_check.json" ] || REC+=(--blind-path "$RUN/blind_check.json")
    [ ! -f "$RUN/steps.json" ] || REC+=(--steps-path "$RUN/steps.json")
    pcode=0
    if [ "$PROBE" = 1 ]; then
        "${PROBE_CMD[@]}" || pcode=$?
        REC+=(--probe-seconds-exit "$pcode")
        [ ! -f "$RUN/probe_seconds.json" ] || REC+=(--probe-seconds-path "$RUN/probe_seconds.json")
    fi
    "${REC[@]}" || echo "WARNING: the results of B $b could not be written to its ledger" >&2
    if [ "$status" != complete ] || [ "$scode" -ne 0 ] || [ "$pcode" -ne 0 ] || [ "$hmatch" != true ]; then
        WHY="the condition to go on (spec 11-3a sec. 6) is not met: status $status, steps exit $scode"
        [ "$PROBE" = 0 ] || WHY="$WHY, probe exit $pcode"
        WHY="$WHY, hparams_match $hmatch; no later run is started"
        echo "ERROR: B $b: $WHY" >&2
        led add-note --run-id "$RID" --ledger-dir "$LEDGER_DIR" --text "$WHY" \
            || echo "WARNING: the note could not be written to the ledger of B $b" >&2
        FAILED=1
        break
    fi
    WENT_ON=$((WENT_ON + 1))
done
# Not the default action: a USR1 that comes after the runs ended would kill this shell before the uploads.
trap 'echo "USR1 after the runs ended; ignored"' USR1

# 6. the table (only when all five went on) and its record, the working tree, the other jobs, then the ledgers
tcode=
if [ "$WENT_ON" = 5 ]; then
    RUNS=()
    for rid in "${MADE[@]}"; do
        RUNS+=("$WORK/$rid")
    done
    tcode=0
    "${TABLE_CMD[@]}" "${RUNS[@]}" || tcode=$?
    echo "track3_muonh_time.py table exit $tcode ($TABLE)"
    if [ "$tcode" -eq 0 ]; then
        # Revision 1 item 4: a record of its own, so that a later field that cannot be written (sacct's rows) never
        # keeps the table's SHA-256 out of the ledgers (the precheck refuses a new job from it, decision 23).
        for rid in "${MADE[@]}"; do
            if ! led record --run-id "$rid" --ledger-dir "$LEDGER_DIR" --time-table-path "$TABLE"; then
                echo "ERROR: the table could not be written to the ledger of $rid" >&2
                FAILED=1
            fi
        done
    else
        FAILED=1
    fi
else
    echo "ERROR: $WENT_ON of 5 runs went on; no table is made" >&2
    FAILED=1
fi
END_STATUS=$(git --no-optional-locks status --porcelain)
CLEAN=yes
if [ -n "$END_STATUS" ]; then
    CLEAN=no
    echo "WARNING: the working tree is not clean at the end of the job:" >&2
    echo "$END_STATUS" >&2
fi
OTHER=$WORK/other_jobs.txt
OTHER_WHY=
if [ "$HAVE_SACCT" = 0 ]; then
    OTHER=
    OTHER_WHY="sacct is not found"
    echo "WARNING: sacct is not found; the jobs that ran meanwhile are not recorded" >&2
elif ALL_JOBS=$("${SACCT[@]}"); then
    printf '%s\n' "$ALL_JOBS" | awk -F'|' -v j="$JOB" 'NF && $1 != j' > "$OTHER"
    echo "jobs of $USER that ran meanwhile (sacct, $JOB_START to the end):"
    if [ -s "$OTHER" ]; then cat "$OTHER"; else echo "  (none)"; fi
else
    OTHER=
    OTHER_WHY="sacct failed"
    echo "WARNING: sacct failed; the jobs that ran meanwhile are not recorded" >&2
fi
for rid in ${MADE[@]+"${MADE[@]}"}; do
    if [ "$CLEAN" = no ]; then
        led add-note --run-id "$rid" --ledger-dir "$LEDGER_DIR" \
            --text "the working tree was not clean at the end of the job: $(echo "$END_STATUS" | tr '\n' ' ')" \
            || echo "WARNING: the note could not be written to the ledger of $rid" >&2
    fi
    if [ -z "$OTHER" ]; then
        led add-note --run-id "$rid" --ledger-dir "$LEDGER_DIR" --text "$OTHER_WHY: other_jobs not recorded" \
            || echo "WARNING: the note could not be written to the ledger of $rid" >&2
    fi
    END_REC=("$PY" scripts/track3_muonh_time_ledger.py record --run-id "$rid" --ledger-dir "$LEDGER_DIR"
             --tree-clean-at-end "$CLEAN")
    [ -z "$OTHER" ] || END_REC+=(--other-jobs-file "$OTHER")
    "${END_REC[@]}" || echo "WARNING: the end of the job could not be written to the ledger of $rid" >&2
done

# 7. W&B, for every run that has a ledger
for rid in ${MADE[@]+"${MADE[@]}"}; do
    ATTACH=()
    for f in "$WORK/$rid/steps.json" "$WORK/$rid/probe_seconds.json"; do
        [ ! -f "$f" ] || ATTACH+=(--attach "$f")
    done
    [ "$tcode" != 0 ] || ATTACH+=(--attach "$TABLE")
    "$PY" scripts/upload_track3_muonh_wandb.py "$LEDGER_DIR/$rid.json" ${ATTACH[@]+"${ATTACH[@]}"} \
        || echo "WARNING: W&B upload of $rid failed; see wandb_status in its ledger, upload again later" >&2
done
exit $FAILED
