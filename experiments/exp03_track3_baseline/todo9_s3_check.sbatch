#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# exp03 stream M stage 3 (todo/todo9.md stage 3), spec 11-4a sec. 7: the check job exp03-todo9-s3-check, one job that
# runs the training sub-runs of sec. 7.1 one after the other (scripts/track3_muonh_s3_ledger.py sub-runs: det_s2,
# det_s3, det_q_s2, det_q_s3, jump_on, jump_off, one_on, one_off, simple_neg, simple_stop, alg1_up, alg1_s1), each in its
# own torchrun process with its own SWEEP_OUT and ledger, then fused_beta (scripts/track3_muonh_s3_check.py fused, no
# ledger: decision 113) and the verdict of sec. 7.2 (track3_muonh_s3_check.py verify).
# The four deterministic sub-runs start through track3_muonh_s3_check.py det-run (decision 112: deterministic
# algorithms, seed 1) with CUBLAS_WORKSPACE_CONFIG=:4096:8 in their environment; the others run in the normal mode.
# Every sub-run's working directory is the job directory $PROJECT/runs/exp03/exp03-todo9-s3-check_j<jobid>/ (its
# data/fineweb10B -> $PROJECT/data/track3/fineweb10B, the Track 3 logs in its logs/), so that the shards have the same
# path in every sub-run (sec. 7.2 (i) 1 and 3 compare it); <job dir>/<sub-run>/ holds sweep/, ckpt/ (the saves),
# console.txt, stderr.txt, gpu_memory.csv every 30 s, gpu_clock.csv every second, the caches and closed.tgz. The plan
# of sec. 7.1 (theta 0.01, t0 -0.1 and 0.35; open, no estimate) is <job dir>/check_plan.json, outside the working tree.
# Submit with experiments/exp03_track3_baseline/todo9_s3_check_submit.sh from ~/soap-cbs-s3 only (checked here by
# comparing git rev-parse --show-toplevel with $HOME/soap-cbs-s3, pwd -P); it passes --job-name=exp03-todo9-s3-check,
# --time=<CAP_H>:00:00 and --export=ALL,CAP_H. CAP_H must be the ledger's cap-h. SWEEP_*, PROBE_* and MUONH_* variables
# of the submitting shell are dropped and CUBLAS_WORKSPACE_CONFIG is unset.
# Before anything is made: the job name; pkill; the tree clean; third_party/modded_nanogpt against SHA256SUMS; the
# ledger's precheck; the time limit; nvidia-smi's memory and clock queries (as todo9_s2_run.sbatch); free space under
# $PROJECT for the 6 saves (1.5 GB each). On USR1 (300 s before the time limit) the children of torchrun get SIGTERM, no
# further sub-run is started, and a ledger started without its copy is closed with finish --not-started. After the
# sub-runs: fused, verify (s3_check.json; its summary lines come into this log), then per ledger the check's exit, its
# closed.tgz and W&B (the OPEN_KEYS_S3 fields and the status), and last whether the working tree is still clean.
# The exit code is 0 only if every sub-run is complete and verify exits 0.
# DRY_RUN=1 CAP_H=<h> SLURM_SUBMIT_DIR=$PWD bash experiments/exp03_track3_baseline/todo9_s3_check.sbatch
# runs the checks and prints the commands; it makes no ledger, no directory and runs nothing.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_muonh_s3_ledger.py ] || { echo "submit from the repository root (~/soap-cbs-s3)" >&2; exit 1; }
[ $# -eq 0 ] || { echo "usage: todo9_s3_check.sbatch (CAP_H in the environment)" >&2; exit 1; }
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/soap-cbs-s3" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    echo "ERROR: the repository is $TOP, not \$HOME/soap-cbs-s3; stream M stage 3 jobs run only from there" >&2
    exit 1
fi
CAP_H=${CAP_H:-}
[[ $CAP_H =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: CAP_H must be the time limit in whole hours, not '$CAP_H'" >&2; exit 1; }
for v in $(compgen -e); do
    case "$v" in SWEEP_* | PROBE_* | MUONH_*) unset "$v" ;; esac
done
unset CUBLAS_WORKSPACE_CONFIG
PY=$PROJECT/envs/soap/bin/python
TORCHRUN=$PROJECT/envs/soap/bin/torchrun
MANIFEST=$PROJECT/data/track3/manifest_103.json
LEDGER_DIR=$PROJECT/ledger/runs
JOB=${SLURM_JOB_ID:-}
CUBLAS=:4096:8
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
led() {
    "$PY" scripts/track3_muonh_s3_ledger.py "$@"
}
JOB_NAME=$(led job-name)
if [ -z "${DRY_RUN:-}" ] && [ "${SLURM_JOB_NAME:-}" != "$JOB_NAME" ]; then
    echo "ERROR: the job name is '${SLURM_JOB_NAME:-}', not $JOB_NAME (submit with todo9_s3_check_submit.sh);" \
         "nothing is made" >&2
    exit 1
fi
WANT_H=$(led cap-h)
[ "$CAP_H" = "$WANT_H" ] || { echo "ERROR: CAP_H is $CAP_H, spec 11-4a sec. 7.1 gives $WANT_H" >&2; exit 1; }
SAVE_BYTES=1500000000  # decision 16-6: 1.5 GB per save
N_SAVES=6  # det_s2 250, det_s3 250, det_q_s2 1 and 250, det_q_s3 1 and 250
SUBS=()
while read -r name code det; do
    SUBS+=("$name $code $det")
done <<< "$(led sub-runs)"

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job ${JOB:-<jobid>} ($JOB_NAME) on $(hostname), commit $COMMIT, CAP_H $CAP_H h, ${#SUBS[@]} sub-runs"

# 1. checks before anything is made
command -v pkill > /dev/null \
    || { echo "ERROR: pkill is not found; USR1 could not stop torchrun, nothing is made" >&2; exit 1; }
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
sha256sum -c third_party/modded_nanogpt/SHA256SUMS || { echo "ERROR: third_party/modded_nanogpt differs from SHA256SUMS" >&2; exit 1; }
[ -f "$MANIFEST" ] || { echo "ERROR: $MANIFEST is missing" >&2; exit 1; }
[ -x "$TORCHRUN" ] || { echo "ERROR: $TORCHRUN is missing" >&2; exit 1; }
led precheck --ledger-dir "$LEDGER_DIR" || { echo "ERROR: the check before the job failed; refusing to run" >&2; exit 1; }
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
# As todo9_s2_run.sbatch: the four fields of each query must be read, or nothing is made.
MEM_QUERY=timestamp,memory.used,memory.total,utilization.gpu  # the 4 fields track3_ledger.gpu_memory reads
CLOCK_QUERY=timestamp,clocks.sm,temperature.gpu,power.draw
smi_fields() {  # smi_fields <query> <awk test of field i>: one answer, the query's number of fields, each tested
    local out n
    n=$(awk -F, '{ print NF }' <<< "$1")
    out=$(nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits 2>&1) || { printf '%s\n' "$out"; return 2; }
    printf '%s\n' "$out"
    ! grep -q "not a valid field" <<< "$out" || return 2  # a name this nvidia-smi does not accept
    awk -F, -v n="$n" "
        NF != n { bad = 1 }
        { for (i = 2; i <= NF; i++) { v = \$i; gsub(/^[ \\t]+|[ \\t]+\$/, \"\", v); if (!($2)) bad = 1 } }
        END { exit bad || NR == 0 }" <<< "$out"
}
NUMBER='v ~ /^-?[0-9]+(\.[0-9]+)?$/'
smi_check() {  # smi_check <query>: stops the job unless every field after the timestamp is a number
    local out
    if ! out=$(smi_fields "$1" "$NUMBER"); then
        echo "ERROR: nvidia-smi --query-gpu=$1 did not give $(awk -F, '{ print NF }' <<< "$1") fields with numbers" \
             "after the timestamp; nothing is made. It gave:" >&2
        printf '%s\n' "$out" >&2
        exit 1
    fi
    echo "nvidia-smi --query-gpu=$1: $out"
}
CLOCK_LOG_QUERY=$CLOCK_QUERY
GPU_TRIED=()
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: nvidia-smi is not asked; the job asks --query-gpu=$MEM_QUERY and --query-gpu=$CLOCK_QUERY once" \
         "each and stops unless every field after the timestamp is a number, then tries" \
         "$CLOCK_QUERY,power.limit,clocks_event_reasons.active (clocks_throttle_reasons.active if that name is not" \
         "accepted) and records the four fields only if the answer is not numbers and 0x..."
    CLOCK_LOG_QUERY="<decided at the job's start>"
else
    smi_check "$MEM_QUERY"
    smi_check "$CLOCK_QUERY"
    EXTRA_TEST="(i <= 4 && $NUMBER) || (i == 5 && $NUMBER) || (i == 6 && v ~ /^0x[0-9a-fA-F]+\$/)"
    for reasons in clocks_event_reasons.active clocks_throttle_reasons.active; do
        q=$CLOCK_QUERY,power.limit,$reasons
        rc=0
        out=$(smi_fields "$q" "$EXTRA_TEST") || rc=$?
        if [ "$rc" = 2 ]; then
            GPU_TRIED+=("$reasons:not accepted")
            echo "nvidia-smi --query-gpu=$q is not accepted: $out"
            continue
        fi
        if [ "$rc" = 0 ]; then
            GPU_TRIED+=("$reasons:ok")
            CLOCK_LOG_QUERY=$q
            echo "nvidia-smi --query-gpu=$q: $out (gpu_clock.csv records these fields)"
        else
            GPU_TRIED+=("$reasons:not numbers and 0x")
            echo "nvidia-smi --query-gpu=$q gave '$out', not numbers and 0x...; gpu_clock.csv records the four fields"
        fi
        break
    done
fi
WORK=$PROJECT/runs/exp03/${JOB_NAME}_j${JOB:-<jobid>}
[ ! -e "$WORK" ] || { echo "ERROR: $WORK exists; refusing to run" >&2; exit 1; }
for s in "${SUBS[@]}"; do
    read -r name _ _ <<< "$s"
    RID=$(led run-id --sub-run "$name" --job-id "${JOB:-<jobid>}")
    [ ! -e "$LEDGER_DIR/$RID.json" ] || { echo "ERROR: $LEDGER_DIR/$RID.json exists; refusing to run" >&2; exit 1; }
done
NEED=$((N_SAVES * SAVE_BYTES))
AVAIL_KB=$(df -Pk "$PROJECT" | awk 'NR == 2 { print $4 }')
[[ $AVAIL_KB =~ ^[0-9]+$ ]] || { echo "ERROR: df -Pk $PROJECT gave no free space ('$AVAIL_KB')" >&2; exit 1; }
if [ $((AVAIL_KB * 1024)) -le "$NEED" ]; then
    echo "ERROR: $((AVAIL_KB * 1024)) bytes free under $PROJECT (df), the $N_SAVES saves need more than $NEED" >&2
    exit 1
fi
echo "free under $PROJECT: $((AVAIL_KB * 1024)) bytes (df) > $NEED bytes for $N_SAVES saves"

# 2. what the job ran on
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
    # The job directory before any ledger, so that no ledger says running for a job that failed to set it up; the
    # ledger reads the reserved shards' headers through its data link.
    mkdir -p "$WORK/data"
    ln -s "$PROJECT/data/track3/fineweb10B" "$WORK/data/fineweb10B"
    "$PY" -m pip freeze > "$WORK/pip_freeze.txt"
    echo "pip freeze sha256 $(sha256sum "$WORK/pip_freeze.txt" | cut -d' ' -f1) ($WORK/pip_freeze.txt)"
    led check-plan --out "$WORK/check_plan.json"
fi
TRIED=$(IFS=,; echo "${GPU_TRIED[*]+${GPU_TRIED[*]}}")
GPU_MEM_LOG=(nvidia-smi --query-gpu=$MEM_QUERY --format=csv,noheader,nounits -l 30)
GPU_CLOCK_LOG=(nvidia-smi --query-gpu=$CLOCK_LOG_QUERY --format=csv,noheader,nounits -l 1)
FUSED=("$PY" scripts/track3_muonh_s3_check.py fused --out "$WORK/s3_fused.json")
VERIFY=("$PY" scripts/track3_muonh_s3_check.py verify "$WORK" --out "$WORK/s3_check.json")

# 3. the sub-runs' settings (sec. 7.1, from the ledger's env) with the paths
sub_env() {  # sub_env <name>: fills ENV
    local sub=$WORK/$1 line
    ENV=()
    while IFS= read -r line; do
        ENV+=("$line")
    done <<< "$(led env --sub-run "$1")"
    ENV+=(SWEEP_OUT="$sub/sweep")
    case " ${ENV[*]} " in *" SWEEP_SAVE_STEPS="*) ENV+=(SWEEP_SAVE_DIR="$sub/ckpt") ;; esac
    case " ${ENV[*]} " in *" MUONH_S3_PLAN_KEY="*) ENV+=(MUONH_S3_PLAN="$WORK/check_plan.json") ;; esac
    ENV+=(TORCHINDUCTOR_CACHE_DIR="$sub/inductor_cache" TRITON_CACHE_DIR="$sub/triton_cache")
}
sub_cmd() {  # sub_cmd <code> <det|prod>: fills CMD and RUN_ENV (the environment of the ledger's start and the copy)
    RUN_ENV=()
    if [ "$2" = det ]; then
        CMD=("$TORCHRUN" --standalone --nproc_per_node=1 "$PWD/scripts/track3_muonh_s3_check.py" det-run "$PWD/$1")
        RUN_ENV=(CUBLAS_WORKSPACE_CONFIG=$CUBLAS)
    else
        # Nothing after the code's path: with no argument the code runs one trial (num_trials, #37 line 257).
        CMD=("$TORCHRUN" --standalone --nproc_per_node=1 "$PWD/$1")
    fi
}
start_cmd() {  # start_cmd <name> <rid>: fills START
    local sub=$WORK/$1 e
    START=("$PY" scripts/track3_muonh_s3_ledger.py start --sub-run "$1" --ledger-dir "$LEDGER_DIR"
           --job-id "${JOB:-<jobid>}" --sub-dir "$sub" --commit "$COMMIT" --gpu-model "$GPU_NAME"
           --gpu-memory "$GPU_MEM" --gpu-driver "$GPU_DRIVER" --manifest "$MANIFEST" --versions "$VERSIONS"
           --pip-freeze "$WORK/pip_freeze.txt" --host "$(hostname)" --cap-h "$CAP_H"
           --gpu-clock-query "$CLOCK_LOG_QUERY" --gpu-tried "$TRIED" --inductor-cache-dir "$sub/inductor_cache"
           --triton-cache-dir "$sub/triton_cache")
    for e in "${ENV[@]}"; do
        START+=(--env "$e")
    done
}
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: job dir $WORK, data/fineweb10B -> $PROJECT/data/track3/fineweb10B, check_plan.json from" \
         "track3_muonh_s3_ledger.py check-plan"
    for s in "${SUBS[@]}"; do
        read -r name code det <<< "$s"
        sub_env "$name"
        sub_cmd "$code" "$det"
        start_cmd "$name"
        printf 'DRY_RUN: %s ledger: env' "$name"; printf ' %q' ${RUN_ENV[@]+"${RUN_ENV[@]}"} "${START[@]}"; echo
        printf 'DRY_RUN: %s run: cd %q && env' "$name" "$WORK"
        printf ' %q' ${RUN_ENV[@]+"${RUN_ENV[@]}"} "${ENV[@]}" "${CMD[@]}"
        echo " > $WORK/$name/console.txt 2> $WORK/$name/stderr.txt &"
    done
    echo "DRY_RUN: gpu per sub-run: ${GPU_MEM_LOG[*]} > <sub-run>/gpu_memory.csv; ${GPU_CLOCK_LOG[*]} >" \
         "<sub-run>/gpu_clock.csv (until its torchrun ends)"
    echo "DRY_RUN: finish per sub-run: $PY scripts/track3_muonh_s3_ledger.py finish --run-id <run_id> --ledger-dir" \
         "$LEDGER_DIR --torchrun-exit <code>"
    printf 'DRY_RUN: fused:'; printf ' %q' "${FUSED[@]}"; echo
    printf 'DRY_RUN: verify (sec. 7.2):'; printf ' %q' "${VERIFY[@]}"; echo
    echo "DRY_RUN: per ledger: record --check-exit, close, upload (the OPEN_KEYS_S3 fields and the status)"
    echo "DRY_RUN: last, git status --porcelain must still be empty (written to every ledger)"
    echo "DRY_RUN: nothing was run"
    exit 0
fi

# 4. the sub-runs; 5. the time limit
STOPPED=0
PID=
send_term() {  # torchrun's children (the worker), or torchrun itself while it has none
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
    echo "USR1: the time limit is 300 s away; no further sub-run is started"
    send_term
}
trap on_usr1 USR1
RIDS=()
ALL_COMPLETE=1
for s in "${SUBS[@]}"; do
    read -r name code det <<< "$s"
    if [ "$STOPPED" = 1 ]; then
        echo "----- $name: not started (the time limit is near)"
        ALL_COMPLETE=0
        continue
    fi
    SUB=$WORK/$name
    mkdir -p "$SUB"
    sub_env "$name"
    sub_cmd "$code" "$det"
    start_cmd "$name"
    RID=$(led run-id --sub-run "$name" --job-id "$JOB")
    echo "----- $name ($RID): $code, $det"
    if ! env ${RUN_ENV[@]+"${RUN_ENV[@]}"} "${START[@]}"; then
        # the ledgers already made are still checked, closed and sent below
        echo "ERROR: the ledger of $name could not be started; no further sub-run is started" >&2
        ALL_COMPLETE=0
        break
    fi
    RIDS+=("$RID")
    if [ "$STOPPED" = 1 ]; then  # USR1 during the start
        led finish --run-id "$RID" --ledger-dir "$LEDGER_DIR" --not-started \
            || echo "ERROR: finish --not-started of $RID failed; the ledger may still say running" >&2
        ALL_COMPLETE=0
        continue
    fi
    "${GPU_MEM_LOG[@]}" > "$SUB/gpu_memory.csv" &
    MEM_PID=$!
    "${GPU_CLOCK_LOG[@]}" > "$SUB/gpu_clock.csv" &
    CLOCK_PID=$!
    (cd "$WORK" && exec env ${RUN_ENV[@]+"${RUN_ENV[@]}"} "${ENV[@]}" "${CMD[@]}") > "$SUB/console.txt" \
        2> "$SUB/stderr.txt" &
    PID=$!
    # A USR1 while the line above ran found PID empty and sent nothing; the copy is running now, so send it here.
    [ "$STOPPED" = 0 ] || send_term
    code_=0
    wait "$PID" || code_=$?
    if [ "$STOPPED" = 1 ]; then  # the trap ended the first wait; this one returns torchrun's own exit code
        code_=0
        wait "$PID" || code_=$?
    fi
    PID=
    kill "$MEM_PID" "$CLOCK_PID" 2> /dev/null || true
    wait "$MEM_PID" 2> /dev/null || true
    wait "$CLOCK_PID" 2> /dev/null || true
    echo "----- $SUB/console.txt"
    cat "$SUB/console.txt"
    echo "----- $SUB/stderr.txt"
    cat "$SUB/stderr.txt"
    echo "----- $name: torchrun exit $code_ (stopped by the time limit: $STOPPED)"
    FINISH=("$PY" scripts/track3_muonh_s3_ledger.py finish --run-id "$RID" --ledger-dir "$LEDGER_DIR"
            --torchrun-exit "$code_")
    [ "$STOPPED" = 0 ] || FINISH+=(--stopped-cap)
    fcode=0
    RESULT=$("${FINISH[@]}") || fcode=$?
    echo "$RESULT"
    if [ "$fcode" -ne 0 ]; then
        echo "ERROR: finish of $RID failed (exit $fcode); the ledger may still say running" >&2
        ALL_COMPLETE=0
        continue
    fi
    read -r _ _ status <<< "$RESULT"
    [ "$status" = complete ] || ALL_COMPLETE=0
done
# Not the default action: a USR1 that comes after the last torchrun would kill this shell before the ledgers are done.
trap 'echo "USR1 after the sub-runs; ignored"' USR1

# 6. fused (no ledger, decision 113) and the verdict of sec. 7.2
if [ "$STOPPED" = 0 ]; then
    fucode=0
    "${FUSED[@]}" || fucode=$?
    echo "track3_muonh_s3_check.py fused exit $fucode ($WORK/s3_fused.json)"
fi
kcode=0
"${VERIFY[@]}" || kcode=$?
echo "track3_muonh_s3_check.py verify exit $kcode ($WORK/s3_check.json)"

# 7. per ledger: the check's exit, closed.tgz, W&B
for RID in ${RIDS[@]+"${RIDS[@]}"}; do
    led record --run-id "$RID" --ledger-dir "$LEDGER_DIR" --check-exit "$kcode" --check-path "$WORK/s3_check.json" \
        || echo "WARNING: the check's exit could not be written to $RID" >&2
    led close --run-id "$RID" --ledger-dir "$LEDGER_DIR" \
        || echo "WARNING: closed.tgz of $RID was not made; make it by hand before copying anything" >&2
    led upload --run-id "$RID" --ledger-dir "$LEDGER_DIR" \
        || echo "WARNING: W&B upload of $RID failed; see wandb_status in its ledger, upload again later" >&2
done

# 8. the working tree, as at the start
END_STATUS=$(git --no-optional-locks status --porcelain)
CLEAN=yes
if [ -n "$END_STATUS" ]; then
    CLEAN=no
    echo "WARNING: the working tree is not clean at the end of the job:" >&2
    echo "$END_STATUS" >&2
fi
for RID in ${RIDS[@]+"${RIDS[@]}"}; do
    led record --run-id "$RID" --ledger-dir "$LEDGER_DIR" --tree-clean-at-end "$CLEAN" \
        || echo "WARNING: tree_clean_at_end could not be written to $RID" >&2
done
FAILED=0
[ "$ALL_COMPLETE" = 1 ] || FAILED=1
[ "$kcode" -eq 0 ] || FAILED=1
exit $FAILED
