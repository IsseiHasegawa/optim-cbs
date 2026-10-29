#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# exp03 stream M stage 2 (todo/todo9.md "段階2：推定量の検証"), spec 11-3b sec. 4 and 8: one run of the MuonH copy
# (scripts/track3_sweep37_tuned.py) in the normal mode, as todo9_s0_train.sbatch runs stage 0's, one run per job:
#   TODO9_S2_ROLE=lr     1x, K 3250, setting s2_mu<level>_x<mult>, 8 saves into $PROJECT/checkpoints/<run_id>/ (which
#                        must not exist, and only with more free space under $PROJECT than 8 x 1.5 GB); the base level
#                        0950 with the probe and the training record (MUONH_PROBE=grid, MUONH_TRAIN_CBS=grid), the
#                        others with the NS record (MUONH_NS=grid); TODO9_S2_RERUN_OF=<run_id>: the rerun of a
#                        base-level LR run, its setting and records, no saves (decisions 14-4, 43-9)
#   TODO9_S2_ROLE=sweep  a run of the K rule, TODO9_S2_ROLE=repro a run of A7: B, K and the setting from the plan's
#                        submit list (TODO9_S2_PLAN, its SHA-256 in TODO9_S2_PLAN_SHA256), every MUONH_* off, no saves
# Every run: SWEEP_RECORD=1, MUONH_CBS_DETERMINISM=keep, an eval every 65,536,000 tokens. The settings come from
# scripts/track3_muonh_s2_ledger.py env and its start refuses any other (sec. 4).
# Submit with experiments/exp03_track3_baseline/todo9_s2_submit.sh from ~/soap-cbs-muonh only (checked here by comparing
# git rev-parse --show-toplevel with $HOME/soap-cbs-muonh, pwd -P); it passes --job-name (the ledger's job-name),
# --time=<CAP_H>:00:00 and --export=ALL,TODO9_S2_ROLE,TODO9_S2_LEVEL,TODO9_S2_MULT (lr only),TODO9_S2_BATCH,TODO9_S2_K,
# TODO9_S2_PLAN,TODO9_S2_PLAN_SHA256 (sweep and repro),TODO9_S2_DEFER_WANDB (1 or empty),CAP_H,RETRY_OF,
# TODO9_S2_RERUN_OF. CAP_H must be the ledger's cap-h. SWEEP_*, PROBE_* and MUONH_* variables of the submitting shell
# are dropped and CUBLAS_WORKSPACE_CONFIG is unset.
# The run directory is $PROJECT/runs/exp03/<job name>_j<jobid>/<role>/ (logs/<uuid>.txt, data/fineweb10B ->
# $PROJECT/data/track3/fineweb10B, sweep/, console.txt, stderr.txt, gpu_memory.csv every 30 s, gpu_clock.csv every
# second, s2_check.json, blind_check.json, closed.tgz) with its own TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR.
# Before anything is made: the job name is the ledger's (not checked under DRY_RUN); pkill is there (USR1 needs it);
# nvidia-smi answers the memory query (4 fields) and spec 11-3a's clock query (timestamp,clocks.sm,temperature.gpu,
# power.draw) once each with a number in every field after the timestamp, or the job stops (spec 11-3a revision 1 item
# 3); then the clock query with power.limit and clocks_event_reasons.active (clocks_throttle_reasons.active if the
# first name is not accepted) is tried once: if its fields are a number and a hexadecimal 0x..., gpu_clock.csv records
# them, otherwise the four fields only, and the job goes on either way; gpu_extra_fields in the ledger says which
# (decisions 43-12, 46-7). Not asked under DRY_RUN.
# Order (sec. 8): the ledger's start; the copy, its stdout to <run dir>/console.txt and its stderr to
# <run dir>/stderr.txt with "> console.txt 2> stderr.txt &" (spec 11-3a revision 1 item 1); only when
# TODO9_S2_DEFER_WANDB is empty both are then copied into this log, otherwise one line says where they are (decision
# 46-6: until commit 3 nobody opens them); the ledger's finish; the check of sec. 7 (s2_check.json); blind_check (TODO7's table, no --expect-steps);
# closed.tgz; W&B (the 11-2 uploader with s2_check.json attached), or with TODO9_S2_DEFER_WANDB=1 nothing (the ledger
# says wandb_deferred; track3_muonh_s2_ledger.py upload-deferred sends it after commit 3); last, whether the working
# tree is still clean goes to the ledger. On USR1 (300 s before the time limit) the children of torchrun get SIGTERM,
# or torchrun itself while it has none, and nothing is sent while no copy runs; a run whose ledger was started but
# whose copy was not is closed with finish --not-started. The exit code is 0 only if the run is complete, torchrun
# ended with 0 and the check of sec. 7 passed. A failed W&B upload does not fail the job.
# DRY_RUN=1 TODO9_S2_ROLE=... CAP_H=<h> SLURM_SUBMIT_DIR=$PWD bash experiments/exp03_track3_baseline/todo9_s2_run.sbatch
# runs the checks and prints the commands; it makes no ledger, no directory and runs nothing.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_muonh_s2_ledger.py ] || { echo "submit from the repository root (~/soap-cbs-muonh)" >&2; exit 1; }
[ $# -eq 0 ] || { echo "usage: todo9_s2_run.sbatch (settings in TODO9_S2_*, CAP_H and RETRY_OF)" >&2; exit 1; }
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/soap-cbs-muonh" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    echo "ERROR: the repository is $TOP, not \$HOME/soap-cbs-muonh; stream M jobs run only from there" >&2
    exit 1
fi
ROLE=${TODO9_S2_ROLE:-}
LEVEL=${TODO9_S2_LEVEL:-}
MULT=${TODO9_S2_MULT:-}
BATCH=${TODO9_S2_BATCH:-}
K=${TODO9_S2_K:-}
PLAN=${TODO9_S2_PLAN:-}
PLAN_SHA=${TODO9_S2_PLAN_SHA256:-}
DEFER=${TODO9_S2_DEFER_WANDB:-}
RERUN_OF=${TODO9_S2_RERUN_OF:-}
CAP_H=${CAP_H:-}
RETRY_OF=${RETRY_OF:-}
case "$ROLE" in
    lr)
        [[ $MULT =~ ^[0-9]{4}$ ]] || { echo "ERROR: TODO9_S2_MULT is required for lr, not '$MULT'" >&2; exit 1; }
        [ -z "$PLAN$PLAN_SHA" ] || { echo "ERROR: an lr run takes no TODO9_S2_PLAN" >&2; exit 1; } ;;
    sweep | repro)
        [ -z "$MULT" ] || { echo "ERROR: TODO9_S2_MULT is for lr only; $ROLE takes the plan's" >&2; exit 1; }
        [ -z "$RERUN_OF" ] || { echo "ERROR: only an lr run is a rerun" >&2; exit 1; }
        [ -f "$PLAN" ] && [[ $PLAN_SHA =~ ^[0-9a-f]{64}$ ]] \
            || { echo "ERROR: $ROLE needs TODO9_S2_PLAN (a file) and TODO9_S2_PLAN_SHA256" >&2; exit 1; } ;;
    *) echo "ERROR: TODO9_S2_ROLE must be lr, sweep or repro, not '$ROLE'" >&2; exit 1 ;;
esac
[[ $LEVEL =~ ^[0-9]{4}$ ]] || { echo "ERROR: TODO9_S2_LEVEL must be 0929, 0950 or 0975, not '$LEVEL'" >&2; exit 1; }
[[ $BATCH =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: TODO9_S2_BATCH must be the batch tokens, not '$BATCH'" >&2; exit 1; }
[[ $K =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: TODO9_S2_K must be the steps, not '$K'" >&2; exit 1; }
[ -z "$DEFER" ] || [ "$DEFER" = 1 ] || { echo "ERROR: TODO9_S2_DEFER_WANDB must be 1 or empty" >&2; exit 1; }
[[ $CAP_H =~ ^[1-9][0-9]*$ ]] \
    || { echo "ERROR: CAP_H must be the time limit in whole hours, not '$CAP_H'" >&2; exit 1; }
[ -z "$RETRY_OF" ] || [[ $RETRY_OF =~ ^[0-9]+$ ]] \
    || { echo "ERROR: RETRY_OF must be the job id of the job retried, not '$RETRY_OF'" >&2; exit 1; }
for v in $(compgen -e); do
    case "$v" in SWEEP_* | PROBE_* | MUONH_*) unset "$v" ;; esac
done
unset CUBLAS_WORKSPACE_CONFIG
PY=$PROJECT/envs/soap/bin/python
TORCHRUN=$PROJECT/envs/soap/bin/torchrun
MANIFEST=$PROJECT/data/track3/manifest_103.json
LEDGER_DIR=$PROJECT/ledger/runs
JOB=${SLURM_JOB_ID:-}
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
led() {
    "$PY" scripts/track3_muonh_s2_ledger.py "$@"
}
RUN_ARGS=(--role "$ROLE" --level "$LEVEL" --batch "$BATCH" --K "$K" --ledger-dir "$LEDGER_DIR")
[ -z "$RERUN_OF" ] || RUN_ARGS+=(--rerun-of "$RERUN_OF")
LR_MULT=()
[ -z "$MULT" ] || LR_MULT=(--mult "$MULT")
PLAN_ARGS=()
[ -z "$PLAN" ] || PLAN_ARGS=(--plan "$PLAN")
JOB_NAME=$(led job-name "${RUN_ARGS[@]}" ${LR_MULT[@]+"${LR_MULT[@]}"})
if [ -z "${DRY_RUN:-}" ] && [ "${SLURM_JOB_NAME:-}" != "$JOB_NAME" ]; then
    echo "ERROR: the job name is '${SLURM_JOB_NAME:-}', not $JOB_NAME (submit with todo9_s2_submit.sh); nothing is" \
         "made" >&2
    exit 1
fi
# The run's settings (sec. 4) from the ledger, which checks the same at its start; MULT first (the plan's for sweep and
# repro), then the K=V lines the copy gets.
SETTINGS=$(led env "${RUN_ARGS[@]}" ${LR_MULT[@]+"${LR_MULT[@]}"} ${PLAN_ARGS[@]+"${PLAN_ARGS[@]}"})
ENV=()
while IFS= read -r line; do
    ENV+=("$line")
done <<< "$SETTINGS"
[[ ${ENV[0]} =~ ^MULT=([0-9]{4})$ ]] || { echo "ERROR: track3_muonh_s2_ledger.py env gave '${ENV[0]}'" >&2; exit 1; }
MULT=${BASH_REMATCH[1]}
ENV=("${ENV[@]:1}")
RUN_ARGS+=(--mult "$MULT")  # from here on every call names the multiplier (sweep and repro: the plan's)
SAVE_STEPS=
for e in "${ENV[@]}"; do
    case "$e" in SWEEP_SAVE_STEPS=*) SAVE_STEPS=${e#SWEEP_SAVE_STEPS=} ;; esac
done
WANT_H=$(led cap-h --role "$ROLE" --level "$LEVEL" --batch "$BATCH" --K "$K" ${RERUN_OF:+--rerun-of "$RERUN_OF"})
[ "$CAP_H" = "$WANT_H" ] || { echo "ERROR: CAP_H is $CAP_H, spec 11-3b sec. 8 gives $WANT_H" >&2; exit 1; }
SAVE_BYTES=1500000000  # decision 16-6: 1.5 GB per save

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job ${JOB:-<jobid>} ($JOB_NAME) on $(hostname), commit $COMMIT, $ROLE level $LEVEL x$MULT B $BATCH K $K," \
     "CAP_H $CAP_H h, retry of ${RETRY_OF:--}${RERUN_OF:+, rerun of $RERUN_OF}${PLAN:+, plan $PLAN}," \
     "W&B ${DEFER:+deferred until commit 3}${DEFER:-at the end}"
echo "saves: ${SAVE_STEPS:-none}"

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
led precheck "${RUN_ARGS[@]}" ${PLAN_ARGS[@]+"${PLAN_ARGS[@]}"} --retry-of "$RETRY_OF" \
    || { echo "ERROR: the check before the run failed; refusing to run" >&2; exit 1; }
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
# Spec 11-3a revision 1 item 3: the four fields of each query must be read, or nothing is made.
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
    # Decisions 43-12, 46-7: the power limit and why the clocks were lowered, when this node gives them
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
RID=$(led run-id "${RUN_ARGS[@]}" --job-id "${JOB:-<jobid>}")
if [ -e "$LEDGER_DIR/$RID.json" ]; then
    echo "ERROR: $LEDGER_DIR/$RID.json exists; refusing to run" >&2
    exit 1
fi
WORK=$PROJECT/runs/exp03/${JOB_NAME}_j${JOB:-<jobid>}
[ ! -e "$WORK" ] || { echo "ERROR: $WORK exists; refusing to run" >&2; exit 1; }
RUN=$WORK/$ROLE
SAVE_DIR=
if [ -n "$SAVE_STEPS" ]; then
    # A retry gets its own run_id, so the saves of the run it retries are kept where they are.
    SAVE_DIR=$PROJECT/checkpoints/$RID
    [ ! -e "$SAVE_DIR" ] || { echo "ERROR: $SAVE_DIR exists; refusing to run" >&2; exit 1; }
    N_SAVES=$(echo "$SAVE_STEPS" | tr ',' '\n' | wc -l | tr -d ' ')
    NEED=$((N_SAVES * SAVE_BYTES))
    AVAIL_KB=$(df -Pk "$PROJECT" | awk 'NR == 2 { print $4 }')
    [[ $AVAIL_KB =~ ^[0-9]+$ ]] || { echo "ERROR: df -Pk $PROJECT gave no free space ('$AVAIL_KB')" >&2; exit 1; }
    if [ $((AVAIL_KB * 1024)) -le "$NEED" ]; then
        echo "ERROR: $((AVAIL_KB * 1024)) bytes free under $PROJECT (df), the $N_SAVES saves need more than $NEED" >&2
        exit 1
    fi
    echo "free under $PROJECT: $((AVAIL_KB * 1024)) bytes (df) > $NEED bytes for $N_SAVES saves"
fi

# 2. what the run ran on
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
    # The run directory is made here, before the ledger, so that no ledger says running for a job that failed to set
    # it up; the ledger reads the reserved shards' headers through its data link.
    mkdir -p "$RUN/data"
    ln -s "$PROJECT/data/track3/fineweb10B" "$RUN/data/fineweb10B"
    "$PY" -m pip freeze > "$WORK/pip_freeze.txt"
    echo "pip freeze sha256 $(sha256sum "$WORK/pip_freeze.txt" | cut -d' ' -f1) ($WORK/pip_freeze.txt)"
fi

# 3. the settings (sec. 4, from the ledger's env) with the paths, and the ledger
[ -z "$SAVE_DIR" ] || ENV+=(SWEEP_SAVE_DIR="$SAVE_DIR")
ENV+=(TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache" TRITON_CACHE_DIR="$RUN/triton_cache")
TRIED=$(IFS=,; echo "${GPU_TRIED[*]+${GPU_TRIED[*]}}")
START=("$PY" scripts/track3_muonh_s2_ledger.py start "${RUN_ARGS[@]}" ${PLAN_ARGS[@]+"${PLAN_ARGS[@]}"}
       --plan-sha256 "$PLAN_SHA" --job-id "${JOB:-<jobid>}" --work-dir "$RUN" --commit "$COMMIT"
       --gpu-model "$GPU_NAME" --gpu-memory "$GPU_MEM" --gpu-driver "$GPU_DRIVER" --manifest "$MANIFEST"
       --versions "$VERSIONS" --pip-freeze "$WORK/pip_freeze.txt" --host "$(hostname)" --cap-h "$CAP_H"
       --retry-of "$RETRY_OF" --defer-wandb "$DEFER" --gpu-clock-query "$CLOCK_LOG_QUERY" --gpu-tried "$TRIED"
       --project "$PROJECT" --inductor-cache-dir "$RUN/inductor_cache" --triton-cache-dir "$RUN/triton_cache")
for e in "${ENV[@]}"; do
    START+=(--env "$e")
done
# Nothing after the code's path: with no argument the code runs one trial (num_trials, #37 line 257).
CMD=("$TORCHRUN" --standalone --nproc_per_node=1 "$PWD/scripts/track3_sweep37_tuned.py")
GPU_MEM_LOG=(nvidia-smi --query-gpu=$MEM_QUERY --format=csv,noheader,nounits -l 30)
GPU_CLOCK_LOG=(nvidia-smi --query-gpu=$CLOCK_LOG_QUERY --format=csv,noheader,nounits -l 1)
CHECK_CMD=("$PY" scripts/track3_muonh_s2_check.py "$RUN/sweep" --ledger "$LEDGER_DIR/$RID.json")
BLIND=("$PY" scripts/track3_muonh_blind_check.py "$RUN/sweep" --out "$RUN/blind_check.json")
CLOSE=("$PY" scripts/track3_muonh_s2_ledger.py close --run-id "$RID" --ledger-dir "$LEDGER_DIR")
UPLOAD=("$PY" scripts/upload_track3_muonh_wandb.py "$LEDGER_DIR/$RID.json" --attach "$RUN/s2_check.json")
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is ${CUBLAS_WORKSPACE_CONFIG-not set}"
    printf 'DRY_RUN: ledger:'; printf ' %q' "${START[@]}"; echo
    echo "DRY_RUN: work dir: $RUN, data/fineweb10B -> $PROJECT/data/track3/fineweb10B"
    printf 'DRY_RUN: run %s: cd %q && env' "$ROLE" "$RUN"; printf ' %q' "${ENV[@]}" "${CMD[@]}"
    echo " > $RUN/console.txt 2> $RUN/stderr.txt &"
    echo "DRY_RUN: gpu: ${GPU_MEM_LOG[*]} > $RUN/gpu_memory.csv; ${GPU_CLOCK_LOG[*]} > $RUN/gpu_clock.csv" \
         "(until torchrun ends)"
    if [ -n "$DEFER" ]; then
        echo "DRY_RUN: console: not copied into this log (TODO9_S2_DEFER_WANDB=1: opened after commit 3 only)"
    else
        echo "DRY_RUN: console: $RUN/console.txt, then $RUN/stderr.txt, copied into this log after torchrun"
    fi
    echo "DRY_RUN: finish: $PY scripts/track3_muonh_s2_ledger.py finish --run-id $RID --ledger-dir $LEDGER_DIR" \
         "--torchrun-exit <code>"
    printf 'DRY_RUN: check (sec. 7):'; printf ' %q' "${CHECK_CMD[@]}"; echo " > $RUN/s2_check.json"
    printf 'DRY_RUN: blind_check:'; printf ' %q' "${BLIND[@]}"; echo
    printf 'DRY_RUN: close:'; printf ' %q' "${CLOSE[@]}"; echo
    if [ -n "$DEFER" ]; then
        echo "DRY_RUN: W&B: deferred (wandb_deferred true in the ledger; upload-deferred after commit 3)"
    else
        printf 'DRY_RUN: W&B:'; printf ' %q' "${UPLOAD[@]}"; echo
    fi
    echo "DRY_RUN: last, git status --porcelain must still be empty (written to the ledger)"
    echo "DRY_RUN: nothing was run"
    exit 0
fi

# 4. the run; 5. the time limit
STOPPED=0
PID=
send_term() {  # spec 11-3a revision 1 item 2: torchrun's children (the worker), or torchrun itself while it has none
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
not_started() {  # the ledger was started, the copy was not
    echo "ERROR: the time limit is near; the copy is not started, its ledger is closed as stopped" >&2
    led finish --run-id "$RID" --ledger-dir "$LEDGER_DIR" --not-started \
        || echo "ERROR: track3_muonh_s2_ledger.py finish --not-started failed; the ledger may still say running" >&2
    exit 1
}
"${START[@]}"
[ "$STOPPED" = 0 ] || not_started  # USR1 during the start
"${GPU_MEM_LOG[@]}" > "$RUN/gpu_memory.csv" &
MEM_PID=$!
"${GPU_CLOCK_LOG[@]}" > "$RUN/gpu_clock.csv" &
CLOCK_PID=$!
if [ "$STOPPED" = 1 ]; then  # USR1 while the samplers were started
    kill "$MEM_PID" "$CLOCK_PID" 2> /dev/null || true
    wait "$MEM_PID" 2> /dev/null || true
    wait "$CLOCK_PID" 2> /dev/null || true
    not_started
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
# Not the default action: a USR1 that comes after torchrun ended would kill this shell before the ledger is written.
trap 'echo "USR1 after torchrun ended; ignored"' USR1
if [ -n "$DEFER" ]; then
    # Decision 46-6: the console holds the val losses, which nobody reads before commit 3
    echo "----- the console is in $RUN/console.txt and $RUN/stderr.txt (not opened until commit 3)"
else
    echo "----- $RUN/console.txt"
    cat "$RUN/console.txt"
    echo "----- $RUN/stderr.txt"
    cat "$RUN/stderr.txt"
fi
echo "----- torchrun exit $code (stopped by the time limit: $STOPPED)"

# 6. the ledger's end
FINISH=("$PY" scripts/track3_muonh_s2_ledger.py finish --run-id "$RID" --ledger-dir "$LEDGER_DIR"
        --torchrun-exit "$code")
if [ "$STOPPED" = 1 ]; then
    FINISH+=(--stopped-cap)
fi
fcode=0
RESULT=$("${FINISH[@]}") || fcode=$?
echo "$RESULT"
if [ "$fcode" -ne 0 ]; then
    echo "ERROR: track3_muonh_s2_ledger.py finish failed (exit $fcode); the ledger may still say running" >&2
    exit 1
fi
read -r _ _ status <<< "$RESULT"

# 7. the check of sec. 7, blind_check and closed.tgz; their results go to the ledger's own fields, never its status
kcode=0
"${CHECK_CMD[@]}" > "$RUN/s2_check.json" || kcode=$?
echo "track3_muonh_s2_check.py exit $kcode ($RUN/s2_check.json)"
bcode=0
"${BLIND[@]}" || bcode=$?
echo "track3_muonh_blind_check.py exit $bcode ($RUN/blind_check.json; recorded, not a condition)"
led record --run-id "$RID" --ledger-dir "$LEDGER_DIR" --check-exit "$kcode" --check-path "$RUN/s2_check.json" \
    --blind-exit "$bcode" --blind-path "$RUN/blind_check.json" \
    || echo "WARNING: the results could not be written to the ledger" >&2
"${CLOSE[@]}" || echo "WARNING: closed.tgz was not made; make it by hand before copying anything" >&2

# 8. W&B, or its deferral until commit 3 (wandb_deferred is in the ledger since its start)
if [ -n "$DEFER" ]; then
    echo "W&B: deferred until commit 3 (track3_muonh_s2_ledger.py upload-deferred sends it)"
else
    "${UPLOAD[@]}" || echo "WARNING: W&B upload of $RID failed; see wandb_status in its ledger, upload again later" >&2
fi

# 9. the working tree, as at the start
END_STATUS=$(git --no-optional-locks status --porcelain)
CLEAN=yes
if [ -n "$END_STATUS" ]; then
    CLEAN=no
    echo "WARNING: the working tree is not clean at the end of the job:" >&2
    echo "$END_STATUS" >&2
    led add-note --run-id "$RID" --ledger-dir "$LEDGER_DIR" \
        --text "the working tree was not clean at the end of the job: $(echo "$END_STATUS" | tr '\n' ' ')" \
        || echo "WARNING: the note could not be written to the ledger" >&2
fi
led record --run-id "$RID" --ledger-dir "$LEDGER_DIR" --tree-clean-at-end "$CLEAN" \
    || echo "WARNING: tree_clean_at_end could not be written to the ledger" >&2
FAILED=0
[ "$status" = complete ] || FAILED=1
[ "$code" -eq 0 ] || FAILED=1
[ "$kcode" -eq 0 ] || FAILED=1
exit $FAILED
