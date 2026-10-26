#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# exp03 TODO3 (todo/todo3.md), spec 10-3 sec. 4: one run of the new code (scripts/track3_sweep36.py) at batch B and K
# steps, records on, no saves, run to its end in the normal mode as todo2_full.sbatch runs B_full: torchrun --standalone
# --nproc_per_node=1 <code>, nothing after it. CUBLAS_WORKSPACE_CONFIG is not set (it is unset if the submitting shell
# had it), and SWEEP_* and PROBE_* variables of that shell are dropped.
# Submit with experiments/exp03_track3_baseline/todo3_submit.sh (round1, next or retry <jobid>); it passes
# --job-name=exp03-todo3-B<B>, --time=<CAP_H>:00:00 and --export=ALL,TODO3_B=<B>,TODO3_K=<K>,CAP_H=<h>,RETRY_OF=<job id
# retried or empty>. CAP_H must be scripts/track3_sweep_ledger.py cap-h of B and K (spec 10-3 sec. 7).
# The run directory is $PROJECT/runs/exp03/exp03-todo3-B<B>_j<jobid>/sweep_prod/ (logs/<uuid>.txt, data/fineweb10B ->
# $PROJECT/data/track3/fineweb10B, sweep/), with its own TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR inside it.
# GPU memory: nvidia-smi every 30 s into <run dir>/gpu_memory.csv while torchrun runs, as todo2_full.sbatch.
# Before anything is made (track3_sweep_ledger.py precheck): the two codes have the SHA-256 of the first valid TODO3
# ledger (the first run only records it), and no valid ledger of the same B and K exists unless RETRY_OF is that B and
# K's latest run, which did not end.
# After the ledger: scripts/track3_sweep_check.py <run dir>/sweep writes $WORK/sweep_check.json. The exit code is 0
# only if the run is complete and the check passes. A failed W&B upload does not fail the job.
# DRY_RUN=1 TODO3_B=<B> TODO3_K=<K> CAP_H=<h> SLURM_SUBMIT_DIR=$PWD bash experiments/exp03_track3_baseline/todo3_run.sbatch
# runs the checks and prints the commands; it makes no ledger, no directory and runs nothing.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_sweep_ledger.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
[ $# -eq 0 ] || { echo "usage: todo3_run.sbatch (settings in TODO3_B, TODO3_K, CAP_H, RETRY_OF)" >&2; exit 1; }
B=${TODO3_B:-}
K=${TODO3_K:-}
CAP_H=${CAP_H:-}
RETRY_OF=${RETRY_OF:-}
[[ $B =~ ^[1-9][0-9]*$ ]] && [ $((B % 65536)) -eq 0 ] \
    || { echo "ERROR: TODO3_B must be the batch tokens, a positive multiple of 65536, not '$B'" >&2; exit 1; }
[[ $K =~ ^[1-9][0-9]*$ ]] && [ "$K" -ge 25 ] \
    || { echo "ERROR: TODO3_K must be the number of steps, at least 25, not '$K'" >&2; exit 1; }
[[ $CAP_H =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: CAP_H must be the time limit in whole hours, not '$CAP_H'" >&2; exit 1; }
[ -z "$RETRY_OF" ] || [[ $RETRY_OF =~ ^[0-9]+$ ]] \
    || { echo "ERROR: RETRY_OF must be the job id of the job retried, not '$RETRY_OF'" >&2; exit 1; }
for v in $(compgen -e); do
    case "$v" in SWEEP_* | PROBE_*) unset "$v" ;; esac
done
unset CUBLAS_WORKSPACE_CONFIG
PY=$PROJECT/envs/soap/bin/python
TORCHRUN=$PROJECT/envs/soap/bin/torchrun
MANIFEST=$PROJECT/data/track3/manifest_103.json
LEDGER_DIR=$PROJECT/ledger/runs
JOB=${SLURM_JOB_ID:-}
JOB_NAME=exp03-todo3-B$B  # the name todo3_submit.sh gives and looks for in the queue
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
CHECK=sweep
MODE=prod
WANT_H=$("$PY" scripts/track3_sweep_ledger.py cap-h --batch-tokens "$B" --train-steps "$K")
[ "$CAP_H" = "$WANT_H" ] || { echo "ERROR: CAP_H is $CAP_H, the rule gives $WANT_H for B $B K $K" >&2; exit 1; }

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job ${JOB:-<jobid>} ($JOB_NAME) on $(hostname), commit $COMMIT, B $B K $K, CAP_H $CAP_H h, retry of ${RETRY_OF:--}"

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
"$PY" scripts/track3_sweep_ledger.py precheck --batch-tokens "$B" --train-steps "$K" --retry-of-job "$RETRY_OF" \
    --ledger-dir "$LEDGER_DIR" || { echo "ERROR: the check before the run failed; refusing to run" >&2; exit 1; }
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
RID="exp03-step4-todo3_muon36_B${B}_K${K}_j${JOB:-<jobid>}"  # as track3_sweep_ledger.py run_id3
if [ -e "$LEDGER_DIR/$RID.json" ]; then
    echo "ERROR: $LEDGER_DIR/$RID.json exists; refusing to run" >&2
    exit 1
fi
WORK=$PROJECT/runs/exp03/${JOB_NAME}_j${JOB:-<jobid>}
[ ! -e "$WORK" ] || { echo "ERROR: $WORK exists; refusing to run" >&2; exit 1; }
RUN=$WORK/${CHECK}_$MODE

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
    # it up.
    mkdir -p "$RUN/data"
    ln -s "$PROJECT/data/track3/fineweb10B" "$RUN/data/fineweb10B"
    "$PY" -m pip freeze > "$WORK/pip_freeze.txt"
    echo "pip freeze sha256 $(sha256sum "$WORK/pip_freeze.txt" | cut -d' ' -f1) ($WORK/pip_freeze.txt)"
fi

# 3. ledger
LEDGER=(--todo todo3 --check "$CHECK" --mode "$MODE" --batch-tokens "$B" --train-steps "$K" --ledger-dir "$LEDGER_DIR"
        --job-id "${JOB:-<jobid>}")
START=("$PY" scripts/track3_sweep_ledger.py start "${LEDGER[@]}" --eval-tokens 65536000 --record-tokens 13107200
       --record-enabled 1 --work-dir "$RUN" --commit "$COMMIT" --gpu-model "$GPU_NAME" --gpu-memory "$GPU_MEM"
       --gpu-driver "$GPU_DRIVER" --manifest "$MANIFEST" --versions "$VERSIONS" --pip-freeze "$WORK/pip_freeze.txt"
       --host "$(hostname)" --cap-h "$CAP_H" --retry-of-job "$RETRY_OF" --inductor-cache-dir "$RUN/inductor_cache"
       --triton-cache-dir "$RUN/triton_cache")
ENV=(SWEEP_BATCH_TOKENS=$B SWEEP_TRAIN_STEPS=$K SWEEP_RECORD=1
     TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache" TRITON_CACHE_DIR="$RUN/triton_cache")
# Nothing after the code's path: with no argument the code runs one trial (num_trials, line 257 of #36).
CMD=("$TORCHRUN" --standalone --nproc_per_node=1 "$PWD/scripts/track3_sweep36.py")
GPU_LOG=(nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 30)
CHECK_CMD=("$PY" scripts/track3_sweep_check.py "$RUN/sweep")
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is ${CUBLAS_WORKSPACE_CONFIG-not set}"
    printf 'DRY_RUN: ledger:'; printf ' %q' "${START[@]}"; echo
    echo "DRY_RUN: work dir: $RUN, data/fineweb10B -> $PROJECT/data/track3/fineweb10B"
    printf 'DRY_RUN: run %s: cd %q && env' "$CHECK" "$RUN"; printf ' %q' "${ENV[@]}" "${CMD[@]}"; echo
    echo "DRY_RUN: gpu memory: ${GPU_LOG[*]} > $RUN/gpu_memory.csv (until torchrun ends)"  # no argument has a space
    echo "DRY_RUN: check: ${CHECK_CMD[*]} > $WORK/sweep_check.json"
    echo "DRY_RUN: nothing was run"
    exit 0
fi
"${START[@]}"

# 4. training, 5. the time limit
STOPPED=0
PID=
on_usr1() {
    STOPPED=1
    echo "USR1: the time limit is 300 s away; sending SIGTERM to the children of torchrun"
    if [ -n "$PID" ]; then
        pkill -TERM -P "$PID" || true
    fi
}
trap on_usr1 USR1
(cd "$RUN" && exec env "${ENV[@]}" "${CMD[@]}") &
PID=$!
"${GPU_LOG[@]}" > "$RUN/gpu_memory.csv" &
GPU_PID=$!
code=0
wait "$PID" || code=$?
if [ "$STOPPED" = 1 ]; then  # the trap ended the first wait; this one returns torchrun's own exit code
    code=0
    wait "$PID" || code=$?
fi
# Stopped after torchrun in every case, the time limit included; a sampler that already died is not an error.
kill "$GPU_PID" 2> /dev/null || true
wait "$GPU_PID" 2> /dev/null || true
# Not the default action: a USR1 that comes after torchrun ended would kill this shell before the ledger is written.
trap 'echo "USR1 after torchrun ended; ignored"' USR1
echo "torchrun exit $code (stopped by the time limit: $STOPPED)"

# 6. the ledger's end
FINISH=("$PY" scripts/track3_sweep_ledger.py finish "${LEDGER[@]}" --torchrun-exit "$code")
if [ "$STOPPED" = 1 ]; then
    FINISH+=(--stopped-cap)
fi
fcode=0
RESULT=$("${FINISH[@]}") || fcode=$?
echo "$RESULT"
if [ "$fcode" -ne 0 ]; then
    echo "ERROR: track3_sweep_ledger.py finish failed (exit $fcode); the ledger may still say running" >&2
    exit 1
fi
read -r _ _ status <<< "$RESULT"

# 7. the check of the records (spec 10-2 sec. 9.4)
kcode=0
"${CHECK_CMD[@]}" > "$WORK/sweep_check.json" || kcode=$?
echo "track3_sweep_check.py exit $kcode ($WORK/sweep_check.json)"

# 8. W&B
"$PY" scripts/upload_track3_sweep_wandb.py "$LEDGER_DIR/$RID.json" \
    || echo "WARNING: W&B upload of $RID failed; see wandb_status in its ledger, upload again later" >&2
FAILED=0
[ "$status" = complete ] || FAILED=1
[ "$code" -eq 0 ] || FAILED=1
[ "$kcode" -eq 0 ] || FAILED=1
exit $FAILED
