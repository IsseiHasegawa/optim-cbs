#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# exp03 TODO7 (todo/todo7.md), spec 10-6 sec. 5: the GNS probe (scripts/track3_gns_probe.py) of one parent, a TODO8
# first run: the pilot (1x, step 3250, GNS_VAL_REPEAT=2, GNS_FP32=1) or its 8 saved steps (run). The probe only reads
# the parent's saves and ledger. Submit with experiments/exp03_track3_baseline/todo7_submit.sh (pilot, run <parent
# job> or retry <jobid>) from ~/soap-cbs-probe; it passes --job-name=exp03-todo7-B<B>, --time=<CAP_H>:00:00 and
# --export=ALL,TODO7_MODE=<pilot|run>,TODO7_PARENT_JOB=<TODO8 job>,CAP_H=<h>,RETRY_OF=<job id retried or empty>.
# CAP_H must be scripts/track3_gns_ledger.py cap-h of the mode (pilot 1 h; run ceil((8 x 1.3 x T_pilot + 900) / 3600)).
# The work directory is $PROJECT/runs/exp03/exp03-todo7-B<B>_j<jobid>/ (data/fineweb10B -> $PROJECT/data/track3/
# fineweb10B, gns/ for the point JSONs, its own TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR), as TODO8's.
# Before anything is made: a clean tree, third_party SHA256SUMS, track3_gns_ledger.py precheck (the parent complete,
# valid, first run, hparams_match, manifest, the 8 saves and their SHA-256, the training files of spec 10-6 sec. 1, no
# valid TODO7 ledger of the same parent and mode unless RETRY_OF), the time limit = CAP_H.
# After: the ledger's finish and the W&B upload (scripts/upload_track3_gns_wandb.py; a failure does not fail the job).
# The exit code is 0 only if the ledger says complete and the probe ended with 0 (3: a main time above 900 s).
# DRY_RUN=1 TODO7_MODE=<m> TODO7_PARENT_JOB=<job> CAP_H=<h> SLURM_SUBMIT_DIR=$PWD bash <this> runs the checks and prints
# the commands; it makes no ledger, no directory and runs nothing.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_gns_ledger.py ] || { echo "submit from the repository root (~/soap-cbs-probe)" >&2; exit 1; }
[ $# -eq 0 ] || { echo "usage: todo7_probe.sbatch (settings in TODO7_MODE, TODO7_PARENT_JOB, CAP_H, RETRY_OF)" >&2; exit 1; }
MODE=${TODO7_MODE:-}
PARENT_JOB=${TODO7_PARENT_JOB:-}
CAP_H=${CAP_H:-}
RETRY_OF=${RETRY_OF:-}
[ "$MODE" = pilot ] || [ "$MODE" = run ] || { echo "ERROR: TODO7_MODE must be pilot or run, not '$MODE'" >&2; exit 1; }
[[ $PARENT_JOB =~ ^[0-9]+$ ]] || { echo "ERROR: TODO7_PARENT_JOB must be a TODO8 job id, not '$PARENT_JOB'" >&2; exit 1; }
[[ $CAP_H =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: CAP_H must be the time limit in whole hours, not '$CAP_H'" >&2; exit 1; }
[ -z "$RETRY_OF" ] || [[ $RETRY_OF =~ ^[0-9]+$ ]] \
    || { echo "ERROR: RETRY_OF must be the job id of the job retried, not '$RETRY_OF'" >&2; exit 1; }
for v in $(compgen -e); do
    case "$v" in GNS_* | SWEEP_* | PROBE_*) unset "$v" ;; esac
done
unset CUBLAS_WORKSPACE_CONFIG
PY=$PROJECT/envs/soap/bin/python
TORCHRUN=$PROJECT/envs/soap/bin/torchrun
MANIFEST=$PROJECT/data/track3/manifest_103.json
LEDGER_DIR=$PROJECT/ledger/runs
JOB=${SLURM_JOB_ID:-}
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
WANT_H=$("$PY" scripts/track3_gns_ledger.py cap-h --mode "$MODE" --ledger-dir "$LEDGER_DIR")
[ "$CAP_H" = "$WANT_H" ] || { echo "ERROR: CAP_H is $CAP_H, the rule gives $WANT_H for the $MODE" >&2; exit 1; }
# Assigned first, so that a parent that is not there stops the job (set -e).
PARENT_LINE=$("$PY" scripts/track3_gns_ledger.py parent --parent-job "$PARENT_JOB" --ledger-dir "$LEDGER_DIR")
read -r PARENT_RID B K SAVE_DIR SAVE_STEPS <<< "$PARENT_LINE"
if [ "$MODE" = pilot ]; then
    [ "$PARENT_JOB" = 49883652 ] || { echo "ERROR: the pilot's parent is job 49883652 (1x), not $PARENT_JOB" >&2; exit 1; }
    STEPS=3250
else
    STEPS=$SAVE_STEPS
fi
JOB_NAME=exp03-todo7-B$B  # the name todo7_submit.sh gives and looks for in the queue

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job ${JOB:-<jobid>} ($JOB_NAME) on $(hostname), commit $COMMIT, $MODE of $PARENT_RID, steps $STEPS, CAP_H $CAP_H h, retry of ${RETRY_OF:--}"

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
"$PY" scripts/track3_gns_ledger.py precheck --mode "$MODE" --parent-job "$PARENT_JOB" --manifest "$MANIFEST" \
    --retry-of-job "$RETRY_OF" --ledger-dir "$LEDGER_DIR" \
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
RID=$("$PY" scripts/track3_gns_ledger.py run-id --mode "$MODE" --parent-job "$PARENT_JOB" --job-id "${JOB:-<jobid>}" \
    --ledger-dir "$LEDGER_DIR")
if [ -e "$LEDGER_DIR/$RID.json" ]; then
    echo "ERROR: $LEDGER_DIR/$RID.json exists; refusing to run" >&2
    exit 1
fi
WORK=$PROJECT/runs/exp03/${JOB_NAME}_j${JOB:-<jobid>}
[ ! -e "$WORK" ] || { echo "ERROR: $WORK exists; refusing to run" >&2; exit 1; }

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
    # The work directory is made here, before the ledger, so that no ledger says running for a job that failed to
    # set it up.
    mkdir -p "$WORK/data"
    ln -s "$PROJECT/data/track3/fineweb10B" "$WORK/data/fineweb10B"
    "$PY" -m pip freeze > "$WORK/pip_freeze.txt"
    echo "pip freeze sha256 $(sha256sum "$WORK/pip_freeze.txt" | cut -d' ' -f1) ($WORK/pip_freeze.txt)"
fi

# 3. ledger
START=("$PY" scripts/track3_gns_ledger.py start --mode "$MODE" --parent-job "$PARENT_JOB" --manifest "$MANIFEST"
       --retry-of-job "$RETRY_OF" --ledger-dir "$LEDGER_DIR" --job-id "${JOB:-<jobid>}" --commit "$COMMIT"
       --gpu-model "$GPU_NAME" --gpu-memory "$GPU_MEM" --gpu-driver "$GPU_DRIVER" --versions "$VERSIONS"
       --pip-freeze "$WORK/pip_freeze.txt" --work-dir "$WORK" --host "$(hostname)" --cap-h "$CAP_H")
ENV=(GNS_MODE="$MODE" GNS_PARENT_RUN_ID="$PARENT_RID" GNS_CKPT_DIR="$SAVE_DIR" GNS_STEPS="$STEPS" GNS_OUT="$WORK/gns"
     TORCHINDUCTOR_CACHE_DIR="$WORK/inductor_cache" TRITON_CACHE_DIR="$WORK/triton_cache")
if [ "$MODE" = pilot ]; then
    ENV+=(GNS_VAL_REPEAT=2 GNS_FP32=1)
fi
CMD=("$TORCHRUN" --standalone --nproc_per_node=1 "$PWD/scripts/track3_gns_probe.py")
GPU_LOG=(nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 30)
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is ${CUBLAS_WORKSPACE_CONFIG-not set}"
    printf 'DRY_RUN: ledger:'; printf ' %q' "${START[@]}"; echo
    echo "DRY_RUN: work dir: $WORK, data/fineweb10B -> $PROJECT/data/track3/fineweb10B"
    printf 'DRY_RUN: run probe: cd %q && env' "$WORK"; printf ' %q' "${ENV[@]}" "${CMD[@]}"; echo
    echo "DRY_RUN: gpu memory: ${GPU_LOG[*]} > $WORK/gpu_memory.csv (until torchrun ends)"
    echo "DRY_RUN: nothing was run"
    exit 0
fi
"${START[@]}"

# 4. the probe, 5. the time limit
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
(cd "$WORK" && exec env "${ENV[@]}" "${CMD[@]}") &
PID=$!
"${GPU_LOG[@]}" > "$WORK/gpu_memory.csv" &
GPU_PID=$!
code=0
wait "$PID" || code=$?
if [ "$STOPPED" = 1 ]; then  # the trap ended the first wait; this one returns torchrun's own exit code
    code=0
    wait "$PID" || code=$?
fi
kill "$GPU_PID" 2> /dev/null || true
wait "$GPU_PID" 2> /dev/null || true
trap 'echo "USR1 after torchrun ended; ignored"' USR1
echo "torchrun exit $code (stopped by the time limit: $STOPPED)"

# 6. the ledger's end
FINISH=("$PY" scripts/track3_gns_ledger.py finish --run-id "$RID" --ledger-dir "$LEDGER_DIR" --probe-exit "$code")
if [ "$STOPPED" = 1 ]; then
    FINISH+=(--stopped-cap)
fi
fcode=0
RESULT=$("${FINISH[@]}") || fcode=$?
echo "$RESULT"
if [ "$fcode" -ne 0 ]; then
    echo "ERROR: track3_gns_ledger.py finish failed (exit $fcode); the ledger may still say running" >&2
    exit 1
fi
read -r _ _ status <<< "$RESULT"

# 7. W&B
"$PY" scripts/upload_track3_gns_wandb.py "$LEDGER_DIR/$RID.json" \
    || echo "WARNING: W&B upload of $RID failed; see wandb_status in its ledger, upload again later" >&2
if [ "$status" != complete ]; then
    exit 1
fi
exit "$code"
