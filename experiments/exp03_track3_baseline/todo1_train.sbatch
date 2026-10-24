#!/bin/bash
#SBATCH --job-name=exp03-todo1-train
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# exp03 TODO1 (todo/todo1.md), spec 10-1 sec. 5: one Track 3 public record, its code unchanged.
#   todo1_train.sbatch muonw12          #12 MuonW: one process, num_trials = 3 (trials t1-t3), the code sets no seed
#   todo1_train.sbatch klsoaph19 <seed> #19 KL-SOAP-H: seed 7, 8 or 9 through KL_SOAP_SEED
# Submit with experiments/exp03_track3_baseline/todo1_submit.sh, which passes --time=<CAP_H>:00:00 and
# --export=ALL,CAP_H=<h>,RETRY_OF=<run_id or empty>; the job stops if squeue's time limit is not CAP_H hours.
# The only inputs given to the Track 3 code are the num_trials argument of #12 (3) and KL_SOAP_SEED of #19 (spec
# 10-1 sec. 2). The code runs from the repository file itself, in $PROJECT/runs/exp03/<job name>_j<jobid>/, where it
# writes logs/<uuid>.txt and reads data/fineweb10B (a symlink to $PROJECT/data/track3/fineweb10B).
# --signal=B:USR1@300: Slurm signals this shell 300 s before the time limit; torchrun runs in the background so that
# the trap can stop it and the ledger records stopped_cap (a trial that had finished stays complete).
# --no-requeue: a requeued job keeps its id, and its ledger files would already exist.
# A failed W&B upload does not fail the job (wandb_status=failed in the ledger; upload again with
# scripts/upload_track3_wandb.py). The exit code is 0 only if every run of the job is complete.
# DRY_RUN=1 CAP_H=<h> SLURM_SUBMIT_DIR=$PWD bash experiments/exp03_track3_baseline/todo1_train.sbatch <record> [<seed>]
# runs the checks and prints the commands; it makes no ledger, no directory and runs nothing.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_ledger.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
usage() {
    echo "usage: todo1_train.sbatch muonw12 | todo1_train.sbatch klsoaph19 <7|8|9>" >&2
    exit 1
}
RECORD=${1:-}
SEED=${2:-}
case "$RECORD" in
    muonw12) [ $# -eq 1 ] || usage; CODE=track3_12_muonw.py; NAMES="t1 t2 t3" ;;
    klsoaph19)
        [ $# -eq 2 ] || usage
        case "$SEED" in 7 | 8 | 9) ;; *) echo "ERROR: klsoaph19 seed must be 7, 8 or 9, not '$SEED'" >&2; exit 1 ;; esac
        CODE=track3_19_klsoap_h.py; NAMES="s$SEED" ;;
    *) usage ;;
esac
CAP_H=${CAP_H:-}
RETRY_OF=${RETRY_OF:-}
[[ $CAP_H =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: CAP_H must be the time limit in whole hours, not '$CAP_H'" >&2; exit 1; }
PY=$PROJECT/envs/soap/bin/python
TORCHRUN=$PROJECT/envs/soap/bin/torchrun
MANIFEST=$PROJECT/data/track3/manifest.json
LEDGER_DIR=$PROJECT/ledger/runs
JOB=${SLURM_JOB_ID:-}
JOB_NAME=${SLURM_JOB_NAME:-exp03-todo1-$RECORD}
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job ${JOB:-<jobid>} ($JOB_NAME) on $(hostname), commit $COMMIT, record $RECORD ${SEED:+seed $SEED}"

# 1. checks before anything is made (spec 10-1 sec. 5 step 1)
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
sha256sum -c third_party/modded_nanogpt/SHA256SUMS || { echo "ERROR: third_party/modded_nanogpt differs from SHA256SUMS" >&2; exit 1; }
[ -f "$MANIFEST" ] || { echo "ERROR: $MANIFEST is missing (run todo1_submit.sh data first)" >&2; exit 1; }
[ -x "$TORCHRUN" ] || { echo "ERROR: $TORCHRUN is missing" >&2; exit 1; }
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
RUN_IDS=()
for n in $NAMES; do
    RUN_IDS+=("exp03-baseline-todo1_${RECORD}_${n}_j${JOB:-<jobid>}")
done
for rid in "${RUN_IDS[@]}"; do
    if [ -e "$LEDGER_DIR/$rid.json" ]; then
        echo "ERROR: $LEDGER_DIR/$rid.json exists; refusing to run" >&2
        exit 1
    fi
done
WORK=$PROJECT/runs/exp03/${JOB_NAME}_j${JOB:-<jobid>}
[ ! -e "$WORK" ] || { echo "ERROR: $WORK exists; refusing to run" >&2; exit 1; }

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
    # The working directory is made here, before the ledger, so that no ledger says running for a job that failed
    # to set it up.
    mkdir -p "$WORK/data"
    ln -s "$PROJECT/data/track3/fineweb10B" "$WORK/data/fineweb10B"
    "$PY" -m pip freeze > "$WORK/pip_freeze.txt"
    echo "pip freeze sha256 $(sha256sum "$WORK/pip_freeze.txt" | cut -d' ' -f1) ($WORK/pip_freeze.txt)"
fi

# 3. ledger (4. the working directory was made above)
LEDGER=(--record "$RECORD" --ledger-dir "$LEDGER_DIR" --job-id "${JOB:-<jobid>}" --work-dir "$WORK")
if [ "$RECORD" = klsoaph19 ]; then
    LEDGER+=(--seed "$SEED")
fi
START=("$PY" scripts/track3_ledger.py start "${LEDGER[@]}" --commit "$COMMIT" --gpu-model "$GPU_NAME"
       --gpu-memory "$GPU_MEM" --gpu-driver "$GPU_DRIVER" --manifest "$MANIFEST" --versions "$VERSIONS"
       --pip-freeze "$WORK/pip_freeze.txt" --host "$(hostname)" --cap-h "$CAP_H" --retry-of "$RETRY_OF")
CMD=("$TORCHRUN" --standalone --nproc_per_node=1 "$PWD/third_party/modded_nanogpt/$CODE")
if [ "$RECORD" = muonw12 ]; then
    CMD+=(3)  # num_trials (#12 line 257)
else
    CMD=(env "KL_SOAP_SEED=$SEED" "${CMD[@]}")  # #19 lines 338-341
fi
if [ -n "${DRY_RUN:-}" ]; then
    printf 'DRY_RUN: ledger:'; printf ' %q' "${START[@]}"; echo
    echo "DRY_RUN: work dir: $WORK, data/fineweb10B -> $PROJECT/data/track3/fineweb10B"
    printf 'DRY_RUN: torchrun: cd %q &&' "$WORK"; printf ' %q' "${CMD[@]}"; echo
    echo "DRY_RUN: nothing was run"
    exit 0
fi
"${START[@]}"

# 5. training, 6. the time limit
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
(cd "$WORK" && exec "${CMD[@]}") &
PID=$!
code=0
wait "$PID" || code=$?
if [ "$STOPPED" = 1 ]; then  # the trap ended the first wait; this one returns torchrun's own exit code
    code=0
    wait "$PID" || code=$?
fi
# Not the default action: a USR1 that comes after torchrun ended would kill this shell before the ledger is written.
trap 'echo "USR1 after torchrun ended; ignored"' USR1
echo "torchrun exit $code (stopped by the time limit: $STOPPED)"

# 7. the ledger's end
FINISH=("$PY" scripts/track3_ledger.py finish "${LEDGER[@]}" --torchrun-exit "$code")
if [ "$STOPPED" = 1 ]; then
    FINISH+=(--stopped-cap)
fi
fcode=0
RESULT=$("${FINISH[@]}") || fcode=$?
echo "$RESULT"
if [ "$fcode" -ne 0 ]; then
    echo "ERROR: track3_ledger.py finish failed (exit $fcode); the ledgers may still say running" >&2
    exit 1
fi

# 8. W&B
for rid in "${RUN_IDS[@]}"; do
    "$PY" scripts/upload_track3_wandb.py "$LEDGER_DIR/$rid.json" \
        || echo "WARNING: W&B upload of $rid failed; see wandb_status in its ledger, upload again later" >&2
done
FAILED=0
while read -r word rid status; do
    [ "$word" = run ] || continue
    [ "$status" = complete ] || FAILED=1
done <<< "$RESULT"
[ "$code" -eq 0 ] || FAILED=1
exit $FAILED
