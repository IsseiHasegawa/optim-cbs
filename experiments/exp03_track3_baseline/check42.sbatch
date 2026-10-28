#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# exp03 TODO11 (todo/todo11.md), spec 13-3 sec. 6: the 4.2 check (scripts/track3_cbs_check42.py) of its two points, the
# saves of TODO8's first runs at 1x j = 7 and 4x j = 1. It only reads the parents' saves and ledgers. Submit with
# experiments/exp03_track3_baseline/check42_submit.sh (run or retry <jobid>) from ~/soap-cbs-probe; it passes
# --job-name=exp03-check42, --time=01:00:00 and --export=ALL,CAP_H=1,RETRY_OF=<job id retried or empty>.
# The work directory is $PROJECT/runs/exp03/exp03-check42_j<jobid>/ (data/fineweb10B -> $PROJECT/data/track3/
# fineweb10B, check42/ for the point JSONs, analysis/ for the analysis, its own TORCHINDUCTOR_CACHE_DIR and
# TRITON_CACHE_DIR), as TODO7's. The job writes nothing into the repository's working tree.
# Before anything is made: a clean tree, third_party SHA256SUMS, track3_check42_ledger.py precheck (both parents
# complete, valid, first runs, hparams_match, manifest, the two saves and their SHA-256, the files of spec 13-3 sec. 1,
# no valid check42 ledger unless RETRY_OF), the time limit = CAP_H.
# After: the ledger's finish; if complete, the analysis into the work directory; the W&B upload
# (scripts/upload_track3_check42_wandb.py; a failure does not fail the job); last, the working tree must still be
# clean (if not, it is printed and noted in the ledger's status_note; the job's result is not changed).
# The exit code is 0 only if the ledger says complete and the measurement ended with 0.
# DRY_RUN=1 CAP_H=1 SLURM_SUBMIT_DIR=$PWD bash <this> runs the checks and prints the commands; it makes no ledger, no
# directory and runs nothing.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_check42_ledger.py ] || { echo "submit from the repository root (~/soap-cbs-probe)" >&2; exit 1; }
[ $# -eq 0 ] || { echo "usage: check42.sbatch (settings in CAP_H, RETRY_OF)" >&2; exit 1; }
CAP_H=${CAP_H:-}
RETRY_OF=${RETRY_OF:-}
[[ $CAP_H =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: CAP_H must be the time limit in whole hours, not '$CAP_H'" >&2; exit 1; }
[ -z "$RETRY_OF" ] || [[ $RETRY_OF =~ ^[0-9]+$ ]] \
    || { echo "ERROR: RETRY_OF must be the job id of the job retried, not '$RETRY_OF'" >&2; exit 1; }
for v in $(compgen -e); do
    case "$v" in CHECK42_* | GNS_* | SWEEP_* | PROBE_*) unset "$v" ;; esac
done
unset CUBLAS_WORKSPACE_CONFIG
PY=$PROJECT/envs/soap/bin/python
TORCHRUN=$PROJECT/envs/soap/bin/torchrun
MANIFEST=$PROJECT/data/track3/manifest_103.json
LEDGER_DIR=$PROJECT/ledger/runs
JOB=${SLURM_JOB_ID:-}
JOB_NAME=exp03-check42  # the name check42_submit.sh gives and looks for in the queue
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
WANT_H=$("$PY" scripts/track3_check42_ledger.py cap-h)
[ "$CAP_H" = "$WANT_H" ] || { echo "ERROR: CAP_H is $CAP_H, spec 13-3 sec. 6 gives $WANT_H" >&2; exit 1; }

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job ${JOB:-<jobid>} ($JOB_NAME) on $(hostname), commit $COMMIT, the 4.2 check of P1 and P2, CAP_H $CAP_H h, retry of ${RETRY_OF:--}"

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
"$PY" scripts/track3_check42_ledger.py precheck --manifest "$MANIFEST" --retry-of-job "$RETRY_OF" \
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
RID=$("$PY" scripts/track3_check42_ledger.py run-id --job-id "${JOB:-<jobid>}")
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
START=("$PY" scripts/track3_check42_ledger.py start --manifest "$MANIFEST" --retry-of-job "$RETRY_OF"
       --ledger-dir "$LEDGER_DIR" --job-id "${JOB:-<jobid>}" --commit "$COMMIT" --gpu-model "$GPU_NAME"
       --gpu-memory "$GPU_MEM" --gpu-driver "$GPU_DRIVER" --versions "$VERSIONS" --pip-freeze "$WORK/pip_freeze.txt"
       --work-dir "$WORK" --host "$(hostname)" --cap-h "$CAP_H")
ENV=(CHECK42_OUT="$WORK/check42" TORCHINDUCTOR_CACHE_DIR="$WORK/inductor_cache" TRITON_CACHE_DIR="$WORK/triton_cache")
CMD=("$TORCHRUN" --standalone --nproc_per_node=1 "$PWD/scripts/track3_cbs_check42.py")
GPU_LOG=(nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 30)
ANALYSIS=("$PY" scripts/track3_check42_analysis.py --points "$WORK/check42" --ledger "$LEDGER_DIR/$RID.json"
          --out-dir "$WORK/analysis")
UPLOAD=("$PY" scripts/upload_track3_check42_wandb.py "$LEDGER_DIR/$RID.json")
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is ${CUBLAS_WORKSPACE_CONFIG-not set}"
    printf 'DRY_RUN: ledger:'; printf ' %q' "${START[@]}"; echo
    echo "DRY_RUN: work dir: $WORK, data/fineweb10B -> $PROJECT/data/track3/fineweb10B"
    printf 'DRY_RUN: run check42: cd %q && env' "$WORK"; printf ' %q' "${ENV[@]}" "${CMD[@]}"; echo
    echo "DRY_RUN: gpu memory: ${GPU_LOG[*]} > $WORK/gpu_memory.csv (until torchrun ends)"
    printf 'DRY_RUN: analysis (if complete):'; printf ' %q' "${ANALYSIS[@]}"; echo
    printf 'DRY_RUN: W&B:'; printf ' %q' "${UPLOAD[@]}"; echo
    echo "DRY_RUN: last, git status --porcelain must still be empty (else noted in the ledger)"
    echo "DRY_RUN: nothing was run"
    exit 0
fi
"${START[@]}"

# 4. the measurement, 5. the time limit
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
FINISH=("$PY" scripts/track3_check42_ledger.py finish --run-id "$RID" --ledger-dir "$LEDGER_DIR" --probe-exit "$code")
if [ "$STOPPED" = 1 ]; then
    FINISH+=(--stopped-cap)
fi
fcode=0
RESULT=$("${FINISH[@]}") || fcode=$?
echo "$RESULT"
if [ "$fcode" -ne 0 ]; then
    echo "ERROR: track3_check42_ledger.py finish failed (exit $fcode); the ledger may still say running" >&2
    exit 1
fi
read -r _ _ status <<< "$RESULT"

# 7. the analysis (a complete job only), into the work directory
if [ "$status" = complete ]; then
    "${ANALYSIS[@]}" || echo "WARNING: the analysis failed; run it again from the Mac" >&2
fi

# 8. W&B
"${UPLOAD[@]}" || echo "WARNING: W&B upload of $RID failed; see wandb_status in its ledger, upload again later" >&2

# 9. the working tree, as at the start
END_STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$END_STATUS" ]; then
    echo "WARNING: the working tree is not clean at the end of the job:" >&2
    echo "$END_STATUS" >&2
    "$PY" scripts/track3_check42_ledger.py note --run-id "$RID" --ledger-dir "$LEDGER_DIR" \
        --text "the working tree was not clean at the end of the job: $(echo "$END_STATUS" | tr '\n' ' ')" \
        || echo "WARNING: the note could not be written to the ledger" >&2
fi
if [ "$status" != complete ]; then
    exit 1
fi
exit "$code"
