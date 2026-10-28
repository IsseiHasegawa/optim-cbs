#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# exp03 stream M stage 0, connection 3 (todo/todo9.md stage 0), spec 11-2 sec. 10, the form of check42.sbatch: the
# recheck of sec. 8 (scripts/track3_muonh_recheck.py) of det-copy's in-training records at s = 1 and 125 from its saves.
# It only reads the det job's saves, records and ledgers. The parent is the latest det-copy ledger
# (track3_muonh_ledger.py latest --role det-copy). The ledger's start runs the precheck (the code's SHA-256, the parent
# complete, the det job's comparison pass, det-copy's blind_check with --expect-steps 1,125 exit 0); when it fails, the
# ledger is written and finished as stopped and nothing is computed (sec. 10).
# Submit with experiments/exp03_track3_baseline/todo9_submit.sh (s0, which submits it with
# --dependency=afterany:<the det job>, recheck, or retry <jobid>) from ~/soap-cbs-muonh only (checked here); it passes
# --job-name=exp03-todo9-s0-recheck, --time=<CAP_H>:00:00 and --export=ALL,CAP_H=<h>,RETRY_OF=<job id retried or
# empty>,TODO9_DIAGNOSTIC=<1 or empty>. CUBLAS_WORKSPACE_CONFIG=:4096:8 is exported before any process starts, as in the
# det job; SWEEP_*, PROBE_* and MUONH_* variables of the submitting shell are dropped.
# The work directory is $PROJECT/runs/exp03/exp03-todo9-s0-recheck_j<jobid>/ (data/fineweb10B -> $PROJECT/data/track3/
# fineweb10B, recheck/ with recheck.json, closed/ and closed_recheck.tgz, its own TORCHINDUCTOR_CACHE_DIR and
# TRITON_CACHE_DIR); nvidia-smi writes the GPU memory every 30 s into <work dir>/gpu_memory.csv. The job writes nothing
# into the repository's working tree.
# After: the ledger's finish (complete, stopped or failed; recheck_verdict pass or fail), the W&B upload of sec. 5.3
# with recheck.json attached (a failure does not fail the job); last, whether the working tree is still clean goes to
# the ledger. The exit code is 0 only if the ledger says complete (the verdict is in recheck_verdict).
# DRY_RUN=1 CAP_H=<h> SLURM_SUBMIT_DIR=$PWD bash experiments/exp03_track3_baseline/todo9_s0_recheck.sbatch runs the
# checks and prints the commands; it makes no ledger, no directory and runs nothing.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_muonh_ledger.py ] || { echo "submit from the repository root (~/soap-cbs-muonh)" >&2; exit 1; }
[ $# -eq 0 ] || { echo "usage: todo9_s0_recheck.sbatch (settings in CAP_H, RETRY_OF, TODO9_DIAGNOSTIC)" >&2; exit 1; }
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/soap-cbs-muonh" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    echo "ERROR: the repository is $TOP, not \$HOME/soap-cbs-muonh; stream M jobs run only from there" >&2
    exit 1
fi
CAP_H=${CAP_H:-}
RETRY_OF=${RETRY_OF:-}
DIAGNOSTIC=${TODO9_DIAGNOSTIC:-}
[[ $CAP_H =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: CAP_H must be the time limit in whole hours, not '$CAP_H'" >&2; exit 1; }
[ -z "$RETRY_OF" ] || [[ $RETRY_OF =~ ^[0-9]+$ ]] \
    || { echo "ERROR: RETRY_OF must be the job id of the job retried, not '$RETRY_OF'" >&2; exit 1; }
[ -z "$DIAGNOSTIC" ] || [ "$DIAGNOSTIC" = 1 ] || { echo "ERROR: TODO9_DIAGNOSTIC must be 1 or empty" >&2; exit 1; }
for v in $(compgen -e); do
    case "$v" in SWEEP_* | PROBE_* | MUONH_*) unset "$v" ;; esac
done
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=$PROJECT/envs/soap/bin/python
MANIFEST=$PROJECT/data/track3/manifest_103.json
LEDGER_DIR=$PROJECT/ledger/runs
JOB=${SLURM_JOB_ID:-}
JOB_NAME=exp03-todo9-s0-recheck  # the name todo9_submit.sh gives and looks for in the queue
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
led() {
    "$PY" scripts/track3_muonh_ledger.py "$@"
}
WANT_H=$(led cap-h --unit recheck)
[ "$CAP_H" = "$WANT_H" ] || { echo "ERROR: CAP_H is $CAP_H, spec 11-2 sec. 6 gives $WANT_H for recheck" >&2; exit 1; }
DIAG=()
[ -z "$DIAGNOSTIC" ] || DIAG=(--diagnostic)

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
PARENT=$(led latest --role det-copy --ledger-dir "$LEDGER_DIR" || true)
PARENT_RID=
if [[ $PARENT =~ ^[0-9]+\ ([^ ]+)\  ]]; then
    PARENT_RID=${BASH_REMATCH[1]}
fi
echo "job ${JOB:-<jobid>} ($JOB_NAME) on $(hostname), commit $COMMIT, CAP_H $CAP_H h," \
     "retry of ${RETRY_OF:--}${DIAGNOSTIC:+, a second run for diagnosis}"
if [ -n "$PARENT_RID" ]; then
    echo "parent (latest det-copy): $PARENT"
else
    echo "parent: none ($PARENT); the ledger's precheck stops the recheck, which computes nothing"
fi

# 1. checks before anything is made (the ledger's precheck is run by its start: a failure is recorded, sec. 10)
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
sha256sum -c third_party/modded_nanogpt/SHA256SUMS || { echo "ERROR: third_party/modded_nanogpt differs from SHA256SUMS" >&2; exit 1; }
[ -f "$MANIFEST" ] || { echo "ERROR: $MANIFEST is missing" >&2; exit 1; }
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
RID=$(led run-id --role recheck --job-id "${JOB:-<jobid>}")
if [ -e "$LEDGER_DIR/$RID.json" ]; then
    echo "ERROR: $LEDGER_DIR/$RID.json exists; refusing to run" >&2
    exit 1
fi
WORK=$PROJECT/runs/exp03/${JOB_NAME}_j${JOB:-<jobid>}
[ ! -e "$WORK" ] || { echo "ERROR: $WORK exists; refusing to run" >&2; exit 1; }
echo "precheck (the ledger's start writes it):"
led precheck --unit recheck --retry-of "$RETRY_OF" ${DIAG[@]+"${DIAG[@]}"} --ledger-dir "$LEDGER_DIR" \
    || echo "precheck failed: the ledger is written and finished as stopped, nothing is computed"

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
ENV=(TORCHINDUCTOR_CACHE_DIR="$WORK/inductor_cache" TRITON_CACHE_DIR="$WORK/triton_cache")
START=("$PY" scripts/track3_muonh_ledger.py start --role recheck --job-id "${JOB:-<jobid>}" --ledger-dir "$LEDGER_DIR"
       --work-dir "$WORK" --commit "$COMMIT" --gpu-model "$GPU_NAME" --gpu-memory "$GPU_MEM" --gpu-driver "$GPU_DRIVER"
       --manifest "$MANIFEST" --versions "$VERSIONS" --pip-freeze "$WORK/pip_freeze.txt" --host "$(hostname)"
       --cap-h "$CAP_H" --retry-of "$RETRY_OF" --project "$PROJECT" --inductor-cache-dir "$WORK/inductor_cache"
       --triton-cache-dir "$WORK/triton_cache" ${DIAG[@]+"${DIAG[@]}"})
for e in "${ENV[@]}"; do
    START+=(--env "$e")
done
CMD=("$PY" "$PWD/scripts/track3_muonh_recheck.py" --ledger "$LEDGER_DIR/${PARENT_RID:-<parent>}.json"
     --out "$WORK/recheck")
GPU_LOG=(nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 30)
UPLOAD=("$PY" scripts/upload_track3_muonh_wandb.py "$LEDGER_DIR/$RID.json" --attach "$WORK/recheck/recheck.json")
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: exported before every process: CUBLAS_WORKSPACE_CONFIG=$CUBLAS_WORKSPACE_CONFIG"
    printf 'DRY_RUN: ledger:'; printf ' %q' "${START[@]}"; echo
    echo "DRY_RUN: work dir: $WORK, data/fineweb10B -> $PROJECT/data/track3/fineweb10B"
    printf 'DRY_RUN: run recheck (if the precheck passes): cd %q && env' "$WORK"
    printf ' %q' "${ENV[@]}" "${CMD[@]}"; echo
    echo "DRY_RUN: gpu memory: ${GPU_LOG[*]} > $WORK/gpu_memory.csv (until the recheck ends)"
    printf 'DRY_RUN: W&B (sec. 5.3):'; printf ' %q' "${UPLOAD[@]}"; echo
    echo "DRY_RUN: last, git status --porcelain must still be empty (written to the ledger)"
    echo "DRY_RUN: nothing was run"
    exit 0
fi
scode=0
"${START[@]}" || scode=$?
if [ "$scode" -ne 0 ] && [ "$scode" -ne 3 ]; then
    echo "ERROR: the ledger was not made (exit $scode); nothing is run" >&2
    exit 1
fi

# 4. the recheck (only if the precheck passed: start exit 0), 5. the time limit
STOPPED=0
PID=
on_usr1() {
    STOPPED=1
    echo "USR1: the time limit is 300 s away; sending SIGTERM to the recheck"
    if [ -n "$PID" ]; then
        kill -TERM "$PID" || true
    fi
}
trap on_usr1 USR1
code=2
if [ "$scode" -eq 0 ]; then
    (cd "$WORK" && exec env "${ENV[@]}" "${CMD[@]}") &
    PID=$!
    "${GPU_LOG[@]}" > "$WORK/gpu_memory.csv" &
    GPU_PID=$!
    code=0
    wait "$PID" || code=$?
    if [ "$STOPPED" = 1 ]; then  # the trap ended the first wait; this one returns the recheck's own exit code
        code=0
        wait "$PID" || code=$?
    fi
    kill "$GPU_PID" 2> /dev/null || true
    wait "$GPU_PID" 2> /dev/null || true
fi
trap 'echo "USR1 after the recheck ended; ignored"' USR1
echo "recheck exit $code (stopped by the time limit: $STOPPED)"

# 6. the ledger's end
FINISH=("$PY" scripts/track3_muonh_ledger.py finish --run-id "$RID" --ledger-dir "$LEDGER_DIR" --recheck-exit "$code")
if [ "$STOPPED" = 1 ]; then
    FINISH+=(--stopped-cap)
fi
fcode=0
RESULT=$("${FINISH[@]}") || fcode=$?
echo "$RESULT"
if [ "$fcode" -ne 0 ]; then
    echo "ERROR: track3_muonh_ledger.py finish failed (exit $fcode); the ledger may still say running" >&2
    exit 1
fi
read -r _ _ status <<< "$RESULT"

# 7. W&B (recheck.json is attached only if the recheck wrote it)
[ -f "$WORK/recheck/recheck.json" ] || UPLOAD=("${UPLOAD[@]:0:3}")
"${UPLOAD[@]}" || echo "WARNING: W&B upload of $RID failed; see wandb_status in its ledger, upload again later" >&2

# 8. the working tree, as at the start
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
if [ "$status" != complete ]; then
    exit 1
fi
exit 0
