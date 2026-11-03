#!/bin/bash
#SBATCH --job-name=exp03-todo12-s1-check
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# exp03 TODO12 stage 1 (todo/todo12.md), spec 14-1 sec. 8: the GPU tests of stage 1 in one job. B0 first (the shard
# plans of every condition of stage 3-1, no GPU), then the 17 sub-runs of spec 14-1 sec. 8 one after another, each
# through scripts/track3_probe.py (unchanged) on scripts/track3_cmp_w.py or scripts/track3_cmp_h.py, then the analysis
# scripts/track3_cmp_s1_check.py check <job dir> (ctl, B1-B7) and the W&B uploads.
# The settings of each sub-run come from scripts/track3_cmp_ledger.py s1-env (one table for the job and the ledger):
# det mode with PROBE_DETERMINISTIC=1, PROBE_SEED = CMP_SEED, CUBLAS_WORKSPACE_CONFIG=:4096:8 and SWEEP_EVAL_TOKENS =
# 13107200 (an eval every 25 steps, so the matrix record's flush runs too); normal mode with PROBE_DETERMINISTIC=0, no
# CUBLAS_WORKSPACE_CONFIG (timed as stages 2 and 3 will run) and SWEEP_EVAL_TOKENS=65536000. SWEEP_*, PROBE_*, CMP_* and
# CUBLAS_WORKSPACE_CONFIG of the submitting shell are dropped, so that only those settings reach the runs.
# Each sub-run has its own directory $PROJECT/runs/exp03/<job name>_j<jobid>/<sub-run>/ (logs/<uuid>.txt,
# data/fineweb10B -> $PROJECT/data/track3/fineweb10B, probe/, sweep/) with its own TORCHINDUCTOR_CACHE_DIR and
# TRITON_CACHE_DIR inside it; the short runs that save write $PROJECT/checkpoints/<run_id>/.
# A sub-run that fails does not stop the job: the next ones still run and the failure stays in its ledger. From 300 s
# before the time limit (USR1, --signal=B:USR1@300 as todo2_det.sbatch) the children of torchrun get SIGTERM and no new
# sub-run is started. Exit 0 only if every sub-run completed and the analysis ran (the verdicts do not set the exit).
# Submit with experiments/exp03_track3_baseline/todo12_s1_submit.sh, which passes --time=<CAP_H>:00:00 and
# --export=ALL,CAP_H=<h>,RETRY_OF=<job id retried or empty>; the job stops if squeue's time limit is not CAP_H hours.
# DRY_RUN=1 CAP_H=<h> SLURM_SUBMIT_DIR=$PWD bash experiments/exp03_track3_baseline/todo12_s1_check.sbatch
# runs the checks and prints the commands; it makes no ledger, no directory and runs nothing.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_cmp_ledger.py ] || { echo "submit from the repository root (~/soap-cbs-muoncmp)" >&2; exit 1; }
[ $# -eq 0 ] || { echo "usage: todo12_s1_check.sbatch (no arguments)" >&2; exit 1; }
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/soap-cbs-muoncmp" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    echo "ERROR: the repository is $TOP, not \$HOME/soap-cbs-muoncmp; TODO12 jobs run only from there" >&2
    exit 1
fi
CAP_H=${CAP_H:-}
RETRY_OF=${RETRY_OF:-}
[[ $CAP_H =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: CAP_H must be the time limit in whole hours, not '$CAP_H'" >&2; exit 1; }
[ -z "$RETRY_OF" ] || [[ $RETRY_OF =~ ^[0-9]+$ ]] \
    || { echo "ERROR: RETRY_OF must be the job id of the job retried, not '$RETRY_OF'" >&2; exit 1; }
for v in $(compgen -e); do
    case "$v" in SWEEP_* | PROBE_* | CMP_* | CUBLAS_WORKSPACE_CONFIG) unset "$v" ;; esac
done
PY=$PROJECT/envs/soap/bin/python
TORCHRUN=$PROJECT/envs/soap/bin/torchrun
MANIFEST=$PROJECT/data/track3/manifest_103.json
DATA=$PROJECT/data/track3/fineweb10B
LEDGER_DIR=$PROJECT/ledger/runs
JOB=${SLURM_JOB_ID:-}
JOB_ID=${JOB:-<jobid>}
JOB_NAME=${SLURM_JOB_NAME:-exp03-todo12-s1-check}
OCEAN_NEED_GB=57  # spec 14-1 sec. 14: about 57 GB of saves [computed]
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
LEDGER=("$PY" scripts/track3_cmp_ledger.py)
WANT_CAP=$("${LEDGER[@]}" cap-h)
[ "$CAP_H" = "$WANT_CAP" ] || { echo "ERROR: CAP_H is $CAP_H, spec 14-1 sec. 8 gives $WANT_CAP" >&2; exit 1; }
[ "$JOB_NAME" = exp03-todo12-s1-check ] \
    || { echo "ERROR: the job name is '$JOB_NAME', not exp03-todo12-s1-check" >&2; exit 1; }

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job $JOB_ID ($JOB_NAME) on $(hostname), commit $COMMIT${RETRY_OF:+, retry of job $RETRY_OF}"

# 1. checks before anything is made
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
sha256sum -c third_party/modded_nanogpt/SHA256SUMS || { echo "ERROR: third_party/modded_nanogpt differs from SHA256SUMS" >&2; exit 1; }
[ -f "$MANIFEST" ] || { echo "ERROR: $MANIFEST is missing" >&2; exit 1; }
[ -d "$DATA" ] || { echo "ERROR: $DATA is missing" >&2; exit 1; }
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
# No other job may run from this tree: a job reads the repository's files while it runs.
OTHERS=$(squeue -u "$USER" -h -t RUNNING -o "%i %Z" | awk -v j="$JOB" -v d="$PWD" '$1 != j && $2 == d { print $1 }')
if [ -n "$OTHERS" ]; then
    echo "ERROR: jobs $OTHERS are running from $PWD; refusing to run" >&2
    exit 1
fi
AVAIL_KB=$(df -Pk "$PROJECT" | awk 'NR == 2 { print $4 }')
[[ $AVAIL_KB =~ ^[0-9]+$ ]] || { echo "ERROR: the free space of $PROJECT cannot be read (df -Pk)" >&2; exit 1; }
if [ "$AVAIL_KB" -le $((OCEAN_NEED_GB * 1024 * 1024)) ]; then
    echo "ERROR: $PROJECT has $((AVAIL_KB / 1024 / 1024)) GB free (df), at most the $OCEAN_NEED_GB GB this job writes" >&2
    exit 1
fi
echo "free on $PROJECT: $((AVAIL_KB / 1024 / 1024)) GB (df) > $OCEAN_NEED_GB GB"
echo "ledger check (scripts/track3_cmp_ledger.py s1-precheck):"
"${LEDGER[@]}" s1-precheck --ledger-dir "$LEDGER_DIR" --retry-of-job "$RETRY_OF" \
    || { echo "ERROR: the ledger check failed; refusing to run" >&2; exit 1; }
WORK=$PROJECT/runs/exp03/${JOB_NAME}_j$JOB_ID
[ ! -e "$WORK" ] || { echo "ERROR: $WORK exists; refusing to run" >&2; exit 1; }
SUBRUNS=$("${LEDGER[@]}" s1-plan)
for s in $SUBRUNS; do
    RID=$("${LEDGER[@]}" run-id --sub-run "$s" --job-id "$JOB_ID")
    [ ! -e "$LEDGER_DIR/$RID.json" ] || { echo "ERROR: $LEDGER_DIR/$RID.json exists; refusing to run" >&2; exit 1; }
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

# 3. the commands
CMD=("$TORCHRUN" --standalone --nproc_per_node=1 "$PWD/scripts/track3_probe.py")
B0_CMD=("$PY" "$PWD/scripts/track3_cmp_s1_check.py" b0 --out "$WORK/b0_shards.json")
CHECK_CMD=("$PY" scripts/track3_cmp_s1_check.py check "$WORK")
run_settings() {  # run_settings <sub-run>: sets RUN, RID, ENV and START
    RUN=$WORK/$1
    RID=$("${LEDGER[@]}" run-id --sub-run "$1" --job-id "$JOB_ID")
    local text line
    text=$("${LEDGER[@]}" s1-env --sub-run "$1" --run-dir "$RUN" --job-id "$JOB_ID" --project "$PROJECT") || return 1
    ENV=()
    while IFS= read -r line; do
        ENV+=("$line")
    done <<< "$text"
    START=("${LEDGER[@]}" start --sub-run "$1" --job-id "$JOB_ID" --commit "$COMMIT" --gpu-model "$GPU_NAME"
           --gpu-memory "$GPU_MEM" --gpu-driver "$GPU_DRIVER" --manifest "$MANIFEST" --versions "$VERSIONS"
           --pip-freeze "$WORK/pip_freeze.txt" --work-dir "$RUN" --host "$(hostname)" --project "$PROJECT"
           --ledger-dir "$LEDGER_DIR" --cap-h "$CAP_H" --job-name "$JOB_NAME" --retry-of-job "$RETRY_OF")
}
upload_cmd() {  # upload_cmd <sub-run>: sets UPLOAD (after run_settings)
    UPLOAD=("$PY" scripts/upload_track3_cmp_wandb.py "$LEDGER_DIR/$RID.json" --attach "$WORK/todo12_s1_check.json")
}
if [ -n "${DRY_RUN:-}" ]; then
    printf 'DRY_RUN: B0: cd %q &&' "$WORK/b0"; printf ' %q' "${B0_CMD[@]}"; echo
    for s in $SUBRUNS; do
        run_settings "$s"
        upload_cmd "$s"
        printf 'DRY_RUN: ledger %s:' "$s"; printf ' %q' "${START[@]}"; echo
        echo "DRY_RUN: work dir $s: $RUN, data/fineweb10B -> $DATA"
        printf 'DRY_RUN: run %s: cd %q && env' "$s" "$RUN"; printf ' %q' "${ENV[@]}" "${CMD[@]}"; echo
        printf 'DRY_RUN: upload %s:' "$s"; printf ' %q' "${UPLOAD[@]}"; echo
    done
    printf 'DRY_RUN: analysis:'; printf ' %q' "${CHECK_CMD[@]}"; echo
    [ -z "${CUBLAS_WORKSPACE_CONFIG:-}" ] && echo "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is not set (only the det runs get it)"
    echo "DRY_RUN: nothing was run"
    exit 0
fi

# 4. B0, without a GPU
mkdir -p "$WORK/b0/data"
ln -s "$DATA" "$WORK/b0/data/fineweb10B"
FAILED=0
b0code=0
(cd "$WORK/b0" && exec "${B0_CMD[@]}") || b0code=$?
if [ "$b0code" -ne 0 ]; then
    echo "ERROR: B0 exit $b0code; the sub-runs still run (B0 is a record of stage 3-1's conditions)" >&2
    FAILED=1
fi

# 5. the sub-runs, one after another; the time limit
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
MADE=()
NOT_STARTED=()
for s in $SUBRUNS; do
    if [ "$STOPPED" = 1 ]; then
        NOT_STARTED+=("$s")
        FAILED=1
        continue
    fi
    if ! run_settings "$s"; then
        echo "ERROR: the settings of $s were not made; $s is not run" >&2
        FAILED=1
        continue
    fi
    # The run directory is made before the ledger, so that no ledger says running for a run that failed to set up.
    mkdir -p "$RUN/data"
    ln -s "$DATA" "$RUN/data/fineweb10B"
    if ! "${START[@]}"; then
        echo "ERROR: the ledger of $s was not made; $s is not run" >&2
        FAILED=1
        continue
    fi
    MADE+=("$s")
    (cd "$RUN" && exec env "${ENV[@]}" "${CMD[@]}") &
    PID=$!
    code=0
    wait "$PID" || code=$?
    if [ "$STOPPED" = 1 ]; then  # the trap ended the first wait; this one returns torchrun's own exit code
        code=0
        wait "$PID" || code=$?
    fi
    PID=
    echo "$s: torchrun exit $code (stopped by the time limit: $STOPPED)"
    FINISH=("${LEDGER[@]}" finish --run-id "$RID" --ledger-dir "$LEDGER_DIR" --torchrun-exit "$code")
    if [ "$STOPPED" = 1 ]; then
        FINISH+=(--stopped-cap)
    fi
    fcode=0
    RESULT=$("${FINISH[@]}") || fcode=$?
    echo "$RESULT"
    if [ "$fcode" -ne 0 ]; then
        echo "ERROR: track3_cmp_ledger.py finish failed (exit $fcode); the ledger of $s may still say running" >&2
        FAILED=1
        continue
    fi
    read -r _ _ status <<< "$RESULT"
    if [ "$status" != complete ] || [ "$code" -ne 0 ]; then
        echo "WARNING: $s is $status (torchrun exit $code); the next sub-runs still run" >&2
        FAILED=1
    fi
done
# Not the default action: a USR1 that comes after the runs ended would kill this shell before the analysis.
trap 'echo "USR1 after the runs ended; ignored"' USR1
if [ ${#NOT_STARTED[@]} -gt 0 ]; then
    echo "ERROR: the time limit was near; not started: ${NOT_STARTED[*]}" >&2
fi

# 6. the analysis (it reads what is there; a missing sub-run is recorded as missing)
acode=0
"${CHECK_CMD[@]}" || acode=$?
if [ "$acode" -ne 0 ]; then
    echo "ERROR: track3_cmp_s1_check.py check exit $acode" >&2
    FAILED=1
fi

# 7. W&B, for every sub-run that has a ledger; a failed upload does not fail the job
for s in ${MADE[@]+"${MADE[@]}"}; do
    run_settings "$s"
    upload_cmd "$s"
    "${UPLOAD[@]}" || echo "WARNING: W&B upload of $RID failed; see wandb_status in its ledger, upload again later" >&2
done
exit $FAILED
