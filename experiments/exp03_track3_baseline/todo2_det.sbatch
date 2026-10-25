#!/bin/bash
#SBATCH --job-name=exp03-todo2-det
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# exp03 TODO2 (todo/todo2.md), spec 10-2 sec. 9.1 and 9.2: observation runs in deterministic mode, one after another,
# each through scripts/track3_probe.py (saves at s = 0, 1, 2, 3, 10, 50, 125, 250, stop at 250).
#   todo2_det.sbatch det                     orig (#36 itself), new (scripts/track3_sweep36.py, b = 1, K = 3250, records
#                                            on, saves at steps 125 and 250), e25 (new with SWEEP_EVAL_TOKENS=13107200);
#                                            then the comparisons orig vs new and new vs e25, both --check-records
#   todo2_det.sbatch diag --ref-job <jobid>  only if det did not agree: origrep (#36 a second time) and new0 (new with
#                                            SWEEP_RECORD=0), compared with orig of the det job <jobid> (orig vs new0
#                                            --check-records)
# new, e25 and new0 get the same SWEEP_SAVE_STEPS=125,250 and SWEEP_SAVE_DIR=<run dir>/ckpt (spec 10-2 revision 1, R5),
# so that two runs compared differ in one setting; orig and origrep get none (#36 has no saves).
# Every run of det and diag gets the same PROBE_SEED=1 (spec 10-2 revision 2, R10): #36 sets no seed, and in det job
# 49822575 the random initial weights differed between processes, so the runs compared must start from the same seed.
# The seed is set by track3_probe.py only; #36 and the new code are not changed, and todo2_full.sbatch gets no seed.
# Submit with experiments/exp03_track3_baseline/todo2_submit.sh, which passes --time=<CAP_H>:00:00 and
# --export=ALL,CAP_H=<h>,RETRY_OF=<job id retried or empty>; the job stops if squeue's time limit is not CAP_H hours.
# CUBLAS_WORKSPACE_CONFIG=:4096:8 is exported before any process starts; track3_probe.py checks it and turns on
# torch.use_deterministic_algorithms(True). SWEEP_* and PROBE_* variables of the submitting shell are dropped, so that
# only the settings below reach the runs. Each run has its own directory
# $PROJECT/runs/exp03/<job name>_j<jobid>/<check>_det/ (logs/<uuid>.txt, data/fineweb10B -> $PROJECT/data/track3/
# fineweb10B, probe/, sweep/ for the new code) and its own TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR inside it.
# A run that is not complete (or whose torchrun exit is not 0) stops the job: the remaining runs are not started and
# get no ledger, and nothing is compared. A comparison that finds a difference is a result, not a failure of the job.
# --signal=B:USR1@300 and --no-requeue as todo1_train.sbatch. A failed W&B upload does not fail the job.
# DRY_RUN=1 CAP_H=<h> SLURM_SUBMIT_DIR=$PWD bash experiments/exp03_track3_baseline/todo2_det.sbatch det
# runs the checks and prints the commands; it makes no ledger, no directory and runs nothing.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_sweep_ledger.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
usage() {
    echo "usage: todo2_det.sbatch det | diag --ref-job <jobid>" >&2
    exit 1
}
STAGE=${1:-}
REF_JOB=
case "$STAGE" in
    det) [ $# -eq 1 ] || usage; CHECKS="orig new e25" ;;
    diag)
        [ $# -eq 3 ] && [ "$2" = --ref-job ] || usage
        REF_JOB=$3
        [[ $REF_JOB =~ ^[0-9]+$ ]] || { echo "ERROR: --ref-job must be a job id, not '$REF_JOB'" >&2; exit 1; }
        CHECKS="origrep new0" ;;
    *) usage ;;
esac
CAP_H=${CAP_H:-}
RETRY_OF=${RETRY_OF:-}
[[ $CAP_H =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: CAP_H must be the time limit in whole hours, not '$CAP_H'" >&2; exit 1; }
[ -z "$RETRY_OF" ] || [[ $RETRY_OF =~ ^[0-9]+$ ]] \
    || { echo "ERROR: RETRY_OF must be the job id of the job retried, not '$RETRY_OF'" >&2; exit 1; }
for v in $(compgen -e); do
    case "$v" in SWEEP_* | PROBE_*) unset "$v" ;; esac
done
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=$PROJECT/envs/soap/bin/python
TORCHRUN=$PROJECT/envs/soap/bin/torchrun
MANIFEST=$PROJECT/data/track3/manifest_103.json
LEDGER_DIR=$PROJECT/ledger/runs
JOB=${SLURM_JOB_ID:-}
JOB_NAME=${SLURM_JOB_NAME:-exp03-todo2-$STAGE}
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
MODE=det
B=524288
K=3250
EVAL_TOKENS=65536000
RECORD_TOKENS=13107200
SAVE_STEPS=125,250
PROBE_SEED=1  # as scripts/track3_sweep_ledger.py PROBE_SEED, which refuses another value

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job ${JOB:-<jobid>} ($JOB_NAME) on $(hostname), commit $COMMIT, stage $STAGE${REF_JOB:+ (ref job $REF_JOB)}"

# 1. checks before anything is made
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
sha256sum -c third_party/modded_nanogpt/SHA256SUMS || { echo "ERROR: third_party/modded_nanogpt differs from SHA256SUMS" >&2; exit 1; }
[ -f "$MANIFEST" ] || { echo "ERROR: $MANIFEST is missing (run todo2_submit.sh data first)" >&2; exit 1; }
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
run_id() {  # as scripts/track3_sweep_ledger.py run_id
    echo "exp03-step4-todo2_muon36_${1}_${MODE}_B${B}_K${K}_j${JOB:-<jobid>}"
}
for c in $CHECKS; do
    if [ -e "$LEDGER_DIR/$(run_id "$c").json" ]; then
        echo "ERROR: $LEDGER_DIR/$(run_id "$c").json exists; refusing to run" >&2
        exit 1
    fi
done
WORK=$PROJECT/runs/exp03/${JOB_NAME}_j${JOB:-<jobid>}
[ ! -e "$WORK" ] || { echo "ERROR: $WORK exists; refusing to run" >&2; exit 1; }
REF=
if [ "$STAGE" = diag ]; then
    REF=$PROJECT/runs/exp03/exp03-todo2-det_j$REF_JOB/orig_det
    [ -d "$REF/probe" ] || { echo "ERROR: $REF/probe is missing (orig of the det job $REF_JOB)" >&2; exit 1; }
fi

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

# 3. the settings of each run (spec 10-2 sec. 9.1, 9.2); the ledger refuses settings that are not those of the check
run_settings() {  # run_settings <check>: sets RUN, CODE, ENV and SWEEP_ARGS
    RUN=$WORK/${1}_$MODE
    SWEEP_ENV=()
    SWEEP_ARGS=()
    case "$1" in
        orig | origrep) CODE=$PWD/third_party/modded_nanogpt/track3_36_muon.py ;;
        new)
            CODE=$PWD/scripts/track3_sweep36.py
            SWEEP_ENV=(SWEEP_BATCH_TOKENS=$B SWEEP_TRAIN_STEPS=$K SWEEP_RECORD=1)
            SWEEP_ARGS=(--eval-tokens "$EVAL_TOKENS" --record-tokens "$RECORD_TOKENS" --record-enabled 1) ;;
        e25)
            CODE=$PWD/scripts/track3_sweep36.py
            SWEEP_ENV=(SWEEP_BATCH_TOKENS=$B SWEEP_TRAIN_STEPS=$K SWEEP_RECORD=1 SWEEP_EVAL_TOKENS=13107200)
            SWEEP_ARGS=(--eval-tokens 13107200 --record-tokens "$RECORD_TOKENS" --record-enabled 1) ;;
        new0)
            CODE=$PWD/scripts/track3_sweep36.py
            SWEEP_ENV=(SWEEP_BATCH_TOKENS=$B SWEEP_TRAIN_STEPS=$K SWEEP_RECORD=0)
            SWEEP_ARGS=(--eval-tokens "$EVAL_TOKENS" --record-tokens "$RECORD_TOKENS" --record-enabled 0) ;;
    esac
    case "$1" in
        new | e25 | new0)
            SWEEP_ENV+=(SWEEP_SAVE_STEPS=$SAVE_STEPS SWEEP_SAVE_DIR="$RUN/ckpt")
            SWEEP_ARGS+=(--save-steps "$SAVE_STEPS" --save-dir "$RUN/ckpt") ;;
    esac
    ENV=(PROBE_TARGET="$CODE" PROBE_OUT="$RUN/probe" PROBE_DETERMINISTIC=1 PROBE_SEED=$PROBE_SEED
         TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache" TRITON_CACHE_DIR="$RUN/triton_cache"
         ${SWEEP_ENV[@]+"${SWEEP_ENV[@]}"})
}
compare_of() {  # the comparison whose second run is <check>: attached to that run's W&B upload
    case "$1" in
        new) echo compare_orig_new.json ;;
        e25) echo compare_new_e25.json ;;
        origrep) echo compare_orig_origrep.json ;;
        new0) echo compare_orig_new0.json ;;
    esac
}
COMPARE=("$PY" scripts/track3_probe_compare.py)
if [ "$STAGE" = det ]; then
    COMPARES=("$WORK/orig_det $WORK/new_det $WORK/compare_orig_new.json --check-records"
              "$WORK/new_det $WORK/e25_det $WORK/compare_new_e25.json --check-records")
else
    # origrep is #36 itself, which writes no records: --check-records does not apply to it.
    COMPARES=("$REF $WORK/origrep_det $WORK/compare_orig_origrep.json"
              "$REF $WORK/new0_det $WORK/compare_orig_new0.json --check-records")
fi
CMD=("$TORCHRUN" --standalone --nproc_per_node=1 "$PWD/scripts/track3_probe.py")
LEDGER=(--mode "$MODE" --batch-tokens "$B" --train-steps "$K" --ledger-dir "$LEDGER_DIR" --job-id "${JOB:-<jobid>}")
start_cmd() {  # start_cmd <check>: sets START (after run_settings)
    START=("$PY" scripts/track3_sweep_ledger.py start --check "$1" "${LEDGER[@]}" ${SWEEP_ARGS[@]+"${SWEEP_ARGS[@]}"}
           --work-dir "$RUN" --commit "$COMMIT" --gpu-model "$GPU_NAME" --gpu-memory "$GPU_MEM"
           --gpu-driver "$GPU_DRIVER" --manifest "$MANIFEST" --versions "$VERSIONS" --pip-freeze "$WORK/pip_freeze.txt"
           --host "$(hostname)" --cap-h "$CAP_H" --retry-of-job "$RETRY_OF" --inductor-cache-dir "$RUN/inductor_cache"
           --triton-cache-dir "$RUN/triton_cache" --probe-seed "$PROBE_SEED")
}
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: exported before every process: CUBLAS_WORKSPACE_CONFIG=$CUBLAS_WORKSPACE_CONFIG"
    for c in $CHECKS; do
        run_settings "$c"
        start_cmd "$c"
        printf 'DRY_RUN: ledger %s:' "$c"; printf ' %q' "${START[@]}"; echo
        echo "DRY_RUN: work dir $c: $RUN, data/fineweb10B -> $PROJECT/data/track3/fineweb10B"
        printf 'DRY_RUN: run %s: cd %q && env' "$c" "$RUN"; printf ' %q' "${ENV[@]}" "${CMD[@]}"; echo
    done
    for p in "${COMPARES[@]}"; do
        echo "DRY_RUN: compare: ${COMPARE[*]} $(echo "$p" | awk '{ print $1, $2, "--out", $3, $4 }')"
    done
    echo "DRY_RUN: nothing was run"
    exit 0
fi

# 4. the runs, one after another; 5. the time limit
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
FAILED=0
for c in $CHECKS; do
    if [ "$STOPPED" = 1 ]; then
        echo "ERROR: the time limit is near; $c and the runs after it are not started" >&2
        FAILED=1
        break
    fi
    run_settings "$c"
    start_cmd "$c"
    # The run directory is made before the ledger, so that no ledger says running for a run that failed to set up.
    mkdir -p "$RUN/data"
    ln -s "$PROJECT/data/track3/fineweb10B" "$RUN/data/fineweb10B"
    "${START[@]}" || { echo "ERROR: the ledger of $c was not made; $c is not run" >&2; FAILED=1; break; }
    MADE+=("$c")
    (cd "$RUN" && exec env "${ENV[@]}" "${CMD[@]}") &
    PID=$!
    code=0
    wait "$PID" || code=$?
    if [ "$STOPPED" = 1 ]; then  # the trap ended the first wait; this one returns torchrun's own exit code
        code=0
        wait "$PID" || code=$?
    fi
    PID=
    echo "$c: torchrun exit $code (stopped by the time limit: $STOPPED)"
    FINISH=("$PY" scripts/track3_sweep_ledger.py finish --check "$c" "${LEDGER[@]}" --torchrun-exit "$code")
    if [ "$STOPPED" = 1 ]; then
        FINISH+=(--stopped-cap)
    fi
    fcode=0
    RESULT=$("${FINISH[@]}") || fcode=$?
    echo "$RESULT"
    if [ "$fcode" -ne 0 ]; then
        echo "ERROR: track3_sweep_ledger.py finish failed (exit $fcode); the ledger of $c may still say running" >&2
        FAILED=1
        break
    fi
    read -r _ _ status <<< "$RESULT"
    if [ "$status" != complete ] || [ "$code" -ne 0 ]; then
        echo "ERROR: $c is $status (torchrun exit $code); the runs after it are not started" >&2
        FAILED=1
        break
    fi
done
# Not the default action: a USR1 that comes after the runs ended would kill this shell before the uploads.
trap 'echo "USR1 after the runs ended; ignored"' USR1

# 6. the comparisons, only if every run is complete
if [ "$FAILED" = 0 ]; then
    for p in "${COMPARES[@]}"; do
        read -r a b out flag <<< "$p"
        ccode=0
        "${COMPARE[@]}" "$a" "$b" --out "$out" ${flag:+"$flag"} || ccode=$?
        if [ "$ccode" -gt 1 ]; then
            echo "ERROR: track3_probe_compare.py exit $ccode for $out" >&2
            FAILED=1
        fi
    done
fi

# 7. W&B, for every run that has a ledger
for c in ${MADE[@]+"${MADE[@]}"}; do
    ATTACH=()
    f=$(compare_of "$c")
    if [ -n "$f" ] && [ -f "$WORK/$f" ]; then
        ATTACH=(--attach "$WORK/$f")
    fi
    "$PY" scripts/upload_track3_sweep_wandb.py "$LEDGER_DIR/$(run_id "$c").json" ${ATTACH[@]+"${ATTACH[@]}"} \
        || echo "WARNING: W&B upload of $(run_id "$c") failed; see wandb_status in its ledger, upload again later" >&2
done
exit $FAILED
