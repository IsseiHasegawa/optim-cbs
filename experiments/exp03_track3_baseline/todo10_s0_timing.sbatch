#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# exp03 stream K stage 0, run 4 (todo/todo10.md stage 0), spec 12-2 sec. 12.4 and sec. 3 (K-g): four runs of the copy
# (scripts/track3_sweep19_tuned.py) in one job, one after the other, each 100 steps in the normal mode with
# KL_SOAP_SEED=1, SWEEP_RECORD=0 and the probe and the record of the training's microbatches at s = 20, 40, 60 and 80
# (KLSOAPH_PROBE=steps, KLSOAPH_TRAIN_CBS=steps, KLSOAPH_CBS_DETERMINISM=keep):
#   1/4x  KLSOAPH_SETTING=dang         B = 131,072
#   1/2x  KLSOAPH_SETTING=dang_interp  B = 262,144
#   2x    KLSOAPH_SETTING=dang         B = 1,048,576
#   4x    KLSOAPH_SETTING=dang         B = 2,097,152
# For the seconds of a step and of the records and the GPU memory only (no verdict; their values stay closed, R1). Each
# run has its own ledger (run_id ..._timing_B<batch>_K100_j<jobid>), its directory
# $PROJECT/runs/exp03/exp03-todo10-s0-timing_j<jobid>/timing_B<batch>/ with its own caches, gpu_memory.csv and
# console.txt (the run's console through tee: the per-step train_time lines are printed there only, S12). Per run: the
# ledger's start, the copy, the ledger's finish, the check of sec. 7 with --timing console.txt (check.json),
# blind_check of sec. 5.1, closed.tgz, the W&B upload; a run that fails does not stop the next one.
# Submit with experiments/exp03_track3_baseline/todo10_submit.sh (s0, or retry <jobid>) from ~/soap-cbs-klsoap only
# (checked here); it passes --job-name=exp03-todo10-s0-timing, --time=<CAP_H>:00:00 and --export=ALL,CAP_H=<h>,
# RETRY_OF=<job id retried or empty>,TODO10_DIAGNOSTIC=<1 or empty>. SWEEP_*, PROBE_*, KLSOAPH_*, KL_SOAP_SEED,
# NVIDIA_TF32_OVERRIDE, TORCH_*, TORCHINDUCTOR_*, TRITON_*, PYTORCH_* and PYTHONPATH of the submitting shell are dropped
# and CUBLAS_WORKSPACE_CONFIG is unset (revision 2, should 6); WANDB_* are kept and WANDB_MODE goes to the ledgers.
# USR1 (300 s before the time limit): the children of the running torchrun get SIGTERM (torchrun itself if it has
# none), and SIGKILL if torchrun still runs 120 s later (revision 2, should 5); its ledger is finished with --stopped-cap
# (and --sigkill when SIGKILL was sent) and no run after it starts; a USR1 that comes while a ledger is started finishes
# that ledger as not started (minor 3). The job waits a few seconds for tee to write console.txt, then goes on.
# The exit code is 0 only if the four runs are complete with torchrun exit 0. A failed W&B upload does not fail the job.
# DRY_RUN=1 CAP_H=<h> SLURM_SUBMIT_DIR=$PWD bash experiments/exp03_track3_baseline/todo10_s0_timing.sbatch runs the
# checks and prints the commands; it makes no ledger, no directory and runs nothing.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_klsoap_ledger.py ] || { echo "submit from the repository root (~/soap-cbs-klsoap)" >&2; exit 1; }
[ $# -eq 0 ] || { echo "usage: todo10_s0_timing.sbatch (settings in CAP_H, RETRY_OF, TODO10_DIAGNOSTIC)" >&2; exit 1; }
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/soap-cbs-klsoap" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    echo "ERROR: the repository is $TOP, not \$HOME/soap-cbs-klsoap; stream K jobs run only from there" >&2
    exit 1
fi
CAP_H=${CAP_H:-}
RETRY_OF=${RETRY_OF:-}
DIAGNOSTIC=${TODO10_DIAGNOSTIC:-}
[[ $CAP_H =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: CAP_H must be the time limit in whole hours, not '$CAP_H'" >&2; exit 1; }
[ -z "$RETRY_OF" ] || [[ $RETRY_OF =~ ^[0-9]+$ ]] \
    || { echo "ERROR: RETRY_OF must be the job id of the job retried, not '$RETRY_OF'" >&2; exit 1; }
[ -z "$DIAGNOSTIC" ] || [ "$DIAGNOSTIC" = 1 ] || { echo "ERROR: TODO10_DIAGNOSTIC must be 1 or empty" >&2; exit 1; }
for v in $(compgen -e); do
    case "$v" in
        SWEEP_* | PROBE_* | KLSOAPH_* | KL_SOAP_SEED | NVIDIA_TF32_OVERRIDE | TORCH_* | TORCHINDUCTOR_* | TRITON_* \
            | PYTORCH_* | PYTHONPATH) unset "$v" ;;
    esac
done
unset CUBLAS_WORKSPACE_CONFIG
PY=$PROJECT/envs/soap/bin/python
TORCHRUN=$PROJECT/envs/soap/bin/torchrun
MANIFEST=$PROJECT/data/track3/manifest_103.json
LEDGER_DIR=$PROJECT/ledger/runs
JOB=${SLURM_JOB_ID:-}
JOB_NAME=exp03-todo10-s0-timing  # the name todo10_submit.sh gives and looks for in the queue
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
BATCHES="131072 262144 1048576 2097152"
led() {
    "$PY" scripts/track3_klsoap_ledger.py "$@"
}
WANT_H=$(led cap-h --unit timing)
[ "$CAP_H" = "$WANT_H" ] || { echo "ERROR: CAP_H is $CAP_H, spec 12-2 sec. 6 gives $WANT_H for timing" >&2; exit 1; }
DIAG=()
[ -z "$DIAGNOSTIC" ] || DIAG=(--diagnostic)

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job ${JOB:-<jobid>} ($JOB_NAME) on $(hostname), commit $COMMIT, batches $BATCHES, CAP_H $CAP_H h, retry of ${RETRY_OF:--}${DIAGNOSTIC:+, a second run for diagnosis}"
echo "WANDB_MODE ${WANDB_MODE-not set} (kept, recorded in the ledgers)"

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
led precheck --unit timing --retry-of "$RETRY_OF" ${DIAG[@]+"${DIAG[@]}"} --ledger-dir "$LEDGER_DIR" \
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
for b in $BATCHES; do
    rid=$(led run-id --role timing --job-id "${JOB:-<jobid>}" --batch "$b")
    if [ -e "$LEDGER_DIR/$rid.json" ]; then
        echo "ERROR: $LEDGER_DIR/$rid.json exists; refusing to run" >&2
        exit 1
    fi
done
WORK=$PROJECT/runs/exp03/${JOB_NAME}_j${JOB:-<jobid>}
[ ! -e "$WORK" ] || { echo "ERROR: $WORK exists; refusing to run" >&2; exit 1; }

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

# 3. the settings of each run (spec 12-2 sec. 3; the ledger refuses others; KL_SOAP_SEED always given, K-h)
run_settings() {  # run_settings <batch>: sets SETTING, RUN, RID and ENV
    case "$1" in 262144) SETTING=dang_interp ;; *) SETTING=dang ;; esac
    RUN=$WORK/timing_B$1
    RID=$(led run-id --role timing --job-id "${JOB:-<jobid>}" --batch "$1")
    ENV=(KLSOAPH_SETTING="$SETTING" SWEEP_BATCH_TOKENS="$1" SWEEP_TRAIN_STEPS=100 SWEEP_RECORD=0 KLSOAPH_PROBE=steps
         KLSOAPH_TRAIN_CBS=steps KLSOAPH_CBS_STEPS=20,40,60,80 KLSOAPH_CBS_DETERMINISM=keep KL_SOAP_SEED=1
         TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache" TRITON_CACHE_DIR="$RUN/triton_cache")
    START=("$PY" scripts/track3_klsoap_ledger.py start --role timing --batch "$1" --job-id "${JOB:-<jobid>}"
           --ledger-dir "$LEDGER_DIR" --work-dir "$RUN" --commit "$COMMIT" --gpu-model "$GPU_NAME"
           --gpu-memory "$GPU_MEM" --gpu-driver "$GPU_DRIVER" --manifest "$MANIFEST" --versions "$VERSIONS"
           --pip-freeze "$WORK/pip_freeze.txt" --host "$(hostname)" --cap-h "$CAP_H" --retry-of "$RETRY_OF"
           --project "$PROJECT" --inductor-cache-dir "$RUN/inductor_cache" --triton-cache-dir "$RUN/triton_cache"
           ${DIAG[@]+"${DIAG[@]}"})
    for e in "${ENV[@]}"; do
        START+=(--env "$e")
    done
    CHECK_CMD=("$PY" scripts/track3_klsoap_check.py "$RUN/sweep" --setting "$SETTING" --ledger "$LEDGER_DIR/$RID.json"
               --timing "$RUN/console.txt")
    BLIND=("$PY" scripts/track3_klsoap_blind_check.py "$RUN/sweep" --out "$RUN/blind_check.json")
}
CMD=("$TORCHRUN" --standalone --nproc_per_node=1 "$PWD/scripts/track3_sweep19_tuned.py")
GPU_LOG=(nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 30)
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is ${CUBLAS_WORKSPACE_CONFIG-not set}"
    for b in $BATCHES; do
        run_settings "$b"
        printf 'DRY_RUN: ledger B%s:' "$b"; printf ' %q' "${START[@]}"; echo
        echo "DRY_RUN: work dir B$b: $RUN, data/fineweb10B -> $PROJECT/data/track3/fineweb10B"
        printf 'DRY_RUN: run B%s: cd %q && env' "$b" "$RUN"; printf ' %q' "${ENV[@]}" "${CMD[@]}"
        echo " (console through tee into $RUN/console.txt)"
        printf 'DRY_RUN: check B%s (sec. 7):' "$b"; printf ' %q' "${CHECK_CMD[@]}"; echo " > $RUN/check.json"
        printf 'DRY_RUN: blind_check B%s (sec. 5.1):' "$b"; printf ' %q' "${BLIND[@]}"; echo
        echo "DRY_RUN: close and W&B B$b: track3_klsoap_ledger.py close --run-id $RID," \
             "upload_track3_klsoap_wandb.py $LEDGER_DIR/$RID.json"
    done
    echo "DRY_RUN: gpu memory per run: ${GPU_LOG[*]} > <run dir>/gpu_memory.csv"
    echo "DRY_RUN: last, git status --porcelain must still be empty (written to the ledgers)"
    echo "DRY_RUN: nothing was run"
    exit 0
fi

# 4. the runs, one after the other; 5. the time limit
STOPPED=0
PID=
KILLER=
on_usr1() {
    STOPPED=1
    echo "USR1: the time limit is 300 s away; SIGTERM to the children of torchrun (to torchrun if it has none)"
    if [ -n "$PID" ]; then
        pkill -TERM -P "$PID" || kill -TERM "$PID" 2> /dev/null || true
        # A worker stuck where Python cannot run its handler would outlive the 300 s: SIGKILL 120 s later, so that the
        # ledger can still be closed (should 5); the mark says so to the ledger.
        local pid=$PID mark=$RUN/sigkill_sent
        ( sleep 120 > /dev/null  # left behind when this subshell is killed, it holds none of the job's output
          if kill -0 "$pid" 2> /dev/null; then
              echo "USR1 + 120 s: torchrun $pid still runs; SIGKILL to its children (to torchrun if it has none)"
              : > "$mark"
              pkill -KILL -P "$pid" || kill -KILL "$pid"
          fi ) 2> /dev/null &
        KILLER=$!
    fi
}
trap on_usr1 USR1
MADE=()
FAILED=0
for b in $BATCHES; do
    if [ "$STOPPED" = 1 ]; then
        echo "ERROR: the time limit is near; B$b is not started" >&2
        FAILED=1
        break
    fi
    run_settings "$b"
    mkdir -p "$RUN/data"
    ln -s "$PROJECT/data/track3/fineweb10B" "$RUN/data/fineweb10B"
    "${START[@]}" || { echo "ERROR: the ledger of B$b was not made; B$b is not run" >&2; FAILED=1; continue; }
    MADE+=("$b")
    if [ "$STOPPED" = 1 ]; then  # USR1 came while the ledger was started: torchrun is not started (minor 3)
        echo "ERROR: the time limit is near; B$b is not started (its ledger says so)" >&2
        led finish --run-id "$RID" --ledger-dir "$LEDGER_DIR" --stopped-cap --not-started \
            || echo "ERROR: the ledger of B$b could not be finished; it may still say running" >&2
        "$PY" scripts/upload_track3_klsoap_wandb.py "$LEDGER_DIR/$RID.json" \
            || echo "WARNING: W&B upload of $RID failed; see wandb_status in its ledger, upload again later" >&2
        FAILED=1
        break
    fi
    # The console goes to the job's log and to console.txt (S12); the torchrun's own pid is kept for USR1.
    exec 3> >(tee "$RUN/console.txt")
    TEE=$!
    (cd "$RUN" && exec env "${ENV[@]}" "${CMD[@]}") >&3 2>&1 &
    PID=$!
    "${GPU_LOG[@]}" > "$RUN/gpu_memory.csv" &
    GPU_PID=$!
    code=0
    wait "$PID" || code=$?
    if [ "$STOPPED" = 1 ]; then  # the trap ended the first wait; this one returns torchrun's own exit code
        code=0
        wait "$PID" || code=$?
    fi
    PID=
    if [ -n "$KILLER" ]; then  # torchrun has ended: no SIGKILL is due any more
        kill "$KILLER" 2> /dev/null || true
        wait "$KILLER" 2> /dev/null || true
        KILLER=
    fi
    kill "$GPU_PID" 2> /dev/null || true
    wait "$GPU_PID" 2> /dev/null || true
    exec 3>&-
    # tee ends when nothing holds the pipe any more; a process left behind by torchrun that still holds it would keep
    # a wait here for ever, so a few seconds and then on (minor 3)
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        kill -0 "$TEE" 2> /dev/null || break
        sleep 0.5
    done
    if kill -0 "$TEE" 2> /dev/null; then
        echo "WARNING: tee of B$b still runs after 5 s; console.txt may lack its last lines" >&2
    fi
    echo "B$b: torchrun exit $code (stopped by the time limit: $STOPPED)"
    FINISH=("$PY" scripts/track3_klsoap_ledger.py finish --run-id "$RID" --ledger-dir "$LEDGER_DIR"
            --torchrun-exit "$code")
    if [ "$STOPPED" = 1 ]; then
        FINISH+=(--stopped-cap)
        if [ -e "$RUN/sigkill_sent" ]; then
            FINISH+=(--sigkill)
        fi
    fi
    fcode=0
    RESULT=$("${FINISH[@]}") || fcode=$?
    echo "$RESULT"
    if [ "$fcode" -ne 0 ]; then
        echo "ERROR: track3_klsoap_ledger.py finish failed (exit $fcode); the ledger of B$b may still say running" >&2
        FAILED=1
        continue
    fi
    read -r _ _ status <<< "$RESULT"
    if [ "$status" != complete ] || [ "$code" -ne 0 ]; then
        echo "WARNING: B$b is $status (torchrun exit $code); the next run starts" >&2
        FAILED=1
    fi
    kcode=0
    "${CHECK_CMD[@]}" > "$RUN/check.json" || kcode=$?
    echo "track3_klsoap_check.py exit $kcode ($RUN/check.json)"
    bcode=0
    "${BLIND[@]}" || bcode=$?
    echo "track3_klsoap_blind_check.py exit $bcode ($RUN/blind_check.json)"
    led record --run-id "$RID" --ledger-dir "$LEDGER_DIR" --check-exit "$kcode" --check-path "$RUN/check.json" \
        --blind-exit "$bcode" --blind-path "$RUN/blind_check.json" \
        || echo "WARNING: the results of B$b could not be written to the ledger" >&2
    led close --run-id "$RID" --ledger-dir "$LEDGER_DIR" \
        || echo "WARNING: closed.tgz of B$b was not made (sec. 5.2); make it by hand before copying anything" >&2
    "$PY" scripts/upload_track3_klsoap_wandb.py "$LEDGER_DIR/$RID.json" \
        || echo "WARNING: W&B upload of $RID failed; see wandb_status in its ledger, upload again later" >&2
done
# Not the default action: a USR1 that comes after the runs ended would kill this shell before the ledgers are written.
trap 'echo "USR1 after the runs ended; ignored"' USR1

# 6. the working tree, as at the start
END_STATUS=$(git --no-optional-locks status --porcelain)
CLEAN=yes
if [ -n "$END_STATUS" ]; then
    CLEAN=no
    echo "WARNING: the working tree is not clean at the end of the job:" >&2
    echo "$END_STATUS" >&2
fi
for b in ${MADE[@]+"${MADE[@]}"}; do
    rid=$(led run-id --role timing --job-id "$JOB" --batch "$b")
    if [ "$CLEAN" = no ]; then
        led add-note --run-id "$rid" --ledger-dir "$LEDGER_DIR" \
            --text "the working tree was not clean at the end of the job: $(echo "$END_STATUS" | tr '\n' ' ')" \
            || echo "WARNING: the note could not be written to the ledger of B$b" >&2
    fi
    led record --run-id "$rid" --ledger-dir "$LEDGER_DIR" --tree-clean-at-end "$CLEAN" \
        || echo "WARNING: tree_clean_at_end could not be written to the ledger of B$b" >&2
done
[ "${#MADE[@]}" -eq 4 ] || FAILED=1
exit $FAILED
