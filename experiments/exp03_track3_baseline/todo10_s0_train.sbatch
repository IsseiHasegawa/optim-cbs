#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# exp03 stream K stage 0 (todo/todo10.md stage 0), spec 12-2 sec. 12.2, the form of todo9_s0_train.sbatch: one training
# run of the KL-SOAP-H copy (scripts/track3_sweep19_tuned.py) at B = 524,288 in the normal mode:
# torchrun --standalone --nproc_per_node=1 <copy>, nothing after it.
#   TODO10_ROLE=dang   run 1: Dang et al.'s 512K settings, K = 3,250, KL_SOAP_SEED=1; the probe and the record of the
#                      training's microbatches at the 25 grid points (KLSOAPH_PROBE=grid, KLSOAPH_TRAIN_CBS=grid,
#                      KLSOAPH_CBS_DETERMINISM=keep); the smallest saves (KLSOAPH_SAVE=min) at
#                      track3_klsoap_hparams.save_steps(3250) into $PROJECT/checkpoints/<run_id>/, which must not exist,
#                      and only with more free space under $PROJECT (df) than 8 x 2.5 GB (stream K decision 5-3)
#   TODO10_ROLE=rec19  run 2: #19's public settings, K = 3,125, KL_SOAP_SEED=7, the estimates off, the Recorder's
#                      gradient records on (closed, R1), no saves
# Submit with experiments/exp03_track3_baseline/todo10_submit.sh (s0, or retry <jobid>) from ~/soap-cbs-klsoap, the
# fifth tree: checked here and there by comparing git rev-parse --show-toplevel with $HOME/soap-cbs-klsoap (pwd -P). It
# passes --job-name=exp03-todo10-s0-<role>, --time=<CAP_H>:00:00 and --export=ALL,TODO10_ROLE=<role>,CAP_H=<h>,
# RETRY_OF=<job id retried or empty>,TODO10_DIAGNOSTIC=<1 for a second run for diagnosis, or empty>. CAP_H must be
# scripts/track3_klsoap_ledger.py cap-h of the role (spec 12-2 sec. 6). SWEEP_*, PROBE_*, KLSOAPH_*, KL_SOAP_SEED,
# NVIDIA_TF32_OVERRIDE, TORCH_*, TORCHINDUCTOR_*, TRITON_*, PYTORCH_* and PYTHONPATH of the submitting shell are dropped
# and CUBLAS_WORKSPACE_CONFIG is unset, so that only the settings below reach the run (revision 2, should 6); WANDB_*
# are kept and WANDB_MODE goes to the ledger.
# The run directory is $PROJECT/runs/exp03/exp03-todo10-s0-<role>_j<jobid>/<role>/ (logs/<uuid>.txt, data/fineweb10B ->
# $PROJECT/data/track3/fineweb10B, sweep/, check.json, blind_check.json, closed.tgz) with its own
# TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR inside it; nvidia-smi writes the GPU memory every 30 s into
# <run dir>/gpu_memory.csv. At USR1 (300 s before the time limit) the children of torchrun get SIGTERM (torchrun itself
# if it has none): the hooks write cbs_summary.json with terminated SIGTERM (sec. 11); if torchrun still runs 120 s
# later, its children (or it) get SIGKILL, so that the ledger can be closed within the 300 s (revision 2, should 5).
# The ledger is finished with --stopped-cap (and --sigkill when SIGKILL was sent).
# Order (sec. 12.2): the ledger's start, the copy, the ledger's finish, the check of sec. 7 (check.json), blind_check of
# sec. 5.1 (blind_check.json and the open copies in sweep/), closed.tgz of sec. 5.2, the W&B upload of sec. 5.4; last,
# whether the working tree is still clean goes to the ledger. The exit code is 0 only if the run is complete, torchrun
# ended with 0 and the check of sec. 7 passed; blind_check's exit is recorded in the ledger, not here. A failed W&B
# upload does not fail the job.
# DRY_RUN=1 TODO10_ROLE=<role> CAP_H=<h> SLURM_SUBMIT_DIR=$PWD \
#     bash experiments/exp03_track3_baseline/todo10_s0_train.sbatch
# runs the checks and prints the commands; it makes no ledger, no directory and runs nothing.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_klsoap_ledger.py ] || { echo "submit from the repository root (~/soap-cbs-klsoap)" >&2; exit 1; }
[ $# -eq 0 ] || { echo "usage: todo10_s0_train.sbatch (settings in TODO10_ROLE, CAP_H, RETRY_OF, TODO10_DIAGNOSTIC)" >&2
                  exit 1; }
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/soap-cbs-klsoap" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    echo "ERROR: the repository is $TOP, not \$HOME/soap-cbs-klsoap; stream K jobs run only from there" >&2
    exit 1
fi
ROLE=${TODO10_ROLE:-}
CAP_H=${CAP_H:-}
RETRY_OF=${RETRY_OF:-}
DIAGNOSTIC=${TODO10_DIAGNOSTIC:-}
case "$ROLE" in
    dang | rec19) ;;
    *) echo "ERROR: TODO10_ROLE must be dang or rec19, not '$ROLE'" >&2; exit 1 ;;
esac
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
JOB_NAME=exp03-todo10-s0-$ROLE  # the name todo10_submit.sh gives and looks for in the queue
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
led() {
    "$PY" scripts/track3_klsoap_ledger.py "$@"
}
WANT_H=$(led cap-h --unit "$ROLE")
[ "$CAP_H" = "$WANT_H" ] || { echo "ERROR: CAP_H is $CAP_H, spec 12-2 sec. 6 gives $WANT_H for $ROLE" >&2; exit 1; }
SAVE_STEPS=$(led save-steps --role "$ROLE")
SAVE_BYTES=2500000000  # stream K decision 5-3: 2.5 GB per smallest save (2.10 GB with a margin)
DIAG=()
[ -z "$DIAGNOSTIC" ] || DIAG=(--diagnostic)

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job ${JOB:-<jobid>} ($JOB_NAME) on $(hostname), commit $COMMIT, role $ROLE, CAP_H $CAP_H h, retry of ${RETRY_OF:--}${DIAGNOSTIC:+, a second run for diagnosis}"
echo "WANDB_MODE ${WANDB_MODE-not set} (kept, recorded in the ledger)"
echo "saves: ${SAVE_STEPS:-none}"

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
led precheck --unit "$ROLE" --retry-of "$RETRY_OF" ${DIAG[@]+"${DIAG[@]}"} --ledger-dir "$LEDGER_DIR" \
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
RID=$(led run-id --role "$ROLE" --job-id "${JOB:-<jobid>}")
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

# 3. the settings (spec 12-2 sec. 3; the ledger refuses others) and the ledger; KL_SOAP_SEED always given (K-h)
case "$ROLE" in
    dang) ENV=(KLSOAPH_SETTING=dang SWEEP_BATCH_TOKENS=524288 SWEEP_TRAIN_STEPS=3250 SWEEP_RECORD=1 KLSOAPH_PROBE=grid
               KLSOAPH_TRAIN_CBS=grid KLSOAPH_CBS_DETERMINISM=keep KLSOAPH_SAVE=min KL_SOAP_SEED=1
               SWEEP_SAVE_STEPS="$SAVE_STEPS" SWEEP_SAVE_DIR="$SAVE_DIR") ;;
    rec19) ENV=(KLSOAPH_SETTING=rec19 SWEEP_BATCH_TOKENS=524288 SWEEP_TRAIN_STEPS=3125 SWEEP_RECORD=1 KLSOAPH_PROBE=off
                KLSOAPH_TRAIN_CBS=off KL_SOAP_SEED=7) ;;
esac
ENV+=(TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache" TRITON_CACHE_DIR="$RUN/triton_cache")
START=("$PY" scripts/track3_klsoap_ledger.py start --role "$ROLE" --job-id "${JOB:-<jobid>}" --ledger-dir "$LEDGER_DIR"
       --work-dir "$RUN" --commit "$COMMIT" --gpu-model "$GPU_NAME" --gpu-memory "$GPU_MEM" --gpu-driver "$GPU_DRIVER"
       --manifest "$MANIFEST" --versions "$VERSIONS" --pip-freeze "$WORK/pip_freeze.txt" --host "$(hostname)"
       --cap-h "$CAP_H" --retry-of "$RETRY_OF" --project "$PROJECT" --inductor-cache-dir "$RUN/inductor_cache"
       --triton-cache-dir "$RUN/triton_cache" ${DIAG[@]+"${DIAG[@]}"})
for e in "${ENV[@]}"; do
    START+=(--env "$e")
done
# Nothing after the code's path: with no argument the code runs one trial.
CMD=("$TORCHRUN" --standalone --nproc_per_node=1 "$PWD/scripts/track3_sweep19_tuned.py")
GPU_LOG=(nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 30)
CHECK_CMD=("$PY" scripts/track3_klsoap_check.py "$RUN/sweep" --setting "$ROLE" --ledger "$LEDGER_DIR/$RID.json")
BLIND=("$PY" scripts/track3_klsoap_blind_check.py "$RUN/sweep" --out "$RUN/blind_check.json")
CLOSE=("$PY" scripts/track3_klsoap_ledger.py close --run-id "$RID" --ledger-dir "$LEDGER_DIR")
UPLOAD=("$PY" scripts/upload_track3_klsoap_wandb.py "$LEDGER_DIR/$RID.json")
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is ${CUBLAS_WORKSPACE_CONFIG-not set}"
    printf 'DRY_RUN: ledger:'; printf ' %q' "${START[@]}"; echo
    echo "DRY_RUN: work dir: $RUN, data/fineweb10B -> $PROJECT/data/track3/fineweb10B"
    printf 'DRY_RUN: run %s: cd %q && env' "$ROLE" "$RUN"; printf ' %q' "${ENV[@]}" "${CMD[@]}"; echo
    echo "DRY_RUN: gpu memory: ${GPU_LOG[*]} > $RUN/gpu_memory.csv (until torchrun ends)"
    printf 'DRY_RUN: check (sec. 7):'; printf ' %q' "${CHECK_CMD[@]}"; echo " > $RUN/check.json"
    printf 'DRY_RUN: blind_check (sec. 5.1):'; printf ' %q' "${BLIND[@]}"; echo
    printf 'DRY_RUN: close (sec. 5.2):'; printf ' %q' "${CLOSE[@]}"; echo
    printf 'DRY_RUN: W&B (sec. 5.4):'; printf ' %q' "${UPLOAD[@]}"; echo
    echo "DRY_RUN: last, git status --porcelain must still be empty (written to the ledger)"
    echo "DRY_RUN: nothing was run"
    exit 0
fi
"${START[@]}"

# 4. training, 5. the time limit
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
if [ -n "$KILLER" ]; then  # torchrun has ended: no SIGKILL is due any more
    kill "$KILLER" 2> /dev/null || true
    wait "$KILLER" 2> /dev/null || true
fi
# Stopped after torchrun in every case, the time limit included; a sampler that already died is not an error.
kill "$GPU_PID" 2> /dev/null || true
wait "$GPU_PID" 2> /dev/null || true
# Not the default action: a USR1 that comes after torchrun ended would kill this shell before the ledger is written.
trap 'echo "USR1 after torchrun ended; ignored"' USR1
echo "torchrun exit $code (stopped by the time limit: $STOPPED)"

# 6. the ledger's end
FINISH=("$PY" scripts/track3_klsoap_ledger.py finish --run-id "$RID" --ledger-dir "$LEDGER_DIR" --torchrun-exit "$code")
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
    echo "ERROR: track3_klsoap_ledger.py finish failed (exit $fcode); the ledger may still say running" >&2
    exit 1
fi
read -r _ _ status <<< "$RESULT"

# 7. the check of sec. 7, blind_check of sec. 5.1 and closed.tgz of sec. 5.2; their results go to the ledger's own
# fields, never into its status
kcode=0
"${CHECK_CMD[@]}" > "$RUN/check.json" || kcode=$?
echo "track3_klsoap_check.py exit $kcode ($RUN/check.json)"
bcode=0
"${BLIND[@]}" || bcode=$?
echo "track3_klsoap_blind_check.py exit $bcode ($RUN/blind_check.json)"
led record --run-id "$RID" --ledger-dir "$LEDGER_DIR" --check-exit "$kcode" --check-path "$RUN/check.json" \
    --blind-exit "$bcode" --blind-path "$RUN/blind_check.json" \
    || echo "WARNING: the results could not be written to the ledger" >&2
"${CLOSE[@]}" || echo "WARNING: closed.tgz was not made (sec. 5.2); make it by hand before copying anything" >&2

# 8. W&B
"${UPLOAD[@]}" || echo "WARNING: W&B upload of $RID failed; see wandb_status in its ledger, upload again later" >&2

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
