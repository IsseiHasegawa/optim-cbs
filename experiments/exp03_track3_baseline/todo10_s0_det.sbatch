#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# exp03 stream K stage 0, run 3 (todo/todo10.md stage 0, "run 3の規則"), spec 12-2 sec. 12.3, the form of
# todo9_s0_det.sbatch: four observation runs in deterministic mode, one after the other, each through
# scripts/track3_probe.py (PROBE_STEPS and PROBE_STOP at their defaults: saves at s = 0, 1, 2, 3, 10, 50, 125, 250, stop
# at 250; PROBE_DETERMINISTIC=1, PROBE_SEED=1, KL_SOAP_SEED=1):
#   det-orig1, det-orig2, det-orig3  #19 itself (third_party/modded_nanogpt/track3_19_klsoap_h.py)
#   det-copy  the copy (scripts/track3_sweep19_tuned.py) with KLSOAPH_SETTING=rec19, B = 524,288, K = 3,125 (R5 (b)),
#             records on, the probe and the record of the training's microbatches forced at s = 1, 2 and 125 (R5 (a),
#             KLSOAPH_CBS_DETERMINISM=keep) and the copy's saves at 1, 2 and 125, the whole state and the smallest set
#             (KLSOAPH_SAVE=both), into <run dir>/ckpt on Ocean
# in the order det-orig1, det-copy, det-orig2, det-orig3. The observation saves go to the node's local disk (K-a):
# PROBE_OUT=$LOCAL/exp03-todo10-s0-det_j<jobid>/<role>/probe, with <run dir>/probe a symbolic link to it (it dangles
# after the job; the ledger says so). Before anything is made, $LOCAL must be set, a directory with more than 140 GB
# free (df), and $PROJECT must have more than 3 x (5.0 + 2.5) GB = 22.5 GB free for the copy's saves; otherwise nothing runs
# and no ledger is made. Each role has its own empty TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR in its run directory,
# and nvidia-smi writes its GPU memory every 30 s into <run dir>/gpu_memory.csv.
# $LOCAL is /local itself, shared with the node's other jobs (spec 12-2 revision 2, should 7): the job's own directory
# $LOCAL/exp03-todo10-s0-det_j<jobid> is made readable by no one else (umask 077), and at the job's end, whatever the
# end (complete, failed, the time limit, --first failing; an EXIT trap), it is deleted once $LOCAL is seen to be set and
# not /, and the path to delete is exactly $LOCAL/exp03-todo10-s0-det_j$SLURM_JOB_ID; its size before (du -sb) and
# whether it was deleted go to every role's ledger. DRY_RUN never makes it, so never deletes anything.
# Steps (sec. 12.3): det-orig1 (if it is not complete with torchrun exit 0, the job stops there: nothing to compare
# with, S8); det-copy; scripts/track3_klsoap_det_compare.py --first, (det-orig1, det-copy) bit for bit with
# --check-records and own_vs_obs, written to Ocean before det-orig2 starts (S8); det-orig2; det-orig3 (each role's
# ledger started and finished on its own); the rest of sec. 8 (det_compare.json: verdict, mode, own_vs_obs, D_s); 5.1 on
# det-copy (--expect-steps 1,2,125 --probe-meta); sec. 7 on det-copy (--det, S6); closed.tgz of det-copy; the W&B upload
# of each role (det-copy's with det_compare.json attached). The comparison's verdict, mode, undetermined kind and
# own_vs_obs go to every role's ledger. Last, whether the working tree is still clean goes to the ledgers.
# USR1 (300 s before the time limit): while a torchrun runs, its children get SIGTERM (torchrun itself if it has none),
# and if torchrun still runs 120 s later its children (or it) get SIGKILL, so that the ledger can be closed within the
# 300 s (revision 2, should 5); its ledger is finished with --stopped-cap (and --sigkill when SIGKILL was sent). In a
# comparison it is only marked (bash runs the trap when that command ends): no new run and no new comparison starts
# after it. A USR1 that comes while a ledger is started finishes that ledger as not started (minor 3).
# Submit with experiments/exp03_track3_baseline/todo10_submit.sh (s0, or retry <jobid>) from ~/soap-cbs-klsoap only
# (checked here); it passes --job-name=exp03-todo10-s0-det, --time=<CAP_H>:00:00 and --export=ALL,CAP_H=<h>,
# RETRY_OF=<job id retried or empty>,TODO10_DIAGNOSTIC=<1 or empty>. CUBLAS_WORKSPACE_CONFIG=:4096:8 is exported before
# any process starts; SWEEP_*, PROBE_*, KLSOAPH_*, KL_SOAP_SEED, NVIDIA_TF32_OVERRIDE, TORCH_*, TORCHINDUCTOR_*,
# TRITON_*, PYTORCH_* and PYTHONPATH of the submitting shell are dropped (revision 2, should 6: only this job's
# settings and caches reach the runs); WANDB_* are kept and WANDB_MODE goes to the ledgers.
# The exit code is 0 only if the four runs are complete with torchrun exit 0 and the comparison ended with exit 0. A
# failed W&B upload does not fail the job.
# DRY_RUN=1 CAP_H=<h> SLURM_SUBMIT_DIR=$PWD LOCAL=<dir> bash experiments/exp03_track3_baseline/todo10_s0_det.sbatch runs
# the checks and prints the commands; it makes no ledger, no directory and runs nothing.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_klsoap_ledger.py ] || { echo "submit from the repository root (~/soap-cbs-klsoap)" >&2; exit 1; }
[ $# -eq 0 ] || { echo "usage: todo10_s0_det.sbatch (settings in CAP_H, RETRY_OF, TODO10_DIAGNOSTIC)" >&2; exit 1; }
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
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=$PROJECT/envs/soap/bin/python
TORCHRUN=$PROJECT/envs/soap/bin/torchrun
MANIFEST=$PROJECT/data/track3/manifest_103.json
LEDGER_DIR=$PROJECT/ledger/runs
JOB=${SLURM_JOB_ID:-}
JOB_NAME=exp03-todo10-s0-det  # the name todo10_submit.sh gives and looks for in the queue
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
ROLES="det-orig1 det-copy det-orig2 det-orig3"
led() {
    "$PY" scripts/track3_klsoap_ledger.py "$@"
}
WANT_H=$(led cap-h --unit det)
[ "$CAP_H" = "$WANT_H" ] || { echo "ERROR: CAP_H is $CAP_H, spec 12-2 sec. 6 gives $WANT_H for det" >&2; exit 1; }
DIAG=()
[ -z "$DIAGNOSTIC" ] || DIAG=(--diagnostic)

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job ${JOB:-<jobid>} ($JOB_NAME) on $(hostname), commit $COMMIT, $ROLES, CAP_H $CAP_H h, retry of ${RETRY_OF:--}${DIAGNOSTIC:+, a second run for diagnosis}"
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
led precheck --unit det --retry-of "$RETRY_OF" ${DIAG[@]+"${DIAG[@]}"} --ledger-dir "$LEDGER_DIR" \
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
RID_ORIG1=$(led run-id --role det-orig1 --job-id "${JOB:-<jobid>}")
RID_COPY=$(led run-id --role det-copy --job-id "${JOB:-<jobid>}")
RID_ORIG2=$(led run-id --role det-orig2 --job-id "${JOB:-<jobid>}")
RID_ORIG3=$(led run-id --role det-orig3 --job-id "${JOB:-<jobid>}")
rid() {  # rid <role>: the run_id of the role in this job (no associative array: bash 3 runs the tests on the Mac)
    case "$1" in
        det-orig1) echo "$RID_ORIG1" ;; det-copy) echo "$RID_COPY" ;;
        det-orig2) echo "$RID_ORIG2" ;; det-orig3) echo "$RID_ORIG3" ;;
    esac
}
for r in $ROLES; do
    if [ -e "$LEDGER_DIR/$(rid "$r").json" ]; then
        echo "ERROR: $LEDGER_DIR/$(rid "$r").json exists; refusing to run" >&2
        exit 1
    fi
done
WORK=$PROJECT/runs/exp03/${JOB_NAME}_j${JOB:-<jobid>}
[ ! -e "$WORK" ] || { echo "ERROR: $WORK exists; refusing to run" >&2; exit 1; }
# K-a: the observation saves (4 runs x (7 x 4.2 + 0.6) GB, about 120 GB) on the node's local disk
LOCAL_DIR=${LOCAL:-}
LOCAL_NEED=140000000000
if [ -z "$LOCAL_DIR" ] || [ ! -d "$LOCAL_DIR" ]; then
    echo "ERROR: \$LOCAL is '$LOCAL_DIR', not a directory; the observation saves have nowhere to go (K-a)" >&2
    exit 1
fi
LOCAL_KB=$(df -Pk "$LOCAL_DIR" | awk 'NR == 2 { print $4 }')
[[ $LOCAL_KB =~ ^[0-9]+$ ]] || { echo "ERROR: df -Pk $LOCAL_DIR gave no free space ('$LOCAL_KB')" >&2; exit 1; }
if [ $((LOCAL_KB * 1024)) -le "$LOCAL_NEED" ]; then
    echo "ERROR: $((LOCAL_KB * 1024)) bytes free on \$LOCAL $LOCAL_DIR (df), more than $LOCAL_NEED needed (K-a)" >&2
    exit 1
fi
echo "free on \$LOCAL $LOCAL_DIR: $((LOCAL_KB * 1024)) bytes (df) > $LOCAL_NEED bytes"
LOCAL_JOB=$LOCAL_DIR/${JOB_NAME}_j${JOB:-<jobid>}
[ ! -e "$LOCAL_JOB" ] || { echo "ERROR: $LOCAL_JOB exists; refusing to run" >&2; exit 1; }
NEED=22500000000  # det-copy's saves: 3 x (the whole state 5.0 GB + the smallest set 2.5 GB)
AVAIL_KB=$(df -Pk "$PROJECT" | awk 'NR == 2 { print $4 }')
[[ $AVAIL_KB =~ ^[0-9]+$ ]] || { echo "ERROR: df -Pk $PROJECT gave no free space ('$AVAIL_KB')" >&2; exit 1; }
if [ $((AVAIL_KB * 1024)) -le "$NEED" ]; then
    echo "ERROR: $((AVAIL_KB * 1024)) bytes free under $PROJECT (df), det-copy's saves need more than $NEED" >&2
    exit 1
fi
echo "free under $PROJECT: $((AVAIL_KB * 1024)) bytes (df) > $NEED bytes for det-copy's saves"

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
run_settings() {  # run_settings <role>: sets RUN and ENV
    RUN=$WORK/$1
    ENV=(PROBE_DETERMINISTIC=1 PROBE_SEED=1 KL_SOAP_SEED=1)
    case "$1" in
        det-orig*) ENV+=(PROBE_TARGET="$PWD/third_party/modded_nanogpt/track3_19_klsoap_h.py") ;;
        det-copy) ENV+=(PROBE_TARGET="$PWD/scripts/track3_sweep19_tuned.py" KLSOAPH_SETTING=rec19
                        SWEEP_BATCH_TOKENS=524288 SWEEP_TRAIN_STEPS=3125 SWEEP_RECORD=1 KLSOAPH_PROBE=steps
                        KLSOAPH_TRAIN_CBS=steps KLSOAPH_CBS_STEPS=1,2,125 KLSOAPH_CBS_DETERMINISM=keep
                        SWEEP_SAVE_STEPS=1,2,125 KLSOAPH_SAVE=both SWEEP_SAVE_DIR="$RUN/ckpt") ;;
    esac
    ENV+=(PROBE_OUT="$LOCAL_JOB/$1/probe" TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache"
          TRITON_CACHE_DIR="$RUN/triton_cache")
}
start_cmd() {  # start_cmd <role>: sets START (after run_settings)
    START=("$PY" scripts/track3_klsoap_ledger.py start --role "$1" --job-id "${JOB:-<jobid>}" --ledger-dir "$LEDGER_DIR"
           --work-dir "$RUN" --commit "$COMMIT" --gpu-model "$GPU_NAME" --gpu-memory "$GPU_MEM"
           --gpu-driver "$GPU_DRIVER" --manifest "$MANIFEST" --versions "$VERSIONS" --pip-freeze "$WORK/pip_freeze.txt"
           --host "$(hostname)" --cap-h "$CAP_H" --retry-of "$RETRY_OF" --project "$PROJECT"
           --inductor-cache-dir "$RUN/inductor_cache" --triton-cache-dir "$RUN/triton_cache"
           --local-dir "$LOCAL_DIR" --local-free-kb "$LOCAL_KB" ${DIAG[@]+"${DIAG[@]}"})
    for e in "${ENV[@]}"; do
        START+=(--env "$e")
    done
}
CMD=("$TORCHRUN" --standalone --nproc_per_node=1 "$PWD/scripts/track3_probe.py")
GPU_LOG=(nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 30)
FIRST=("$PY" scripts/track3_klsoap_det_compare.py "$WORK" --first --out "$WORK/det_compare_first.json")
COMPARE_OUT=$WORK/det_compare.json
FINAL=("$PY" scripts/track3_klsoap_det_compare.py "$WORK" --out "$COMPARE_OUT" --ledger-dir "$LEDGER_DIR"
       --job-id "${JOB:-<jobid>}")
META=$LOCAL_JOB/det-copy/probe/probe_meta.json
BLIND=("$PY" scripts/track3_klsoap_blind_check.py "$WORK/det-copy/sweep" --out "$WORK/det-copy/blind_check.json"
       --expect-steps 1,2,125 --probe-meta "$META")
CHECK_CMD=("$PY" scripts/track3_klsoap_check.py "$WORK/det-copy/sweep" --setting rec19
           --ledger "$LEDGER_DIR/$RID_COPY.json" --det "$META")
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: exported before every process: CUBLAS_WORKSPACE_CONFIG=$CUBLAS_WORKSPACE_CONFIG"
    for r in $ROLES; do
        run_settings "$r"
        start_cmd "$r"
        printf 'DRY_RUN: ledger %s:' "$r"; printf ' %q' "${START[@]}"; echo
        echo "DRY_RUN: work dir $r: $RUN, data/fineweb10B -> $PROJECT/data/track3/fineweb10B," \
             "probe -> $LOCAL_JOB/$r/probe"
        printf 'DRY_RUN: run %s: cd %q && env' "$r" "$RUN"; printf ' %q' "${ENV[@]}" "${CMD[@]}"; echo
        echo "DRY_RUN: gpu memory $r: ${GPU_LOG[*]} > $RUN/gpu_memory.csv (until torchrun ends)"
        if [ "$r" = det-copy ]; then
            printf 'DRY_RUN: compare first (sec. 8.2 items 1 and 5):'; printf ' %q' "${FIRST[@]}"; echo
        fi
    done
    printf 'DRY_RUN: compare (sec. 8):'; printf ' %q' "${FINAL[@]}"; echo
    printf 'DRY_RUN: blind_check (sec. 5.1):'; printf ' %q' "${BLIND[@]}"; echo
    printf 'DRY_RUN: check (sec. 7):'; printf ' %q' "${CHECK_CMD[@]}"; echo " > $WORK/det-copy/check.json"
    echo "DRY_RUN: close (sec. 5.2): $PY scripts/track3_klsoap_ledger.py close --run-id $RID_COPY" \
         "--ledger-dir $LEDGER_DIR"
    echo "DRY_RUN: W&B (sec. 5.4): $PY scripts/upload_track3_klsoap_wandb.py <ledger> for each run," \
         "det-copy's with --attach $COMPARE_OUT"
    echo "DRY_RUN: last, git status --porcelain must still be empty (written to the ledgers)"
    echo "DRY_RUN: at the end (EXIT trap): du -sb and rm -rf of $LOCAL_JOB only, written to the ledgers"
    echo "DRY_RUN: nothing was run"
    exit 0
fi

# 4. the runs, one after the other, with the first comparison after det-copy; 5. the time limit
MADE=()
FAILED=0
COMPARED=0
# The job's own directory on $LOCAL (should 7): made readable by no one else, deleted at the job's end however it ends.
cleanup_local() {
    local code=$? bytes= deleted=no want=
    trap - EXIT
    if [ -n "$LOCAL_DIR" ] && [ "$LOCAL_DIR" != / ] && [[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ ]]; then
        want=$LOCAL_DIR/exp03-todo10-s0-det_j$SLURM_JOB_ID
    fi
    if [ -n "$want" ] && [ "$LOCAL_JOB" = "$want" ] && [ -d "$LOCAL_JOB" ] && [ ! -L "$LOCAL_JOB" ]; then
        bytes=$(du -sb -- "$LOCAL_JOB" | cut -f1) || bytes=
        [[ $bytes =~ ^[0-9]+$ ]] || bytes=
        if rm -rf -- "$LOCAL_JOB"; then
            deleted=yes
        fi
        echo "\$LOCAL: $LOCAL_JOB (${bytes:-?} bytes, du -sb) deleted: $deleted"
    else
        echo "WARNING: \$LOCAL: '$LOCAL_JOB' is not this job's own directory under a \$LOCAL that is set and not /;" \
             "nothing is deleted" >&2
    fi
    for r in ${MADE[@]+"${MADE[@]}"}; do
        led record --run-id "$(rid "$r")" --ledger-dir "$LEDGER_DIR" ${bytes:+--local-bytes "$bytes"} \
            --local-deleted "$deleted" || echo "WARNING: \$LOCAL's deletion could not be written to the ledger of $r" >&2
    done
    exit "$code"
}
( umask 077 && mkdir -- "$LOCAL_JOB" )
trap cleanup_local EXIT
STOPPED=0
PID=
KILLER=
on_usr1() {
    STOPPED=1
    if [ -n "$PID" ]; then
        echo "USR1: the time limit is 300 s away; SIGTERM to the children of torchrun (to torchrun if it has none)"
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
    else
        echo "USR1: the time limit is 300 s away; no new run or comparison is started"
    fi
}
trap on_usr1 USR1
for r in $ROLES; do
    if [ "$STOPPED" = 1 ]; then
        echo "ERROR: the time limit is near; $r is not started" >&2
        FAILED=1
        break
    fi
    run_settings "$r"
    start_cmd "$r"
    # The run directory and the link to the local disk are made before the ledger, so that no ledger says running for
    # a run that failed to set up. track3_probe.py makes PROBE_OUT itself (it must not exist).
    mkdir -p "$RUN/data"
    mkdir -- "$LOCAL_JOB/$r"
    ln -s "$PROJECT/data/track3/fineweb10B" "$RUN/data/fineweb10B"
    ln -s "$LOCAL_JOB/$r/probe" "$RUN/probe"
    "${START[@]}" || { echo "ERROR: the ledger of $r was not made; $r is not run" >&2; FAILED=1; break; }
    MADE+=("$r")
    if [ "$STOPPED" = 1 ]; then  # USR1 came while the ledger was started: torchrun is not started (minor 3)
        echo "ERROR: the time limit is near; $r is not started (its ledger says so)" >&2
        led finish --run-id "$(rid "$r")" --ledger-dir "$LEDGER_DIR" --stopped-cap --not-started \
            || echo "ERROR: the ledger of $r could not be finished; it may still say running" >&2
        FAILED=1
        break
    fi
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
    PID=
    if [ -n "$KILLER" ]; then  # torchrun has ended: no SIGKILL is due any more
        kill "$KILLER" 2> /dev/null || true
        wait "$KILLER" 2> /dev/null || true
        KILLER=
    fi
    # Stopped after torchrun in every case, the time limit included; a sampler that already died is not an error.
    kill "$GPU_PID" 2> /dev/null || true
    wait "$GPU_PID" 2> /dev/null || true
    echo "$r: torchrun exit $code (stopped by the time limit: $STOPPED)"
    FINISH=("$PY" scripts/track3_klsoap_ledger.py finish --run-id "$(rid "$r")" --ledger-dir "$LEDGER_DIR"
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
        echo "ERROR: track3_klsoap_ledger.py finish failed (exit $fcode); the ledger of $r may still say running" >&2
        FAILED=1
        break
    fi
    read -r _ _ status <<< "$RESULT"
    if [ "$status" != complete ] || [ "$code" -ne 0 ]; then
        FAILED=1
        if [ "$r" = det-orig1 ]; then
            echo "ERROR: det-orig1 is $status (torchrun exit $code); nothing to compare with, the job stops (S8)" >&2
            break
        fi
        echo "WARNING: $r is $status (torchrun exit $code); the next run starts" >&2
    fi
    if [ "$r" = det-copy ] && [ "$STOPPED" = 0 ]; then
        ccode=0
        "${FIRST[@]}" || ccode=$?
        if [ "$ccode" -ne 0 ]; then
            echo "ERROR: track3_klsoap_det_compare.py --first exit $ccode; the runs after it are not started" >&2
            FAILED=1
            break
        fi
        COMPARED=1
    fi
done
# Only marked from here on: a USR1 now comes inside a comparison or the uploads (bash runs the trap after the command).
trap 'STOPPED=1; echo "USR1: the time limit is 300 s away; no new comparison is started"' USR1

# 6. the rest of the comparison (sec. 8), blind_check (5.1) and the check (7) of det-copy, closed.tgz (5.2)
dcode=
if [ "$COMPARED" = 1 ] && [ "$STOPPED" = 0 ]; then
    dcode=0
    "${FINAL[@]}" || dcode=$?
    if [ "$dcode" -ne 0 ]; then
        echo "ERROR: track3_klsoap_det_compare.py exit $dcode" >&2
        FAILED=1
    else
        for r in ${MADE[@]+"${MADE[@]}"}; do
            led record --run-id "$(rid "$r")" --ledger-dir "$LEDGER_DIR" --compare-path "$COMPARE_OUT" \
                || echo "WARNING: the comparison could not be written to the ledger of $r" >&2
        done
    fi
elif [ "$COMPARED" = 1 ]; then
    echo "ERROR: the time limit came before the comparison of sec. 8; the det job has no verdict" >&2
    FAILED=1
fi
for r in ${MADE[@]+"${MADE[@]}"}; do
    if [ "$r" = det-copy ]; then
        bcode=0
        "${BLIND[@]}" || bcode=$?
        echo "track3_klsoap_blind_check.py exit $bcode ($WORK/det-copy/blind_check.json)"
        kcode=0
        "${CHECK_CMD[@]}" > "$WORK/det-copy/check.json" || kcode=$?
        echo "track3_klsoap_check.py exit $kcode ($WORK/det-copy/check.json)"
        led record --run-id "$RID_COPY" --ledger-dir "$LEDGER_DIR" --blind-exit "$bcode" \
            --blind-path "$WORK/det-copy/blind_check.json" --blind-expect-steps 1,2,125 --blind-probe-meta "$META" \
            --check-exit "$kcode" --check-path "$WORK/det-copy/check.json" \
            || echo "WARNING: blind_check's and the check's exits could not be written to the ledger" >&2
        led close --run-id "$RID_COPY" --ledger-dir "$LEDGER_DIR" \
            || echo "WARNING: closed.tgz of det-copy was not made (sec. 5.2); make it before copying anything" >&2
    fi
done

# 7. W&B, for every run that has a ledger
for r in ${MADE[@]+"${MADE[@]}"}; do
    ATTACH=()
    if [ "$r" = det-copy ] && [ -f "$COMPARE_OUT" ]; then
        ATTACH=(--attach "$COMPARE_OUT")
    fi
    "$PY" scripts/upload_track3_klsoap_wandb.py "$LEDGER_DIR/$(rid "$r").json" ${ATTACH[@]+"${ATTACH[@]}"} \
        || echo "WARNING: W&B upload of $(rid "$r") failed; see wandb_status in its ledger, upload again later" >&2
done

# 8. the working tree, as at the start
END_STATUS=$(git --no-optional-locks status --porcelain)
CLEAN=yes
if [ -n "$END_STATUS" ]; then
    CLEAN=no
    echo "WARNING: the working tree is not clean at the end of the job:" >&2
    echo "$END_STATUS" >&2
fi
for r in ${MADE[@]+"${MADE[@]}"}; do
    if [ "$CLEAN" = no ]; then
        led add-note --run-id "$(rid "$r")" --ledger-dir "$LEDGER_DIR" \
            --text "the working tree was not clean at the end of the job: $(echo "$END_STATUS" | tr '\n' ' ')" \
            || echo "WARNING: the note could not be written to the ledger of $r" >&2
    fi
    led record --run-id "$(rid "$r")" --ledger-dir "$LEDGER_DIR" --tree-clean-at-end "$CLEAN" \
        || echo "WARNING: tree_clean_at_end could not be written to the ledger of $r" >&2
done
[ "${#MADE[@]}" -eq 4 ] || FAILED=1
[ "$dcode" = 0 ] || FAILED=1
exit $FAILED
