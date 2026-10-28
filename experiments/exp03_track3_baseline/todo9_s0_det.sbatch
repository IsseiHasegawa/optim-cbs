#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# exp03 stream M stage 0, run 3 (todo/todo9.md stage 0), spec 11-2 sec. 10, the form of todo2_det.sbatch: two
# observation runs in deterministic mode, one after the other, each through scripts/track3_probe.py (PROBE_STEPS and
# PROBE_STOP at their defaults: saves at s = 0, 1, 2, 3, 10, 50, 125, 250, stop at 250; PROBE_DETERMINISTIC=1,
# PROBE_SEED=1):
#   det-orig  #37 itself (third_party/modded_nanogpt/track3_37_muonh.py)
#   det-copy  the copy (scripts/track3_sweep37_tuned.py) with MUONH_SETTING=rec37, B = 524,288, K = 3,250, records on,
#             the probe and the record of the training's microbatches forced at s = 1 and 125 (MUONH_CBS_STEPS=1,125,
#             MUONH_CBS_DETERMINISM=keep, decided 2026-10-28 14:13 EDT) and the copy's saves at 1 and 125 into
#             <run dir>/ckpt
# det-copy starts only if det-orig is complete with torchrun exit 0. Then track3_probe_compare.py det-orig det-copy
# --check-records (exit 1 is a result, 2 or more fails the job), blind_check of sec. 5.1 on det-copy with
# --expect-steps 1,125, closed.tgz of sec. 5.2 for det-copy, and the W&B upload of sec. 5.3 of each run that has a
# ledger (det-copy's with the comparison attached); the comparison's verdict and blind_check's exit go to the ledgers'
# own fields. Last, whether the working tree is still clean goes to the ledgers.
# Submit with experiments/exp03_track3_baseline/todo9_submit.sh (s0, or retry <jobid>) from ~/soap-cbs-muonh only
# (checked here); it passes --job-name=exp03-todo9-s0-det, --time=<CAP_H>:00:00 and --export=ALL,CAP_H=<h>,RETRY_OF=<job
# id retried or empty>,TODO9_DIAGNOSTIC=<1 or empty>. CUBLAS_WORKSPACE_CONFIG=:4096:8 is exported before any process
# starts; SWEEP_*, PROBE_* and MUONH_* variables of the submitting shell are dropped.
# Before anything is made, the free space under $PROJECT (df) must be more than (2 x 8 + 2) x 1.5 GB = 27 GB, the 8
# observation saves of each run and det-copy's 2 saves (spec 11-2 revision 1 item 8).
# The runs' directories are $PROJECT/runs/exp03/exp03-todo9-s0-det_j<jobid>/<role>/ (logs/<uuid>.txt, data/fineweb10B ->
# $PROJECT/data/track3/fineweb10B, probe/, and for det-copy sweep/, ckpt/ and closed.tgz), each with its own
# TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR. A failed W&B upload does not fail the job. The exit code is 0 only if
# both runs are complete with torchrun exit 0 and the comparison ran (exit 0 or 1).
# DRY_RUN=1 CAP_H=<h> SLURM_SUBMIT_DIR=$PWD bash experiments/exp03_track3_baseline/todo9_s0_det.sbatch runs the checks
# and prints the commands; it makes no ledger, no directory and runs nothing.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_muonh_ledger.py ] || { echo "submit from the repository root (~/soap-cbs-muonh)" >&2; exit 1; }
[ $# -eq 0 ] || { echo "usage: todo9_s0_det.sbatch (settings in CAP_H, RETRY_OF, TODO9_DIAGNOSTIC)" >&2; exit 1; }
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
TORCHRUN=$PROJECT/envs/soap/bin/torchrun
MANIFEST=$PROJECT/data/track3/manifest_103.json
LEDGER_DIR=$PROJECT/ledger/runs
JOB=${SLURM_JOB_ID:-}
JOB_NAME=exp03-todo9-s0-det  # the name todo9_submit.sh gives and looks for in the queue
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
ROLES="det-orig det-copy"
led() {
    "$PY" scripts/track3_muonh_ledger.py "$@"
}
WANT_H=$(led cap-h --unit det)
[ "$CAP_H" = "$WANT_H" ] || { echo "ERROR: CAP_H is $CAP_H, spec 11-2 sec. 6 gives $WANT_H for det" >&2; exit 1; }
DIAG=()
[ -z "$DIAGNOSTIC" ] || DIAG=(--diagnostic)

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job ${JOB:-<jobid>} ($JOB_NAME) on $(hostname), commit $COMMIT, det-orig then det-copy, CAP_H $CAP_H h, retry of ${RETRY_OF:--}${DIAGNOSTIC:+, a second run for diagnosis}"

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
RID_ORIG=$(led run-id --role det-orig --job-id "${JOB:-<jobid>}")
RID_COPY=$(led run-id --role det-copy --job-id "${JOB:-<jobid>}")
rid() {  # rid <role>: the run_id of the role in this job (no associative array: bash 3 runs the tests on the Mac)
    case "$1" in det-orig) echo "$RID_ORIG" ;; det-copy) echo "$RID_COPY" ;; esac
}
for r in $ROLES; do
    if [ -e "$LEDGER_DIR/$(rid "$r").json" ]; then
        echo "ERROR: $LEDGER_DIR/$(rid "$r").json exists; refusing to run" >&2
        exit 1
    fi
done
WORK=$PROJECT/runs/exp03/${JOB_NAME}_j${JOB:-<jobid>}
[ ! -e "$WORK" ] || { echo "ERROR: $WORK exists; refusing to run" >&2; exit 1; }
N_SAVES=18  # 2 runs x 8 observation saves (s = 0, 1, 2, 3, 10, 50, 125, 250) + det-copy's saves at 1 and 125
SAVE_BYTES=1500000000  # decision 16-6: 1.5 GB per save
NEED=$((N_SAVES * SAVE_BYTES))
AVAIL_KB=$(df -Pk "$PROJECT" | awk 'NR == 2 { print $4 }')
[[ $AVAIL_KB =~ ^[0-9]+$ ]] || { echo "ERROR: df -Pk $PROJECT gave no free space ('$AVAIL_KB')" >&2; exit 1; }
if [ $((AVAIL_KB * 1024)) -le "$NEED" ]; then
    echo "ERROR: $((AVAIL_KB * 1024)) bytes free under $PROJECT (df), the $N_SAVES saves need more than $NEED" >&2
    exit 1
fi
echo "free under $PROJECT: $((AVAIL_KB * 1024)) bytes (df) > $NEED bytes for $N_SAVES saves"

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

# 3. the settings of each run (spec 11-2 sec. 3; the ledger refuses others)
run_settings() {  # run_settings <role>: sets RUN and ENV
    RUN=$WORK/$1
    ENV=(PROBE_DETERMINISTIC=1 PROBE_SEED=1)
    case "$1" in
        det-orig) ENV+=(PROBE_TARGET="$PWD/third_party/modded_nanogpt/track3_37_muonh.py") ;;
        det-copy) ENV+=(PROBE_TARGET="$PWD/scripts/track3_sweep37_tuned.py" SWEEP_BATCH_TOKENS=524288
                        SWEEP_TRAIN_STEPS=3250 SWEEP_RECORD=1 MUONH_SETTING=rec37 MUONH_PROBE=steps
                        MUONH_TRAIN_CBS=steps MUONH_CBS_STEPS=1,125 MUONH_CBS_DETERMINISM=keep SWEEP_SAVE_STEPS=1,125
                        SWEEP_SAVE_DIR="$RUN/ckpt") ;;
    esac
    ENV+=(PROBE_OUT="$RUN/probe" TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache" TRITON_CACHE_DIR="$RUN/triton_cache")
}
start_cmd() {  # start_cmd <role>: sets START (after run_settings)
    START=("$PY" scripts/track3_muonh_ledger.py start --role "$1" --job-id "${JOB:-<jobid>}" --ledger-dir "$LEDGER_DIR"
           --work-dir "$RUN" --commit "$COMMIT" --gpu-model "$GPU_NAME" --gpu-memory "$GPU_MEM"
           --gpu-driver "$GPU_DRIVER" --manifest "$MANIFEST" --versions "$VERSIONS" --pip-freeze "$WORK/pip_freeze.txt"
           --host "$(hostname)" --cap-h "$CAP_H" --retry-of "$RETRY_OF" --project "$PROJECT"
           --inductor-cache-dir "$RUN/inductor_cache" --triton-cache-dir "$RUN/triton_cache" ${DIAG[@]+"${DIAG[@]}"})
    for e in "${ENV[@]}"; do
        START+=(--env "$e")
    done
}
CMD=("$TORCHRUN" --standalone --nproc_per_node=1 "$PWD/scripts/track3_probe.py")
COMPARE_OUT=$WORK/compare_orig_copy.json
COMPARE=("$PY" scripts/track3_probe_compare.py "$WORK/det-orig" "$WORK/det-copy" --out "$COMPARE_OUT" --check-records)
BLIND=("$PY" scripts/track3_muonh_blind_check.py "$WORK/det-copy/sweep" --out "$WORK/det-copy/blind_check.json"
       --expect-steps 1,125)
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: exported before every process: CUBLAS_WORKSPACE_CONFIG=$CUBLAS_WORKSPACE_CONFIG"
    for r in $ROLES; do
        run_settings "$r"
        start_cmd "$r"
        printf 'DRY_RUN: ledger %s:' "$r"; printf ' %q' "${START[@]}"; echo
        echo "DRY_RUN: work dir $r: $RUN, data/fineweb10B -> $PROJECT/data/track3/fineweb10B"
        printf 'DRY_RUN: run %s: cd %q && env' "$r" "$RUN"; printf ' %q' "${ENV[@]}" "${CMD[@]}"; echo
    done
    printf 'DRY_RUN: compare:'; printf ' %q' "${COMPARE[@]}"; echo
    printf 'DRY_RUN: blind_check (sec. 5.1):'; printf ' %q' "${BLIND[@]}"; echo
    echo "DRY_RUN: close (sec. 5.2): $PY scripts/track3_muonh_ledger.py close --run-id $RID_COPY" \
         "--ledger-dir $LEDGER_DIR"
    echo "DRY_RUN: W&B (sec. 5.3): $PY scripts/upload_track3_muonh_wandb.py <ledger> for each run," \
         "det-copy's with --attach $COMPARE_OUT"
    echo "DRY_RUN: last, git status --porcelain must still be empty (written to the ledgers)"
    echo "DRY_RUN: nothing was run"
    exit 0
fi

# 4. the runs, one after the other; 5. the time limit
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
for r in $ROLES; do
    if [ "$STOPPED" = 1 ]; then
        echo "ERROR: the time limit is near; $r is not started" >&2
        FAILED=1
        break
    fi
    run_settings "$r"
    start_cmd "$r"
    # The run directory is made before the ledger, so that no ledger says running for a run that failed to set up.
    mkdir -p "$RUN/data"
    ln -s "$PROJECT/data/track3/fineweb10B" "$RUN/data/fineweb10B"
    "${START[@]}" || { echo "ERROR: the ledger of $r was not made; $r is not run" >&2; FAILED=1; break; }
    MADE+=("$r")
    (cd "$RUN" && exec env "${ENV[@]}" "${CMD[@]}") &
    PID=$!
    code=0
    wait "$PID" || code=$?
    if [ "$STOPPED" = 1 ]; then  # the trap ended the first wait; this one returns torchrun's own exit code
        code=0
        wait "$PID" || code=$?
    fi
    PID=
    echo "$r: torchrun exit $code (stopped by the time limit: $STOPPED)"
    FINISH=("$PY" scripts/track3_muonh_ledger.py finish --run-id "$(rid "$r")" --ledger-dir "$LEDGER_DIR"
            --torchrun-exit "$code")
    if [ "$STOPPED" = 1 ]; then
        FINISH+=(--stopped-cap)
    fi
    fcode=0
    RESULT=$("${FINISH[@]}") || fcode=$?
    echo "$RESULT"
    if [ "$fcode" -ne 0 ]; then
        echo "ERROR: track3_muonh_ledger.py finish failed (exit $fcode); the ledger of $r may still say running" >&2
        FAILED=1
        break
    fi
    read -r _ _ status <<< "$RESULT"
    if [ "$status" != complete ] || [ "$code" -ne 0 ]; then
        echo "ERROR: $r is $status (torchrun exit $code); the runs after it are not started" >&2
        FAILED=1
        break
    fi
done
# Not the default action: a USR1 that comes after the runs ended would kill this shell before the uploads.
trap 'echo "USR1 after the runs ended; ignored"' USR1

# 6. the comparison, blind_check and closed.tgz, only if both runs are complete
if [ "$FAILED" = 0 ]; then
    ccode=0
    "${COMPARE[@]}" || ccode=$?
    if [ "$ccode" -gt 1 ]; then
        echo "ERROR: track3_probe_compare.py exit $ccode" >&2
        FAILED=1
    else
        VERDICT=$([ "$ccode" -eq 0 ] && echo pass || echo fail)
        for r in $ROLES; do
            led record --run-id "$(rid "$r")" --ledger-dir "$LEDGER_DIR" --compare-verdict "$VERDICT" \
                --compare-path "$COMPARE_OUT" \
                || echo "WARNING: the comparison could not be written to the ledger of $r" >&2
        done
    fi
    bcode=0
    "${BLIND[@]}" || bcode=$?
    echo "track3_muonh_blind_check.py exit $bcode ($WORK/det-copy/blind_check.json)"
    led record --run-id "$RID_COPY" --ledger-dir "$LEDGER_DIR" --blind-exit "$bcode" \
        --blind-path "$WORK/det-copy/blind_check.json" --blind-expect-steps 1,125 \
        || echo "WARNING: blind_check's exit could not be written to the ledger" >&2
fi
for r in ${MADE[@]+"${MADE[@]}"}; do
    if [ "$r" = det-copy ]; then
        led close --run-id "$(rid "$r")" --ledger-dir "$LEDGER_DIR" \
            || echo "WARNING: closed.tgz of det-copy was not made (sec. 5.2); make it before copying anything" >&2
    fi
done

# 7. W&B, for every run that has a ledger
for r in ${MADE[@]+"${MADE[@]}"}; do
    ATTACH=()
    if [ "$r" = det-copy ] && [ -f "$COMPARE_OUT" ]; then
        ATTACH=(--attach "$COMPARE_OUT")
    fi
    "$PY" scripts/upload_track3_muonh_wandb.py "$LEDGER_DIR/$(rid "$r").json" ${ATTACH[@]+"${ATTACH[@]}"} \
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
exit $FAILED
