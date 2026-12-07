#!/bin/bash
#SBATCH --partition=ai
#SBATCH --account=cis261753-ai
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# --- expected values (spec 16-3 sec. 11: those of todo9_s3_anvil.sbatch) ---
# Only these values are used for the checks; the tests rewrite only this block.
ANVIL_PROJECT=/anvil/projects/x-cis261753
WANT_TORCH=2.14.0+cu130
WANT_CUDA=13.0
WANT_CUDNN=92400
WANT_NCCL=2.30.7
WANT_TRITON=3.8.0
WANT_PIP_SHA=d14a0a46c1925978853a76c5d94a21e2b48553232c816b0fc0e52ca80f7899b0
WANT_MANIFEST_SHA=a9c63e452b31436a6b98056e737645a12f02ca43932728e2c0364b9fa442cd28
WANT_GPU="NVIDIA H100 80GB HBM3"
WANT_CPUS=12
WANT_FREE_GB=20
# --- end of expected values ---
# exp03 TODO14 (Figure C, todo/todo14.md sec. 11), spec 16-3 sec. 11: one production run of Figure C on Anvil AI, after
# a short check on the same node. The submit tool (spec 16-4) gives --job-name=exp03-todo14-<unit>, --time and
# --export=ALL,FIGC_JOB_FILE,FIGC_JOB_SHA256,SUBMIT_COMMIT; the job file ($PROJECT/runs/exp03/figc/jobs/<unit>.json)
# holds the run, the short check's N and partner, and the time.
# Checks before anything is made (a failing one stops the job): the tree is $HOME/soap-cbs-figc, clean, at
# SUBMIT_COMMIT; SWEEP_*, MUONH_*, PROBE_*, CMP_*, CUBLAS_WORKSPACE_CONFIG, TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR
# are dropped (the run files are the runs' only source of them), TORCHDYNAMO_*, TORCH_COMPILE_*, other TORCHINDUCTOR_*,
# NVIDIA_TF32_OVERRIDE and PYTHONPATH refused; $PROJECT, the CPUs; the job file by track3_figc_ledger.py job-check
# (its SHA-256, the commit, the job name and Slurm's time limit); the versions, pip freeze, the GPU, third_party, the
# manifest, the data, torchrun, pkill, the free space; the job dir $PROJECT/runs/exp03/figc/<job name>_j<jobid>/ does
# not exist yet.
# Then, each stage with a line at its start and one at its end (time, name, exit code): make-runs, run-start (the
# ledger), gpu_memory.csv (nvidia-smi every 60 s), check_launch and check_partner (the deterministic mode,
# CUBLAS_WORKSPACE_CONFIG=:4096:8 on these two commands only; check_partner only after check_launch exited 0),
# check-compare, the time left, run-phase, the production (no CUBLAS_WORKSPACE_CONFIG), run-finish. Each torchrun runs
# in its run dir (cwd) with its output in <run dir>/console.txt, never here. A failed short check, too little time
# left or USR1 (300 s before the time limit; the children of torchrun get SIGTERM) ends the job through run-finish; a
# stop outside the stages after run-start goes to run-finish --reason job_error (the EXIT trap). The job's exit code
# is run-finish's: 0 for complete or diverged, else 1.
# DRY_RUN=1 FIGC_JOB_FILE=.. FIGC_JOB_SHA256=.. SUBMIT_COMMIT=.. SLURM_SUBMIT_DIR=$PWD bash
# experiments/exp03_track3_baseline/todo14_anvil_run.sbatch runs the checks that need no GPU and no Slurm (job-check
# without the job name and the time limit), runs make-runs in a temporary folder (removed at the end) and prints each
# stage's command; it makes no job dir, no ledger and runs no torchrun. logs/ is gitignored, so this log does not make
# the tree dirty.
JOB_START=$(date +%s)  # the job's start, for the time left before the production (sec. 6)
set -euo pipefail
# The Anvil environment lines of todo9_s3_anvil.sbatch: written here, then LD_LIBRARY_PATH, CC and CXX unset;
# LD_PRELOAD is kept
echo "environment: PATH=$PATH"
echo "environment: LD_LIBRARY_PATH=${LD_LIBRARY_PATH-<not set>} CC=${CC-<not set>} CXX=${CXX-<not set>} (unset now)"
echo "environment: LD_PRELOAD=${LD_PRELOAD-<not set>} (kept)"
unset LD_LIBRARY_PATH CC CXX
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_figc_ledger.py ] || { echo "submit from the repository root (~/soap-cbs-figc)" >&2; exit 1; }
[ $# -eq 0 ] || { echo "usage: todo14_anvil_run.sbatch (FIGC_JOB_FILE, FIGC_JOB_SHA256, SUBMIT_COMMIT)" >&2; exit 1; }
fail() {
    echo "ERROR: $*" >&2
    exit 1
}
now() {
    date +%Y-%m-%dT%H:%M:%S%z
}

# 1. the inputs (sec. 11-3)
JOB_FILE=${FIGC_JOB_FILE:-}
JOB_SHA=${FIGC_JOB_SHA256:-}
SUBMIT_COMMIT=${SUBMIT_COMMIT:-}
[ -f "$JOB_FILE" ] || fail "FIGC_JOB_FILE '$JOB_FILE' is not a file"
[[ $JOB_SHA =~ ^[0-9a-f]{64}$ ]] || fail "FIGC_JOB_SHA256 must be the job file's SHA-256, not '$JOB_SHA'"
[[ $SUBMIT_COMMIT =~ ^[0-9a-f]{40}$ ]] || fail "SUBMIT_COMMIT must be the 40-digit HEAD at submission, not '$SUBMIT_COMMIT'"

# 2. the tree (sec. 11-4)
TOP=$(git rev-parse --show-toplevel)
WANT_TREE=$(cd "$HOME/soap-cbs-figc" 2> /dev/null && pwd -P || true)
if [ -z "$WANT_TREE" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT_TREE" ]; then
    fail "the repository is $TOP, not \$HOME/soap-cbs-figc; Figure C jobs run only from there"
fi
ROOT=$WANT_TREE
# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
[ "$COMMIT" = "$SUBMIT_COMMIT" ] \
    || fail "HEAD $COMMIT is not SUBMIT_COMMIT $SUBMIT_COMMIT (the tree moved after the submission); refusing to run"

# 3. the environment (sec. 11-5): the launcher and plain refuse the dropped names, so a value left by the submitting
# shell would stop the first run; the refused ones change what torch.compile, TF32 or the imports do
DROPPED=
for v in $(compgen -e); do
    case "$v" in
        SWEEP_* | MUONH_* | PROBE_* | CMP_* | CUBLAS_WORKSPACE_CONFIG | TORCHINDUCTOR_CACHE_DIR | TRITON_CACHE_DIR)
            DROPPED="$DROPPED $v"
            unset "$v" ;;
    esac
done
echo "environment: dropped${DROPPED:- <none>}"
LEFT=$(compgen -e | grep -E '^(TORCHDYNAMO_|TORCH_COMPILE_|TORCHINDUCTOR_|NVIDIA_TF32_OVERRIDE$|PYTHONPATH$)' || true)
[ -z "$LEFT" ] || fail "the job's environment has $(echo $LEFT); unset them in the submitting shell"
[ "${PROJECT-}" = "$ANVIL_PROJECT" ] || fail "PROJECT is '${PROJECT-}', not $ANVIL_PROJECT"
JOB=${SLURM_JOB_ID:-}
if [ -n "${SLURM_CPUS_ON_NODE:-}" ]; then
    [ "$SLURM_CPUS_ON_NODE" = "$WANT_CPUS" ] || fail "SLURM_CPUS_ON_NODE is $SLURM_CPUS_ON_NODE, not $WANT_CPUS"
    echo "CPUs $SLURM_CPUS_ON_NODE (SLURM_CPUS_ON_NODE) = $WANT_CPUS"
elif [ -n "${DRY_RUN:-}" ] && [ -z "$JOB" ]; then
    echo "DRY_RUN: no SLURM_JOB_ID and no SLURM_CPUS_ON_NODE; the number of CPUs is not checked"
else
    fail "SLURM_CPUS_ON_NODE is not set; the number of CPUs cannot be checked"
fi
PY=$PROJECT/envs/soap/bin/python
TORCHRUN=$PROJECT/envs/soap/bin/torchrun
MANIFEST=$PROJECT/data/track3/manifest_103.json
DATA=$PROJECT/data/track3/fineweb10B
LEDGER_DIR=$PROJECT/ledger/runs
CLOSED_DIR=$PROJECT/ledger/figc_closed
led() {
    "$PY" "$ROOT/scripts/track3_figc_ledger.py" "$@"
}

# 4. the job file (sec. 11-6-1): its SHA-256, the commit, the rules of spec 16-3 sec. 3; in a job also the job name
# and Slurm's time limit
seconds() {  # Slurm time [D-]H:MM:SS in seconds, or nothing
    if [[ $1 =~ ^(([0-9]+)-)?([0-9]+):([0-9]{2}):([0-9]{2})$ ]]; then
        echo $(( 10#${BASH_REMATCH[2]:-0} * 86400 + 10#${BASH_REMATCH[3]} * 3600 + 10#${BASH_REMATCH[4]} * 60
                 + 10#${BASH_REMATCH[5]} ))
    fi
}
CHECK=(job-check --job-file "$JOB_FILE" --sha256 "$JOB_SHA" --commit "$SUBMIT_COMMIT")
if [ -z "${DRY_RUN:-}" ]; then
    [ -n "$JOB" ] || fail "SLURM_JOB_ID is not set (submit with sbatch)"
    LIMIT=$(squeue -h -j "$JOB" -o %l)
    LIMIT_SLURM=$(seconds "$LIMIT")
    [ -n "$LIMIT_SLURM" ] || fail "the job's time limit '$LIMIT' (squeue %l) cannot be read"
    CHECK+=(--job-name "${SLURM_JOB_NAME:-}" --limit-s "$LIMIT_SLURM")
else
    echo "DRY_RUN: job-check without the job name and the time limit"
fi
CHECKED=$(led "${CHECK[@]}") || fail "the job file is refused (job-check above); nothing is made"
echo "$CHECKED"
read -r _ _ UNIT _ JOB_NAME _ STEM _ N _ PARTNER _ E_RUN _ CAP_RUN _ E_CHK _ CAP_CHK _ LIMIT_S <<< "$CHECKED"
[[ $CAP_RUN =~ ^[0-9]+$ ]] && [[ $LIMIT_S =~ ^[0-9]+$ ]] || fail "job-check's line cannot be read: $CHECKED"
case "$PARTNER" in
    plain) PARTNER_TOOL=track3_figc_plain.py ;;
    eval_off) PARTNER_TOOL=track3_figc_launch.py ;;
    *) fail "the partner '$PARTNER' is neither plain nor eval_off" ;;
esac
JOB_ID=${JOB:-<jobid>}
RID=${STEM}_j$JOB_ID
WORK=$PROJECT/runs/exp03/figc/${JOB_NAME}_j$JOB_ID
echo "job $JOB_ID ($JOB_NAME) on $(hostname), commit $COMMIT, unit $UNIT, run $RID"

# 5. what the job runs on (sec. 11-6-2), as todo9_s3_anvil.sbatch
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
# Only in DRY_RUN with no GPU seen may cuDNN and NCCL be unavailable or null, and are then not compared
if nvidia-smi -L > /dev/null 2>&1; then GPU_SEEN=1; else GPU_SEEN=; fi
LENIENT=0
[ -z "${DRY_RUN:-}" ] || [ -n "$GPU_SEEN" ] || LENIENT=1
COMPARE_PY='
import json, sys
got = json.loads(sys.argv[1])
want = dict(torch=sys.argv[2], cuda=sys.argv[3], cudnn=int(sys.argv[4]), nccl=sys.argv[5], triton=sys.argv[6])
bad = []
for k, v in want.items():
    g = got.get(k)
    if sys.argv[7] == "1" and k in ("cudnn", "nccl") and (g is None or (isinstance(g, str) and g.startswith("unavailable"))):
        print(f"DRY_RUN with no GPU seen: {k} is {g!r}, not compared")
    elif type(g) is not type(v) or g != v:
        bad.append(f"{k} {g!r} ({type(g).__name__}), not {v!r} ({type(v).__name__})")
if bad:
    print("versions differ: " + "; ".join(bad))
    sys.exit(1)
print("versions = the expected values")
'
COMPARED=$("$PY" -c "$COMPARE_PY" "$VERSIONS" "$WANT_TORCH" "$WANT_CUDA" "$WANT_CUDNN" "$WANT_NCCL" "$WANT_TRITON" \
    "$LENIENT") || fail "${COMPARED:-the versions cannot be compared}; refusing to run"
echo "$COMPARED"
PIP_SHA=$("$PY" -m pip freeze | sha256sum | cut -d' ' -f1)
[ "$PIP_SHA" = "$WANT_PIP_SHA" ] || fail "the SHA-256 of pip freeze is $PIP_SHA, not $WANT_PIP_SHA; refusing to run"
echo "pip freeze sha256 $PIP_SHA = the expected value"
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: nvidia-smi is not asked; the job compares the GPU's name with $WANT_GPU"
    GPU_NAME="<nvidia-smi name>" GPU_MEM="<memory.total>" GPU_DRIVER="<driver_version>"
else
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    IFS=, read -r GPU_NAME GPU_MEM GPU_DRIVER <<< "$(nvidia-smi --query-gpu=name,memory.total,driver_version \
        --format=csv,noheader | head -n 1)"
    GPU_NAME=$(echo "$GPU_NAME" | sed 's/^ *//; s/ *$//')
    GPU_MEM=$(echo "$GPU_MEM" | sed 's/^ *//; s/ *$//')
    GPU_DRIVER=$(echo "$GPU_DRIVER" | sed 's/^ *//; s/ *$//')
    [ "$GPU_NAME" = "$WANT_GPU" ] || fail "the GPU is '$GPU_NAME', not $WANT_GPU; refusing to run"
fi
sha256sum -c third_party/modded_nanogpt/SHA256SUMS || fail "third_party/modded_nanogpt differs from SHA256SUMS"
[ -f "$MANIFEST" ] || fail "$MANIFEST is missing"
GOT_MANIFEST_SHA=$(sha256sum "$MANIFEST" | cut -d' ' -f1)
[ "$GOT_MANIFEST_SHA" = "$WANT_MANIFEST_SHA" ] \
    || fail "the SHA-256 of $MANIFEST is $GOT_MANIFEST_SHA, not $WANT_MANIFEST_SHA"
[ -d "$DATA" ] || fail "$DATA is missing"
[ -x "$TORCHRUN" ] || fail "$TORCHRUN is missing"
command -v pkill > /dev/null || fail "pkill is not found; USR1 could not stop torchrun, nothing is made"
AVAIL_KB=$(df -Pk "$PROJECT" | awk 'NR == 2 { print $4 }')
[[ $AVAIL_KB =~ ^[0-9]+$ ]] || fail "df -Pk $PROJECT gave no free space ('$AVAIL_KB')"
FREE_MIN=$((WANT_FREE_GB * 1000000000))
[ $((AVAIL_KB * 1024)) -ge "$FREE_MIN" ] \
    || fail "$((AVAIL_KB * 1024)) bytes free under $PROJECT (df), the job needs at least $FREE_MIN"
echo "free under $PROJECT: $((AVAIL_KB * 1024)) bytes (df) >= $FREE_MIN bytes"
[ ! -e "$WORK" ] || fail "$WORK exists; refusing to run"

# 6. the commands of the stages (sec. 11-7)
GPU_LOG=(nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 60)
torch_cmd() {  # torch_cmd <deterministic 0|1> <tool> <run file>: the command of one run, into the array CMD
    CMD=()
    [ "$1" = 0 ] || CMD=(env CUBLAS_WORKSPACE_CONFIG=:4096:8)
    CMD+=("$TORCHRUN" --standalone --nproc_per_node=1 "$ROOT/scripts/$2" --run-file "$3")
}
start_cmd() {  # the ledger's run-start, into the array START
    START=(run-start --job-file "$JOB_FILE" --job-dir "$WORK" --job-id "$JOB_ID" --ledger-dir "$LEDGER_DIR"
           --closed-dir "$CLOSED_DIR" --manifest "$MANIFEST" --pip-freeze "$WORK/pip_freeze.txt" --gpu "$GPU_NAME"
           --gpu-driver "$GPU_DRIVER" --gpu-memory-total "$GPU_MEM" --versions "$VERSIONS" --host "$(hostname)"
           --job-start-epoch "$JOB_START")
}
FINISH_ARGS=(--ledger-dir "$LEDGER_DIR" --run-id "$RID" --job-dir "$WORK" --closed-dir "$CLOSED_DIR")
if [ -n "${DRY_RUN:-}" ]; then
    # make-runs in a temporary folder whose name ends as a job dir's (<job name>_j<digits>), to check the three run
    # files with their loaders; removed before the end
    TMP_TOP=$(mktemp -d "${TMPDIR:-/tmp}/figc_anvil_dry.XXXXXX")
    TMP_WORK=$TMP_TOP/${JOB_NAME}_j${JOB:-0}
    mkdir "$TMP_WORK"
    MCODE=0
    MADE=$(led make-runs --job-file "$JOB_FILE" --job-dir "$TMP_WORK" --job-id "${JOB:-0}" --data "$DATA" 2>&1) \
        || MCODE=$?
    rm -rf "$TMP_TOP"
    [ "$MCODE" -eq 0 ] || fail "make-runs (exit $MCODE): $(echo "$MADE" | tail -n 1)"
    echo "DRY_RUN: make-runs in a temporary folder (removed):"
    printf '%s\n' "$MADE" | sed 's/^/DRY_RUN:   /'
    echo "DRY_RUN: job dir $WORK"
    printf 'DRY_RUN: stage make-runs:'; printf ' %q' "$PY" "$ROOT/scripts/track3_figc_ledger.py" make-runs \
        --job-file "$JOB_FILE" --job-dir "$WORK" --job-id "$JOB_ID" --data "$DATA"; echo
    start_cmd
    printf 'DRY_RUN: stage run-start:'; printf ' %q' "$PY" "$ROOT/scripts/track3_figc_ledger.py" "${START[@]}"; echo
    echo "DRY_RUN: gpu_memory.csv: ${GPU_LOG[*]} > $WORK/gpu_memory.csv &"
    torch_cmd 1 track3_figc_launch.py "$WORK/check_launch.json"
    printf 'DRY_RUN: stage check_launch: (cd %q && exec' "$WORK/check_launch"; printf ' %q' "${CMD[@]}"
    printf ') > %q 2>&1\n' "$WORK/check_launch/console.txt"
    torch_cmd 1 "$PARTNER_TOOL" "$WORK/check_partner.json"
    printf 'DRY_RUN: stage check_partner (%s, only if check_launch exits 0): (cd %q && exec' "$PARTNER" \
        "$WORK/check_partner"; printf ' %q' "${CMD[@]}"
    printf ') > %q 2>&1\n' "$WORK/check_partner/console.txt"
    printf 'DRY_RUN: stage check-compare:'; printf ' %q' "$PY" "$ROOT/scripts/track3_figc_ledger.py" check-compare \
        --job-dir "$WORK" --ledger-dir "$LEDGER_DIR" --run-id "$RID"
    echo " --launch-exit <check_launch's exit> [--partner-exit <check_partner's exit>]"
    echo "DRY_RUN: if check-compare does not exit 0: run-finish --reason short_check"
    echo "DRY_RUN: time left: the production starts only if limit_s $LIMIT_S - the seconds since the job's start" \
         ">= cap_run_s $CAP_RUN, else run-finish --reason time_left"
    printf 'DRY_RUN: stage run-phase:'; printf ' %q' "$PY" "$ROOT/scripts/track3_figc_ledger.py" run-phase \
        --ledger-dir "$LEDGER_DIR" --run-id "$RID" --phase production
    echo " --remaining-s <time left>"
    torch_cmd 0 track3_figc_launch.py "$WORK/run.json"
    printf 'DRY_RUN: stage production: (cd %q && exec' "$WORK/run"; printf ' %q' "${CMD[@]}"
    printf ') > %q 2>&1\n' "$WORK/run/console.txt"
    printf 'DRY_RUN: stage run-finish:'; printf ' %q' "$PY" "$ROOT/scripts/track3_figc_ledger.py" run-finish \
        "${FINISH_ARGS[@]}"
    echo " --torchrun-exit <production's exit> [--usr1]"
    echo "DRY_RUN: on USR1 at any stage: SIGTERM to the children of the running torchrun, then run-finish --usr1"
    echo "DRY_RUN: nothing was run"
    exit 0
fi

# 7. the job dir, the run files and the ledger (sec. 11-6-3, 11-7-1, 11-7-2)
mkdir -p "$PROJECT/runs/exp03/figc"
mkdir "$WORK"
"$PY" -m pip freeze > "$WORK/pip_freeze.txt"
GOT_PIP_SHA=$(sha256sum "$WORK/pip_freeze.txt" | cut -d' ' -f1)
[ "$GOT_PIP_SHA" = "$WANT_PIP_SHA" ] || fail "the SHA-256 of $WORK/pip_freeze.txt is $GOT_PIP_SHA, not $WANT_PIP_SHA"
echo "pip freeze sha256 $GOT_PIP_SHA ($WORK/pip_freeze.txt)"
stage() {  # stage <name> <ledger command...>: a line at the start and one at the end; the exit code into CODE
    local name=$1
    shift
    echo "$(now) stage $name start"
    CODE=0
    led "$@" || CODE=$?
    echo "$(now) stage $name end exit $CODE"
}
stage make-runs make-runs --job-file "$JOB_FILE" --job-dir "$WORK" --job-id "$JOB" --data "$DATA"
[ "$CODE" = 0 ] || fail "make-runs exited $CODE; no ledger was made and nothing was run"
start_cmd
stage run-start "${START[@]}"
[ "$CODE" = 0 ] || fail "run-start exited $CODE; no ledger was made and nothing was run"

# 8. from here every end goes through run-finish: the stages call finish, the EXIT trap catches a stop outside them
FINISHED=0
GPU_PID=
STOPPED=0
PID=
finish() {  # finish <run-finish options>: the job ends with run-finish's exit code
    local fcode=0
    FINISHED=1
    echo "$(now) stage run-finish start ($*)"
    led run-finish "${FINISH_ARGS[@]}" "$@" || fcode=$?
    echo "$(now) stage run-finish end exit $fcode"
    exit "$fcode"
}
on_exit() {
    local code=$?
    if [ -n "$GPU_PID" ]; then
        kill "$GPU_PID" 2> /dev/null || true
        wait "$GPU_PID" 2> /dev/null || true
    fi
    if [ "$FINISHED" = 0 ]; then
        FINISHED=1
        echo "ERROR: the job stopped outside its stages (exit $code); run-finish --reason job_error" >&2
        echo "$(now) stage run-finish start (--reason job_error)"
        local fcode=0
        led run-finish "${FINISH_ARGS[@]}" --reason job_error || fcode=$?
        echo "$(now) stage run-finish end exit $fcode"
    fi
}
trap on_exit EXIT
send_term() {  # torchrun's children (the worker), or torchrun itself while it has none (todo9_s3_anvil.sbatch)
    if [ -z "$PID" ]; then
        echo "USR1: no torchrun is running; nothing is sent"
    elif pkill -TERM -P "$PID"; then
        echo "USR1: SIGTERM sent to the children of torchrun ($PID)"
    else
        echo "USR1: torchrun ($PID) has no child; SIGTERM sent to torchrun"
        kill -TERM "$PID" 2> /dev/null || true
    fi
}
on_usr1() {
    STOPPED=1
    echo "$(now) USR1: the time limit is 300 s away; no further stage is started"
    send_term
}
trap on_usr1 USR1
run_torch() {  # run_torch <stage> <run dir> <deterministic 0|1> <tool> <run file>: torchrun's exit code into CODE
    torch_cmd "$3" "$4" "$5"
    echo "$(now) stage $1 start"
    (cd "$2" && exec "${CMD[@]}") > "$2/console.txt" 2>&1 < /dev/null &
    PID=$!
    # A USR1 while the line above ran found PID empty and sent nothing; the run is started now, so send it here.
    [ "$STOPPED" = 0 ] || send_term
    CODE=0
    wait "$PID" || CODE=$?
    if [ "$STOPPED" = 1 ]; then  # the trap ended the first wait; this one returns torchrun's own exit code
        CODE=0
        wait "$PID" || CODE=$?
    fi
    PID=
    echo "$(now) stage $1 end exit $CODE"
}
"${GPU_LOG[@]}" > "$WORK/gpu_memory.csv" 2> /dev/null &
GPU_PID=$!

# 9. the short check (sec. 5-2, 5-3)
run_torch check_launch "$WORK/check_launch" 1 track3_figc_launch.py "$WORK/check_launch.json"
LCODE=$CODE
PARTNER_EXIT=()
if [ "$STOPPED" = 1 ]; then
    finish --usr1 --torchrun-exit "$LCODE"
fi
if [ "$LCODE" = 0 ]; then
    run_torch check_partner "$WORK/check_partner" 1 "$PARTNER_TOOL" "$WORK/check_partner.json"
    PARTNER_EXIT=(--partner-exit "$CODE")
    [ "$STOPPED" = 0 ] || finish --usr1 --torchrun-exit "$CODE"
else
    echo "$(now) stage check_partner not run (check_launch exit $LCODE)"
fi
stage check-compare check-compare --job-dir "$WORK" --ledger-dir "$LEDGER_DIR" --run-id "$RID" --launch-exit "$LCODE" \
    ${PARTNER_EXIT[@]+"${PARTNER_EXIT[@]}"}
[ "$CODE" = 0 ] || finish --reason short_check
[ "$STOPPED" = 0 ] || finish --usr1

# 10. the time left (sec. 6) and the production
NOW_S=$(date +%s)
REMAIN=$((LIMIT_S - (NOW_S - JOB_START)))
echo "$(now) time left $REMAIN s (limit_s $LIMIT_S, since the job's start $((NOW_S - JOB_START)) s), cap_run_s $CAP_RUN s"
[ "$REMAIN" -ge "$CAP_RUN" ] || finish --reason time_left
stage run-phase run-phase --ledger-dir "$LEDGER_DIR" --run-id "$RID" --phase production --remaining-s "$REMAIN"
[ "$CODE" = 0 ] || finish --reason job_error
[ "$STOPPED" = 0 ] || finish --usr1
run_torch production "$WORK/run" 0 track3_figc_launch.py "$WORK/run.json"
if [ "$STOPPED" = 1 ]; then
    finish --usr1 --torchrun-exit "$CODE"
fi
finish --torchrun-exit "$CODE"
