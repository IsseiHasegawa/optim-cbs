#!/bin/bash
#SBATCH --partition=ghx4
#SBATCH --account=bjyc-dtai-gh
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100g
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@1500
# --- expected values (spec 16-2 sec. 6: the values of todo13_deltaai_train.sbatch) ---
# Only these values are used for the checks; the tests rewrite only this block.
WANT_PROJECT=/work/hdd/bjyc/ihasegawa
WANT_PY=/projects/bjyc/ihasegawa/envs/soap/bin/python
WANT_TORCH=2.14.0+cu130
WANT_CUDA=13.0
WANT_CUDNN=92400
WANT_NCCL=2.30.7
WANT_TRITON=3.8.0
WANT_PIP_SHA=d14a0a46c1925978853a76c5d94a21e2b48553232c816b0fc0e52ca80f7899b0
WANT_MANIFEST_SHA=a9c63e452b31436a6b98056e737645a12f02ca43932728e2c0364b9fa442cd28
WANT_GPU="NVIDIA GH200 120GB"
WANT_CPUS=16
WANT_CLUSTER=delta-gh
WANT_ARCH=aarch64
# --- end of expected values ---
# exp03 TODO14 (Figure C, todo/todo14.md sec. 11), spec 16-2 sec. 6: the DeltaAI check job, checks 1 to 6 of spec
# 16-2 sec. 2 in one job. The sub-runs of spec 16-2 sec. 3 run one after another, each with torchrun in its own run
# folder <job dir>/<name>/ (cwd), through scripts/track3_figc_launch.py or scripts/track3_figc_plain.py, in the
# deterministic mode (CUBLAS_WORKSPACE_CONFIG=:4096:8); their output goes to <run dir>/console.txt only (R1-M3), never
# here. This output gets only this script's lines and those of scripts/track3_figc_dcheck.py.
# The submit script gives --job-name=exp03-todo14-dcheck (set main) or exp03-todo14-dcheck-r1 (set rerun_a), --time,
# --comment="<HEAD> figc dcheck <set>" and --export=ALL,SUBMIT_COMMIT=..,CAP_MIN=..,DCHECK_SET=..,DCHECK_SEED=..
# (main seed 0, rerun_a seed 1). A missing or wrong value stops the job before anything is made, and so does
# TORCHDYNAMO_*, TORCH_COMPILE_*, TORCHINDUCTOR_*, NVIDIA_TF32_OVERRIDE, WANDB_MODE or PYTHONPATH in the environment
# the job got (E1's R7). SWEEP_*, MUONH_*, PROBE_*, CMP_*, CUBLAS_WORKSPACE_CONFIG and TRITON_CACHE_DIR of the
# submitting shell are dropped: the run files are the sub-runs' only source of the copies' variables, and each sub-run
# gets its own Triton cache <run dir>/triton_cache from its run file (spec 16-2 revision 1; a TRITON_CACHE_DIR found
# here is written with its value in one line, then unset, also in DRY_RUN).
# Checks before anything is made: the tree is $HOME/soap-cbs-figc, clean, at SUBMIT_COMMIT; third_party's SHA256SUMS,
# the manifest and the data; $PROJECT, uname -m, SLURM_CLUSTER_NAME, SLURM_CPUS_ON_NODE; the time limit is CAP_MIN
# minutes; the job directory $PROJECT/runs/exp03/figc/<job name>_j<jobid>/ does not exist and df shows more free space
# under $PROJECT than 60 GB (main) or 10 GB (rerun_a) (E7); the versions, the SHA-256 of pip freeze and the GPU.
# Then: pip freeze to <job dir>/pip_freeze.txt, nvidia-smi every 30 s to <job dir>/gpu_memory.csv; make-runs --part
# first; phase 1, make-runs --part second (3-6), phase 2, phase 3, each sub-run with a start line and an end line
# (times, torchrun's exit code and the status of its record). If the set's first sub-run (main a_300, rerun_a a_full)
# does not end as planned the others are not run (E6). From 1500 s before the time limit (USR1) the children of the
# running torchrun get SIGTERM and the sub-runs left are not run. After the runs: HEAD and the tree again (as E1's
# job; a change goes to verify as --tree-changed), then verify, whose exit code is the job's.
# DRY_RUN=1 DCHECK_SET=.. DCHECK_SEED=.. CAP_MIN=.. SUBMIT_COMMIT=.. SLURM_SUBMIT_DIR=$PWD bash
# experiments/exp03_track3_baseline/todo14_deltaai_check.sbatch runs the checks, makes the sub-runs of make-runs
# --part first in a temporary folder (checked, then removed) and prints the table and the commands; it makes no job
# directory and runs nothing. logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
# E1's job (spec 15-1 sec. 4): the shell's environment written here, then LD_LIBRARY_PATH, CC and CXX unset;
# LD_PRELOAD (XALT) is kept
echo "environment: PATH=$PATH"
echo "environment: LD_LIBRARY_PATH=${LD_LIBRARY_PATH-<not set>} CC=${CC-<not set>} CXX=${CXX-<not set>} (unset now)"
echo "environment: LD_PRELOAD=${LD_PRELOAD-<not set>} (kept)"
echo "environment: module list:"
MCODE=0
( set +u; module list ) 2>&1 || MCODE=$?
echo "environment: module list exit $MCODE"
if command -v gcc > /dev/null 2>&1; then
    echo "environment: gcc $(command -v gcc): $(gcc --version 2>&1 | head -n 1)"
else
    echo "environment: gcc not found"
fi
if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "environment: $(scontrol show job "$SLURM_JOB_ID" 2>&1 | grep -o 'AllocTRES=[^ ]*' || echo 'AllocTRES not shown')"
fi
unset LD_LIBRARY_PATH CC CXX
echo "environment after unset: LD_LIBRARY_PATH='${LD_LIBRARY_PATH-}' CC='${CC-}' CXX='${CXX-}'"
# module is a shell function that may read unset variables, hence set +u around it
set +u
if module purge > /dev/null 2>&1; then PURGED=yes; else PURGED=no; fi
set -u
echo "environment: module purge passed: $PURGED"
DROPPED=$(compgen -e | grep -E '^(CONDA_|PIP_|VIRTUAL_ENV$)' || true)
for v in $DROPPED; do
    unset "$v"
done
echo "environment: unset $(echo ${DROPPED:-<none>})"
export PATH="$(dirname "$WANT_PY"):$PATH"
export PYTHONNOUSERSITE=1
echo "environment: PATH=$PATH PYTHONNOUSERSITE=$PYTHONNOUSERSITE"
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_figc_dcheck.py ] || { echo "submit from the repository root (~/soap-cbs-figc)" >&2; exit 1; }
[ $# -eq 0 ] || { echo "usage: todo14_deltaai_check.sbatch (settings in DCHECK_SET, DCHECK_SEED, CAP_MIN, SUBMIT_COMMIT)" >&2; exit 1; }
fail() {
    echo "ERROR: $*" >&2
    exit 1
}
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/soap-cbs-figc" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    fail "the repository is $TOP, not \$HOME/soap-cbs-figc; Figure C jobs run only from there"
fi
ROOT=$WANT

# 0. the inputs (spec 16-2 sec. 6)
SET=${DCHECK_SET:-}
SEED=${DCHECK_SEED:-}
CAP_MIN=${CAP_MIN:-}
SUBMIT_COMMIT=${SUBMIT_COMMIT:-}
case "$SET" in
    main) WANT_SEED=0 WANT_NAME=exp03-todo14-dcheck FIRST=a_300 FIRST_END="status stopped_at exit 0"
          FREE_MIN=60000000000 ;;
    rerun_a) WANT_SEED=1 WANT_NAME=exp03-todo14-dcheck-r1 FIRST=a_full FIRST_END="status finished exit 0"
             FREE_MIN=10000000000 ;;
    *) fail "DCHECK_SET must be main or rerun_a, not '$SET'" ;;
esac
[ "$SEED" = "$WANT_SEED" ] || fail "DCHECK_SEED is '$SEED'; the set $SET runs with seed $WANT_SEED (spec 16-2 sec. 3-6)"
[[ $CAP_MIN =~ ^[1-9][0-9]*$ ]] || fail "CAP_MIN must be the time limit in whole minutes, not '$CAP_MIN'"
[[ $SUBMIT_COMMIT =~ ^[0-9a-f]{40}$ ]] || fail "SUBMIT_COMMIT must be the 40-digit HEAD at submission, not '$SUBMIT_COMMIT'"
# E1's R7: variables that change what torch.compile, TF32, W&B or the imports do are refused, not dropped
LEFT=$(compgen -e | grep -E '^(TORCHDYNAMO_|TORCH_COMPILE_|TORCHINDUCTOR_|NVIDIA_TF32_OVERRIDE$|WANDB_MODE$|PYTHONPATH$)' \
    || true)
[ -z "$LEFT" ] || fail "the job's environment has $(echo $LEFT); unset them in the submitting shell (E1's R7)"
# revision 1: the launcher and plain refuse an inherited TRITON_CACHE_DIR (exit 2), so it is dropped, not refused, to
# keep a value set on the compute node alone from stopping the first sub-run and with it the whole job
if [ -n "${TRITON_CACHE_DIR+set}" ]; then
    echo "environment: TRITON_CACHE_DIR=$TRITON_CACHE_DIR unset (spec 16-2 revision 1)"
fi
for v in $(compgen -e); do  # the sub-runs get the copies' variables from their run files only
    case "$v" in SWEEP_* | MUONH_* | PROBE_* | CMP_* | CUBLAS_WORKSPACE_CONFIG | TRITON_CACHE_DIR) unset "$v" ;; esac
done
[ "${PROJECT-}" = "$WANT_PROJECT" ] || fail "PROJECT is '${PROJECT-}', not $WANT_PROJECT"
# A login node in DRY_RUN, with no SLURM_JOB_ID, has no SLURM_CLUSTER_NAME; only then is the name not checked (as the
# CPUs below)
ARCH=$(uname -m)
[ "$ARCH" = "$WANT_ARCH" ] || fail "uname -m is '$ARCH', not $WANT_ARCH"
if [ -n "${SLURM_CLUSTER_NAME:-}" ]; then
    [ "$SLURM_CLUSTER_NAME" = "$WANT_CLUSTER" ] || fail "SLURM_CLUSTER_NAME is $SLURM_CLUSTER_NAME, not $WANT_CLUSTER"
    echo "cluster: uname -m $ARCH, SLURM_CLUSTER_NAME $SLURM_CLUSTER_NAME"
elif [ -n "${DRY_RUN:-}" ] && [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "DRY_RUN: no SLURM_JOB_ID and no SLURM_CLUSTER_NAME; the cluster's name is not checked (uname -m $ARCH)"
else
    fail "SLURM_CLUSTER_NAME is not set; the cluster cannot be checked"
fi
if [ -n "${SLURM_CPUS_ON_NODE:-}" ]; then
    [ "$SLURM_CPUS_ON_NODE" = "$WANT_CPUS" ] || fail "SLURM_CPUS_ON_NODE is $SLURM_CPUS_ON_NODE, not $WANT_CPUS"
    echo "CPUs $SLURM_CPUS_ON_NODE (SLURM_CPUS_ON_NODE) = $WANT_CPUS"
elif [ -n "${DRY_RUN:-}" ] && [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "DRY_RUN: no SLURM_JOB_ID and no SLURM_CPUS_ON_NODE; the number of CPUs is not checked"
else
    fail "SLURM_CPUS_ON_NODE is not set; the number of CPUs cannot be checked"
fi
PY=$WANT_PY
TORCHRUN=$(dirname "$WANT_PY")/torchrun
MANIFEST=$PROJECT/data/track3/manifest_103.json
DATA=$PROJECT/data/track3/fineweb10B
JOB=${SLURM_JOB_ID:-}
JOB_ID=${JOB:-<jobid>}
JOB_NAME=${SLURM_JOB_NAME:-$WANT_NAME}
[ "$JOB_NAME" = "$WANT_NAME" ] || fail "the job name is '$JOB_NAME'; the set $SET runs as $WANT_NAME"
WORK=$PROJECT/runs/exp03/figc/${JOB_NAME}_j$JOB_ID
DCHECK=("$PY" "$ROOT/scripts/track3_figc_dcheck.py")

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job $JOB_ID ($JOB_NAME) on $(hostname), commit $COMMIT, set $SET, seed $SEED, CAP_MIN $CAP_MIN"

# 1. the tree
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
[ "$COMMIT" = "$SUBMIT_COMMIT" ] \
    || fail "HEAD $COMMIT is not SUBMIT_COMMIT $SUBMIT_COMMIT (the tree moved after the submission); refusing to run"
# 2. third_party and the data
sha256sum -c third_party/modded_nanogpt/SHA256SUMS || fail "third_party/modded_nanogpt differs from SHA256SUMS"
[ -f "$MANIFEST" ] || fail "$MANIFEST is missing"
GOT_MANIFEST_SHA=$(sha256sum "$MANIFEST" | cut -d' ' -f1)
[ "$GOT_MANIFEST_SHA" = "$WANT_MANIFEST_SHA" ] \
    || fail "the SHA-256 of $MANIFEST is $GOT_MANIFEST_SHA, not $WANT_MANIFEST_SHA"
[ -d "$DATA" ] || fail "$DATA is missing"
[ -x "$TORCHRUN" ] || fail "$TORCHRUN is missing"
# 3. the time limit
seconds() {  # Slurm time [D-]H:MM:SS in seconds, or nothing
    if [[ $1 =~ ^(([0-9]+)-)?([0-9]+):([0-9]{2}):([0-9]{2})$ ]]; then
        echo $(( 10#${BASH_REMATCH[2]:-0} * 86400 + 10#${BASH_REMATCH[3]} * 3600 + 10#${BASH_REMATCH[4]} * 60
                 + 10#${BASH_REMATCH[5]} ))
    fi
}
if [ -n "$JOB" ]; then
    LIMIT=$(squeue -h -j "$JOB" -o %l)
    [ "$(seconds "$LIMIT")" = "$((CAP_MIN * 60))" ] || fail "the job's time limit is '$LIMIT', CAP_MIN is $CAP_MIN minutes"
    echo "time limit $LIMIT = CAP_MIN $CAP_MIN min"
elif [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: no SLURM_JOB_ID; the time limit is not checked"
else
    fail "SLURM_JOB_ID is not set (submit with sbatch)"
fi
# 4. the job directory and the free space (E7)
[ ! -e "$WORK" ] || fail "$WORK exists; refusing to run"
AVAIL_KB=$(df -Pk "$PROJECT" | awk 'NR == 2 { print $4 }')
[[ $AVAIL_KB =~ ^[0-9]+$ ]] || fail "df -Pk $PROJECT gave no free space ('$AVAIL_KB')"
[ $((AVAIL_KB * 1024)) -gt "$FREE_MIN" ] \
    || fail "$((AVAIL_KB * 1024)) bytes free under $PROJECT (df), the set $SET needs more than $FREE_MIN"
echo "free under $PROJECT: $((AVAIL_KB * 1024)) bytes (df) > $FREE_MIN bytes for the set $SET"

# 5. what the runs ran on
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
# The types are VERSIONS_PY's (cuDNN an integer, NCCL a string). Only in DRY_RUN with no GPU seen may cuDNN and NCCL
# be unavailable or null, and are then not compared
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
    GPU_NAME="<nvidia-smi name>"
else
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | sed 's/^ *//; s/ *$//')
    [ "$GPU_NAME" = "$WANT_GPU" ] || fail "the GPU is '$GPU_NAME', not $WANT_GPU; refusing to run"
fi

# 6. the commands
GPU_LOG=(nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 30)
subrun_cmd() {  # the command of one sub-run, written into the array CMD: <tool> <run file>
    CMD=(env CUBLAS_WORKSPACE_CONFIG=:4096:8 "$TORCHRUN" --standalone --nproc_per_node=1 "$ROOT/scripts/$1"
         --run-file "$2")
}
if [ -n "${DRY_RUN:-}" ]; then
    # make-runs --part first in a temporary folder whose name ends as a job directory's (_j<digits>), to check the
    # data, the plan file and every run file; removed before the end
    TMP_TOP=$(mktemp -d "${TMPDIR:-/tmp}/figc_dcheck_dry.XXXXXX")
    TMP_WORK=$TMP_TOP/${JOB_NAME}_j${JOB:-0}
    mkdir "$TMP_WORK"
    MCODE=0
    MADE=$("${DCHECK[@]}" make-runs --job-dir "$TMP_WORK" --set "$SET" --seed "$SEED" --part first --data "$DATA" \
        2>&1) || MCODE=$?
    if [ "$MCODE" -ne 0 ]; then
        rm -rf "$TMP_TOP"
        fail "make-runs --part first (exit $MCODE): $(echo "$MADE" | tail -n 1)"
    fi
    echo "DRY_RUN: the sub-runs (made in $TMP_WORK by make-runs --part first, removed at the end):"
    printf '%s\n' "$MADE" | sed 's/^/DRY_RUN:   /'
    for phase in 1 3; do
        while read -r name tool rf rd; do
            [ -n "$name" ] || continue
            subrun_cmd "$tool" "$rf"
            printf 'DRY_RUN: run %s: (cd %q && exec' "$name" "$rd"; printf ' %q' "${CMD[@]}"
            printf ') > %q 2>&1\n' "$rd/console.txt"
        done <<< "$("${DCHECK[@]}" list --job-dir "$TMP_WORK" --phase "$phase")"
        if [ "$phase" = 1 ]; then
            echo "DRY_RUN: then ${DCHECK[*]} make-runs --job-dir $WORK --set $SET --seed $SEED --part second" \
                 "--data $DATA, and phase 2 as listed by list --phase 2"
        fi
    done
    rm -rf "$TMP_TOP"
    echo "DRY_RUN: job dir: $WORK (pip_freeze.txt, gpu_memory.csv: ${GPU_LOG[*]})"
    echo "DRY_RUN: the first sub-run $FIRST must end with '$FIRST_END', else the others are not run"
    echo "DRY_RUN: after the runs: HEAD against SUBMIT_COMMIT $SUBMIT_COMMIT and git status --porcelain empty"
    echo "DRY_RUN: verify: ${DCHECK[*]} verify --job-dir $WORK --out $WORK/dcheck.json --closed-out" \
         "$WORK/dcheck_closed.json --job-id $JOB_ID --job-name $JOB_NAME --commit $COMMIT --gpu <GPU>" \
         "--versions <versions> [--tree-changed <why>]"
    echo "DRY_RUN: nothing was run"
    exit 0
fi
mkdir -p "$PROJECT/runs/exp03/figc"
mkdir "$WORK"
"$PY" -m pip freeze > "$WORK/pip_freeze.txt"
echo "pip freeze sha256 $(sha256sum "$WORK/pip_freeze.txt" | cut -d' ' -f1) ($WORK/pip_freeze.txt)"
"${GPU_LOG[@]}" > "$WORK/gpu_memory.csv" &
GPU_PID=$!
MCODE=0
"${DCHECK[@]}" make-runs --job-dir "$WORK" --set "$SET" --seed "$SEED" --part first --data "$DATA" || MCODE=$?
if [ "$MCODE" -ne 0 ]; then
    kill "$GPU_PID" 2> /dev/null || true
    fail "make-runs --part first exited $MCODE; nothing was run"
fi

# 7. the sub-runs (3-2), the first sub-run's rule and the time limit
STOPPED=0
SKIP=
PID=
on_usr1() {
    STOPPED=1
    echo "USR1: the time limit is 1500 s away; sending SIGTERM to the children of torchrun; no sub-run is started"
    if [ -n "$PID" ]; then
        pkill -TERM -P "$PID" || true
    fi
}
trap on_usr1 USR1
now() {
    date +%Y-%m-%dT%H:%M:%S%z
}
run_phase() {  # the sub-runs of one phase, in order
    local rows name tool rf rd start code st
    # a failing list leaves the phase empty (its sub-runs are then not run, which verify counts) rather than ending
    # the job before verify
    rows=$("${DCHECK[@]}" list --job-dir "$WORK" --phase "$1") || { echo "ERROR: list --phase $1 failed" >&2; rows=; }
    while read -r name tool rf rd; do
        [ -n "$name" ] || continue
        if [ "$STOPPED" = 1 ]; then
            echo "subrun $name not run (time limit)"
            continue
        fi
        if [ -n "$SKIP" ]; then
            echo "subrun $name not run (the first sub-run $FIRST did not end as planned)"
            continue
        fi
        subrun_cmd "$tool" "$rf"
        start=$(now)
        echo "subrun $name start $start"
        (cd "$rd" && exec "${CMD[@]}") > "$rd/console.txt" 2>&1 < /dev/null &
        PID=$!
        code=0
        wait "$PID" || code=$?
        if [ "$STOPPED" = 1 ]; then  # the trap ended the first wait; this one returns torchrun's own exit code
            code=0
            wait "$PID" || code=$?
        fi
        PID=
        st=$("${DCHECK[@]}" status --run-dir "$rd") || st="status unreadable"
        echo "subrun $name start $start end $(now) torchrun exit $code $st"
        if [ "$name" = "$FIRST" ] && [ "$st" != "$FIRST_END" ]; then
            SKIP=1
            echo "subrun $name: not '$FIRST_END'; the other sub-runs are not run (spec 16-2 sec. 3-2, E6)"
        fi
    done <<< "$rows"
}
run_phase 1
if [ "$STOPPED" = 1 ]; then
    echo "make-runs --part second not run (time limit)"
elif [ -n "$SKIP" ]; then
    echo "make-runs --part second not run (the first sub-run $FIRST did not end as planned)"
else
    SCODE=0
    "${DCHECK[@]}" make-runs --job-dir "$WORK" --set "$SET" --seed "$SEED" --part second --data "$DATA" || SCODE=$?
    echo "make-runs --part second exit $SCODE"
fi
run_phase 2
run_phase 3
kill "$GPU_PID" 2> /dev/null || true
wait "$GPU_PID" 2> /dev/null || true
# Not the default action: a USR1 after the last sub-run would kill this shell before verify.
trap 'echo "USR1 after the sub-runs; ignored"' USR1

# 8. after the runs: HEAD and the tree again, as E1's job; a pull while the job ran would put another commit under the
# verdict. Only the stdout of git status is compared, and an exit other than 0 counts as changed
HEAD_AFTER=$(git --no-optional-locks rev-parse HEAD 2> /dev/null) || HEAD_AFTER=unknown
GCODE=0
STATUS_AFTER=$(git --no-optional-locks status --porcelain) || GCODE=$?
WHY=()
[ "$HEAD_AFTER" = "$SUBMIT_COMMIT" ] || WHY+=("HEAD $HEAD_AFTER after the runs, not SUBMIT_COMMIT $SUBMIT_COMMIT")
[ "$GCODE" -eq 0 ] || WHY+=("git status --porcelain failed after the runs (exit $GCODE)")
[ -z "$STATUS_AFTER" ] || WHY+=("git status --porcelain after the runs: $(printf '%s' "$STATUS_AFTER" | tr '\n' ';')")
TREE=()
if [ ${#WHY[@]} -gt 0 ]; then
    NOTE=$(printf '%s; ' "${WHY[@]}")
    NOTE=${NOTE%; }
    echo "WARNING: $NOTE; every check is unconfirmed" >&2
    TREE=(--tree-changed "$NOTE")
fi
# 9. the verdict
VCODE=0
"${DCHECK[@]}" verify --job-dir "$WORK" --out "$WORK/dcheck.json" --closed-out "$WORK/dcheck_closed.json" \
    --job-id "$JOB_ID" --job-name "$JOB_NAME" --commit "$COMMIT" --gpu "$GPU_NAME" --versions "$VERSIONS" \
    ${TREE[@]+"${TREE[@]}"} || VCODE=$?
echo "job exit $VCODE (verify)"
exit "$VCODE"
