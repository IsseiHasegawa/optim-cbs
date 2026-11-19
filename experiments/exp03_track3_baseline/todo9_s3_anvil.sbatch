#!/bin/bash
#SBATCH --partition=ai
#SBATCH --account=cis261753-ai
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# --- expected values (spec 11-4c sec. 6: those of todo12_anvil_train.sbatch) ---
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
# --- end of expected values ---
# exp03 stream M stage 3 on Anvil AI (todo/todo9.md stage 3), spec 11-4c sec. 6: one job runs the runs of its job file
# ($PROJECT/runs/exp03/s3_jobs/<NN>.json, written by todo9_s3_anvil_submit.sh) one after the other, each in its own
# torchrun process with its own SWEEP_OUT and ledger (scripts/track3_muonh_s3_ledger.py run-*): the stage-3 copy
# (scripts/track3_sweep37_adapt.py) for adapt_up, adapt_s1, simple, rep_up, nocal_up and nocal_s1, stage 2's copy
# (scripts/track3_sweep37_tuned.py) for fixed, every run in the normal mode.
# The submit gives --job-name=exp03-todo9-s3-b<NN> or exp03-todo9-s3-fixed-mu<level>-<a|b>[-r<n>] (revision 2
# D-b), --time=<CAP_H>:00:00, --comment="<HEAD> s3 <NN>" and --export=ALL,S3_JOB_FILE,S3_JOB_SHA256,SUBMIT_COMMIT,CAP_H.
# The Anvil lines are todo12_anvil_train.sbatch's (spec 14-5 sec. 4-1): the #SBATCH lines above; LD_LIBRARY_PATH, CC
# and CXX written to this log and unset (LD_PRELOAD, XALT, kept and written); $PROJECT, the CPUs and $PROJECT/wandb
# checked; the manifest's SHA-256; the versions, pip freeze's SHA-256 and the GPU's name compared with the values above
# before anything is made.
# Checks before anything is made: the job file's SHA-256 is S3_JOB_SHA256 and its fields and types are sec. 7 item 8's
# (track3_muonh_s3_ledger.py job-check), CAP_H is the job file's (ceil of the sum of the runs' caps / 3600); HEAD is
# SUBMIT_COMMIT; the tree is $HOME/soap-cbs-s3 or $HOME/soap-cbs-s3-<first 7 digits of SUBMIT_COMMIT> and clean;
# third_party/modded_nanogpt against SHA256SUMS; the SHA-256 of CODE_FILES_S3 (RUN1_SAME among them) are the job file's
# (the values the submit checked); TORCHDYNAMO_*, TORCH_COMPILE_*, TORCHINDUCTOR_*, NVIDIA_TF32_OVERRIDE, WANDB_MODE and
# PYTHONPATH are refused; SWEEP_*, PROBE_*, MUONH_* and CUBLAS_WORKSPACE_CONFIG of the submitting shell are dropped; the
# time limit is CAP_H; nvidia-smi's memory and clock queries as todo9_s3_check.sbatch's.
# The job directory $PROJECT/runs/exp03/<job name>_j<jobid>/ (C12) is every run's cwd: data/fineweb10B ->
# $PROJECT/data/track3/fineweb10B, logs/ (the Track 3 logs), job_file.json (the job file's copy), pip_freeze.txt; each
# run has <job dir>/<label>/ with sweep/, closed.tgz, console.txt, stderr.txt, gpu_memory.csv (every 30 s),
# gpu_clock.csv (every second), inductor_cache/, triton_cache/ and, for fixed, s2_check.json and blind_check.json.
# Per run, in the job file's order: if the time left (CAP_H and the job's elapsed time) is shorter than the run's cap,
# that run and the ones after it are not started and get no ledger (the plan counts them as not finished); else the
# ledger's run-start, the copy, run-finish, for fixed the checks of stage 2's runs (track3_muonh_s2_check.py into
# s2_check.json, track3_muonh_blind_check.py into blind_check.json), closed.tgz and W&B (the stage-3 copy: the ledger's
# run-upload; fixed: upload_track3_muonh_wandb.py with s2_check.json, as stage 2's). A run that fails does not stop the
# next one (its ledger says why); a run whose ledger cannot be started is skipped. On USR1 (300 s before the time
# limit) the children of torchrun get SIGTERM and no further run is started. Last, whether the working tree is still
# clean goes to every ledger. Exit 0 only if every run is complete.
# DRY_RUN=1 CAP_H=<h> S3_JOB_FILE=... S3_JOB_SHA256=... SUBMIT_COMMIT=... SLURM_SUBMIT_DIR=$PWD bash
# experiments/exp03_track3_baseline/todo9_s3_anvil.sbatch runs the checks and prints each run's commands and settings;
# it makes no ledger, no directory and runs nothing.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
echo "environment: PATH=$PATH"
echo "environment: LD_LIBRARY_PATH=${LD_LIBRARY_PATH-<not set>} CC=${CC-<not set>} CXX=${CXX-<not set>} (unset now)"
echo "environment: LD_PRELOAD=${LD_PRELOAD-<not set>} (kept)"
echo "environment: module list:"
MCODE=0
( set +u; module list ) 2>&1 || MCODE=$?
echo "environment: module list exit $MCODE"
if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "environment: $(scontrol show job "$SLURM_JOB_ID" 2>&1 | grep -o 'AllocTRES=[^ ]*' || echo 'AllocTRES not shown')"
fi
unset LD_LIBRARY_PATH CC CXX
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_muonh_s3_ledger.py ] || { echo "submit from the repository root (~/soap-cbs-s3)" >&2; exit 1; }
[ $# -eq 0 ] || { echo "usage: todo9_s3_anvil.sbatch (S3_JOB_FILE, S3_JOB_SHA256, SUBMIT_COMMIT, CAP_H)" >&2; exit 1; }
fail() {
    echo "ERROR: $*" >&2
    exit 1
}

# 0. the inputs
JOB_FILE=${S3_JOB_FILE:-}
JOB_SHA=${S3_JOB_SHA256:-}
SUBMIT_COMMIT=${SUBMIT_COMMIT:-}
CAP_H=${CAP_H:-}
[ -f "$JOB_FILE" ] || fail "S3_JOB_FILE '$JOB_FILE' is not a file"
[[ $JOB_SHA =~ ^[0-9a-f]{64}$ ]] || fail "S3_JOB_SHA256 must be the job file's SHA-256, not '$JOB_SHA'"
[[ $SUBMIT_COMMIT =~ ^[0-9a-f]{40}$ ]] || fail "SUBMIT_COMMIT must be the 40-digit HEAD at submission, not '$SUBMIT_COMMIT'"
[[ $CAP_H =~ ^[1-9][0-9]*$ ]] || fail "CAP_H must be the time limit in whole hours, not '$CAP_H'"
TOP=$(git rev-parse --show-toplevel)
TOP_REAL=$(cd "$TOP" && pwd -P)
OK_TREE=
for d in "$HOME/soap-cbs-s3" "$HOME/soap-cbs-s3-${SUBMIT_COMMIT:0:7}"; do
    WANT=$(cd "$d" 2> /dev/null && pwd -P || true)
    [ -n "$WANT" ] && [ "$TOP_REAL" = "$WANT" ] && OK_TREE=1
done
[ -n "$OK_TREE" ] || fail "the repository is $TOP, not \$HOME/soap-cbs-s3 or \$HOME/soap-cbs-s3-${SUBMIT_COMMIT:0:7} (C1)"
LEFT=$(compgen -e | grep -E '^(TORCHDYNAMO_|TORCH_COMPILE_|TORCHINDUCTOR_|NVIDIA_TF32_OVERRIDE$|WANDB_MODE$|PYTHONPATH$)' \
    || true)
[ -z "$LEFT" ] || fail "the job's environment has $(echo $LEFT); unset them in the submitting shell"
for v in $(compgen -e); do
    case "$v" in SWEEP_* | PROBE_* | MUONH_* | CUBLAS_WORKSPACE_CONFIG) unset "$v" ;; esac
done
[ "${PROJECT-}" = "$ANVIL_PROJECT" ] || fail "PROJECT is '${PROJECT-}', not $ANVIL_PROJECT"
if [ -n "${SLURM_CPUS_ON_NODE:-}" ]; then
    [ "$SLURM_CPUS_ON_NODE" = "$WANT_CPUS" ] || fail "SLURM_CPUS_ON_NODE is $SLURM_CPUS_ON_NODE, not $WANT_CPUS"
    echo "CPUs $SLURM_CPUS_ON_NODE (SLURM_CPUS_ON_NODE) = $WANT_CPUS"
elif [ -n "${DRY_RUN:-}" ] && [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "DRY_RUN: no SLURM_JOB_ID and no SLURM_CPUS_ON_NODE; the number of CPUs is not checked"
else
    fail "SLURM_CPUS_ON_NODE is not set; the number of CPUs cannot be checked"
fi
[ -d "$PROJECT/wandb" ] || fail "$PROJECT/wandb is not a directory; create it before submitting"
PY=$PROJECT/envs/soap/bin/python
TORCHRUN=$PROJECT/envs/soap/bin/torchrun
MANIFEST=$PROJECT/data/track3/manifest_103.json
DATA=$PROJECT/data/track3/fineweb10B
LEDGER_DIR=$PROJECT/ledger/runs
JOB=${SLURM_JOB_ID:-}
JOB_ID=${JOB:-<jobid>}
JOB_NAME=${SLURM_JOB_NAME:-}
if [ -z "${DRY_RUN:-}" ] || [ -n "$JOB_NAME" ]; then
    [[ $JOB_NAME =~ ^exp03-todo9-s3-(b[0-9]{2,}|fixed-mu(0929|0975)-(a|b)(-r[1-9][0-9]*)?)$ ]] \
        || fail "the job name is '$JOB_NAME', not exp03-todo9-s3-b<NN> or exp03-todo9-s3-fixed-mu<level>-<a|b>[-r<n>]"
else
    JOB_NAME="exp03-todo9-s3-<name>"
fi
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
led() {
    "$PY" scripts/track3_muonh_s3_ledger.py "$@"
}

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job $JOB_ID ($JOB_NAME) on $(hostname), commit $COMMIT, CAP_H $CAP_H h, job file $JOB_FILE"

# 1. the tree, the code and the data
command -v pkill > /dev/null || fail "pkill is not found; USR1 could not stop torchrun, nothing is made"
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
[ "$COMMIT" = "$SUBMIT_COMMIT" ] \
    || fail "HEAD $COMMIT is not SUBMIT_COMMIT $SUBMIT_COMMIT (the tree moved after the submission); refusing to run"
sha256sum -c third_party/modded_nanogpt/SHA256SUMS || fail "third_party/modded_nanogpt differs from SHA256SUMS"
[ -f "$MANIFEST" ] || fail "$MANIFEST is missing"
GOT_MANIFEST_SHA=$(sha256sum "$MANIFEST" | cut -d' ' -f1)
[ "$GOT_MANIFEST_SHA" = "$WANT_MANIFEST_SHA" ] || fail "the SHA-256 of $MANIFEST is $GOT_MANIFEST_SHA, not $WANT_MANIFEST_SHA"
[ -d "$DATA" ] || fail "$DATA is missing"
[ -x "$TORCHRUN" ] || fail "$TORCHRUN is missing"
# The job file's SHA-256, fields and types (sec. 7 item 8), CAP_H, and CODE_FILES_S3 against the job file's values
CHECKED=$(led job-check --job-file "$JOB_FILE" --sha256 "$JOB_SHA" --cap-h "$CAP_H") \
    || fail "the job file or the code is refused (job-check above); refusing to run"
RUNS=()
while read -r i label role cap copy; do
    RUNS+=("$i $label $role $cap $copy")
done <<< "$(printf '%s\n' "$CHECKED" | tail -n +2)"
echo "job file: ${#RUNS[@]} runs, $(printf '%s\n' "$CHECKED" | head -n 1)"
seconds() {  # Slurm time [D-]H:MM:SS in seconds, or nothing
    if [[ $1 =~ ^(([0-9]+)-)?([0-9]+):([0-9]{2}):([0-9]{2})$ ]]; then
        echo $(( 10#${BASH_REMATCH[2]:-0} * 86400 + 10#${BASH_REMATCH[3]} * 3600 + 10#${BASH_REMATCH[4]} * 60
                 + 10#${BASH_REMATCH[5]} ))
    fi
}
if [ -n "$JOB" ]; then
    LIMIT=$(squeue -h -j "$JOB" -o %l)
    [ "$(seconds "$LIMIT")" = "$((CAP_H * 3600))" ] || fail "the job's time limit is '$LIMIT', CAP_H is $CAP_H hours"
    echo "time limit $LIMIT = CAP_H $CAP_H h"
elif [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: no SLURM_JOB_ID; the time limit is not checked"
else
    fail "SLURM_JOB_ID is not set (submit with sbatch)"
fi

# 2. what the job runs on (todo12_anvil_train.sbatch's comparison)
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
print("versions = the expected values (spec 11-4c sec. 6)")
'
COMPARED=$("$PY" -c "$COMPARE_PY" "$VERSIONS" "$WANT_TORCH" "$WANT_CUDA" "$WANT_CUDNN" "$WANT_NCCL" "$WANT_TRITON" \
    "$LENIENT") || fail "${COMPARED:-the versions cannot be compared}; refusing to run"
echo "$COMPARED"
PIP_SHA=$("$PY" -m pip freeze | sha256sum | cut -d' ' -f1)
[ "$PIP_SHA" = "$WANT_PIP_SHA" ] || fail "the SHA-256 of pip freeze is $PIP_SHA, not $WANT_PIP_SHA; refusing to run"
echo "pip freeze sha256 $PIP_SHA = the expected value"
# As todo9_s3_check.sbatch: the four fields of each query must be read, or nothing is made.
MEM_QUERY=timestamp,memory.used,memory.total,utilization.gpu  # the 4 fields track3_ledger.gpu_memory reads
CLOCK_QUERY=timestamp,clocks.sm,temperature.gpu,power.draw
smi_fields() {  # smi_fields <query> <awk test of field i>: one answer, the query's number of fields, each tested
    local out n
    n=$(awk -F, '{ print NF }' <<< "$1")
    out=$(nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits 2>&1) || { printf '%s\n' "$out"; return 2; }
    printf '%s\n' "$out"
    ! grep -q "not a valid field" <<< "$out" || return 2  # a name this nvidia-smi does not accept
    awk -F, -v n="$n" "
        NF != n { bad = 1 }
        { for (i = 2; i <= NF; i++) { v = \$i; gsub(/^[ \\t]+|[ \\t]+\$/, \"\", v); if (!($2)) bad = 1 } }
        END { exit bad || NR == 0 }" <<< "$out"
}
NUMBER='v ~ /^-?[0-9]+(\.[0-9]+)?$/'
smi_check() {  # smi_check <query>: stops the job unless every field after the timestamp is a number
    local out
    if ! out=$(smi_fields "$1" "$NUMBER"); then
        echo "ERROR: nvidia-smi --query-gpu=$1 did not give $(awk -F, '{ print NF }' <<< "$1") fields with numbers" \
             "after the timestamp; nothing is made. It gave:" >&2
        printf '%s\n' "$out" >&2
        exit 1
    fi
    echo "nvidia-smi --query-gpu=$1: $out"
}
CLOCK_LOG_QUERY=$CLOCK_QUERY
GPU_TRIED=()
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: nvidia-smi is not asked; the job asks --query-gpu=$MEM_QUERY and --query-gpu=$CLOCK_QUERY once" \
         "each and stops unless every field after the timestamp is a number, then tries" \
         "$CLOCK_QUERY,power.limit,clocks_event_reasons.active (clocks_throttle_reasons.active if that name is not" \
         "accepted) and records the four fields only if the answer is not numbers and 0x..."
    CLOCK_LOG_QUERY="<decided at the job's start>"
    GPU_NAME="<nvidia-smi name>" GPU_MEM="<memory.total>" GPU_DRIVER="<driver_version>"
else
    smi_check "$MEM_QUERY"
    smi_check "$CLOCK_QUERY"
    EXTRA_TEST="(i <= 4 && $NUMBER) || (i == 5 && $NUMBER) || (i == 6 && v ~ /^0x[0-9a-fA-F]+\$/)"
    for reasons in clocks_event_reasons.active clocks_throttle_reasons.active; do
        q=$CLOCK_QUERY,power.limit,$reasons
        rc=0
        out=$(smi_fields "$q" "$EXTRA_TEST") || rc=$?
        if [ "$rc" = 2 ]; then
            GPU_TRIED+=("$reasons:not accepted")
            echo "nvidia-smi --query-gpu=$q is not accepted: $out"
            continue
        fi
        if [ "$rc" = 0 ]; then
            GPU_TRIED+=("$reasons:ok")
            CLOCK_LOG_QUERY=$q
            echo "nvidia-smi --query-gpu=$q: $out (gpu_clock.csv records these fields)"
        else
            GPU_TRIED+=("$reasons:not numbers and 0x")
            echo "nvidia-smi --query-gpu=$q gave '$out', not numbers and 0x...; gpu_clock.csv records the four fields"
        fi
        break
    done
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    IFS=, read -r GPU_NAME GPU_MEM GPU_DRIVER <<< "$(nvidia-smi --query-gpu=name,memory.total,driver_version \
        --format=csv,noheader | head -n 1)"
    GPU_NAME=$(echo "$GPU_NAME" | sed 's/^ *//; s/ *$//')
    GPU_MEM=$(echo "$GPU_MEM" | sed 's/^ *//; s/ *$//')
    GPU_DRIVER=$(echo "$GPU_DRIVER" | sed 's/^ *//; s/ *$//')
    [ "$GPU_NAME" = "$WANT_GPU" ] || fail "the GPU is '$GPU_NAME', not $WANT_GPU; refusing to run"
fi
TRIED=$(IFS=,; echo "${GPU_TRIED[*]+${GPU_TRIED[*]}}")
WORK=$PROJECT/runs/exp03/${JOB_NAME}_j$JOB_ID
[ ! -e "$WORK" ] || fail "$WORK exists; refusing to run"
for r in "${RUNS[@]}"; do
    read -r _ label _ _ _ <<< "$r"
    RID=$(led run-rid --label "$label" --job-id "$JOB_ID")
    [ ! -e "$LEDGER_DIR/$RID.json" ] || fail "$LEDGER_DIR/$RID.json exists; refusing to run"
done
GPU_MEM_LOG=(nvidia-smi --query-gpu=$MEM_QUERY --format=csv,noheader,nounits -l 30)
GPU_CLOCK_LOG=(nvidia-smi --query-gpu=$CLOCK_LOG_QUERY --format=csv,noheader,nounits -l 1)

# 3. each run's settings (sec. 3, from the job file) and commands
run_env() {  # run_env <index> <label>: fills ENV
    local line
    ENV=()
    while IFS= read -r line; do
        ENV+=("$line")
    done <<< "$(led run-env --job-file "$JOB_FILE" --index "$1" --run-dir "$WORK/$2")"
}
start_cmd() {  # start_cmd <index> <label>: fills START
    local e
    START=("$PY" scripts/track3_muonh_s3_ledger.py run-start --ledger-dir "$LEDGER_DIR" --index "$1"
           --job-file "$JOB_FILE" --job-sha256 "$JOB_SHA" --job-id "$JOB_ID" --job-name "$JOB_NAME"
           --run-dir "$WORK/$2" --commit "$COMMIT" --submit-commit "$SUBMIT_COMMIT" --gpu-model "$GPU_NAME"
           --gpu-memory "$GPU_MEM" --gpu-driver "$GPU_DRIVER" --manifest "$MANIFEST" --versions "$VERSIONS"
           --pip-freeze "$WORK/pip_freeze.txt" --host "$(hostname)" --cap-h "$CAP_H"
           --gpu-clock-query "$CLOCK_LOG_QUERY" --gpu-tried "$TRIED" --inductor-cache-dir "$WORK/$2/inductor_cache"
           --triton-cache-dir "$WORK/$2/triton_cache")
    for e in "${ENV[@]}"; do
        START+=(--env "$e")
    done
}
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: job dir $WORK, data/fineweb10B -> $DATA, job_file.json (a copy of $JOB_FILE), pip_freeze.txt"
    for r in "${RUNS[@]}"; do
        read -r i label role cap copy <<< "$r"
        run_env "$i" "$label"
        start_cmd "$i" "$label"
        printf 'DRY_RUN: %s ledger:' "$label"; printf ' %q' "${START[@]}"; echo
        # Nothing after the copy's path: with no argument the code runs one trial (num_trials, #37 line 257).
        printf 'DRY_RUN: %s run (%s, cap %s s): cd %q && env' "$label" "$role" "$cap" "$WORK"
        printf ' %q' "${ENV[@]}" "$TORCHRUN" --standalone --nproc_per_node=1 "$PWD/$copy"
        echo " > $WORK/$label/console.txt 2> $WORK/$label/stderr.txt &"
        if [ "$role" = fixed ]; then
            echo "DRY_RUN: $label after: run-finish, track3_muonh_s2_check.py > $WORK/$label/s2_check.json," \
                 "track3_muonh_blind_check.py --out $WORK/$label/blind_check.json, run-record, run-close," \
                 "upload_track3_muonh_wandb.py --attach $WORK/$label/s2_check.json"
        else
            echo "DRY_RUN: $label after: run-finish, run-close, run-upload"
        fi
    done
    echo "DRY_RUN: gpu per run: ${GPU_MEM_LOG[*]} > <run dir>/gpu_memory.csv; ${GPU_CLOCK_LOG[*]} >" \
         "<run dir>/gpu_clock.csv (until its torchrun ends)"
    echo "DRY_RUN: before each run: not started if CAP_H x 3600 - the elapsed seconds < its cap"
    echo "DRY_RUN: last, git status --porcelain must still be empty (written to every ledger)"
    echo "DRY_RUN: nothing was run"
    exit 0
fi
# The job directory before any ledger, so that no ledger says running for a job that failed to set it up; the ledger
# reads the reserved shards' headers through its data link.
mkdir -p "$WORK/data"
ln -s "$DATA" "$WORK/data/fineweb10B"
cp "$JOB_FILE" "$WORK/job_file.json"
"$PY" -m pip freeze > "$WORK/pip_freeze.txt"
echo "pip freeze sha256 $(sha256sum "$WORK/pip_freeze.txt" | cut -d' ' -f1) ($WORK/pip_freeze.txt)"

# 4. the runs; 5. the time limit
STOPPED=0
PID=
send_term() {  # torchrun's children (the worker), or torchrun itself while it has none
    if [ -z "$PID" ]; then
        echo "USR1: no copy is running; nothing is sent"
    elif pkill -TERM -P "$PID"; then
        echo "USR1: SIGTERM sent to the children of torchrun ($PID)"
    else
        echo "USR1: torchrun ($PID) has no child; SIGTERM sent to torchrun"
        kill -TERM "$PID" 2> /dev/null || true
    fi
}
on_usr1() {
    STOPPED=1
    echo "USR1: the time limit is 300 s away; no further run is started"
    send_term
}
trap on_usr1 USR1
RIDS=()
ALL_COMPLETE=1
LEFT_OUT=0
for r in "${RUNS[@]}"; do
    read -r i label role cap copy <<< "$r"
    RUN=$WORK/$label
    LEFT_S=$((CAP_H * 3600 - SECONDS))
    if [ "$STOPPED" = 1 ] || [ "$LEFT_OUT" = 1 ] || [ "$LEFT_S" -lt "$cap" ]; then
        echo "----- $label: not started (time left $LEFT_S s, its cap $cap s, stopped by USR1: $STOPPED); no ledger"
        LEFT_OUT=1
        ALL_COMPLETE=0
        continue
    fi
    mkdir -p "$RUN"
    run_env "$i" "$label"
    start_cmd "$i" "$label"
    RID=$(led run-rid --label "$label" --job-id "$JOB")
    echo "----- $label ($RID): $role, $copy, cap $cap s, time left $LEFT_S s"
    if ! "${START[@]}"; then
        echo "ERROR: the ledger of $label could not be started; the run is skipped" >&2
        ALL_COMPLETE=0
        continue
    fi
    RIDS+=("$RID $role $label")
    if [ "$STOPPED" = 1 ]; then  # USR1 during the start
        led run-finish --run-id "$RID" --ledger-dir "$LEDGER_DIR" --not-started \
            || echo "ERROR: run-finish --not-started of $RID failed; the ledger may still say running" >&2
        ALL_COMPLETE=0
        continue
    fi
    "${GPU_MEM_LOG[@]}" > "$RUN/gpu_memory.csv" &
    MEM_PID=$!
    "${GPU_CLOCK_LOG[@]}" > "$RUN/gpu_clock.csv" &
    CLOCK_PID=$!
    # Nothing after the copy's path: with no argument the code runs one trial (num_trials, #37 line 257). The path is
    # made here, at the repository root: inside the subshell $PWD is the job directory.
    CMD=("$TORCHRUN" --standalone --nproc_per_node=1 "$PWD/$copy")
    (cd "$WORK" && exec env "${ENV[@]}" "${CMD[@]}") > "$RUN/console.txt" 2> "$RUN/stderr.txt" &
    PID=$!
    # A USR1 while the line above ran found PID empty and sent nothing; the copy is running now, so send it here.
    [ "$STOPPED" = 0 ] || send_term
    code_=0
    wait "$PID" || code_=$?
    if [ "$STOPPED" = 1 ]; then  # the trap ended the first wait; this one returns torchrun's own exit code
        code_=0
        wait "$PID" || code_=$?
    fi
    PID=
    kill "$MEM_PID" "$CLOCK_PID" 2> /dev/null || true
    wait "$MEM_PID" 2> /dev/null || true
    wait "$CLOCK_PID" 2> /dev/null || true
    echo "----- $label: torchrun exit $code_ (stopped by the time limit: $STOPPED)"
    FINISH=("$PY" scripts/track3_muonh_s3_ledger.py run-finish --run-id "$RID" --ledger-dir "$LEDGER_DIR"
            --torchrun-exit "$code_")
    [ "$STOPPED" = 0 ] || FINISH+=(--stopped-cap)
    fcode=0
    RESULT=$("${FINISH[@]}") || fcode=$?
    echo "$RESULT"
    if [ "$fcode" -ne 0 ]; then
        echo "ERROR: run-finish of $RID failed (exit $fcode); the ledger may still say running" >&2
        ALL_COMPLETE=0
        continue
    fi
    read -r _ _ status <<< "$RESULT"
    [ "$status" = complete ] || ALL_COMPLETE=0
    if [ "$role" = fixed ]; then  # stage 2's checks of a run (todo9_s2_run.sbatch)
        kcode=0
        "$PY" scripts/track3_muonh_s2_check.py "$RUN/sweep" --ledger "$LEDGER_DIR/$RID.json" > "$RUN/s2_check.json" \
            || kcode=$?
        bcode=0
        "$PY" scripts/track3_muonh_blind_check.py "$RUN/sweep" --out "$RUN/blind_check.json" || bcode=$?
        echo "track3_muonh_s2_check.py exit $kcode, track3_muonh_blind_check.py exit $bcode (recorded)"
        led run-record --run-id "$RID" --ledger-dir "$LEDGER_DIR" --check-exit "$kcode" \
            --check-path "$RUN/s2_check.json" --blind-exit "$bcode" --blind-path "$RUN/blind_check.json" \
            || echo "WARNING: the checks' exits could not be written to $RID" >&2
    fi
    led run-close --run-id "$RID" --ledger-dir "$LEDGER_DIR" \
        || echo "WARNING: closed.tgz of $RID was not made; make it by hand before copying anything" >&2
    if [ "$role" = fixed ]; then
        "$PY" scripts/upload_track3_muonh_wandb.py "$LEDGER_DIR/$RID.json" --attach "$RUN/s2_check.json" \
            || echo "WARNING: W&B upload of $RID failed; see wandb_status in its ledger, upload again later" >&2
    else
        led run-upload --run-id "$RID" --ledger-dir "$LEDGER_DIR" \
            || echo "WARNING: W&B upload of $RID failed; see wandb_status in its ledger, upload again later" >&2
    fi
done
# Not the default action: a USR1 that comes after the last torchrun would kill this shell before the ledgers are done.
trap 'echo "USR1 after the runs; ignored"' USR1

# 6. the working tree, as at the start
END_STATUS=$(git --no-optional-locks status --porcelain)
CLEAN=yes
if [ -n "$END_STATUS" ] || [ "$(git --no-optional-locks rev-parse HEAD)" != "$SUBMIT_COMMIT" ]; then
    CLEAN=no
    echo "WARNING: the working tree is not clean or HEAD moved at the end of the job:" >&2
    echo "$END_STATUS" >&2
fi
for x in ${RIDS[@]+"${RIDS[@]}"}; do
    read -r RID _ _ <<< "$x"
    led run-record --run-id "$RID" --ledger-dir "$LEDGER_DIR" --tree-clean-at-end "$CLEAN" \
        || echo "WARNING: tree_clean_at_end could not be written to $RID" >&2
done
exit $((1 - ALL_COMPLETE))
