#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
# exp02 probe 9A: the cost and variance job of one method on pilot checkpoints (spec 9-1 sec. 4.7, 6 and 13).
# Submitted by probe_9a_submit.sh as
#   sbatch --job-name exp02-probe-9A-<method> --time <cap + 15 min> probe_9a.sbatch <method>
# A DRY_RUN by hand, from the repository root:
#   DRY_RUN=1 SLURM_SUBMIT_DIR=$PWD bash experiments/exp02_probe/probe_9a.sbatch <method>
# (Slurm sets SLURM_SUBMIT_DIR in a job; without it the script stops at its first line.)
# Before anything runs (each check stops the job): a clean tree and kl_opt.py present (exit 1), scripts/ and
# third_party/ equal to f54abb7 and experiments/exp01_pilot/p3c7_runs.py (the source of the GPU T2 arguments) equal to
# 5aa8058 (exit 2), every checkpoint of probe_9a_runs.py checkpoints present (exit 2), no output directory
# $PROJECT/exp02/probe9A/<job id> yet (exit 1). Then the line "checks passed: ...". Printed for the record:
# the job's TORCH*, TRITON* and CUBLAS* environment ("environ begin", "environ NAME=VALUE", "environ end").
# Every process runs with TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES=0 (spec 9-1 sec. 4.4); the GPU T2 runs and process 2
# also with CUBLAS_WORKSPACE_CONFIG=:4096:8 (deterministic mode), process 1 with it removed (env -u). The order (spec
# 9-1 sec. 6, 7), each step printed as "cmd <label>: env <environment> <command>" and then "<label> exit <code>":
#   1. the two GPU T2 train.py runs (R1 resumed at 350 and 375 for one update), labels "t2 u350" and "t2 u375";
#   2. process 2 (probe_9a.py --process 2), only if both runs exited 0, label "process 2";
#   3. process 1, only if process 2 exited 0, label "process 1"; otherwise "process 1 not started: process 2 did not
#      pass" and the job exits 3.
# Each output also goes to <out>/t2u<u>.log or <out>/process<N>.log. At the end "V8: <n> 'torch._dynamo hit config'
# line(s) in the logs of this job's processes". Exit 0 only if every step exited 0 and V8 found no line, else 1 (3 when
# process 1 did not start). DRY_RUN=1 makes the checks and prints the commands with their environment; it runs none of
# them and creates no file or directory. logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
usage() {
    echo "usage: sbatch --job-name exp02-probe-9A-<method> --time <time> $0 <method>" >&2
    echo "  (by hand: DRY_RUN=1 SLURM_SUBMIT_DIR=\$PWD bash $0 <method>)" >&2
    exit 1
}
[ $# -eq 1 ] || usage
METHOD=$1
case "$METHOD" in adamw | soap | muon | klsoap) ;; *) usage ;; esac
NAME=exp02-probe-9A-$METHOD
if [ -z "${DRY_RUN:-}" ] && [ "${SLURM_JOB_NAME:-}" != "$NAME" ]; then
    echo "ERROR: job name '${SLURM_JOB_NAME:-}' is not $NAME; submit with probe_9a_submit.sh" >&2
    exit 1
fi
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
PY=$PROJECT/envs/soap/bin/python
DIR=experiments/exp02_probe
JOBID=${SLURM_JOB_ID:-<jobid>}
START=$(date +%s)  # probe_9a.py counts the job's cap from here
OUT=$PROJECT/exp02/probe9A/$JOBID
DET=CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES=0

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job $JOBID on $(hostname), commit $COMMIT, method $METHOD"
[ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
if [ ! -f third_party/kl_opt.py ]; then
    echo "ERROR: third_party/kl_opt.py missing; fetch it with: $PY scripts/fetch_kl_opt.py" >&2
    exit 1
fi
if ! git --no-optional-locks diff --quiet f54abb7 -- scripts third_party; then
    echo "ERROR: scripts/ or third_party/ differ from f54abb7; refusing to run" >&2
    exit 2
fi
if ! git --no-optional-locks diff --quiet 5aa8058 -- experiments/exp01_pilot/p3c7_runs.py; then
    echo "ERROR: experiments/exp01_pilot/p3c7_runs.py differs from 5aa8058; refusing to run" >&2
    exit 2
fi
if ! CKPTS=$("$PY" "$DIR/probe_9a_runs.py" checkpoints "$METHOD"); then
    echo "ERROR: probe_9a_runs.py checkpoints failed" >&2
    exit 1
fi
while IFS= read -r path; do
    if [ ! -f "$path" ]; then
        echo "ERROR: checkpoint $path is missing; refusing to run" >&2
        exit 2
    fi
    echo "checkpoint $path"
done <<< "$CKPTS"
if [ -e "$OUT" ]; then
    echo "ERROR: $OUT exists; refusing to run" >&2
    exit 1
fi
echo "checks passed: tree clean, kl_opt.py present, scripts/ and third_party/ equal to f54abb7, p3c7_runs.py equal to" \
     "5aa8058, the checkpoints present"
[ -n "${DRY_RUN:-}" ] || mkdir -p "$WANDB_DIR" "$OUT"

echo "environ begin"
env | LC_ALL=C sort | grep -E '^(TORCH|TRITON|CUBLAS)' | sed 's/^/environ /' || true
echo "environ end"

lines() {  # lines <array name> <command ...>: the command's output lines into the array; exit 1 if it fails
    local name=$1 out
    shift
    if ! out=$("$@"); then
        echo "ERROR: $* failed" >&2
        exit 1
    fi
    eval "$name=()"
    while IFS= read -r line; do
        eval "$name+=(\"\$line\")"
    done <<< "$out"
}

step() {  # step <label> <log name> det|run <command ...>: prints, runs with its output also in the log
    local label=$1 log=$2 code=0 environment
    if [ "$3" = det ]; then
        environment=("$DET")  # deterministic mode
    else
        environment=(-u CUBLAS_WORKSPACE_CONFIG)  # the run's mode
    fi
    shift 3
    if [ -n "${DRY_RUN:-}" ]; then
        printf 'DRY_RUN: %s: env' "$label"
        printf ' %q' "${environment[@]}" "$@"
        echo
        return 0
    fi
    printf 'cmd %s: env' "$label"; printf ' %q' "${environment[@]}" "$@"; echo
    env "${environment[@]}" "$@" < /dev/null 2>&1 | tee "$OUT/$log" || code=$?
    echo "$label exit $code"
    return "$code"
}

T2_OK=1
for u in 350 375; do
    lines CMD "$PY" "$DIR/probe_9a_runs.py" t2argv "$METHOD" "$u" "$JOBID"
    step "t2 u$u" "t2u$u.log" det "${CMD[@]}" || T2_OK=0
done
P2=1
lines CMD "$PY" "$DIR/probe_9a_runs.py" argv 2 "$METHOD" "$JOBID" "$START"
if [ "$T2_OK" -eq 1 ]; then
    step "process 2" process2.log det "${CMD[@]}" && P2=0
else
    echo "process 2 skipped: a GPU T2 train.py run failed"
fi
lines CMD "$PY" "$DIR/probe_9a_runs.py" argv 1 "$METHOD" "$JOBID" "$START"
P1=1
if [ "$P2" -eq 0 ]; then
    step "process 1" process1.log run "${CMD[@]}" && P1=0
elif [ -z "${DRY_RUN:-}" ]; then
    echo "process 1 not started: process 2 did not pass"
fi
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: nothing was run"
    exit 0
fi
HITS=$(cat "$OUT"/*.log 2>/dev/null | grep -c 'torch._dynamo hit config' || true)
echo "V8: $HITS 'torch._dynamo hit config' line(s) in the logs of this job's processes"
if [ "$P2" -ne 0 ]; then
    exit 3
fi
if [ "$P1" -ne 0 ] || [ "$HITS" -ne 0 ]; then
    exit 1
fi
exit 0
