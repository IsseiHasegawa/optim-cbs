#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
# exp02 probe 9A: the deterministic-probe check of one method on the P5 checkpoints 5 and 10 (spec 9-1 sec. 19, 19.2).
# Submitted by probe_9a_det_submit.sh as
#   sbatch --job-name exp02-probe-9A-det-<method> --time <cap + 15 min> probe_9a_det.sbatch <method>
# A DRY_RUN by hand, from the repository root:
#   DRY_RUN=1 SLURM_SUBMIT_DIR=$PWD bash experiments/exp02_probe/probe_9a_det.sbatch <method>
# Before anything runs (each check stops the job): a clean tree and kl_opt.py present (exit 1), scripts/ and
# third_party/ equal to f54abb7, experiments/exp01_pilot/p3c7_runs.py (probe_9a_runs.py takes paths, run names and
# the SU count from it) equal to 5aa8058 and experiments/exp02_probe/probe_core.py equal to f1f4884 (exit 2), both
# checkpoints of probe_9a_runs.py det checkpoints present (exit 2), no output directory
# $PROJECT/exp02/probe9A_det/<job id> yet (exit 1). Then the line "checks passed: ...", and the job's TORCH*, TRITON*
# and CUBLAS* environment ("environ begin", "environ NAME=VALUE", "environ end").
# Both processes run with TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES=0. Each step printed as "cmd <label>: env <environment>
# <command>" and then "<label> exit <code>", its output also in <out>/process<D|N>.log:
#   1. process D (probe_9a.py --process D, deterministic mode: CUBLAS_WORKSPACE_CONFIG=:4096:8), label "process D";
#      it writes the Delta files under <out>/delta;
#   2. process N (probe_9a.py --process N, the run's mode: CUBLAS_WORKSPACE_CONFIG removed), label "process N", in
#      every case: after a V3 or V4 failure in D (an outcome, D exits 0) and also after D stopped or failed (N then
#      reports the missing Delta files as "no D").
# At the end "V8: <n> 'torch._dynamo hit config' line(s) in the logs of this job's processes" (spec 9-1 sec. 15 M1).
# Exit 0 only if both processes exited 0 and V8 found no line, else 1. DRY_RUN=1 makes the checks and prints the
# commands with their environment; it runs none of them and creates no file or directory.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
usage() {
    echo "usage: sbatch --job-name exp02-probe-9A-det-<method> --time <time> $0 <method>" >&2
    echo "  (by hand: DRY_RUN=1 SLURM_SUBMIT_DIR=\$PWD bash $0 <method>)" >&2
    exit 1
}
[ $# -eq 1 ] || usage
METHOD=$1
case "$METHOD" in adamw | soap | muon | klsoap) ;; *) usage ;; esac
NAME=exp02-probe-9A-det-$METHOD
if [ -z "${DRY_RUN:-}" ] && [ "${SLURM_JOB_NAME:-}" != "$NAME" ]; then
    echo "ERROR: job name '${SLURM_JOB_NAME:-}' is not $NAME; submit with probe_9a_det_submit.sh" >&2
    exit 1
fi
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
PY=$PROJECT/envs/soap/bin/python
DIR=experiments/exp02_probe
JOBID=${SLURM_JOB_ID:-<jobid>}
START=$(date +%s)  # probe_9a.py counts the job's cap from here
OUT=$PROJECT/exp02/probe9A_det/$JOBID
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
if ! git --no-optional-locks diff --quiet f1f4884 -- experiments/exp02_probe/probe_core.py; then
    echo "ERROR: experiments/exp02_probe/probe_core.py differs from f1f4884; refusing to run" >&2
    exit 2
fi
if ! CKPTS=$("$PY" "$DIR/probe_9a_runs.py" det checkpoints "$METHOD"); then
    echo "ERROR: probe_9a_runs.py det checkpoints failed" >&2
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
     "5aa8058, probe_core.py equal to f1f4884, the checkpoints present"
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
        environment=(CUBLAS_WORKSPACE_CONFIG=:4096:8)  # deterministic mode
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

PD=0
PN=0
lines CMD "$PY" "$DIR/probe_9a_runs.py" det argv D "$METHOD" "$JOBID" "$START"
step "process D" processD.log det "${CMD[@]}" || PD=$?
# N runs in every case (spec 9-1 sec. 19: a V3 / V4 failure in D is an outcome; if D stopped, N reports "no D")
lines CMD "$PY" "$DIR/probe_9a_runs.py" det argv N "$METHOD" "$JOBID" "$START"
step "process N" processN.log run "${CMD[@]}" || PN=$?
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: nothing was run"
    exit 0
fi
HITS=$(cat "$OUT"/*.log 2>/dev/null | grep -c 'torch._dynamo hit config' || true)
echo "V8: $HITS 'torch._dynamo hit config' line(s) in the logs of this job's processes"
if [ "$PD" -ne 0 ] || [ "$PN" -ne 0 ] || [ "$HITS" -ne 0 ]; then
    exit 1
fi
exit 0
