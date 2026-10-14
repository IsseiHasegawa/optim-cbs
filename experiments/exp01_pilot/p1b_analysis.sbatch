#!/bin/bash
#SBATCH --job-name=exp01-P1b-analysis
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
# exp01 pilot P1b analysis (README "P1b: setup"; spec 1-7 sec. 3.3 and 4): p1b_check.py on the ledgers, eval curves,
# checkpoints and W&B runs of the five P1b training jobs, read in place (the ~60 GB of stage-2 checkpoints stay on
# Bridges-2). CPU work: a V100 slot because this allocation has no CPU partition (1 SU per hour, H100 would be 2).
# --time is twice the estimate of spec 1-7 sec. 6a-5: 21.8 min for 95.5 GB read at 134 MB/s from Ocean plus the CPU
# time measured on the Mac for the P1 final.pt pairs (2026-10-13), rounded up to 45 min.
# Submit after the training jobs, with their ids as arguments, in this order:
#   sbatch --dependency=afterany:S1J1:S1J2:S1J3:S1J4:S2J1 experiments/exp01_pilot/p1b_analysis.sbatch \
#       S1J1 S1J2 S1J3 S1J4 S2J1
# Outputs (JSON, CSV, PNG) in $PROJECT/exp01/P1b/analysis_<this job id>/; the job's exit code is p1b_check.py's.
# DRY_RUN=1 prints the command instead of running it, to review it before submitting.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
if [ $# -ne 5 ]; then
    echo "usage: sbatch ... p1b_analysis.sbatch S1J1 S1J2 S1J3 S1J4 S2J1 (the five training job ids)" >&2
    exit 1
fi
for id in "$@"; do
    [[ $id =~ ^[0-9]+$ ]] || { echo "ERROR: job id '$id' is not a number" >&2; exit 1; }
done
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
PY=$PROJECT/envs/soap/bin/python
OUT=$PROJECT/exp01/P1b/analysis_$SLURM_JOB_ID

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job $SLURM_JOB_ID on $(hostname), commit $COMMIT"
[ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# The analysis must run the committed p1b_check.py of the record.
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
# Mapping the KL-SOAP optimizer state to parameter names builds the optimizer, which loads kl_opt.py.
if [ ! -f third_party/kl_opt.py ]; then
    echo "ERROR: third_party/kl_opt.py missing; fetch it with: $PY scripts/fetch_kl_opt.py" >&2
    exit 1
fi
if [ -e "$OUT" ]; then
    echo "ERROR: $OUT already exists; refusing to overwrite" >&2
    exit 1
fi

CMD=("$PY" experiments/exp01_pilot/p1b_check.py --s1-jobs "$1" "$2" "$3" "$4" --s2-job "$5" --commit "$COMMIT"
     --out-dir "$OUT")
if [ -n "${DRY_RUN:-}" ]; then
    printf 'DRY_RUN:'; printf ' %q' "${CMD[@]}"; echo
    echo "DRY_RUN: nothing was run"
else
    "${CMD[@]}"
fi
