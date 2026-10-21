#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
# exp01 pilot P4, B = 4096 re-evaluation: README "P4: setup", step 4, pre-registered in commit 1146424, with the
# clarifications P4-C1 to P4-C4 (commit 0f03a9b, made before any P4 job); spec 4-1 sec. 3.1 and 6a. Submitted only if
# the evaluation setting after stage 1 is not the P3 setting (256 bf16), by p4_submit.sh reeval4096 as
#   sbatch --job-name exp01-P4-reeval4096 --time <cap + 15 min> p4_reeval4096.sbatch
# The job refuses another name (the analysis tells the jobs apart by it).
# The 4 round-2 centre runs at B = 4096, checkpoints 1-18 (updates 8-144), evaluated by p4_eval_ckpts.py with the
# setting read from the committed results/p4_eval.json and, where stage 1 left it to the user, the committed
# p4_user_decisions.tsv (through p4_setting.py). Nothing is trained.
# scripts/ and third_party/ must equal f54abb7 (P-3); a difference or a missing checkpoint stops the job before any
# evaluation (exit 2).
# --no-requeue: a requeued job keeps its id and would append to the same output file.
# DRY_RUN=1 prints the checkpoint list and the command; it writes and evaluates nothing.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
if [ -z "${DRY_RUN:-}" ] && [ "${SLURM_JOB_NAME:-}" != "exp01-P4-reeval4096" ]; then
    echo "ERROR: job name '${SLURM_JOB_NAME:-}' is not exp01-P4-reeval4096; submit with p4_submit.sh reeval4096" >&2
    exit 1
fi
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
PY=$PROJECT/envs/soap/bin/python
GROUP=exp01-pilot-P4
JOB=${SLURM_JOB_ID:-<jobid>}
OUT=$PROJECT/exp01/P4
EVAL=experiments/exp01_pilot/results/p4_eval.json
DECISIONS=experiments/exp01_pilot/p4_user_decisions.tsv

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job $JOB on $(hostname), commit $COMMIT"
[ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
if ! git --no-optional-locks diff --quiet f54abb7 -- scripts third_party; then
    echo "ERROR: scripts/ or third_party/ differ from f54abb7; refusing to evaluate" >&2
    exit 2
fi
committed() {  # tracked and unchanged against HEAD
    git --no-optional-locks ls-files --error-unmatch "$1" > /dev/null 2>&1 &&
        git --no-optional-locks diff --quiet HEAD -- "$1"
}
if ! { [ -f "$EVAL" ] && committed "$EVAL"; }; then
    echo "ERROR: $EVAL missing or not committed (p4_check.py --stage 1, then commit)" >&2
    exit 1
fi
if [ -f "$DECISIONS" ] && ! committed "$DECISIONS"; then
    echo "ERROR: $DECISIONS is not committed" >&2
    exit 1
fi
if ! SETTING=$("$PY" experiments/exp01_pilot/p4_setting.py --eval-json "$EVAL" --decisions "$DECISIONS"); then
    echo "ERROR: no evaluation setting for the re-evaluation (see above)" >&2
    exit 1
fi
read -r SIZE PRECISION COMPILE <<< "$SETTING"
echo "evaluation setting: size $SIZE, $PRECISION, compile $COMPILE"
if [ "$SIZE $PRECISION" = "256 bf16" ]; then
    echo "ERROR: the setting is the P3 setting; B = 4096 is tested on the P3 curves, nothing to re-evaluate" >&2
    exit 1
fi

# The round-2 centre runs at B = 4096 (README "P3: results"), checkpoints every N = 8 updates up to S - K = 144.
REFS=("adamw 49499450 3e-4" "soap 49499451 3e-3" "muon 49499452 0.06" "klsoap 49499453 1e-3")
LIST=()
MISSING=()
for ref in "${REFS[@]}"; do
    read -r m job lr <<< "$ref"
    dir=$PROJECT/checkpoints/exp01-pilot-P3-r1_${m}_B4096_ot1_s101_j${job}_lr${lr}_c
    for k in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18; do
        f=$dir/$(printf 'step_%07d.pt' $((k * 8)))
        if [ -f "$f" ]; then
            LIST+=("$k $f")
        else
            MISSING+=("$f")
        fi
    done
done
if [ ${#MISSING[@]} -gt 0 ]; then
    echo "ERROR: ${#MISSING[@]} of 72 checkpoints missing; nothing evaluated:" >&2
    printf '  %s\n' "${MISSING[@]}" >&2
    exit 2
fi
echo "checkpoints (k, bytes, path): ${#LIST[@]}"
for line in "${LIST[@]}"; do
    read -r k f <<< "$line"
    echo "  $k $(ls -l "$f" | awk '{print $5}') $f"
done
LIST_FILE=$OUT/reeval4096_list_$JOB.txt
CMD=("$PY" experiments/exp01_pilot/p4_eval_ckpts.py --list "$LIST_FILE" --sizes "$SIZE" --precisions "$PRECISION"
     --compile "$COMPILE" --out "$OUT/reeval4096_$JOB.jsonl" --wandb-group "$GROUP")
if [ -n "${DRY_RUN:-}" ]; then
    printf 'DRY_RUN:'; printf ' %q' "${CMD[@]}"; echo
    echo "DRY_RUN: nothing was run"
    exit 0
fi
mkdir -p "$OUT"
printf '%s\n' "${LIST[@]}" > "$LIST_FILE"
code=0
"${CMD[@]}" || code=$?
echo "re-evaluation exit $code"
exit $((code == 0 ? 0 : 1))
