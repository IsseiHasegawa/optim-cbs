#!/bin/bash
#SBATCH --job-name=exp01-P1b-S1-J2
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=01:36:00
#SBATCH --output=logs/%x-%j.out
# exp01 pilot P1b stage 1, job 2 of 4 (README "P1b: setup", pre-registered in commit e553ca9; spec 1-7 sec. 3.1):
# KL-SOAP, conditions B2 (TORCH_COMPILE_DISABLE=1, for each B2 command only) and B3 (--precision fp32),
# three pairs each.
# A pair is two runs of one configuration in this job, r1 then r2 (run tag <condition>p<pair>r<1|2>). Every
# condition is one change from the P1 J2 setting (test_small, B = 16, micro-batch 16, 100 steps, seed 101, bf16,
# compile, TF32, role pilot); LR 3e-3 except B5. Per-run cap 0.25 GPU-hours for the first run of the job (cold
# compile) and 0.1 for the others: 0.25 + 11 x 0.1 = 1.35 h, below --time.
# A failed run does not stop the job: the pairs are independent. Each run prints
# "run <n> <run-tag> <optimizer> exit <code>"; the job exits 1 if any failed.
# DRY_RUN=1 prints the commands instead of running them, to review them before submitting.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
PY=$PROJECT/envs/soap/bin/python
DATA=$PROJECT/data/test_small
GROUP=exp01-pilot-P1b-s1-r1

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job $SLURM_JOB_ID on $(hostname), commit $COMMIT"
[ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# The P1b record must name one clean commit (train.py also refuses a dirty tree for role pilot).
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
# train.py checks the hash; a missing file would fail every KL-SOAP run.
if [ ! -f third_party/kl_opt.py ]; then
    echo "ERROR: third_party/kl_opt.py missing; fetch it with: $PY scripts/fetch_kl_opt.py" >&2
    exit 1
fi

COMMON=(--experiment exp01 --role pilot --seed 101 --seed-role development --wandb-group "$GROUP"
        --data-dir "$DATA" --global-batch 16 --micro-batch 16 --max-steps 100 --horizon-ot 1 --eval-divisions 2000
        --warmup-steps 20 --save-final --est-gpu-hours 0.05)
N=0
FAILED=0
run() {  # run <environment assignment, or -> <optimizer> <lr> <run-tag> [extra train.py arguments]
    local envset=$1 opt=$2 lr=$3 tag=$4
    shift 4
    N=$((N + 1))
    local cap=0.1
    [ "$N" -gt 1 ] || cap=0.25  # the first run of the job compiles cold
    local cmd=("$PY" scripts/train.py --optimizer "$opt" --lr "$lr" --run-tag "$tag" --cap-gpu-hours "$cap"
               "${COMMON[@]}" "$@")
    [ "$envset" = - ] || cmd=(env "$envset" "${cmd[@]}")  # for this command only
    if [ -n "${DRY_RUN:-}" ]; then
        printf 'DRY_RUN:'; printf ' %q' "${cmd[@]}"; echo
        return 0
    fi
    local code=0
    "${cmd[@]}" || code=$?
    echo "run $N $tag $opt exit $code"
    [ "$code" -eq 0 ] || FAILED=1
}
pairs() {  # pairs <optimizer> <condition> <number of pairs>: r1 then r2 of each pair, pairs in order
    local opt=$1 cond=$2 n=$3 envset=- lr=3e-3 p r
    local extra=()
    case $cond in  # README "P1b: setup", stage 1 conditions
        B0) ;;
        B1) extra=(--no-compile) ;;
        B2) envset=TORCH_COMPILE_DISABLE=1 ;;
        B3) extra=(--precision fp32) ;;
        B4) extra=(--deterministic) ;;
        B5) lr=1e-3 ;;
        *) echo "unknown condition $cond" >&2; exit 1 ;;
    esac
    for p in $(seq 1 "$n"); do
        for r in 1 2; do
            run "$envset" "$opt" "$lr" "${cond}p${p}r${r}" ${extra[@]+"${extra[@]}"}
        done
    done
}

pairs klsoap B2 3
pairs klsoap B3 3
[ -z "${DRY_RUN:-}" ] || echo "DRY_RUN: nothing was run"
exit $FAILED
