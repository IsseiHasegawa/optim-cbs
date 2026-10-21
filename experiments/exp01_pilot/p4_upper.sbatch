#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
# exp01 pilot P4, upper-end runs of one method: README "P4: setup", step 4, pre-registered in commit 1146424, with the
# clarifications P4-C1 to P4-C4 (commit 0f03a9b, made before any P4 job); spec 4-1 sec. 3.2 and 6a. Submitted only if
# B = 4096 fails, by p4_submit.sh upper as
#   sbatch --job-name exp01-P4-upper-<method> --time <sum of the run caps + 15 min> p4_upper.sbatch <method>
# The job refuses another name (the analysis tells the jobs apart by it).
# The method's rows of the committed experiments/exp01_pilot/p4_upper_runs.tsv (written by p4_check.py --stage 2), in
# file order B = 2048, 1024, 512: LR (interpolated, README rule), evaluation setting of step 1 (--eval-seqs,
# --eval-precision, --eval-compile or --no-eval-compile), cap and estimate. Otherwise the P3 round-1 settings (spec
# 3-1 sec. 3.1-2) with W&B group exp01-pilot-P4; micro-batch min(B, 32) = 32.
# scripts/ and third_party/ must equal f54abb7 (P-3; README completion criterion 4): checked before any run (exit 2).
# --no-requeue: a requeued job keeps its id, so every run would stop on its existing ledger file.
# Before each run the job prints "cmd <n> <run-tag> <the train.py command, printf %q>": p4_check.py --stage 3 compares
# it with the run list (the ledger has no eval_compile field).
# A failed run does not stop the job; each run prints "run <n> <run-tag> <optimizer> exit <code>"; the job exits 1 if
# any failed. A rerun needs the user's decision (tag <tag>_rerun, its own job script; spec 4-1 sec. 3.2).
# DRY_RUN=1 prints the commands instead of running them.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
[ $# -eq 1 ] || { echo "usage: sbatch --job-name exp01-P4-upper-<method> --time <hh:mm:ss> $0 <method>" >&2; exit 1; }
METHOD=$1
if [ -z "${DRY_RUN:-}" ] && [ "${SLURM_JOB_NAME:-}" != "exp01-P4-upper-$METHOD" ]; then
    echo "ERROR: job name '${SLURM_JOB_NAME:-}' is not exp01-P4-upper-$METHOD; submit with p4_submit.sh upper" >&2
    exit 1
fi
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
PY=$PROJECT/envs/soap/bin/python
GROUP=exp01-pilot-P4
TSV=experiments/exp01_pilot/p4_upper_runs.tsv

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job ${SLURM_JOB_ID:-<jobid>} on $(hostname), commit $COMMIT"
[ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# The P4 record must name one clean commit (train.py also refuses a dirty tree for role pilot).
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
# The same check in all P4 training jobs (train.py checks the hash of kl_opt.py for KL-SOAP runs).
if [ ! -f third_party/kl_opt.py ]; then
    echo "ERROR: third_party/kl_opt.py missing; fetch it with: $PY scripts/fetch_kl_opt.py" >&2
    exit 1
fi
if ! git --no-optional-locks diff --quiet f54abb7 -- scripts third_party; then
    echo "ERROR: scripts/ or third_party/ differ from f54abb7; refusing to run" >&2
    exit 2
fi

# The run list (spec 4-1 sec. 3.2): '# written_by p4_check.py <commit>', then tab-separated rows
# method, B, lr, tag, eval_seqs, eval_precision, eval_compile, est_gpu_h, cap_gpu_h.
if ! { [ -f "$TSV" ] && git --no-optional-locks ls-files --error-unmatch "$TSV" > /dev/null 2>&1 &&
       git --no-optional-locks diff --quiet HEAD -- "$TSV"; }; then
    echo "ERROR: $TSV missing or not committed (p4_check.py --stage 2, then commit)" >&2
    exit 1
fi
if ! grep -Eq '^# written_by p4_check\.py [0-9a-f]{40}$' "$TSV"; then
    echo "ERROR: $TSV has no line '# written_by p4_check.py <40 hex>'" >&2
    exit 1
fi
BAD=$(awk -F'\t' '!/^#/ && NF > 0 && (NF != 9 || $5 !~ /^[0-9]+$/ || $6 !~ /^(bf16|fp32)$/ || $7 !~ /^(on|off)$/) {
    printf " %d", NR }' "$TSV")
if [ -n "$BAD" ]; then
    echo "ERROR: $TSV: malformed row at line(s)$BAD" >&2
    exit 1
fi
ROWS=()
while IFS= read -r line; do
    ROWS+=("$line")
done < <(awk -F'\t' -v m="$METHOD" '!/^#/ && $1 == m' "$TSV")
if [ ${#ROWS[@]} -eq 0 ]; then
    echo "ERROR: $TSV has no row for $METHOD" >&2
    exit 1
fi

COMMON=(--experiment exp01 --role pilot --seed 101 --seed-role development --wandb-group "$GROUP"
        --data-dir "$PROJECT/data/fineweb_edu_gpt2_7B" --horizon-ot 1 --eval-divisions 200 --warmup-steps 20
        --decay-frac 0.10 --final-lr-frac 0 --save-final)
N=0
FAILED=0
run() {  # run <optimizer> <lr> <global batch> <run-tag, or -> <cap GPU-hours> <est GPU-hours> [extra train.py args]
    local opt=$1 lr=$2 batch=$3 tag=$4 cap=$5 est=$6
    shift 6
    N=$((N + 1))
    local micro=$((batch < 32 ? batch : 32))  # README: micro-batch min(B, 32)
    local cmd=("$PY" scripts/train.py --optimizer "$opt" --lr "$lr" --global-batch "$batch" --micro-batch "$micro"
               --cap-gpu-hours "$cap" --est-gpu-hours "$est")
    [ "$tag" = - ] || cmd+=(--run-tag "$tag")
    cmd+=("${COMMON[@]}" "$@")
    if [ -n "${DRY_RUN:-}" ]; then
        printf 'DRY_RUN:'; printf ' %q' "${cmd[@]}"; echo
        return 0
    fi
    printf 'cmd %d %s' "$N" "$tag"; printf ' %q' "${cmd[@]}"; echo
    local code=0
    "${cmd[@]}" || code=$?
    echo "run $N $tag $opt exit $code"
    [ "$code" -eq 0 ] || FAILED=1
}

# In file order (B = 2048, 1024, 512; README step 4).
for row in "${ROWS[@]}"; do
    IFS=$'\t' read -r m batch lr tag eval_seqs precision compile est cap <<< "$row"
    flag=$([ "$compile" = on ] && echo --eval-compile || echo --no-eval-compile)
    run "$m" "$lr" "$batch" "$tag" "$cap" "$est" --eval-seqs "$eval_seqs" --eval-precision "$precision" "$flag"
done
[ -z "${DRY_RUN:-}" ] || echo "DRY_RUN: nothing was run"
exit $FAILED
