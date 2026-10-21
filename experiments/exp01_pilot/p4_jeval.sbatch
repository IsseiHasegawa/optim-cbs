#!/bin/bash
#SBATCH --job-name=exp01-P4-jeval
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=02:29:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
# exp01 pilot P4, job J-eval: README "P4: setup", step 1, pre-registered in commit 1146424, with the clarifications
# P4-C1 to P4-C4 (commit 0f03a9b, made before any P4 job); spec 4-1 sec. 2 and 6a.
# The 8 reference runs (P3 round-2 centre runs at B = 16 and 256), checkpoints 1-10 (80 files), evaluated by
# experiments/exp01_pilot/p4_eval_ckpts.py: part 1 sizes 256, 1024, 2048, all x bf16, fp32, compile off (640 lines);
# part 2 checkpoint 5, sizes 2048 and all x bf16, fp32, compile on (32 lines). Nothing is trained.
# --time: estimate 1.49 GPU-hours (80 x 49.7 s of evaluation, 8 x 30.1 s compiled, 2 x 6.4 s warm-up, 88 loads x ~5 s,
# cold start 644 s, second start 33 s), cap 1.5 x = 2.23 h, + 15 min (spec 4-1 sec. 2.3).
# scripts/ and third_party/ must equal f54abb7 (P-3); a difference stops the job before any evaluation (exit 2), as
# does a missing checkpoint (printed). Part 2 runs even if part 1 failed; the job exits 1 if either failed (6a Q8).
# --no-requeue: a requeued job keeps its id and would append to the same output files.
# DRY_RUN=1 prints the checkpoint list and both commands; it writes and evaluates nothing.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
mkdir -p "$WANDB_DIR"
PY=$PROJECT/envs/soap/bin/python
GROUP=exp01-pilot-P4
JOB=${SLURM_JOB_ID:-<jobid>}
OUT=$PROJECT/exp01/P4

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job $JOB on $(hostname), commit $COMMIT"
[ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# The P4 record must name one clean commit.
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
# P-3: every scored P4 run uses scripts/ and third_party/ as in f54abb7 (kl_opt.py is gitignored; not used here).
if ! git --no-optional-locks diff --quiet f54abb7 -- scripts third_party; then
    echo "ERROR: scripts/ or third_party/ differ from f54abb7; refusing to evaluate" >&2
    exit 2
fi

# The 8 reference runs, run_id as p3_check.run_id(method, B, round-2 job, "lr<centre>_c") (README "P3: results").
REFS=("adamw 16 49499450 1e-3" "adamw 256 49499450 1e-3" "soap 16 49499451 1e-3" "soap 256 49499451 3e-3"
      "muon 16 49499452 0.006" "muon 256 49499452 0.02" "klsoap 16 49499453 1e-3" "klsoap 256 49499453 3e-3")
LIST=()
MISSING=()
for ref in "${REFS[@]}"; do
    read -r m b job lr <<< "$ref"
    n=$([ "$b" = 16 ] && echo 2043 || echo 128)  # N = ceil(S / 20) (spec 4-1 F7)
    dir=$PROJECT/checkpoints/exp01-pilot-P3-r1_${m}_B${b}_ot1_s101_j${job}_lr${lr}_c
    for k in 1 2 3 4 5 6 7 8 9 10; do
        f=$dir/$(printf 'step_%07d.pt' $((k * n)))
        if [ -f "$f" ]; then
            LIST+=("$k $f")
        else
            MISSING+=("$f")
        fi
    done
done
if [ ${#MISSING[@]} -gt 0 ]; then
    echo "ERROR: ${#MISSING[@]} of 80 checkpoints missing; nothing evaluated:" >&2
    printf '  %s\n' "${MISSING[@]}" >&2
    exit 2
fi
echo "checkpoints (k, bytes, path): ${#LIST[@]}"
for line in "${LIST[@]}"; do
    read -r k f <<< "$line"
    echo "  $k $(ls -l "$f" | awk '{print $5}') $f"
done

LIST_FILE=$OUT/jeval_list_$JOB.txt
COMPILE_FILE=$OUT/jeval_list_compile_$JOB.txt
PART1=("$PY" experiments/exp01_pilot/p4_eval_ckpts.py --list "$LIST_FILE" --sizes 256 1024 2048 all
       --precisions bf16 fp32 --compile off --out "$OUT/jeval_$JOB.jsonl" --wandb-group "$GROUP")
PART2=("$PY" experiments/exp01_pilot/p4_eval_ckpts.py --list "$COMPILE_FILE" --sizes 2048 all
       --precisions bf16 fp32 --compile on --out "$OUT/jeval_compile_$JOB.jsonl" --wandb-group "$GROUP")
if [ -n "${DRY_RUN:-}" ]; then
    printf 'DRY_RUN:'; printf ' %q' "${PART1[@]}"; echo
    printf 'DRY_RUN:'; printf ' %q' "${PART2[@]}"; echo
    echo "DRY_RUN: nothing was run"
    exit 0
fi
mkdir -p "$OUT"
printf '%s\n' "${LIST[@]}" > "$LIST_FILE"
for line in "${LIST[@]}"; do
    case $line in "5 "*) echo "$line" ;; esac
done > "$COMPILE_FILE"
FAILED=0
code=0
"${PART1[@]}" || code=$?
echo "part 1 exit $code"
[ "$code" -eq 0 ] || FAILED=1
code=0
"${PART2[@]}" || code=$?
echo "part 2 exit $code"
[ "$code" -eq 0 ] || FAILED=1
exit $FAILED
