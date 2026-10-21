#!/bin/bash
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
# exp01 pilot P5, one run per job: README "P5: setup", pre-registered in commit 48d11c4 (merge 49f107a); spec 5-1
# sec. 3, with the implementation-plan review of sec. 10. Submitted by p5_submit.sh as
#   sbatch --job-name <name> --time <hh:mm:00> p5_train.sbatch <kind> <method> <B> [<run_id>]
# Kinds and job names (the job refuses another name; the analysis tells the jobs apart by it):
#   first  exp01-P5-<method>-B<B>     B = 256 or 4096, the 8 first runs (README 1208)
#   u8x    exp01-P5-U8-<method>-B<B>  B = U = 512, 1024 or 2048, U at 8x (README 1218)
#   re     exp01-P5-re-<method>-B<B>  a rerun (tag <tag>_rerun) of any of the five B, after the user's approval
#   s1     exp01-P5-s1-<method>       the step-1 evaluation alone of an existing B = 256 run (its run_id as argument)
# The row (LR, tag, S, save interval, evaluation setting, clip norm, estimate, cap) comes from p5_runs.py row.
# Training: "cmd 1 <tag> <the train.py command, printf %q>" before the run and "run 1 <tag> <method> exit <code>" after
# it (p5_check.py compares the cmd line with the row: eval_compile is in no ledger field). No --resume (README 1299).
# Step 1 (B = 256 in kinds first and re, and kind s1; README 1223): checkpoints 3, 5, 10 evaluated by p4_eval_ckpts.py
# in all 8 settings, compile off: "cmd step1 <command>" before and "step1 exit <code>" after; a missing checkpoint gives
# "step1 skipped: <files>". The training exit code does not gate it (a diverged run exits 0, spec 5-1 F7).
# The job exits 1 if a step failed or was skipped. scripts/ and third_party/ must equal f54abb7 (README 1199):
# checked before anything runs (exit 2). --no-requeue: a requeued job keeps its id, so its run would stop on the
# existing ledger file. DRY_RUN=1 prints the commands; it runs nothing and creates no file or directory.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
usage() {
    echo "usage: sbatch --job-name <name> --time <hh:mm:00> $0 first|u8x|re|s1 <method> <B> [<run_id>]" >&2
    exit 1
}
[ $# -eq 3 ] || [ $# -eq 4 ] || usage
KIND=$1 METHOD=$2 B=$3 RUN_ID_ARG=${4:-}
case $METHOD in adamw|soap|muon|klsoap) ;; *) echo "ERROR: unknown method '$METHOD'" >&2; exit 1 ;; esac
case "$KIND $B" in
    "first 256"|"first 4096") NAME=exp01-P5-$METHOD-B$B ;;
    "u8x 512"|"u8x 1024"|"u8x 2048") NAME=exp01-P5-U8-$METHOD-B$B ;;
    "re 256"|"re 512"|"re 1024"|"re 2048"|"re 4096") NAME=exp01-P5-re-$METHOD-B$B ;;
    "s1 256") NAME=exp01-P5-s1-$METHOD ;;
    *) echo "ERROR: kind '$KIND' with B = '$B' is not a P5 job" >&2; exit 1 ;;
esac
if [ "$KIND" = s1 ] && [ -z "$RUN_ID_ARG" ]; then
    echo "ERROR: kind s1 needs the run_id of the B = 256 run" >&2
    exit 1
fi
if [ "$KIND" != s1 ] && [ -n "$RUN_ID_ARG" ]; then
    echo "ERROR: only kind s1 takes a run_id" >&2
    exit 1
fi
if [ -z "${DRY_RUN:-}" ] && [ "${SLURM_JOB_NAME:-}" != "$NAME" ]; then
    echo "ERROR: job name '${SLURM_JOB_NAME:-}' is not $NAME; submit with p5_submit.sh" >&2
    exit 1
fi
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
PY=$PROJECT/envs/soap/bin/python
GROUP=exp01-pilot-P5
OUT=$PROJECT/exp01/P5
JOB=${SLURM_JOB_ID:-<jobid>}

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job $JOB on $(hostname), commit $COMMIT"
[ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# The P5 record must name one clean commit (train.py also refuses a dirty tree for role pilot).
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
# The same check in all training jobs (train.py checks the hash of kl_opt.py for KL-SOAP runs).
if [ ! -f third_party/kl_opt.py ]; then
    echo "ERROR: third_party/kl_opt.py missing; fetch it with: $PY scripts/fetch_kl_opt.py" >&2
    exit 1
fi
if ! git --no-optional-locks diff --quiet f54abb7 -- scripts third_party; then
    echo "ERROR: scripts/ or third_party/ differ from f54abb7; refusing to run" >&2
    exit 2
fi
[ -n "${DRY_RUN:-}" ] || mkdir -p "$WANDB_DIR" "$OUT"

# The row (spec 5-1 sec. 2): method, B, lr, tag, S, K, save_every, last_allowed, eval_seqs, eval_precision,
# eval_compile, clip_norm, est_gpu_h, cap_gpu_h, step1_est_gpu_h, time.
if ! ROW=$("$PY" experiments/exp01_pilot/p5_runs.py row "$METHOD" "$B"); then
    echo "ERROR: no P5 row for $METHOD at B = $B (p5_runs.py row)" >&2
    exit 1
fi
IFS=$'\t' read -r m b lr tag S K save_every last_allowed eval_seqs eval_precision eval_compile clip est cap step1_est \
    wall <<< "$ROW"
if [ "$m" != "$METHOD" ] || [ "$b" != "$B" ] || [ -z "${wall:-}" ]; then
    echo "ERROR: p5_runs.py row $METHOD $B gave an unexpected row: $ROW" >&2
    exit 1
fi
TAG=$tag
[ "$KIND" != re ] || TAG=${tag}_rerun
if [ "$KIND" = s1 ]; then
    # <group>_<method>_B256_ot8_s101_j<job>_<tag or tag_rerun> (spec 5-1 sec. 3)
    rest=${RUN_ID_ARG#"${GROUP}_${METHOD}_B256_ot8_s101_j"}
    if [ "$rest" = "$RUN_ID_ARG" ] || ! [[ ${rest%%_*} =~ ^[0-9]+$ ]] ||
       { [ "${rest#*_}" != "$tag" ] && [ "${rest#*_}" != "${tag}_rerun" ]; }; then
        echo "ERROR: '$RUN_ID_ARG' is not a run_id ${GROUP}_${METHOD}_B256_ot8_s101_j<job>_$tag[_rerun]" >&2
        exit 1
    fi
fi

COMMON=(--experiment exp01 --role pilot --seed 101 --seed-role development --wandb-group "$GROUP"
        --data-dir "$PROJECT/data/fineweb_edu_gpt2_7B" --horizon-ot 8 --eval-divisions 200 --warmup-steps 20
        --decay-frac 0.10 --final-lr-frac 0 --save-final)
FAILED=0

if [ "$KIND" != s1 ]; then
    flag=$([ "$eval_compile" = on ] && echo --eval-compile || echo --no-eval-compile)
    cmd=("$PY" scripts/train.py --optimizer "$METHOD" --lr "$lr" --global-batch "$B" --micro-batch 32
         --cap-gpu-hours "$cap" --est-gpu-hours "$est" --run-tag "$TAG" "${COMMON[@]}" --clip-norm "$clip"
         --save-every "$save_every" --eval-seqs "$eval_seqs" --eval-precision "$eval_precision" "$flag")
    if [ -n "${DRY_RUN:-}" ]; then
        printf 'DRY_RUN:'; printf ' %q' "${cmd[@]}"; echo
    else
        printf 'cmd 1 %s' "$TAG"; printf ' %q' "${cmd[@]}"; echo
        code=0
        "${cmd[@]}" || code=$?
        echo "run 1 $TAG $METHOD exit $code"
        [ "$code" -eq 0 ] || FAILED=1
    fi
fi

if [ "$B" = 256 ] && [ "$KIND" != u8x ]; then
    if [ "$KIND" = s1 ]; then
        RID=$RUN_ID_ARG
    else
        RID=${GROUP}_${METHOD}_B256_ot8_s101_j${JOB}_$TAG  # train.py's run_id (spec 5-1 F8)
    fi
    LIST=$OUT/step1_list_$JOB.txt
    files=()
    for k in 3 5 10; do
        files+=("$PROJECT/checkpoints/$RID/$(printf 'step_%07d.pt' $((k * save_every)))")
    done
    ecmd=("$PY" experiments/exp01_pilot/p4_eval_ckpts.py --list "$LIST" --sizes 256 1024 2048 all --precisions bf16
          fp32 --compile off --out "$OUT/step1_$JOB.jsonl" --wandb-group "$GROUP")
    if [ -n "${DRY_RUN:-}" ]; then
        echo "DRY_RUN: step-1 list $LIST:"
        printf '  %s\n' "3 ${files[0]}" "5 ${files[1]}" "10 ${files[2]}"
        printf 'DRY_RUN:'; printf ' %q' "${ecmd[@]}"; echo
    else
        missing=()
        for f in "${files[@]}"; do
            [ -f "$f" ] || missing+=("$f")
        done
        if [ ${#missing[@]} -gt 0 ]; then
            echo "step1 skipped: ${missing[*]}"
            FAILED=1
        else
            printf '%s\n' "3 ${files[0]}" "5 ${files[1]}" "10 ${files[2]}" > "$LIST"
            printf 'cmd step1'; printf ' %q' "${ecmd[@]}"; echo
            code=0
            "${ecmd[@]}" || code=$?
            echo "step1 exit $code"
            [ "$code" -eq 0 ] || FAILED=1
        fi
    fi
fi
[ -z "${DRY_RUN:-}" ] || echo "DRY_RUN: nothing was run"
exit $FAILED
