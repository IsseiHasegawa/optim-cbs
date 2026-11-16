#!/bin/bash
[ "${T12S33_DRIVER:-}" = 1 ] || { echo "ERROR: T12S33_DRIVER=1 is not set (spec 14-6 sec. 4)" >&2; exit 1; }
# --- expected values (spec 14-6 sec. 4) ---
# The copy of todo12_anvil_train.sbatch (stage 3-1's case C on Anvil AI) that runs one run of stages 3-2 and 3-3
# (todo12.md "段階3-2・3-3"). It differs from that file only in the rows of spec 14-6 sec. 4: no #SBATCH lines (the
# driver runs it with bash inside the outer job todo12_s33_anvil_job.sbatch); this heading and WANT_TREE; the tree
# $HOME/$WANT_TREE; the inputs T12S33_KIND, T12S33_JOB_NAME and T12_RUN_SERIAL; the tests; the ledger directory; the
# job name; the ledger commands of scripts/track3_cmp_ledger_t12s33.py; the job directory; the W&B upload; the
# description below. Only these values are used for the checks; the tests rewrite only this block.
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
WANT_TREE=soap-cbs-t12s33
# --- end of expected values ---
# exp03 TODO12 stages 3-2 and 3-3 (todo/todo12.md "段階3-2・3-3"), spec 14-6 sec. 4: one run of stage 3. The driver
# (scripts/track3_cmp_t12s33_driver.py) runs this file with bash for each run of the outer job, its stdout and stderr
# in <run parent>/copy.out, and gives it exactly the run's variables: T12_STAGE=3, T12_TEST (q95, q975, q929; chk for
# the check job), CMP_METHOD, CMP_SETTING=dang, CMP_SEED, CMP_RECORD_MATRIX=1, T12_B, T12_K, CAP_MIN (the outer job's
# limit in minutes), SUBMIT_COMMIT, RETRY_OF (a retry only), CMP_MU (beta 0.975 or 0.929), CMP_LR_MULT,
# T12_SAVE_STEPS (with saves), T12_RUN_SERIAL (the run's number in the job, 3 digits), T12S33_KIND (job or check),
# T12S33_JOB_NAME, T12S33_DRIVER=1 and the T12S33_* that track3_cmp_ledger_t12s33.py writes into the ledger's t12s33.
# The copy of the run's pair (scripts/track3_cmp_w.py for muonw and muon1, scripts/track3_cmp_h.py for muonh and
# muon2) runs in the normal mode: torchrun --standalone --nproc_per_node=1 <copy>, nothing after it, not through
# track3_probe.py, CUBLAS_WORKSPACE_CONFIG not set. A missing, unknown or out-of-range value stops the run before
# anything is made, and so does TORCHDYNAMO_*, TORCH_COMPILE_*, TORCHINDUCTOR_*, NVIDIA_TF32_OVERRIDE, WANDB_MODE or
# PYTHONPATH in its environment (spec 14-3 revision 2, R7). SWEEP_*, PROBE_*, CMP_* and CUBLAS_WORKSPACE_CONFIG are
# dropped; the run gets exactly the variables of track3_cmp_ledger_t12s33.py train-env.
# Checks before anything is made: the tree is $HOME/$WANT_TREE, clean, at SUBMIT_COMMIT; third_party's SHA256SUMS, the
# manifest and the data; the seven files training reads have TRAIN_CODE_SHA256_S3 (train-code-check); resolve() gives
# settings for these CMP_* and B, and the shard plan stays below the reserved shards; the outer job's time limit is
# CAP_MIN minutes; the run_id fits 64 characters; train-precheck passes; the ledger, the job directory and (with saves)
# the save directory do not exist, and with saves df shows more free space under $PROJECT than 1.38 GB per save.
# The run directory is $PROJECT/runs/exp03/<t12s33|t12s33_check>/<job name>_j<jobid>_r<NNN>/<job name>_j<jobid>/run/
# (logs/<uuid>.txt, data/fineweb10B -> $PROJECT/data/track3/fineweb10B, sweep/); pip freeze goes to its parent. GPU
# memory: nvidia-smi every 30 s into <run dir>/gpu_memory.csv while torchrun runs. A USR1 (the driver passes on the
# outer job's, 300 s before its limit, or sends one at the cutoff 2026-11-25 23:59 EST) gives the children of torchrun
# SIGTERM once training has started; before that, bash's default action ends this file.
# After the run, in this order: HEAD and git status --porcelain again (tree_changed); scripts/track3_cmp_run_check.py;
# train-finish; the W&B upload with scripts/track3_cmp_t12s33_upload.py (a failure does not fail the run).
# Exit 0 only if the run is complete, the record check passes and the tree did not change.
# The submit script's DRY_RUN runs this file with the driver's environment of the run, SLURM_SUBMIT_DIR=$PWD and
# DRY_RUN=1: it runs the checks and prints the commands; it makes no ledger, no directory and runs nothing.
set -euo pipefail
# Spec 14-5 sec. 4-1 (decision 5): the environment of Anvil's shell, written here, then LD_LIBRARY_PATH, CC and CXX
# unset (Bridges-2's stage 2 jobs had no LD_*; the MPI wrappers are not needed); LD_PRELOAD (XALT) is kept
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
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_cmp_ledger.py ] || { echo "submit from the repository root (~/$WANT_TREE)" >&2; exit 1; }
[ $# -eq 0 ] || { echo "usage: todo12_train.sbatch (settings in T12_*, CMP_*, CAP_MIN, SUBMIT_COMMIT, RETRY_OF)" >&2; exit 1; }
fail() {
    echo "ERROR: $*" >&2
    exit 1
}
TOP=$(git rev-parse --show-toplevel)
WANT=$(cd "$HOME/$WANT_TREE" 2> /dev/null && pwd -P || true)
if [ -z "$WANT" ] || [ "$(cd "$TOP" && pwd -P)" != "$WANT" ]; then
    fail "the repository is $TOP, not \$HOME/$WANT_TREE; the 3-3 runs run only from there"
fi

# 0. the inputs (spec 14-3 sec. 3)
STAGE=${T12_STAGE:-}
TEST=${T12_TEST:-}
METHOD=${CMP_METHOD:-}
SETTING=${CMP_SETTING:-}
SEED=${CMP_SEED:-}
RECORD=${CMP_RECORD_MATRIX:-}
B=${T12_B:-}
K=${T12_K:-}
CAP_MIN=${CAP_MIN:-}
SUBMIT_COMMIT=${SUBMIT_COMMIT:-}
RETRY_OF=${RETRY_OF:-}
MU_SET=${CMP_MU+1}
MU=${CMP_MU-}
LRM_SET=${CMP_LR_MULT+1}
LRM=${CMP_LR_MULT-}
SAVES_SET=${T12_SAVE_STEPS+1}
SAVES=${T12_SAVE_STEPS-}
KIND=${T12S33_KIND:-}
NAME_IN=${T12S33_JOB_NAME:-}
SERIAL=${T12_RUN_SERIAL:-}
NUM='^([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][-+]?[0-9]+)?$'  # the rule of track3_cmp_common for CMP_MU and CMP_LR_MULT
[[ $STAGE =~ ^[23]$ ]] || fail "T12_STAGE must be 2 or 3, not '$STAGE'"
[[ $TEST =~ ^[a-z0-9]{1,7}$ ]] || fail "T12_TEST must be 1-7 lower-case letters and digits, not '$TEST'"
# Spec 14-6 sec. 3 and 4: the kind of run, its tests, its job name and its number in the job
case "$KIND" in
    job) TESTS='^(q95|q975|q929)$' NAMES='^t12s33-[wh][123](r[1-9][0-9]?)?$' SUB=t12s33 ;;
    check) TESTS='^chk$' NAMES='^t12s33-check$' SUB=t12s33_check ;;
    *) fail "T12S33_KIND must be job or check, not '$KIND'" ;;
esac
[[ $TEST =~ $TESTS ]] || fail "T12_TEST must be a test of a $KIND run (spec 14-6 sec. 3), not '$TEST'"
[[ $NAME_IN =~ $NAMES ]] || fail "T12S33_JOB_NAME must be the name of a $KIND job (spec 14-6 sec. 3), not '$NAME_IN'"
[[ $SERIAL =~ ^[0-9]{3}$ ]] || fail "T12_RUN_SERIAL must be the run's number in the job, 3 digits, not '$SERIAL'"
case "$METHOD" in
    muonw | muon1) PAIR=w COPY=scripts/track3_cmp_w.py ;;
    muonh | muon2) PAIR=h COPY=scripts/track3_cmp_h.py ;;
    *) fail "CMP_METHOD must be muonw, muon1, muonh or muon2, not '$METHOD'" ;;
esac
case "$SETTING" in
    rec | dang) ;;
    *) fail "CMP_SETTING must be rec or dang, not '$SETTING'" ;;
esac
[[ $SEED =~ ^(0|[1-9][0-9]*)$ ]] || fail "CMP_SEED must be an integer >= 0 without leading zeros, not '$SEED'"
[[ $RECORD =~ ^[01]$ ]] || fail "CMP_RECORD_MATRIX must be 0 or 1, not '$RECORD'"
[[ $B =~ ^[1-9][0-9]*$ ]] && [ $((B % 65536)) -eq 0 ] \
    || fail "T12_B must be the batch tokens, a positive multiple of 65536, not '$B'"
[[ $K =~ ^[1-9][0-9]*$ ]] && [ "$K" -ge 25 ] || fail "T12_K must be the number of steps, at least 25, not '$K'"
[[ $CAP_MIN =~ ^[1-9][0-9]*$ ]] || fail "CAP_MIN must be the time limit in whole minutes, not '$CAP_MIN'"
[[ $SUBMIT_COMMIT =~ ^[0-9a-f]{40}$ ]] || fail "SUBMIT_COMMIT must be the 40-digit HEAD at submission, not '$SUBMIT_COMMIT'"
[ -z "$RETRY_OF" ] || [[ $RETRY_OF =~ ^[0-9]+$ ]] || fail "RETRY_OF must be the job id of the job retried, not '$RETRY_OF'"
if [ "$STAGE" = 2 ]; then  # stage 2 runs the records' settings as they are (todo12.md stage 2, T6 and T7)
    [ -z "$MU_SET" ] || fail "stage 2 takes no CMP_MU"
    [ -z "$LRM_SET" ] || fail "stage 2 takes no CMP_LR_MULT"
    [ -z "$SAVES_SET" ] || fail "stage 2 takes no T12_SAVE_STEPS (no saves, T7)"
    [ "$RECORD" = 1 ] || fail "stage 2 runs with CMP_RECORD_MATRIX=1 (T6)"
fi
[ -z "$MU_SET" ] || [[ $MU =~ $NUM ]] || fail "CMP_MU must be a number, not '$MU'"
[ -z "$LRM_SET" ] || [[ $LRM =~ $NUM ]] || fail "CMP_LR_MULT must be a number, not '$LRM'"
[ -z "$SAVES_SET" ] || [[ $SAVES =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] \
    || fail "T12_SAVE_STEPS must be comma-separated steps, not '$SAVES'"
# R7: variables that change what torch.compile, TF32, W&B or the imports do are refused, not dropped, so that a job
# never runs with a setting nobody chose for it
LEFT=$(compgen -e | grep -E '^(TORCHDYNAMO_|TORCH_COMPILE_|TORCHINDUCTOR_|NVIDIA_TF32_OVERRIDE$|WANDB_MODE$|PYTHONPATH$)' \
    || true)
[ -z "$LEFT" ] || fail "the job's environment has $(echo $LEFT); unset them in the submitting shell (spec 14-3 R7)"
for v in $(compgen -e); do  # the run gets its CMP_* again from train-env below, and nothing else of these
    case "$v" in SWEEP_* | PROBE_* | CMP_* | CUBLAS_WORKSPACE_CONFIG) unset "$v" ;; esac
done
# Spec 14-5 sec. 4-1: Anvil's $PROJECT, the CPUs of Bridges-2's stage 2 jobs (decision 4) and W&B's directory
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
LEDGER_DIR=$PROJECT/ledger/runs_$SUB
JOB=${SLURM_JOB_ID:-}
JOB_ID=${JOB:-<jobid>}
WANT_NAME=$NAME_IN
JOB_NAME=${SLURM_JOB_NAME:-$WANT_NAME}
[ "$JOB_NAME" = "$WANT_NAME" ] || fail "the job name is '$JOB_NAME', not $WANT_NAME"
SAVE_BYTES=1380000000  # one save of TODO2's B_full, 1.38 GB (as todo8_run.sbatch)
export WANDB_DIR=$PROJECT/wandb  # W&B working files outside the repository
LEDGER=("$PY" scripts/track3_cmp_ledger_t12s33.py)
ID=(--stage "$STAGE" --test "$TEST" --method "$METHOD" --setting "$SETTING" --seed "$SEED" --batch-tokens "$B"
    --train-steps "$K" --record-matrix "$RECORD")
[ -z "$MU_SET" ] || ID+=(--mu "$MU")
[ -z "$LRM_SET" ] || ID+=(--lr-mult "$LRM")
[ -z "$SAVES_SET" ] || ID+=(--save-steps "$SAVES")
# Also refuses an identity out of range (the ledger's train_id) and a run_id over 64 characters.
RID=$("${LEDGER[@]}" train-run-id "${ID[@]}" --job-id "$JOB_ID")
WORK=$PROJECT/runs/exp03/$SUB/${JOB_NAME}_j${JOB_ID}_r${SERIAL}/${JOB_NAME}_j$JOB_ID
RUN=$WORK/run
ENV_TEXT=$("${LEDGER[@]}" train-env "${ID[@]}" --run-dir "$RUN" --job-id "$JOB_ID" --project "$PROJECT")
ENV=()
while IFS= read -r line; do
    ENV+=("$line")
done <<< "$ENV_TEXT"

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job $JOB_ID ($JOB_NAME) on $(hostname), commit $COMMIT, run $RID, CAP_MIN $CAP_MIN${RETRY_OF:+, retry of job $RETRY_OF}"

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
    || fail "the SHA-256 of $MANIFEST is $GOT_MANIFEST_SHA, not $WANT_MANIFEST_SHA (todo12.md revision 7 (3)(iv))"
[ -d "$DATA" ] || fail "$DATA is missing"
[ -x "$TORCHRUN" ] || fail "$TORCHRUN is missing"
# 3. the seven files training reads (spec 14-3 sec. 1)
"${LEDGER[@]}" train-code-check --stage "$STAGE" || fail "the code training reads is not the code stage 1 tested; refusing to run"
# 4. the settings and the shards, without a GPU (cmp.load_config reads exactly the run's CMP_*)
SETTINGS_PY='
import json, os, sys, tempfile
repo, pair, B, K, data = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sys.path.insert(0, os.path.join(repo, "scripts"))
import track3_cmp_common as cmp
import track3_cmp_hparams as H
import track3_sweep_common as sweep
ccfg = cmp.load_config(pair)
hp, src = H.resolve(pair, ccfg, B)
print("settings (track3_cmp_hparams.resolve): " + json.dumps(hp._asdict(), sort_keys=True))
# shard_plan and reserved read data/fineweb10B under the current directory
with tempfile.TemporaryDirectory(prefix="todo12_shards_") as d:
    os.mkdir(os.path.join(d, "data"))
    os.symlink(data, os.path.join(d, "data", "fineweb10B"))
    os.chdir(d)
    try:
        plan = sweep.shard_plan(cmp.TRAIN_PATTERN, B, K)
        res = cmp.reserved(plan)
    finally:
        os.chdir(repo)
used, available, first, blocks = plan["shards_used"], plan["shards_available"], res["first_index"], res["n_blocks"]
print(f"shards: {used} of {available} used by the training, the reserved ones from index {first} ({blocks} blocks)")
'
env "${ENV[@]}" "$PY" -B -c "$SETTINGS_PY" "$PWD" "$PAIR" "$B" "$K" "$DATA" \
    || fail "the settings or the shard plan of this run are refused; refusing to run"
# 5. the time limit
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
# 6. the run's names and the ledgers
echo "ledger check (scripts/track3_cmp_ledger.py train-precheck):"
"${LEDGER[@]}" train-precheck "${ID[@]}" --ledger-dir "$LEDGER_DIR" --retry-of-job "$RETRY_OF" \
    || fail "the ledger check failed; refusing to run"
[ ! -e "$LEDGER_DIR/$RID.json" ] || fail "$LEDGER_DIR/$RID.json exists; refusing to run"
[ ! -e "$WORK" ] || fail "$WORK exists; refusing to run"
if [ -n "$SAVES_SET" ]; then
    SAVE_DIR=$PROJECT/checkpoints/$RID  # the same as SWEEP_SAVE_DIR of train-env
    [ ! -e "$SAVE_DIR" ] || fail "$SAVE_DIR exists; refusing to run"
    N_SAVES=$(echo "$SAVES" | tr ',' '\n' | wc -l | tr -d ' ')
    NEED=$((N_SAVES * SAVE_BYTES))
    AVAIL_KB=$(df -Pk "$PROJECT" | awk 'NR == 2 { print $4 }')
    [[ $AVAIL_KB =~ ^[0-9]+$ ]] || fail "df -Pk $PROJECT gave no free space ('$AVAIL_KB')"
    [ $((AVAIL_KB * 1024)) -gt "$NEED" ] \
        || fail "$((AVAIL_KB * 1024)) bytes free under $PROJECT (df), the $N_SAVES saves need more than $NEED"
    echo "free under $PROJECT: $((AVAIL_KB * 1024)) bytes (df) > $NEED bytes for $N_SAVES saves"
fi

# 7. what the run ran on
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
# Spec 14-5 sec. 4-1: revision 7 (3)(v) and (7) before any SU is used; the types are VERSIONS_PY's (cuDNN an integer,
# NCCL a string). Only in DRY_RUN with no GPU seen may cuDNN and NCCL be unavailable or null, and are then not compared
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
print("versions = the expected values (spec 14-5 sec. 4-1)")
'
COMPARED=$("$PY" -c "$COMPARE_PY" "$VERSIONS" "$WANT_TORCH" "$WANT_CUDA" "$WANT_CUDNN" "$WANT_NCCL" "$WANT_TRITON" \
    "$LENIENT") || fail "${COMPARED:-the versions cannot be compared} (todo12.md revision 7 (3)(v)); refusing to run"
echo "$COMPARED"
PIP_SHA=$("$PY" -m pip freeze | sha256sum | cut -d' ' -f1)
[ "$PIP_SHA" = "$WANT_PIP_SHA" ] || fail "the SHA-256 of pip freeze is $PIP_SHA, not $WANT_PIP_SHA; refusing to run"
echo "pip freeze sha256 $PIP_SHA = the expected value"
if [ -n "${DRY_RUN:-}" ]; then
    GPU_NAME="<nvidia-smi name>" GPU_MEM="<memory.total>" GPU_DRIVER="<driver_version>"
    echo "DRY_RUN: pip freeze sha256 $("$PY" -m pip freeze | sha256sum | cut -d' ' -f1) (not saved)"
else
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    IFS=, read -r GPU_NAME GPU_MEM GPU_DRIVER <<< "$(nvidia-smi --query-gpu=name,memory.total,driver_version \
        --format=csv,noheader | head -n 1)"
    GPU_NAME=$(echo "$GPU_NAME" | sed 's/^ *//; s/ *$//')
    GPU_MEM=$(echo "$GPU_MEM" | sed 's/^ *//; s/ *$//')
    GPU_DRIVER=$(echo "$GPU_DRIVER" | sed 's/^ *//; s/ *$//')
    [ "$GPU_NAME" = "$WANT_GPU" ] || fail "the GPU is '$GPU_NAME', not $WANT_GPU; refusing to run"
    # The run directory is made here, before the ledger, so that no ledger says running for a job that failed to set
    # it up.
    mkdir -p "$RUN/data"
    ln -s "$DATA" "$RUN/data/fineweb10B"
    "$PY" -m pip freeze > "$WORK/pip_freeze.txt"
    echo "pip freeze sha256 $(sha256sum "$WORK/pip_freeze.txt" | cut -d' ' -f1) ($WORK/pip_freeze.txt)"
fi

# 8. the commands
START=("${LEDGER[@]}" train-start "${ID[@]}" --job-id "$JOB_ID" --job-name "$JOB_NAME" --commit "$COMMIT"
       --submit-commit "$SUBMIT_COMMIT" --gpu-model "$GPU_NAME" --gpu-memory "$GPU_MEM" --gpu-driver "$GPU_DRIVER"
       --cap-min "$CAP_MIN" --manifest "$MANIFEST" --versions "$VERSIONS" --pip-freeze "$WORK/pip_freeze.txt"
       --work-dir "$RUN" --host "$(hostname)" --project "$PROJECT" --ledger-dir "$LEDGER_DIR"
       --retry-of-job "$RETRY_OF")
# Nothing after the copy's path: with no argument the code runs one trial (num_trials).
CMD=("$TORCHRUN" --standalone --nproc_per_node=1 "$PWD/$COPY")
GPU_LOG=(nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 30)
CHECK_CMD=("$PY" scripts/track3_cmp_run_check.py "$RUN/sweep")
UPLOAD=("$PY" scripts/track3_cmp_t12s33_upload.py "$LEDGER_DIR/$RID.json")
if [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is ${CUBLAS_WORKSPACE_CONFIG-not set}"
    printf 'DRY_RUN: ledger:'; printf ' %q' "${START[@]}"; echo
    echo "DRY_RUN: work dir: $RUN, data/fineweb10B -> $DATA"
    printf 'DRY_RUN: run: cd %q && env' "$RUN"; printf ' %q' "${ENV[@]}" "${CMD[@]}"; echo
    echo "DRY_RUN: gpu memory: ${GPU_LOG[*]} > $RUN/gpu_memory.csv (until torchrun ends)"  # no argument has a space
    echo "DRY_RUN: after the run: HEAD against SUBMIT_COMMIT $SUBMIT_COMMIT and git status --porcelain empty"
    echo "DRY_RUN: record check: ${CHECK_CMD[*]} > $WORK/run_check.json"
    echo "DRY_RUN: ledger end: ${LEDGER[*]} train-finish --run-id $RID --ledger-dir $LEDGER_DIR --torchrun-exit <code>" \
         "--run-check $WORK/run_check.json [--stopped-cap] [--tree-changed <HEAD> --tree-note <why>]"
    echo "DRY_RUN: upload: ${UPLOAD[*]}"
    echo "DRY_RUN: nothing was run"
    exit 0
fi
"${START[@]}"

# 9. training, the time limit
STOPPED=0
PID=
on_usr1() {
    STOPPED=1
    echo "USR1: the time limit is 300 s away; sending SIGTERM to the children of torchrun"
    if [ -n "$PID" ]; then
        pkill -TERM -P "$PID" || true
    fi
}
trap on_usr1 USR1
(cd "$RUN" && exec env "${ENV[@]}" "${CMD[@]}") &
PID=$!
"${GPU_LOG[@]}" > "$RUN/gpu_memory.csv" &
GPU_PID=$!
code=0
wait "$PID" || code=$?
if [ "$STOPPED" = 1 ]; then  # the trap ended the first wait; this one returns torchrun's own exit code
    code=0
    wait "$PID" || code=$?
fi
# Stopped after torchrun in every case, the time limit included; a sampler that already died is not an error.
kill "$GPU_PID" 2> /dev/null || true
wait "$GPU_PID" 2> /dev/null || true
# Not the default action: a USR1 that comes after torchrun ended would kill this shell before the ledger is written.
trap 'echo "USR1 after torchrun ended; ignored"' USR1
echo "torchrun exit $code (stopped by the time limit: $STOPPED)"

# 10. after the run (spec 14-3 sec. 3, in this order)
# 10.1 HEAD and the tree again: a pull while the job ran would put another commit under the run (job 46960441), and
# an edit in the tree another file (R13). As before training, only the stdout of git status is compared: a warning on
# stderr (left in this job's output) does not change the tree, and an exit other than 0 counts as changed (R17)
HEAD_AFTER=$(git --no-optional-locks rev-parse HEAD 2> /dev/null) || HEAD_AFTER=unknown
SCODE=0
STATUS_AFTER=$(git --no-optional-locks status --porcelain) || SCODE=$?
WHY=()
[ "$HEAD_AFTER" = "$SUBMIT_COMMIT" ] || WHY+=("HEAD $HEAD_AFTER after the run, not SUBMIT_COMMIT $SUBMIT_COMMIT")
[ "$SCODE" -eq 0 ] || WHY+=("git status --porcelain failed after the run (exit $SCODE)")
[ -z "$STATUS_AFTER" ] || WHY+=("git status --porcelain after the run: $(printf '%s' "$STATUS_AFTER" | tr '\n' ';')")
TREE=()
if [ ${#WHY[@]} -gt 0 ]; then
    NOTE=$(printf '%s; ' "${WHY[@]}")
    NOTE=${NOTE%; }
    echo "WARNING: $NOTE; the ledger gets tree_changed and the run is not used for the verdict" >&2
    TREE=(--tree-changed "$HEAD_AFTER" --tree-note "$NOTE")
fi
# 10.2 the record check
kcode=0
"${CHECK_CMD[@]}" > "$WORK/run_check.json" || kcode=$?
echo "track3_cmp_run_check.py exit $kcode ($WORK/run_check.json)"
# 10.3 the ledger's end
FINISH=("${LEDGER[@]}" train-finish --run-id "$RID" --ledger-dir "$LEDGER_DIR" --torchrun-exit "$code"
        --run-check "$WORK/run_check.json" ${TREE[@]+"${TREE[@]}"})
if [ "$STOPPED" = 1 ]; then
    FINISH+=(--stopped-cap)
fi
fcode=0
RESULT=$("${FINISH[@]}") || fcode=$?
echo "$RESULT"
if [ "$fcode" -ne 0 ]; then
    echo "ERROR: track3_cmp_ledger.py train-finish failed (exit $fcode); the ledger may still say running" >&2
    exit 1
fi
read -r _ _ status <<< "$RESULT"
# 10.4 W&B; a failed upload does not fail the job
"${UPLOAD[@]}" || echo "WARNING: W&B upload of $RID failed; see wandb_status in its ledger, upload again later" >&2
FAILED=0
[ "$status" = complete ] || FAILED=1
[ "$code" -eq 0 ] || FAILED=1
[ "$kcode" -eq 0 ] || FAILED=1
[ ${#TREE[@]} -eq 0 ] || FAILED=1
exit $FAILED
