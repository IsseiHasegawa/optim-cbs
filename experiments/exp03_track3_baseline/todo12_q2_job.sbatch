#!/bin/bash
#SBATCH --no-requeue
# exp03 TODO12 Q2 (todo/todo12.md revision 12, "Q2の事前登録"), spec 14-7 part 2a sec. 3 and part 2b sec. 7: the job
# of Q2, the same file on DeltaAI and Anvil. todo12_q2_submit.sh gives the account, the partition, the GPU, the CPUs,
# the memory (DeltaAI only), --job-name (q2-check, q2-check2, q2-check3, or the group's name for run), --time,
# --comment="<HEAD> q2 <mode>", --output=logs/%x-%j.out and
# --export=ALL,Q2_MODE=<check|check2|check3|run>,Q2_CLUSTER=<deltaai|anvil>,SUBMIT_COMMIT=<HEAD> (run adds
# Q2_GROUP=<group>,Q2_SKIP_J=<j or empty>).
# In order (exit 2 at the first that fails, before any group is measured):
#   1. TORCHDYNAMO_*, TORCH_COMPILE_*, TORCHINDUCTOR_*, TRITON_*, NVIDIA_TF32_OVERRIDE, CUBLAS_WORKSPACE_CONFIG,
#      PYTHONPATH, PYTHONHOME or DRY_RUN in the job's environment;
#   2. the inputs, the job name of the mode, and SLURM_SUBMIT_DIR: the root of $HOME/soap-cbs-q2, clean, at
#      SUBMIT_COMMIT; run: Q2_GROUP one of the 14 groups of 3-3 and the job's name, Q2_SKIP_J empty or one j of 1-8;
#      check, check2, check3: Q2_GROUP and Q2_SKIP_J empty;
#   3. the cluster: uname -m aarch64 (deltaai); uname -m x86_64 and SLURM_CLUSTER_NAME anvil (anvil);
#   4. the environment: module purge on DeltaAI (its output dropped), CONDA_*, PIP_* and VIRTUAL_ENV unset, the bin of
#      the table's Python first in PATH, PROJECT, PYTHONNOUSERSITE=1, WANDB_MODE=disabled, TMPDIR=/tmp/q2_<job id>
#      (made here, removed at the end) with the caches of inductor and triton in it;
#   5. pip freeze's SHA-256, the versions of torch, CUDA, cuDNN, NCCL and triton, and a GPU that torch sees.
# 6. records what the job ran on (the GPU, the node, SLURM_CLUSTER_NAME, uname -m here; module list, LD_LIBRARY_PATH,
# gcc and cc, pip freeze's SHA-256 and the versions in $PROJECT/q2/logs/q2job_j<job id>.env.log). 7. measures the
# groups of the mode one after another (check: q2chk_muonw, q2chk_muon1, q2chk_muonh, q2chk_muon2; check2 and check3:
# q2chk_muonh, which the driver writes to its next measurement folder, _r<n>; run: Q2_GROUP, with --skip-j Q2_SKIP_J
# when that is not empty) with torchrun --standalone --local-addr
# 127.0.0.1; a group that stops does not stop the next. torchrun --standalone binds its rendezvous store and the store
# it shares with the worker to port 0, a free port the system gives (torch 2.14.0, torch/distributed/run.py and
# elastic/rendezvous), so two jobs on one node do not meet on a port. --local-addr 127.0.0.1 keeps the rendezvous from
# waiting on a host name that does not resolve (seen on the Mac, report of part 2a 4-1); one node and one process, and
# the driver never calls init_process_group, so what is measured does not change (revision 1).
# torchrun's standard error goes to $PROJECT/q2/logs/<group>_j<job id>.torchrun.log;
# its standard output, the driver's screen lines, comes here. 8. exit 0 when every group's torchrun exits 0, else 2.
# This job's output holds the lines "q2 job: ...", the driver's lines and "q2 <group> torchrun exit <n>" only: no K, no
# value of a probe, no path.
# --- the cluster table (spec 14-7 part 2a sec. 1; todo12_q2_submit.sh holds the same table) ---
DELTAAI_PROJECT=/work/hdd/bjyc/ihasegawa
DELTAAI_PY=/projects/bjyc/ihasegawa/envs/soap/bin/python
ANVIL_PROJECT=/anvil/projects/x-cis261753
ANVIL_PY=/anvil/projects/x-cis261753/envs/soap/bin/python
WANT_TREE=soap-cbs-q2
WANT_PIP_SHA=d14a0a46c1925978853a76c5d94a21e2b48553232c816b0fc0e52ca80f7899b0
WANT_TORCH=2.14.0+cu130
WANT_CUDA=13.0
WANT_CUDNN=92400
WANT_NCCL="(2, 30, 7)"
WANT_TRITON=3.8.0
TMP_ROOT=/tmp
# --- end of the cluster table ---
set -uo pipefail
say() {
    echo "q2 job: $*"
}
stop() {
    echo "q2 job: ERROR: $*; no group is measured"
    exit 2
}
# 1. variables that would change what the driver does, and DRY_RUN (the submit script's own, never a job's)
# --- the variables a job refuses (spec 14-7 part 2a sec. 3-1; todo12_q2_submit.sh holds the same lines) ---
REFUSED='^(TORCHDYNAMO_|TORCH_COMPILE_|TORCHINDUCTOR_|TRITON_|NVIDIA_TF32_OVERRIDE$|CUBLAS_WORKSPACE_CONFIG$'
REFUSED+='|PYTHONPATH$|PYTHONHOME$)'
# --- end of the variables a job refuses ---
LEFT=$(compgen -e | grep -E -e "$REFUSED" -e '^DRY_RUN$' || true)
[ -z "$LEFT" ] || stop "the job's environment has $(echo $LEFT)"
# 2. the inputs, the job name, the tree
MODE=${Q2_MODE:-}
CLUSTER=${Q2_CLUSTER:-}
COMMIT=${SUBMIT_COMMIT:-}
GROUP=${Q2_GROUP:-}
SKIP_J=${Q2_SKIP_J:-}
SKIP_ARGS=()
case "$MODE" in
    check) WANT_NAME=q2-check
           RUN_GROUPS=(q2chk_muonw q2chk_muon1 q2chk_muonh q2chk_muon2) ;;
    check2) WANT_NAME=q2-check2
            RUN_GROUPS=(q2chk_muonh) ;;
    check3) WANT_NAME=q2-check3
            RUN_GROUPS=(q2chk_muonh) ;;
    run) GROUP_RE='^(q2_(muonw|muon1|muonh|muon2)_(95|975|929)_s1|q2_muonh_95_s[23])$'
         [[ $GROUP =~ $GROUP_RE ]] || stop "Q2_GROUP is not one of the groups of the production"
         [[ -z $SKIP_J || $SKIP_J =~ ^[1-8]$ ]] || stop "Q2_SKIP_J is not empty or one j"
         WANT_NAME=$GROUP
         RUN_GROUPS=("$GROUP")
         [ -z "$SKIP_J" ] || SKIP_ARGS=(--skip-j "$SKIP_J") ;;
    *) stop "Q2_MODE is not one of the modes of the job" ;;
esac
if [ "$MODE" != run ]; then
    [ -z "$GROUP" ] && [ -z "$SKIP_J" ] || stop "Q2_GROUP or Q2_SKIP_J is set in a check mode"
fi
case "$CLUSTER" in
    deltaai | anvil) ;;
    *) stop "Q2_CLUSTER is not deltaai or anvil" ;;
esac
[[ $COMMIT =~ ^[0-9a-f]{40}$ ]] || stop "SUBMIT_COMMIT is not a full commit hash"
[ "${SLURM_JOB_NAME:-}" = "$WANT_NAME" ] || stop "the job name is not the one of the mode"
[[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ ]] || stop "SLURM_JOB_ID is not a job id"
cd "${SLURM_SUBMIT_DIR:-/nonexistent}" 2> /dev/null || stop "SLURM_SUBMIT_DIR cannot be entered"
TOP=$(git rev-parse --show-toplevel 2> /dev/null) || stop "SLURM_SUBMIT_DIR is not in a git repository"
WANT=$(cd "$HOME/$WANT_TREE" 2> /dev/null && pwd -P || true)
[ -n "$WANT" ] && [ "$(pwd -P)" = "$WANT" ] && [ "$(cd "$TOP" && pwd -P)" = "$WANT" ] \
    || stop "SLURM_SUBMIT_DIR is not the root of \$HOME/$WANT_TREE"
STATUS=$(git --no-optional-locks status --porcelain 2> /dev/null) || stop "git status fails"
[ -z "$STATUS" ] || stop "the working tree is not clean"
HEAD=$(git --no-optional-locks rev-parse HEAD 2> /dev/null) || stop "git rev-parse HEAD fails"
[ "$HEAD" = "$COMMIT" ] || stop "HEAD is not SUBMIT_COMMIT (the tree moved after the submission)"
# 3. the cluster
ARCH=$(uname -m)
case "$CLUSTER" in
    deltaai) [ "$ARCH" = aarch64 ] || stop "uname -m is not the one of deltaai"
             PROJECT_DIR=$DELTAAI_PROJECT
             PY=$DELTAAI_PY ;;
    anvil) [ "$ARCH" = x86_64 ] && [ "${SLURM_CLUSTER_NAME:-}" = anvil ] \
               || stop "uname -m or SLURM_CLUSTER_NAME is not the one of anvil"
           PROJECT_DIR=$ANVIL_PROJECT
           PY=$ANVIL_PY ;;
esac
# 4. the environment
PURGED=
if [ "$CLUSTER" = deltaai ]; then
    if module purge > /dev/null 2>&1; then PURGED=yes; else PURGED=no; fi
fi
for v in $(compgen -e | grep -E '^(CONDA_|PIP_|VIRTUAL_ENV$)' || true); do
    unset "$v"
done
PYBIN=$(dirname "$PY")
export PATH="$PYBIN:$PATH"
export PROJECT=$PROJECT_DIR
export PYTHONNOUSERSITE=1
export WANDB_MODE=disabled
Q2_TMP=$TMP_ROOT/q2_$SLURM_JOB_ID
mkdir -p "$Q2_TMP" || stop "TMPDIR cannot be made"
trap 'rm -rf -- "$Q2_TMP"' EXIT
export TMPDIR=$Q2_TMP
export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
export TRITON_CACHE_DIR=$TMPDIR/triton
[ -z "$PURGED" ] || say "module purge: $PURGED"
mkdir -p "$PROJECT/q2/logs" || stop "the folder of the logs cannot be made"
ENVLOG=$PROJECT/q2/logs/q2job_j$SLURM_JOB_ID.env.log
# 5. the environment's checks: yes or no and the versions only on this output, the values in the env log
VERSIONS_PY='
import json, sys
want = dict(torch=sys.argv[1], cuda=sys.argv[2], cudnn=int(sys.argv[3]), nccl=sys.argv[4], triton=sys.argv[5])
got = {}
def get(key, f):
    try:
        got[key] = f()
    except Exception as e:
        got[key] = f"unavailable: {type(e).__name__}"
def nccl():
    v = torch.cuda.nccl.version()
    return str(tuple(v)) if isinstance(v, (tuple, list)) else str(v)
def triton_version():
    import triton
    return triton.__version__
try:
    import torch
except Exception as e:
    torch = None
    got["import"] = f"unavailable: {type(e).__name__}"
if torch is not None:
    get("torch", lambda: str(torch.__version__))
    get("cuda", lambda: torch.version.cuda)
    get("cudnn", torch.backends.cudnn.version)
    get("nccl", nccl)
    get("triton", triton_version)
    get("cuda_available", torch.cuda.is_available)
print("versions " + json.dumps(got, sort_keys=True), file=sys.stderr)
same = all(type(got.get(k)) is type(v) and got.get(k) == v for k, v in want.items())
print("q2 job: torch {}, cuda {}, cudnn {}, nccl {}, triton {}: as expected {}".format(
    *(got.get(k) for k in ("torch", "cuda", "cudnn", "nccl", "triton")), "yes" if same else "no"))
seen = got.get("cuda_available") is True
print("q2 job: torch sees a GPU: " + ("yes" if seen else "no"))
sys.exit(0 if same and seen else 1)
'
PIP_SHA=$("$PY" -m pip freeze 2> /dev/null | sha256sum | cut -d' ' -f1)
echo "pip freeze sha256 $PIP_SHA" >> "$ENVLOG"
if [ "$PIP_SHA" = "$WANT_PIP_SHA" ]; then PIP_OK=yes; else PIP_OK=no; fi
say "pip freeze hash as expected: $PIP_OK"
VCODE=0
"$PY" -c "$VERSIONS_PY" "$WANT_TORCH" "$WANT_CUDA" "$WANT_CUDNN" "$WANT_NCCL" "$WANT_TRITON" 2>> "$ENVLOG" || VCODE=$?
[ "$PIP_OK" = yes ] || stop "pip freeze is not the expected one"
[ "$VCODE" -eq 0 ] || stop "the versions or the GPU are not the expected ones"
# 6. what the job ran on
IFS=, read -r GPU_NAME GPU_DRIVER GPU_MEM <<< "$(nvidia-smi --query-gpu=name,driver_version,memory.total \
    --format=csv,noheader 2> /dev/null | head -n 1)"
trim() {
    echo "$1" | sed 's/^ *//; s/ *$//'
}
say "gpu $(trim "${GPU_NAME:-?}"), driver $(trim "${GPU_DRIVER:-?}"), memory $(trim "${GPU_MEM:-?}")"
say "node $(hostname)"
say "SLURM_CLUSTER_NAME ${SLURM_CLUSTER_NAME:-(not set)}"
say "uname -m $ARCH"
{
    echo "module list:"
    module list 2>&1
    echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
    echo "command -v gcc cc:"
    command -v gcc cc
} >> "$ENVLOG" 2>&1
say "checks passed: mode $MODE, cluster $CLUSTER, HEAD = SUBMIT_COMMIT"
# 7. the groups, one after another
DATA=$PROJECT/data/track3/fineweb10B
N_RUN=0
N_OK=0
for G in "${RUN_GROUPS[@]}"; do
    code=0
    # ${SKIP_ARGS[@]+...}: an empty array under set -u (bash before 4.4)
    "$PYBIN/torchrun" --standalone --nproc_per_node=1 --local-addr 127.0.0.1 scripts/track3_cmp_q2_probe.py \
        --group "$G" --data-dir "$DATA" --cluster "$CLUSTER" ${SKIP_ARGS[@]+"${SKIP_ARGS[@]}"} < /dev/null \
        2>> "$PROJECT/q2/logs/${G}_j$SLURM_JOB_ID.torchrun.log" || code=$?
    echo "q2 $G torchrun exit $code"
    N_RUN=$((N_RUN + 1))
    [ "$code" -ne 0 ] || N_OK=$((N_OK + 1))
done
# 8. the end
rm -rf -- "$Q2_TMP"
echo "q2 job end: groups $N_RUN, exit 0 in $N_OK"
[ "$N_OK" -eq "$N_RUN" ] && exit 0
exit 2
