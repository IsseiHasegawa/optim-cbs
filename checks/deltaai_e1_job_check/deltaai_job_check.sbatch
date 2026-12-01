#!/bin/bash
#SBATCH --partition=ghx4
#SBATCH --account=bjyc-dtai-gh
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100g
#SBATCH --job-name=exp03-todo13-djobcheck
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
# exp03 TODO13 (E1, todo/todo13.md), spec 15-1 sec. 5 (the form of spec 14-5 sec. 4-2): before E1's first submission,
# checks on a DeltaAI compute node that experiments/exp03_track3_baseline/todo13_deltaai_train.sbatch gets through
# everything before training, and that torch.compile (Triton's kernels) and NCCL work there with the job's
# environment. It makes no ledger and is not used for the DeltaAI check's verdict.
# Submit from the root of ~/soap-cbs-e1 at the commit to submit, from a shell without the variables the job refuses,
# after mkdir -p $PROJECT/wandb $PROJECT/runs/exp03/e1 $PROJECT/ledger/e1/runs $PROJECT/e1/dcheck:
#   sbatch checks/deltaai_e1_job_check/deltaai_job_check.sbatch
# The last line is CHECK PASSED if every check passed; otherwise CHECK FAILED and exit 1.
set -euo pipefail
# The values of todo13_deltaai_train.sbatch's block of expected values that this job compares
WANT_PY=/projects/bjyc/ihasegawa/envs/soap/bin/python
WANT_GPU="NVIDIA GH200 120GB"
WANT_CPUS=16
WANT_CLUSTER=delta-gh
WANT_ARCH=aarch64
cd "$SLURM_SUBMIT_DIR"
fail() {
    echo "CHECK FAILED: $*" >&2
    exit 1
}
TORCHRUN=$(dirname "$WANT_PY")/torchrun

# 1. the record
echo "uname -m: $(uname -m)"
[ "$(uname -m)" = "$WANT_ARCH" ] || fail "uname -m is not $WANT_ARCH"
echo "SLURM_CLUSTER_NAME=${SLURM_CLUSTER_NAME-<not set>}"
[ "${SLURM_CLUSTER_NAME-}" = "$WANT_CLUSTER" ] || fail "SLURM_CLUSTER_NAME is not $WANT_CLUSTER (the value train-start compares)"
echo "SLURM_CPUS_ON_NODE=${SLURM_CPUS_ON_NODE-<not set>}"
[ "${SLURM_CPUS_ON_NODE-}" = "$WANT_CPUS" ] || fail "SLURM_CPUS_ON_NODE is not $WANT_CPUS"
echo "module list:"
MCODE=0
( set +u; module list ) 2>&1 || MCODE=$?
echo "module list exit $MCODE"
echo "PATH=$PATH"
echo "command -v gcc cc:"
command -v gcc cc || true
if command -v gcc > /dev/null 2>&1; then
    echo "gcc --version: $(gcc --version 2>&1 | head -n 1)"
fi
echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH-} CC=${CC-} CXX=${CXX-} LD_PRELOAD=${LD_PRELOAD-}"
ls -ld "$PROJECT/wandb" || fail "$PROJECT/wandb is not there"
echo "$(scontrol show job "$SLURM_JOB_ID" 2>&1 | grep -o 'AllocTRES=[^ ]*' || echo 'AllocTRES not shown')"

# 2. the real job script in DRY_RUN (its environment handling, $PROJECT, the cluster, the CPUs, versions, pip freeze,
# manifest, the seven files, the settings and the shards); it makes no ledger and no run directory
echo "== the job in DRY_RUN"
DCODE=0
DRY_OUT=$(env -u SLURM_JOB_ID -u SLURM_JOB_NAME DRY_RUN=1 T12_STAGE=3 T12_TEST=chkrec CMP_METHOD=muonh CMP_SETTING=rec \
    CMP_SEED=0 CMP_RECORD_MATRIX=1 T12_B=524288 T12_K=3250 CAP_MIN=180 SUBMIT_COMMIT="$(git rev-parse HEAD)" RETRY_OF= \
    bash experiments/exp03_track3_baseline/todo13_deltaai_train.sbatch 2>&1) || DCODE=$?
printf '%s\n' "$DRY_OUT"
echo "DRY_RUN exit $DCODE"
[ "$DCODE" -eq 0 ] && [ "$(printf '%s\n' "$DRY_OUT" | tail -n 1)" = "DRY_RUN: nothing was run" ] \
    || fail "todo13_deltaai_train.sbatch did not get through DRY_RUN"

# 3. the GPU, torch.compile and NCCL, with the job's environment: the lines of the job's environment handling, and the
# caches exported only here (exported before 2, the job's R7 would refuse them); the caches are on the node and removed
echo "== GPU, compile, NCCL"
CACHE=/tmp/e1_djobcheck_$SLURM_JOB_ID
trap 'rm -rf -- "$CACHE"' EXIT
(
    unset LD_LIBRARY_PATH CC CXX
    set +u
    if module purge > /dev/null 2>&1; then PURGED=yes; else PURGED=no; fi
    set -u
    echo "module purge passed: $PURGED"
    for v in $(compgen -e | grep -E '^(CONDA_|PIP_|VIRTUAL_ENV$)' || true); do
        unset "$v"
    done
    export PATH="$(dirname "$WANT_PY"):$PATH"
    export PYTHONNOUSERSITE=1
    export TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor_cache TRITON_CACHE_DIR=$CACHE/triton_cache
    NAME=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -n 1)
    echo "nvidia-smi: $NAME"
    [ "${NAME%%,*}" = "$WANT_GPU" ] || fail "the GPU is not $WANT_GPU"
    COMPILE=$("$WANT_PY" -c 'import torch; f=torch.compile(lambda x: torch.nn.functional.gelu(x @ x).float().sum()); x=torch.randn(1024,1024,device="cuda",dtype=torch.bfloat16); print("compile ok", bool(torch.isfinite(f(x))))' 2>&1) \
        || { printf '%s\n' "$COMPILE"; fail "torch.compile failed"; }
    printf '%s\n' "$COMPILE"
    grep -qx "compile ok True" <<< "$COMPILE" || fail "torch.compile did not give compile ok True"
    NCCL=$("$TORCHRUN" --standalone --nproc_per_node=1 checks/deltaai_e1_job_check/nccl_allreduce.py 2>&1) \
        || { printf '%s\n' "$NCCL"; fail "the NCCL check failed"; }
    printf '%s\n' "$NCCL"
    printf '%s\n' "$NCCL" | grep -qx "nccl ok" || fail "the NCCL check did not print nccl ok"
)
echo "CHECK PASSED"
