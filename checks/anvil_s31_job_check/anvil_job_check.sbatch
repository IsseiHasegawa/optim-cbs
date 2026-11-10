#!/bin/bash
#SBATCH --partition=ai
#SBATCH --account=cis261753-ai
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --job-name=exp03-todo12-anvil-check
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
# exp03 TODO12 stage 3-1 case C, spec 14-5 sec. 4-2 (decision 13): before the first submission (the start of the
# freeze), checks on a compute node that experiments/exp03_track3_baseline/todo12_anvil_train.sbatch gets through
# everything before training with 12 CPUs and LD_LIBRARY_PATH, CC and CXX unset, and that torch.compile (Triton's
# kernels) and NCCL work there. It makes no ledger and is not a training job, so it is not frozen.
# Submit from the root of ~/soap-cbs-muoncmp at the commit to submit, from a shell without the variables the job refuses:
#   sbatch checks/anvil_s31_job_check/anvil_job_check.sbatch
# The last line is CHECK PASSED if every check passed; otherwise CHECK FAILED and exit 1.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
fail() {
    echo "CHECK FAILED: $*" >&2
    exit 1
}
PY=$PROJECT/envs/soap/bin/python
TORCHRUN=$PROJECT/envs/soap/bin/torchrun

# 1. the record
echo "SLURM_CLUSTER_NAME=${SLURM_CLUSTER_NAME-<not set>}"
[ "${SLURM_CLUSTER_NAME-}" = anvil ] || fail "SLURM_CLUSTER_NAME is not anvil (the value train-start compares)"
echo "SLURM_CPUS_ON_NODE=${SLURM_CPUS_ON_NODE-<not set>}"
[ "${SLURM_CPUS_ON_NODE-}" = 12 ] || fail "SLURM_CPUS_ON_NODE is not 12"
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

# 2. the real job script in DRY_RUN (its environment handling, CPUs, $PROJECT, versions, pip freeze, manifest, the seven
# files, the settings and the shards); it makes no ledger and no run directory
echo "== the job in DRY_RUN"
DCODE=0
DRY_OUT=$(env -u SLURM_JOB_ID -u SLURM_JOB_NAME DRY_RUN=1 T12_STAGE=3 T12_TEST=anvrec CMP_METHOD=muonw CMP_SETTING=rec \
    CMP_SEED=0 CMP_RECORD_MATRIX=1 T12_B=524288 T12_K=3250 CAP_MIN=180 SUBMIT_COMMIT="$(git rev-parse HEAD)" RETRY_OF= \
    bash experiments/exp03_track3_baseline/todo12_anvil_train.sbatch 2>&1) || DCODE=$?
printf '%s\n' "$DRY_OUT"
echo "DRY_RUN exit $DCODE"
[ "$DCODE" -eq 0 ] && grep -qx "DRY_RUN: nothing was run" <<< "$DRY_OUT" \
    || fail "todo12_anvil_train.sbatch did not get through DRY_RUN"

# 3. the GPU, torch.compile and NCCL, with the job's environment: the three variables unset as the job does, and the
# caches exported only here (exported before 2, the job's R7 would refuse them)
echo "== GPU, compile, NCCL"
(
    unset LD_LIBRARY_PATH CC CXX
    CACHE=/anvil/scratch/$USER/anvil_job_check_$SLURM_JOB_ID
    export TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor_cache TRITON_CACHE_DIR=$CACHE/triton_cache
    NAME=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -n 1)
    echo "nvidia-smi: $NAME"
    [ "${NAME%%,*}" = "NVIDIA H100 80GB HBM3" ] || fail "the GPU is not NVIDIA H100 80GB HBM3"
    COMPILE=$("$PY" -c 'import torch; f=torch.compile(lambda x: torch.nn.functional.gelu(x @ x).float().sum()); x=torch.randn(1024,1024,device="cuda",dtype=torch.bfloat16); print("compile ok", bool(torch.isfinite(f(x))))' 2>&1) \
        || { printf '%s\n' "$COMPILE"; fail "torch.compile failed"; }
    printf '%s\n' "$COMPILE"
    grep -qx "compile ok True" <<< "$COMPILE" || fail "torch.compile did not give compile ok True"
    NCCL=$("$TORCHRUN" --standalone --nproc_per_node=1 checks/anvil_s31_job_check/nccl_allreduce.py 2>&1) \
        || { printf '%s\n' "$NCCL"; fail "the NCCL check failed"; }
    printf '%s\n' "$NCCL"
    printf '%s\n' "$NCCL" | grep -qx "nccl ok" || fail "the NCCL check did not print nccl ok"
)
echo "CHECK PASSED"
