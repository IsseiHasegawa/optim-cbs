#!/bin/bash
#SBATCH -J anvil-env-check
#SBATCH -p ai
#SBATCH -A cis261753-ai
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH -t 00:15:00
#SBATCH -o /home/x-ihasegawa/anvil_env_2026-11-07/env_check_%j.out
#SBATCH --no-requeue
PY=/anvil/projects/x-cis261753/envs/soap/bin/python
W=/anvil/scratch/x-ihasegawa/env_check_$SLURM_JOB_ID
mkdir -p $W && cd $W
export TORCHINDUCTOR_CACHE_DIR=$W/inductor TRITON_CACHE_DIR=$W/triton WANDB_DIR=$W
echo "== node"; hostname; date
echo "== driver"; nvidia-smi; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; cat /proc/driver/nvidia/version
echo "== cc"; command -v gcc cc; gcc --version | head -1
echo "== torch"; $PY -c 'import torch; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.nccl.version()); print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))'; echo "torch exit $?"
echo "== compile"; $PY -c 'import torch; f=torch.compile(lambda x: torch.nn.functional.gelu(x @ x).float().sum()); x=torch.randn(1024,1024,device="cuda",dtype=torch.bfloat16); print("compile ok", bool(torch.isfinite(f(x))))'; echo "compile exit $?"
echo "== smoke"; $PY ~/anvil_env_2026-11-07/gpu_smoke_test.py; echo "smoke exit $?"
date
