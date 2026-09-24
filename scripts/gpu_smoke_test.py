"""Smoke test for a GPU node: checks CUDA, a BF16 matmul, and W&B logging."""
import os
import socket
import time

import torch
import wandb

assert torch.cuda.is_available(), "CUDA is not available on this node"
gpu = torch.cuda.get_device_name(0)
host = socket.gethostname()

run = wandb.init(
    entity="hasegawa01-allegheny-college", project="soap-cbs",
    group="setup-test", name=f"gpu_smoke_{host}", job_type="smoke-test",
    config=dict(host=host, gpu=gpu, torch=torch.__version__, cuda=torch.version.cuda,
                slurm_job_id=os.environ.get("SLURM_JOB_ID")),
)

n = 8192
x = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
for step in range(20):
    start = time.time()
    y = x @ x
    torch.cuda.synchronize()
    tflops = 2 * n**3 / (time.time() - start) / 1e12
    wandb.log({"bf16_matmul_tflops": tflops}, step=step)

print(f"host={host} gpu={gpu} torch={torch.__version__} last_tflops={tflops:.1f}")
run.finish()
