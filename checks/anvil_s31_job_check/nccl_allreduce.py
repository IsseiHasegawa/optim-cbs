"""Spec 14-5 sec. 4-2: an NCCL process group under torchrun --standalone --nproc_per_node=1 (as the training job runs);
one tensor on the GPU is all-reduced and must keep its value (one process). Prints nccl ok, else exits 1."""
import os
import sys

import torch
import torch.distributed as dist


def main():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group(backend="nccl")
    try:
        x = torch.arange(8, dtype=torch.float32, device="cuda")
        want = x.clone()
        dist.all_reduce(x)
        torch.cuda.synchronize()
        ok = dist.get_world_size() == 1 and torch.equal(x, want)
    finally:
        dist.destroy_process_group()
    print("nccl ok" if ok else "nccl: the all_reduce changed the tensor")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
