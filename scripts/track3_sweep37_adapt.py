"""
exp03 stream M stage 3 (spec 11-4a sec. 4): scripts/track3_sweep37_tuned.py with the batch changed during training
(MUONH_S3_MODE adapt, simple, fixed or forced; the values, schedules, loader, probe driver and records are those of
scripts/track3_muonh_s3.py). It differs from that copy only by D1-D11 of spec 11-4a sec. 4 (tests/test_sweep37_adapt.py
checks this).

train_gpt_simple_muonh.py

This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt).
It was prepared as a simplified version of the speedrun for use in neural net optimization research.

Differs from `train_gpt_simple.py` only in the init and the optimizer: the matrix-parameter
Muon update is replaced by MuonH (the same Newton-Schulz orthogonalised direction, applied
via a hyperball projection that preserves the Frobenius norm of every hidden 2D weight
matrix at every step), and the residual-side projections / mlp.fc are initialised with
per-module multipliers on the default Kaiming init so MuonH has non-zero matrices to operate
on from step 0.
"""

import os
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import track3_sweep_common as sweep
import track3_muonh_hparams
import track3_sweep37_cbs as cbs
import track3_muonh_s3 as S3
import track3_muonh_composite as COMP


########################################
#              Dataloader              #
########################################

def _load_data_shard(file: Path):
    header = torch.from_file(str(file), False, 256, dtype=torch.int32) # header is 256 int32
    assert header[0] == 20240520, "magic number mismatch in the data .bin file"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2]) # number of tokens (claimed)
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True)
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy()) # avoid bytes->array copy
        assert nbytes == 2 * num_tokens, "number of tokens read does not match header"
    return tokens

def distributed_data_generator(filename_pattern: str, batch_size: int, seq_len=1024):
    files = sorted(Path.cwd().glob(filename_pattern))
    assert batch_size % dist.get_world_size() == 0
    local_batch_size = batch_size // dist.get_world_size()
    file_iter = iter(cbs.guard_train_files(files))
    tokens, pos = _load_data_shard(next(file_iter)), 0
    while True:
        if pos + batch_size + 1 >= len(tokens):
            tokens, pos = _load_data_shard(next(file_iter)), 0
        buf = tokens[pos + dist.get_rank() * local_batch_size:][:local_batch_size + 1]
        inputs = buf[:-1].to(device="cuda", dtype=torch.int32, non_blocking=True)
        targets = buf[1:].to(device="cuda", dtype=torch.int64, non_blocking=True)
        pos += batch_size
        yield inputs.view(-1, seq_len), targets.view(-1, seq_len)


########################################
#             Architecture             #
########################################

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), weight=self.gains.type_as(x))

class Linear(nn.Linear):
    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=True)

    def forward(self, x):
        return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))

class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        # half-truncate RoPE (w/ base freq tuning)
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim//4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim//4)]))

    def forward(self, x_BTHD: Tensor):
        pos = torch.arange(x_BTHD.size(1), dtype=torch.float32, device=x_BTHD.device)
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        self.rotary = Rotary(head_dim)

    def forward(self, x: Tensor):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), scale=0.12, is_causal=True).transpose(1, 2)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hdim = 4 * dim
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)

    def forward(self, x: Tensor):
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x

class Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = CausalSelfAttention(dim)
        self.mlp = MLP(dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, model_dim).bfloat16()
        self.blocks = nn.ModuleList([Block(model_dim) for _ in range(num_layers)])
        self.proj = Linear(model_dim, vocab_size)
        self.norm1 = RMSNorm(model_dim)
        self.norm2 = RMSNorm(model_dim)

    def forward(self, inputs: Tensor, targets: Tensor):
        x = self.norm1(self.embed(inputs))
        for block in self.blocks:
            x = block(x)
        logits = self.proj(self.norm2(x)).float()
        logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")


########################################
#              Optimizer               #
########################################

def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations, not optimizing for wallclock speed
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X

@torch.compile
def muon_update(grad, momentum, mu=0.95, nesterov=True):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    update = zeropower_via_newtonschulz5(update)
    update *= max(1, grad.size(-2) / grad.size(-1))**0.5
    return update

def scale_invariant_update_(param: Tensor, update: Tensor, lr: float, eps: float = 1e-10) -> None:
    """Hyperball-constrained step: take a Muon-orthogonalised update of size lr * ||param||,
    then renormalise back onto the Frobenius sphere of the parameter's initial radius. Preserves
    ||param|| exactly across training; the invariant lets us drop weight decay on hidden
    matrices entirely (the constraint already prevents norm growth)."""
    p_norm = param.norm()
    u_norm = update.norm()
    new_param = param - lr * update * p_norm / torch.clamp(u_norm, min=eps)
    new_norm = torch.clamp(new_param.norm(), min=eps)
    param.copy_(new_param / new_norm * p_norm)

class MuonH(torch.optim.Optimizer):
    """MuonH: same Newton-Schulz orthogonalised direction as Muon, applied via a Frobenius-
    norm-preserving hyperball projection. Used here for ALL hidden 2D weight matrices —
    q, k, v, mlp.fc, attn.proj, mlp.proj — under non-zero (Kaiming-derived) init."""
    def __init__(self, params, lr=0.014, mu=0.95):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, mu=mu)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        for group in self.param_groups:
            params = group["params"]
            params_pad = params + [torch.empty_like(params[-1])] * (world_size - len(params) % world_size)
            for base_i in range(0, len(params), world_size):
                if base_i + rank < len(params):
                    p = params[base_i + rank]
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum"] = torch.zeros_like(p)
                    update = muon_update(p.grad, state["momentum"], mu=group["mu"])
                    scale_invariant_update_(p, update, group["lr"])
                dist.all_gather(params_pad[base_i:base_i + world_size], params_pad[base_i + rank])


########################################
#                Setup                 #
########################################

# torchrun sets these env variables
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group(backend="nccl", device_id=device)
dist.barrier()
# this code can be run equivalently with 1, 2, 4, or 8 gpus.
assert 8 % dist.get_world_size() == 0

# logging setup
if dist.get_rank() == 0:
    os.makedirs("logs", exist_ok=True)
    logfile = f"logs/{uuid.uuid4()}.txt"
    print(logfile)
def print0(s, console=False, log=True):
    if dist.get_rank() == 0:
        if console:
            print(s)
        if log:
            with open(logfile, "a") as f:
                print(s, file=f)

# we begin by logging this file itself
print0(code)
print0("="*100)
print0(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}"
       + f" on {torch.cuda.get_device_name(device)} with world_size {dist.get_world_size()}")
print0("="*100)
s3cfg = S3.load_config()
T = s3cfg.tokens
print0(S3.config_line(s3cfg))

val_tokens = 20 * 524288
mbs = 64
plan = S3.shard_bound(T, S3.B_MAX)
res = cbs.reserved(plan)
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))

model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
model.compile(dynamic=False)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # we want to minimize this while still reaching 3.28 val loss

    # initialize model parameters. Per-module multipliers on the default nn.Linear Kaiming-uniform
    # init (std = 1/sqrt(3*fan_in), so ~0.0208 for fan_in=768 and ~0.0104 for fan_in=3072):
    #   - attn.proj.weight (fan_in=768):  default × 1.25 → std ≈ 0.026
    #   - mlp.proj.weight  (fan_in=3072): default × 3.0  → std ≈ 0.031
    #   - mlp.fc.weight    (fan_in=768):  default × 1.5  → std ≈ 0.031
    # qkv weights keep their default init. The vocab head (proj.weight) and all "proj" biases are
    # zeroed so initial logits are 0.
    for name, p in model.named_parameters():
        w = p.data
        if name.endswith("weight"):
            if "embed" in name:
                w.normal_()  # default torch init
            else:
                w.normal_(std=0.33**0.5 / w.size(-1)**0.5)  # default torch init
        elif name.endswith("bias"):
            w.zero_()
        elif name.endswith("gains"):
            w.normal_(mean=1, std=0)
        else:
            raise Exception(f"Uninitialized parameter: {name}")
        if name.endswith(".attn.proj.weight"):
            w.mul_(1.25)
        elif name.endswith(".mlp.proj.weight"):
            w.mul_(3.0)
        elif name.endswith(".mlp.fc.weight"):
            w.mul_(1.5)

    # create the optimizer(s)
    # aux AdamW hyperparameters grafted from the tuned baseline in
    # https://github.com/KellerJordan/modded-nanogpt/pull/323 (embed 0.3->0.7,
    # head 1/320->0.004, scalars 0.01->0.015, weight_decay 0->0.001)
    # per-module aux lr tuning around x1.3 center: head_hi (others at x1.3)
    B_start = S3.start_batch(s3cfg)
    mult = S3.MULTS[s3cfg.mult]
    lr_embed, lr_head, lr_scalar = S3.aux_lrs(B_start)
    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=lr_embed),
                        dict(params=[model.proj.weight], lr=lr_head),
                        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=lr_scalar)],
                       betas=S3.betas(B_start), eps=S3.ROW_1X.adam_eps, weight_decay=S3.ROW_1X.adam_wd, fused=True)
    optimizer2 = MuonH([p for p in model.blocks.parameters() if p.ndim == 2], lr=S3.matrix_lr(B_start, mult),
                       mu=S3.LEVELS[s3cfg.level])
    optimizers = [optimizer1, optimizer2]
    assert set(p for opt in optimizers for group in opt.param_groups
               for p in group["params"]) == set(model.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    for group in optimizer1.param_groups:
        group["cooldown_frac"] = S3.ROW_1X.aux_cooldown_frac
    for group in optimizer2.param_groups:
        group["cooldown_frac"] = S3.ROW_1X.matrix_cooldown_frac

    # learning rate schedule: stable then decay. The h (MuonH) groups use full linear cooldown
    # over the entire run (cooldown_frac=1.0); the aux (AdamW) group uses the tuned baseline's
    # cooldown_frac=0.7, matching the schedule under which the PR #323 aux lrs were tuned.
    def set_hparams(read, B_sched, B_actual):
        progress = read / T
        assert 0 <= read < T
        for opt, base in zip(optimizers, (S3.aux_lrs(B_sched), (S3.matrix_lr(B_sched, mult),))):
            for group, lr in zip(opt.param_groups, base):
                if progress < 1 - group["cooldown_frac"]:
                    eta = 1.0
                else:
                    eta = (1 - progress) / group["cooldown_frac"]
                group["lr"] = lr * eta
        for group in optimizer1.param_groups:
            group["betas"] = S3.betas(B_actual)
    train_loader = S3.TokenLoader("data/fineweb10B/fineweb_train_*.bin", _load_data_shard)
    rec = S3.AdaptRecorder(s3cfg, optimizers, train_loader, print0)
    if dist.get_rank() == 0:
        groups = {name: {k: group.get(k) for k in ("lr", "initial_lr", "weight_decay", "betas", "eps", "mu",
                                                   "cooldown_frac")}
                  for names, opt in zip(sweep.group_names(optimizers), optimizers)
                  for name, group in zip(names, opt.param_groups)}
        hp_used = S3.hparams_record(s3cfg, groups, dict(
            s3_file=os.path.abspath(S3.__file__), s3_sha256=sweep.sha256_file(S3.__file__),
            composite_file=os.path.abspath(COMP.__file__), composite_sha256=sweep.sha256_file(COMP.__file__),
            table_file=os.path.abspath(track3_muonh_hparams.__file__),
            table_sha256=sweep.sha256_file(track3_muonh_hparams.__file__),
            cbs_file=os.path.abspath(cbs.__file__), cbs_sha256=sweep.sha256_file(cbs.__file__)))
        with open(os.path.join(s3cfg.out, "hparams.json"), "x") as f:
            f.write(json.dumps(hp_used, indent=1) + "\n")
        print0("tuned_hparams: " + json.dumps(hp_used, sort_keys=True))
    save_steps = S3.save_steps(s3cfg)
    driver = S3.ProbeDriver(s3cfg, model, optimizers, res, out=s3cfg.out, print0=print0,
                            load_shard=_load_data_shard)


    ########################################
    #        Training and Validation       #
    ########################################

    for p in model.parameters():
        dist.broadcast(p.detach(), 0)
    # start the clock
    training_time = 0
    last_val_step = 0
    dist.barrier()
    t0 = time.perf_counter()
    step, read = 0, 0
    while True:

        # --------------- VALIDATION SECTION -----------------
        if driver.eval_due(read, step):
            # stop the clock
            dist.barrier()
            time_since_last_val = time.perf_counter() - t0
            step_avg = time_since_last_val / (step - last_val_step) if step > 0 else float("nan")
            last_val_step = step
            training_time += time_since_last_val
            model.eval()
            val_loss = 0
            with torch.no_grad():
                assert len(val_inputs) % mbs == 0
                for i in range(len(val_inputs) // mbs):
                    val_loss += model(val_inputs[i*mbs:(i+1)*mbs], val_targets[i*mbs:(i+1)*mbs])
            dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
            val_loss /= val_tokens
            print0(f"step:{step} tokens:{read}/{T} val_loss:{val_loss:.5f} train_time:{training_time:.3f}s"
                   + f" step_avg:{1000*step_avg:.2f}ms", console=True)
            rec.eval(step, val_loss, training_time, read)
            model.train()
            # start the clock again
            dist.barrier()
            t0 = time.perf_counter()
        if step in save_steps:
            torch.cuda.synchronize()
            ts = time.perf_counter()
            rec.save(step, model)
            torch.cuda.synchronize()
            t0 += time.perf_counter() - ts

        if read == T:
            break

        # --------------- TRAINING SECTION -----------------
        B_sched = driver.before_step(step, read)
        B_actual = min(B_sched, T - read)
        inputs, targets = train_loader.next(B_actual)
        # accumulate across microbatches in case we are running with fewer than 8 gpus
        assert len(inputs) % mbs == 0
        log_this = driver.record_due(read, step)
        for i in range(len(inputs) // mbs):
            loss = model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs])
            loss.backward()
            if log_this: rec.microbatch(i, loss)
            driver.trace_loss(loss)
        for name, p in model.named_parameters():
            assert p.grad is not None, name
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        if log_this: rec.full_batch(step)
        driver.trace_before()
        # decision 92: the summed gradient of B_actual tokens on the scale of 1x (the Recorder has read it before)
        if s3cfg.normalize and B_actual != S3.B1:
            for p in model.parameters():
                p.grad.mul_(S3.B1 / B_actual)
        # set optimization hyperparameters and take a step
        set_hparams(read, B_sched, B_actual)
        driver.trace_after()
        rec.lr(step)
        for opt in optimizers:
            opt.step()
        if log_this: rec.after_step(step, read, B_actual)
        model.zero_grad(set_to_none=True)
        approx_training_time = training_time + (time.perf_counter() - t0)
        driver.after_step(step, read, B_sched, B_actual, approx_training_time)
        step, read = step + 1, read + B_actual
        print0(f"step:{step} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/step:.2f}ms", console=True, log=False)
    rec.finish()
    driver.finish()

dist.destroy_process_group()
