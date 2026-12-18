"""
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
T_PROCESS_START = time.time()  # exp04: the start of todo2.md's compile time
import argparse
import hashlib
import json
import math
import re
from fractions import Fraction
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist


########################################
#         exp04: the arguments         #
########################################

def parse_args(argv):
    """The model, batch, run length, val interval, microbatch, settings rule and seed of an exp04 run; the defaults
    give #37's run. train_steps is the schedule's tokens over the batch. #37's optional last argument num_trials is
    kept (exp04 todo4.md). exp04 todo5.md adds MuonH's momentum mu (0 allowed), MuonH's LR at batch 524,288 (LR_ref)
    and the rule of the auxiliary AdamW's LRs (sqrt: moved by sqrt(kappa) as TODO4; ref: #37's at every batch), which
    change MuonH or the AdamW LRs only; their defaults give TODO4's run. --cbs-steps and --cbs-out turn on
    exp04_cbs.py's record at those steps (exp04 todo3.md); without them nothing of it is imported or run."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-layers", type=int, default=12)
    ap.add_argument("--model-dim", type=int, default=768)
    ap.add_argument("--batch-size", type=int, default=8 * 64 * 1024, help="tokens")
    ap.add_argument("--schedule-tokens", type=int, default=3250 * 8 * 64 * 1024)
    ap.add_argument("--val-every-tokens", type=int, default=None, help="default: #37's every 125 steps")
    ap.add_argument("--microbatch", type=int, choices=(64, 32), default=64, help="training sequences")
    ap.add_argument("--batch-rule", choices=("none", "todo4"), default="none")
    ap.add_argument("--seed", type=int, default=None, help="default: no seed is set, as #37")
    ap.add_argument("--muon-mu", type=float, default=0.95, help="MuonH's momentum, 0 <= mu < 1")
    ap.add_argument("--muon-lr-ref", type=float, default=0.018, help="MuonH's LR at batch 524,288")
    ap.add_argument("--aux-lr-rule", choices=("sqrt", "ref"), default="sqrt", help="the auxiliary AdamW's LRs")
    ap.add_argument("--cbs-steps", default=None, help="comma-separated, ascending, each before the last step")
    ap.add_argument("--cbs-out", default=None, help="the folder of the estimate records")
    ap.add_argument("num_trials", nargs="?")
    args = ap.parse_args(argv)
    for name in ("num_layers", "model_dim", "batch_size", "schedule_tokens"):
        if getattr(args, name) <= 0:
            ap.error(f"--{name.replace('_', '-')} must be positive")
    if args.val_every_tokens is not None and args.val_every_tokens <= 0:
        ap.error("--val-every-tokens must be positive")
    if args.seed is not None and args.seed < 0:
        ap.error("--seed must not be negative")
    if not 0 <= args.muon_mu < 1:
        ap.error(f"--muon-mu {args.muon_mu} is not in [0, 1)")
    if not (math.isfinite(args.muon_lr_ref) and args.muon_lr_ref > 0):
        ap.error(f"--muon-lr-ref {args.muon_lr_ref} is not a positive number")
    # rule none keeps #37's AdamW LRs at every batch already, so ref would change nothing there
    if args.aux_lr_rule == "ref" and args.batch_rule != "todo4":
        ap.error("--aux-lr-rule ref needs --batch-rule todo4")
    # one GPU: the batch must be whole microbatches of 1024-token sequences, checked before the compile
    if args.batch_size % (args.microbatch * 1024):
        ap.error(f"--batch-size {args.batch_size} is not a multiple of {args.microbatch} x 1024 tokens")
    if args.schedule_tokens % args.batch_size:
        ap.error(f"--schedule-tokens {args.schedule_tokens} is not a multiple of --batch-size {args.batch_size}")
    args.train_steps = args.schedule_tokens // args.batch_size
    if args.cbs_steps is None:
        if args.cbs_out is not None:
            ap.error("--cbs-out is given without --cbs-steps")
        args.cbs_steps = ()
    else:
        if not re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*)*", args.cbs_steps):
            ap.error(f"--cbs-steps must be comma-separated positive integers, not {args.cbs_steps!r}")
        steps = tuple(int(x) for x in args.cbs_steps.split(","))
        if list(steps) != sorted(set(steps)):
            ap.error(f"--cbs-steps {args.cbs_steps} is not ascending without repeats")
        # stream M's rule (1..K-1): the step s that trains, its estimate taken before its update
        if steps[-1] > args.train_steps - 1:
            ap.error(f"--cbs-steps {args.cbs_steps}: a step after {args.train_steps - 1}, the last step that trains")
        if args.cbs_out is None:
            ap.error("--cbs-steps needs --cbs-out")
        # the records are made once per run and never replaced, so a second trial would have nowhere to write
        if args.num_trials is not None:
            ap.error("--cbs-steps runs one trial: num_trials is refused")
        args.cbs_steps = steps
    return args


def val_step(step, batch_size, val_every_tokens):
    """Whether #37's loop runs a val before training step `step` (the last step's val is the loop's own): every 125
    steps as #37 without val_every_tokens; with it, step 0 and the first step at which the tokens trained reach each
    multiple of it (exp04 todo4.md revision 1, item 6)."""
    if val_every_tokens is None:
        return step % 125 == 0
    return step == 0 or step * batch_size // val_every_tokens > (step - 1) * batch_size // val_every_tokens


REF_BATCH = 8 * 64 * 1024  # #37's batch: kappa = 1


def batch_hparams(batch_size, rule, muon_lr_ref=0.018, aux_lr_rule="sqrt"):
    """The optimizers' settings: #37's with MuonH lr muon_lr_ref (rule none), or exp04 todo4.md's rule from #37's at
    kappa = batch / 524,288 (rule todo4): MuonH lr muon_lr_ref sqrt(kappa), the AdamW lrs #37's x sqrt(kappa) (aux
    rule sqrt) or #37's (aux rule ref, exp04 todo5.md "学習率の決め方" 7 (b)), AdamW beta2 0.95^kappa under both aux
    rules; beta1 and the rest stay #37's. The defaults give TODO4's values exactly (the same expressions); at kappa = 1
    the rule gives #37's values exactly (sqrt(1) and x^1 are exact)."""
    hp = dict(muon_lr=muon_lr_ref, adam_lr_embed=0.910, adam_lr_head=0.0064, adam_lr_scalar=0.0195, adam_beta1=0.8,
              adam_beta2=0.95)
    if rule == "todo4":
        kappa = batch_size / REF_BATCH
        root = math.sqrt(kappa)
        hp.update(muon_lr=muon_lr_ref * root, adam_beta2=0.95 ** kappa)
        if aux_lr_rule == "sqrt":
            hp.update(adam_lr_embed=0.910 * root, adam_lr_head=0.0064 * root, adam_lr_scalar=0.0195 * root)
    return hp


def params_sha256(model):
    """SHA-256 of every parameter's name, dtype, shape and bytes, in the order of named_parameters."""
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        t = p.detach().cpu().contiguous()
        h.update(f"{name}:{t.dtype}:{tuple(t.shape)}\n".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

args = parse_args(sys.argv[1:])
sys.argv[1:] = [] if args.num_trials is None else [args.num_trials]  # #37 reads num_trials from sys.argv[-1]
if args.cbs_steps:
    sys.path.append(str(Path(__file__).resolve().parent))
    import exp04_cbs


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
    file_iter = iter(files)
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
print0(f"exp04_args: num_layers:{args.num_layers} model_dim:{args.model_dim} batch_size:{args.batch_size}"
       + f" schedule_tokens:{args.schedule_tokens} train_steps:{args.train_steps} stop_step:None")
print0(f"exp04_timing: process_start at:{T_PROCESS_START:.3f}", console=True)

val_tokens = 20 * 524288
batch_size = args.batch_size
mbs = 64
train_mbs = args.microbatch  # exp04 TODO4: the training's microbatch; the val keeps #37's 64
hp = batch_hparams(batch_size, args.batch_rule, args.muon_lr_ref, args.aux_lr_rule)
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))

model = GPT(vocab_size=50304, num_layers=args.num_layers, model_dim=args.model_dim).cuda()
model.compile(dynamic=False)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # we want to minimize this while still reaching 3.28 val loss
    train_steps = args.train_steps

    # exp04 TODO4: an explicit seed (todo4.md "seed") right before #37's init, which sets every parameter
    if args.seed is not None:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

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
    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=hp["adam_lr_embed"]),
                        dict(params=[model.proj.weight], lr=hp["adam_lr_head"]),
                        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=hp["adam_lr_scalar"])],
                       betas=(hp["adam_beta1"], hp["adam_beta2"]), eps=1e-10, weight_decay=0.001, fused=True)
    optimizer2 = MuonH([p for p in model.blocks.parameters() if p.ndim == 2], lr=hp["muon_lr"], mu=args.muon_mu)
    optimizers = [optimizer1, optimizer2]
    assert set(p for opt in optimizers for group in opt.param_groups
               for p in group["params"]) == set(model.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    for group in optimizer1.param_groups:
        group["cooldown_frac"] = 0.85  # aux cooldown sweep (PR #323 baseline uses 0.7)
    for group in optimizer2.param_groups:
        group["cooldown_frac"] = 1.0
    # exp04 TODO5: the settings the optimizers hold (todo4.md "batchごとの設定", todo5.md "変える条件")
    print0("todo5_hparams: " + json.dumps(dict(
        batch_rule=args.batch_rule, kappa=str(Fraction(batch_size, REF_BATCH)), microbatch=train_mbs,
        val_microbatch=mbs, val_every_tokens=args.val_every_tokens, seed=args.seed, muon_lr_ref=args.muon_lr_ref,
        aux_lr_rule=args.aux_lr_rule, cbs_steps=list(args.cbs_steps),
        adamw=[dict(lr=g["initial_lr"], betas=list(g["betas"]), eps=g["eps"], weight_decay=g["weight_decay"],
                    cooldown_frac=g["cooldown_frac"]) for g in optimizer1.param_groups],
        muonh=[dict(lr=g["initial_lr"], mu=g["mu"], cooldown_frac=g["cooldown_frac"])
               for g in optimizer2.param_groups]), sort_keys=True), console=True)

    # learning rate schedule: stable then decay. The h (MuonH) groups use full linear cooldown
    # over the entire run (cooldown_frac=1.0); the aux (AdamW) group uses the tuned baseline's
    # cooldown_frac=0.7, matching the schedule under which the PR #323 aux lrs were tuned.
    def set_hparams(step):
        progress = step / train_steps
        assert 0 <= progress < 1
        for opt in optimizers:
            for group in opt.param_groups:
                if progress < 1 - group["cooldown_frac"]:
                    eta = 1.0
                else:
                    eta = (1 - progress) / group["cooldown_frac"]
                group["lr"] = group["initial_lr"] * eta

    # exp04 TODO3's record of the training's microbatches at the steps of --cbs-steps (exp04_cbs.py), in the training's
    # microbatch (todo5.md "ついでに記録するもの")
    cbs = None
    if args.cbs_steps:
        cbs = exp04_cbs.Hooks(model, optimizers, batch_size=batch_size, train_steps=train_steps, steps=args.cbs_steps,
                              out=args.cbs_out, print0=print0, ns_fn=zeropower_via_newtonschulz5, mb_seq=train_mbs)

    ########################################
    #        Training and Validation       #
    ########################################

    train_loader = distributed_data_generator("data/fineweb10B/fineweb_train_*.bin", batch_size)
    for p in model.parameters():
        dist.broadcast(p.detach(), 0)
    # exp04 TODO5: the initial parameters (todo4.md "seed"), before the clock starts
    print0(f"todo5_init: seed:{args.seed} params_sha256:{params_sha256(model)}", console=True)
    # start the clock
    training_time = 0
    last_val_step = 0
    dist.barrier()
    t0 = time.perf_counter()
    for step in range(train_steps + 1):

        # --------------- VALIDATION SECTION -----------------
        if step == train_steps or val_step(step, batch_size, args.val_every_tokens):
            # stop the clock
            dist.barrier()
            time_since_last_val = time.perf_counter() - t0
            step_avg = time_since_last_val / (step - last_val_step) if step > 0 else float("nan")
            last_val_step = step
            training_time += time_since_last_val
            # exp04: the val's own times; the sync makes them independent of what the barrier waits for
            val_clock_stop = time.time()
            torch.cuda.synchronize()
            val_start = time.time()
            model.eval()
            val_loss = 0
            with torch.no_grad():
                assert len(val_inputs) % mbs == 0
                for i in range(len(val_inputs) // mbs):
                    val_loss += model(val_inputs[i*mbs:(i+1)*mbs], val_targets[i*mbs:(i+1)*mbs])
            dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
            val_loss /= val_tokens
            print0(f"step:{step}/{train_steps} val_loss:{val_loss:.5f} train_time:{training_time:.3f}s"
                   + f" step_avg:{1000*step_avg:.2f}ms", console=True)
            torch.cuda.synchronize()
            print0(f"exp04_timing: val step:{step} clock_stop:{val_clock_stop:.3f} start:{val_start:.3f}"
                   + f" end:{time.time():.3f} max_memory_allocated:{torch.cuda.max_memory_allocated()}", console=True)
            model.train()
            # start the clock again
            dist.barrier()
            t0 = time.perf_counter()

        if step == train_steps:
            break

        # --------------- TRAINING SECTION -----------------
        inputs, targets = next(train_loader)
        # accumulate across microbatches in case we are running with fewer than 8 gpus
        assert len(inputs) % train_mbs == 0
        if cbs is not None:
            cbs.begin_microbatches(step, len(inputs) // train_mbs, inputs, targets)
        for i in range(len(inputs) // train_mbs):
            model(inputs[i*train_mbs:(i+1)*train_mbs], targets[i*train_mbs:(i+1)*train_mbs]).backward()
            if cbs is not None:
                cbs.after_microbatch(i)
        for name, p in model.named_parameters():
            assert p.grad is not None, name
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        # exp04 TODO3: before opt.step(), since muon_update overwrites p.grad
        if cbs is not None:
            cbs.before_opt_step(step)
        # set optimization hyperparameters and take a step
        set_hparams(step)
        for opt in optimizers:
            opt.step()
        model.zero_grad(set_to_none=True)
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)
        # exp04: the end of step 1 (the compile time) and of step 50 (the start of the speed window), after the GPU
        if step + 1 in (1, 50):
            torch.cuda.synchronize()
            print0(f"exp04_timing: step_end step:{step + 1} at:{time.time():.3f}"
                   + f" train_time:{training_time + (time.perf_counter() - t0):.3f}", console=True)
    if cbs is not None:
        cbs.finish()

dist.destroy_process_group()
