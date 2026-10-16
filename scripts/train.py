"""Train a small decoder-only Transformer on tokenized FineWeb-Edu with AdamW, SOAP, Muon, or KL-SOAP.

Written for stage A-1 of GPU_EXPERIMENT_PROTOCOL_JA.md (sec. 6.1-6.2): correctness checks and
throughput / memory measurement. Main design points:

  * Model follows protocol sec. 4.1 (8 blocks, width 384, 6 heads, SwiGLU 1024, RMSNorm, RoPE,
    no biases, tied input/output embedding, dropout 0). The parameter count P is measured, not assumed.
  * Data order is a seeded permutation of fixed-length sequences, so every optimizer and batch size
    with the same seed sees the same token stream (protocol sec. 4.2). Data is never repeated.
  * The optimizer steps once per global batch; gradient accumulation only splits the batch in memory.
  * LR schedule (spec 0-3): linear warmup, constant, then linear decay over the last fraction of the horizon,
    defined in updates of the horizon S = round(OT * 20P / (B * L)), so that the same fraction of the horizon
    has the same multiplier at every batch size. One multiplier scales every parameter group.
  * Checkpoints contain weights, full optimizer state, step, data cursor and RNG states.
  * Diagnostics (spec 0-4): gradient clipping with its firing rate, per-step gradient norms in grad_norms.npy,
    weight-decay totals, per-step update norms and moment norms at token points. They only read tensors.
  * Evaluation (spec 0-5): a dev subset at token points (the same positions at every batch size), appended to
    eval_curve.jsonl; a complete run ends with one fp32 evaluation of the whole dev split (and of test.bin in
    confirmation runs). Evaluation does not change training.
  * Each run logs to W&B and writes one ledger file <ledger-dir>/<run_id>.json (protocol sec. 13.2): created
    with status "running" before the first step, replaced with the final record at the end.
  * Before train.bin is read (spec 0-7), every check that can fail without it: the code version from git (a
    non-test role needs a clean tree), CUDA (except role test), the GPU-hour cap, the manifest, the schedule and the
    data amount, the optimizers' pinned versions, and the run_id.

Optimizer sources (pinned):
  SOAP  third_party/soap.py = github.com/nikhilvyas/SOAP @ a1e553530fde97d0e6b307d7c82ac6d38b072340 (MIT)
  Muon  pip package from github.com/KellerJordan/Muon @ f98f1cacc0263b04290753e32be8d498c1efc806 (MIT)
  KL-SOAP third_party/kl_opt.py = github.com/yorkerlin/KL-Methods @ a02e6221556301cf84f9607c73f327910afb2b95
          (no license grant: fetched by scripts/fetch_kl_opt.py, never committed; protocol sec. 16 (v))
"""
import time

IMPORT_START = time.time()  # before the heavy imports (torch), so startup cost includes them (protocol sec. 13)

import argparse
import collections.abc
import datetime
import hashlib
import json
import math
import os
import random
import re
import signal
import socket
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "third_party"))

SOAP_COMMIT = "a1e553530fde97d0e6b307d7c82ac6d38b072340"
SOAP_SHA256 = "9e9021335ad02371584622fa256e73fe75f3eb74446a8d8a216e956534148f6b"
MUON_COMMIT = "f98f1cacc0263b04290753e32be8d498c1efc806"
KL_COMMIT = "a02e6221556301cf84f9607c73f327910afb2b95"
KL_SHA256 = "442d743e516f7ed453e60d0502460ffdc744b8e1708dbdac56d4aef0929a9c1a"
KL_OPT_FILE = REPO / "third_party" / "kl_opt.py"
# KL-SOAP side of --optimizer klsoap (spec 0-6 sec. 3.2.2; handoff D9): fp32 state, upstream clamping / damping / init
# factor, no gradient normalization. The LR, betas, eps, weight decay and frequency come from the arguments.
KLSOAP_SETTINGS = dict(using_klsoap=True, cast_dtype=torch.float32, shampoo_beta=-1, init_factor=0.1,
                       using_damping=False, using_clamping=True, max_clamp_value=4000, normalize_grads=False)
SU_PER_GPU_HOUR = {"H100": 2.0, "L40S": 1.0, "V100": 1.0}  # PSC Bridges-2 user guide (checked 2026-09-25)
GIT_TIMEOUT_S = 120  # per git call (spec 0-7 sec. 3.1); git on Lustre can be slow, but must not hang a job
# Protocol sec. 13.2 fields that are known at the start of a run; a null in any of them stops the run (spec 0-2).
REQUIRED_AT_START = (
    "run_id", "protocol_revision", "role", "method", "horizon_ot", "global_sequences", "tokens_per_update",
    "seed_role", "seed", "model_parameters", "planned_tokens", "gpu_model", "gpu_count", "estimated_gpu_hours",
    "hard_gpu_hour_cap", "data_manifest_hash", "optimizer_config_hash", "lr_schedule_hash", "experiment",
)
# Arguments that may differ between a checkpoint and the run resuming it: none changes what is computed
# (spec 0-3 sec. 4.6). Every other saved argument must be equal.
RESUME_MAY_DIFFER = frozenset((
    "run_id", "run_tag", "max_steps", "resume", "ckpt_dir", "save_every", "save_final", "ledger_dir",
    "est_gpu_hours", "cap_gpu_hours", "no_wandb", "log_every", "measure_skip", "data_in_memory",
))
# Checkpoints written before spec 0-3 have no schedule arguments; they ran with no decay.
ARGS_BEFORE_SPEC_0_3 = dict(decay_frac=0.0, final_lr_frac=None)
# One reference recipe per method (notebook 2026-10-12): an optimizer argument that is not given takes the value of
# its method's recipe, and the recipe's source is recorded with the run (spec 0-4 sec. 3.1).
OPTIMIZER_DEFAULTS = dict(
    adamw=dict(beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1),
    soap=dict(beta1=0.95, beta2=0.95, eps=1e-8, weight_decay=0.1, precondition_frequency=10, max_precond_dim=10000),
    # Muon momentum 0.95 is the package default, not an argument. The aux AdamW LR is --lr x aux_lr_ratio, so that it
    # follows an LR search (D7-3; spec 0-7 sec. 3.4).
    muon=dict(beta1=None, beta2=None, weight_decay=0.01, aux_lr_ratio=0.015, aux_beta1=0.9, aux_beta2=0.95,
              aux_weight_decay=0.01),
    klsoap=dict(beta1=0.9, beta2=0.98, eps=1e-8, weight_decay=0.1, precondition_frequency=10, max_precond_dim=10000),
)
DEFAULTS_SOURCE = dict(
    adamw="Wortsman et al. 2024, arXiv 2309.14322, sec. 2.1 and 3.2.2",
    soap='SOAP paper arXiv 2409.11321v2 App. A (beta1, decay "following Wortsman et al.")',
    muon="KellerJordan/Muon README at f98f1ca (usage example; aux LR ratio 0.015 = 3e-4 / 0.02)",
    klsoap="kl_opt.py at a02e622 constructor defaults (betas 0.9, 0.98; eps 1e-8; precondition frequency 10); "
           "weight decay 0.1 as SOAP (notebook 2026-10-12); the SOAP side takes the same values (D9-2)",
)
# Parameter categories of every diagnostic (spec 0-4 sec. 3.3.1) and the per-step quantities of sec. 3.4.1.
CATEGORIES = ("blocks_2d", "embedding", "norm")
DIAG_QUANTITIES = ("delta_norm", "param_norm", "decay_norm", "grad_driven_norm")
# Where decoupled weight decay is applied relative to the update (protocol sec. 5).
DECAY_ORDER = dict(adamw="before the update", muon="before the update", soap="after the update",
                   klsoap="after the update")  # kl_opt.py lines 301-302 and soap.py, on both sides
# Updates in which the optimizer leaves the parameters unchanged; their lr x wd counts as 0 (spec 0-4 sec. 3.3.4).
# SOAP's first step only initializes the state and the preconditioner, then `continue`s (soap.py lines 126-153).
# KL-SOAP's first step does the same on both sides (kl_opt.py lines 277-285).
SKIPPED_UPDATES = dict(soap=(1,), klsoap=(1,))
# Optimizer-state keys of the first and second moment, by the routing table's optimizer name. Muon keeps no v.
MOMENT_KEYS = dict(adamw=("exp_avg", "exp_avg_sq"), soap=("exp_avg", "exp_avg_sq"),
                   klsoap=("exp_avg", "exp_avg_sq"), aux_adamw=("exp_avg", "exp_avg_sq"),
                   muon=("momentum_buffer", None))
IMPORTS_DONE = time.time()
PROCESS_START = IMPORT_START  # startup_s, the GPU-hour cap and the ledger all count from before the imports


# ----------------------------------------------------------------------------- model

class Rotary(nn.Module):
    def __init__(self, head_dim, max_len, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None], persistent=False)

    def forward(self, x):  # x: (batch, heads, time, head_dim)
        t = x.shape[2]
        cos, sin = self.cos[:, :, :t].to(x.dtype), self.sin[:, :, :t].to(x.dtype)
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, n_head, d_ff, max_len):
        super().__init__()
        self.n_head = n_head
        self.norm1 = nn.RMSNorm(d, eps=1e-6)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.rotary = Rotary(d // n_head, max_len)
        self.norm2 = nn.RMSNorm(d, eps=1e-6)
        self.w1 = nn.Linear(d, d_ff, bias=False)
        self.w3 = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).split(d, dim=2)
        q, k, v = (z.view(b, t, self.n_head, d // self.n_head).transpose(1, 2) for z in (q, k, v))
        q, k = self.rotary(q), self.rotary(k)
        # Standard causal attention over the packed sequence (attention crosses document boundaries).
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, d))
        h = self.norm2(x)
        return x + self.w2(F.silu(self.w1(h)) * self.w3(h))


class GPT(nn.Module):
    def __init__(self, vocab, d, n_layer, n_head, d_ff, max_len):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, n_head, d_ff, max_len) for _ in range(n_layer))
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets):
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x)
        logits = F.linear(self.norm(x), self.embed.weight)  # tied output head
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))


# ----------------------------------------------------------------------------- data

class TokenStream:
    """Fixed-length sequences from a flat uint16 token file, visited in a seeded random order."""

    def __init__(self, path, seq_len, seed, in_memory=False):
        # in_memory=True reads the whole file once (sequential I/O). Random memmap reads on Ocean
        # cost ~14 ms per sequence (measured 2026-09-25). The token order is unchanged.
        if in_memory:
            self.tokens = np.fromfile(path, dtype=np.uint16)
        else:
            self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.n_seq = (len(self.tokens) - 1) // seq_len
        self.order = np.random.default_rng(seed).permutation(self.n_seq)
        self.cursor = 0  # number of sequences already consumed

    def take(self, n):
        if self.cursor + n > self.n_seq:
            raise RuntimeError("Training data exhausted; refusing to repeat data (protocol sec. 4.2).")
        idx = self.order[self.cursor:self.cursor + n]
        self.cursor += n
        return self.gather(idx)

    def gather(self, idx):
        L = self.seq_len
        rows = np.stack([self.tokens[i * L:i * L + L + 1] for i in idx]).astype(np.int64)
        rows = torch.from_numpy(rows)
        return rows[:, :-1], rows[:, 1:]


# ----------------------------------------------------------------------------- optimizers

def load_soap():
    src = (REPO / "third_party" / "soap.py").read_bytes()
    if hashlib.sha256(src).hexdigest() != SOAP_SHA256:
        raise RuntimeError("third_party/soap.py does not match the pinned SOAP commit")
    from soap import SOAP
    return SOAP


def load_klopt():
    if not KL_OPT_FILE.exists():
        raise RuntimeError(f"{KL_OPT_FILE} is missing; fetch it with: python scripts/fetch_kl_opt.py")
    if hashlib.sha256(KL_OPT_FILE.read_bytes()).hexdigest() != KL_SHA256:
        raise RuntimeError(f"{KL_OPT_FILE} does not match the pinned commit {KL_COMMIT[:7]} (SHA-256 "
                           f"{KL_SHA256[:12]}...); fetch it again with: python scripts/fetch_kl_opt.py")
    from kl_opt import KLOpt
    return KLOpt


def installed_muon_commit():
    """Commit of the installed muon-optimizer package, from its PEP 610 direct_url.json (vcs_info.commit_id); None if
    the package or that record is absent."""
    from importlib import metadata
    try:
        text = metadata.distribution("muon-optimizer").read_text("direct_url.json")
        return json.loads(text)["vcs_info"]["commit_id"] if text else None
    except (metadata.PackageNotFoundError, ValueError, KeyError, TypeError):
        return None


def check_muon_commit():
    installed = installed_muon_commit()
    if installed != MUON_COMMIT:
        raise RuntimeError(f"muon-optimizer: installed commit {installed} (direct_url.json), pinned {MUON_COMMIT}")


class MergedState(collections.abc.Mapping):
    """Read-only view of several optimizers' state, looked up by parameter."""

    def __init__(self, parts):
        self.parts = parts

    def __getitem__(self, p):
        for o in self.parts:
            if p in o.state:
                return o.state[p]
        raise KeyError(p)

    def __iter__(self):
        for o in self.parts:
            yield from o.state

    def __len__(self):
        return sum(len(o.state) for o in self.parts)


class CompositeOptimizer:
    """Optimizers over disjoint parameters used as one (spec 0-6 sec. 3.2.3): param_groups lists every part's groups
    (one LR schedule scales them all), step and zero_grad act once on each part, state is looked up across the parts,
    and state_dict / load_state_dict use torch's standard layout with global parameter indices (Q1), so checkpoints,
    the resume check, the diagnostics and check_correctness.py see one optimizer."""

    def __init__(self, parts):
        self.parts = list(parts)
        self.state = MergedState(self.parts)

    @property
    def param_groups(self):
        return [g for o in self.parts for g in o.param_groups]

    def zero_grad(self, set_to_none=True):
        for o in self.parts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.parts:
            o.step()

    def state_dict(self):
        state, groups, offset = {}, [], 0
        for o in self.parts:
            sd = o.state_dict()
            state.update({offset + i: s for i, s in sd["state"].items()})
            groups += [dict(g, params=[offset + i for i in g["params"]]) for g in sd["param_groups"]]
            offset += sum(len(g["params"]) for g in sd["param_groups"])
        return {"state": state, "param_groups": groups}

    def load_state_dict(self, state_dict):
        groups, offset = list(state_dict["param_groups"]), 0
        for o in self.parts:
            mine, groups = groups[:len(o.param_groups)], groups[len(o.param_groups):]
            n = sum(len(g["params"]) for g in mine)
            o.load_state_dict({
                "state": {i - offset: s for i, s in state_dict["state"].items() if offset <= i < offset + n},
                "param_groups": [dict(g, params=[i - offset for i in g["params"]]) for g in mine]})
            offset += n
        if groups:
            raise ValueError(f"optimizer state has {len(groups)} more parameter groups than this optimizer")


def klsoap_optimizer(blocks, others, args, block_optimizer=None):
    """KL-SOAP for the 2-D block weights, SOAP for the embedding and the norm gains (routing candidate B, D7), with one
    LR and one set of betas for both sides (D7-3, D9-2). block_optimizer replaces the KL-SOAP side (test V2)."""
    SOAP = load_soap()
    if block_optimizer is None:
        KLOpt = load_klopt()
        block_optimizer = lambda params: KLOpt(params, lr=args.lr, betas=(args.beta1, args.beta2), eps=args.eps,
                                               weight_decay=args.weight_decay,
                                               precondition_frequency=args.precondition_frequency, **KLSOAP_SETTINGS)
    soap = SOAP(others, lr=args.lr, betas=(args.beta1, args.beta2), eps=args.eps, weight_decay=args.weight_decay,
                precondition_frequency=args.precondition_frequency, max_precond_dim=args.max_precond_dim)
    return CompositeOptimizer([block_optimizer(blocks), soap])


def klsoap_clamp_fraction(states, max_clamp_value=KLSOAP_SETTINGS["max_clamp_value"]):
    """Fraction of the eigen_sqrt_inv entries at their cap max(10, min(dim, max_clamp_value)) (kl_opt.py line 118), as
    a device value without a host sync; None while no state has them."""
    capped, total = [], 0
    for state in states:
        for v in state.get("eigen_sqrt_inv") or []:
            if torch.is_tensor(v) and v.numel():
                capped.append((v == max(10, min(v.numel(), max_clamp_value))).sum())
                total += v.numel()
    return torch.stack(capped).sum().double() / total if capped else None


def build_optimizer(model, args):
    """Returns (optimizer, routing table). The routing table follows protocol sec. 5."""
    named = list(model.named_parameters())
    routing = []

    def add(name, p, optimizer, lr, wd, extra=""):
        routing.append(dict(name=name, shape=list(p.shape), optimizer=optimizer, lr=lr,
                            weight_decay=wd, note=extra))

    if args.optimizer == "adamw":
        decay = [p for n, p in named if p.dim() >= 2]
        no_decay = [p for n, p in named if p.dim() < 2]
        for n, p in named:
            add(n, p, "adamw", args.lr, args.weight_decay if p.dim() >= 2 else 0.0)
        opt = torch.optim.AdamW(
            [dict(params=decay, weight_decay=args.weight_decay), dict(params=no_decay, weight_decay=0.0)],
            lr=args.lr, betas=(args.beta1, args.beta2), eps=args.eps, fused=torch.cuda.is_available())
    elif args.optimizer == "soap":
        SOAP = load_soap()
        for n, p in named:
            add(n, p, "soap", args.lr, args.weight_decay,
                "dims > max_precond_dim are not preconditioned" if max(p.shape) > args.max_precond_dim else "")
        opt = SOAP(model.parameters(), lr=args.lr, betas=(args.beta1, args.beta2), eps=args.eps,
                   weight_decay=args.weight_decay, precondition_frequency=args.precondition_frequency,
                   max_precond_dim=args.max_precond_dim)
    elif args.optimizer == "muon":
        check_muon_commit()
        from muon import SingleDeviceMuonWithAuxAdam
        # Muon for hidden 2D weights; AdamW for embedding (= tied head) and norm gains (Muon README).
        hidden = [(n, p) for n, p in named if p.dim() >= 2 and n.startswith("blocks.")]
        other = [(n, p) for n, p in named if not (p.dim() >= 2 and n.startswith("blocks."))]
        aux_lr = args.lr * args.aux_lr_ratio
        for n, p in hidden:
            add(n, p, "muon", args.lr, args.weight_decay)
        for n, p in other:
            add(n, p, "aux_adamw", aux_lr, args.aux_weight_decay)
        opt = SingleDeviceMuonWithAuxAdam([
            dict(params=[p for _, p in hidden], use_muon=True, lr=args.lr, weight_decay=args.weight_decay),
            dict(params=[p for _, p in other], use_muon=False, lr=aux_lr,
                 betas=(args.aux_beta1, args.aux_beta2), weight_decay=args.aux_weight_decay),
        ])
    elif args.optimizer == "klsoap":
        blocks = [(n, p) for n, p in named if p.dim() >= 2 and n.startswith("blocks.")]
        others = [(n, p) for n, p in named if not (p.dim() >= 2 and n.startswith("blocks."))]
        for n, p in blocks:
            add(n, p, "klsoap", args.lr, args.weight_decay)
        for n, p in others:
            note = "1-D: Adam-type" if p.dim() == 1 else (
                f"one-sided: {max(p.shape):,} > max_precond_dim" if max(p.shape) > args.max_precond_dim else "")
            add(n, p, "soap", args.lr, args.weight_decay, note)
        opt = klsoap_optimizer([p for _, p in blocks], [p for _, p in others], args)
    else:
        raise ValueError(args.optimizer)
    return opt, routing


def optimizer_config(args):
    keys = dict(
        adamw=["lr", "beta1", "beta2", "eps", "weight_decay"],
        soap=["lr", "beta1", "beta2", "eps", "weight_decay", "precondition_frequency", "max_precond_dim"],
        muon=["lr", "weight_decay", "aux_lr_ratio", "aux_beta1", "aux_beta2", "aux_weight_decay"],
        klsoap=["lr", "beta1", "beta2", "eps", "weight_decay", "precondition_frequency", "max_precond_dim"],
    )[args.optimizer]
    cfg = {k: getattr(args, k) for k in keys}
    if args.optimizer == "muon":
        cfg["aux_lr"] = args.lr * args.aux_lr_ratio  # the LR build_optimizer gives the aux AdamW group
    cfg["optimizer"] = args.optimizer
    cfg["source"] = dict(adamw=f"torch {torch.__version__}", soap=f"nikhilvyas/SOAP@{SOAP_COMMIT}",
                         muon=f"KellerJordan/Muon@{MUON_COMMIT}",
                         klsoap=f"yorkerlin/KL-Methods@{KL_COMMIT} kl_opt.py (blocks) + nikhilvyas/SOAP@{SOAP_COMMIT} "
                                "(embedding, norm gains)")[args.optimizer]
    if args.optimizer == "klsoap":
        cfg["klsoap_settings"] = {k: str(v) if isinstance(v, torch.dtype) else v for k, v in KLSOAP_SETTINGS.items()}
        # Recorded, not changed (decision C): kl_opt.py has no bias correction (lines 325-337), SOAP has.
        cfg["bias_correction"] = dict(klsoap=False, soap=True)
    recipe = OPTIMIZER_DEFAULTS[args.optimizer]
    cfg["defaults_source"] = DEFAULTS_SOURCE[args.optimizer]
    # By value: an argument given with the recipe's own value counts as the recipe's.
    cfg["defaults_used"] = [k for k in keys if k in recipe and getattr(args, k) == recipe[k]]
    return cfg


def horizon_steps(n_params, global_batch, seq_len, horizon_ot, decay_frac):
    """(S, K): horizon S = round(OT * 20P / (B * L)) and decay length K = round(f * S) in updates, in exact
    rational arithmetic with half-to-even rounding (spec 0-3 sec. 3.1-3.2, Q1). (None, 0) when OT = 0."""
    if horizon_ot == 0:
        return None, 0
    S = round(Fraction(str(horizon_ot)) * 20 * n_params / (global_batch * seq_len))
    return S, round(Fraction(str(decay_frac)) * S)


def lr_multiplier(u, W, S, K, m):
    """Multiplier for update u (1-based): u/W during warmup, 1, then linear decay to m at u = S over K updates."""
    if W > 0 and u <= W:
        return u / W
    if K > 0 and u > S - K:
        # Same line as 1 - (1 - m) * (u - (S - K)) / K, written so that u = S gives exactly m in floating point.
        return m + (1 - m) * (S - u) / K
    return 1.0


def schedule_block(args, S, K):
    return dict(shape="warmup_constant_linear_decay", warmup_steps=args.warmup_steps, decay_frac=args.decay_frac,
                final_lr_frac=args.final_lr_frac, horizon_steps=S, decay_steps=K,
                horizon_tokens=S * args.global_batch * args.seq_len if S is not None else None)


def check_schedule(args, S, K):
    """Rules of spec 0-3 sec. 3.4 that need the horizon S (and so the parameter count)."""
    if S is None:
        return
    if args.warmup_steps + K > S:
        raise RuntimeError(f"warmup ({args.warmup_steps}) + decay ({K}) updates exceed the horizon S = {S}")
    if args.max_steps > S:
        raise RuntimeError(f"--max-steps {args.max_steps} is past the horizon S = {S}")
    if args.max_steps < S and args.role not in ("pilot", "test"):
        raise RuntimeError(f"--max-steps {args.max_steps} < S = {S} is allowed for roles pilot and test only "
                           f"(role {args.role})")


def n_seq_from_size(path, seq_len):
    """TokenStream.n_seq of a uint16 token file, from its size alone (no read)."""
    return (os.path.getsize(path) // 2 - 1) // seq_len


def check_data_amount(args, n_seq):
    if args.max_steps * args.global_batch > n_seq:
        raise RuntimeError(f"max_steps * global_batch = {args.max_steps * args.global_batch} sequences, but "
                           f"train.bin holds {n_seq}; data would repeat (protocol sec. 4.2)")


def param_category(name, p):
    if name == "embed.weight":
        return "embedding"
    if p.dim() >= 2 and name.startswith("blocks."):
        return "blocks_2d"
    if p.dim() == 1:
        return "norm"
    raise ValueError(f"parameter {name} fits no diagnostic category")


def token_points(horizon_tokens, tokens_per_step, n_points=200):
    """{step: [k, ...]}: point k (k = 1..n_points) at k * horizon_tokens / n_points tokens is taken at the first step
    whose cumulative tokens reach it, ceil(k S / n_points), in exact integers (spec 0-4 sec. 3.5.4). The k on one
    step are consecutive. Shared with the evaluation points of spec 0-5."""
    points = {}
    for k in range(1, n_points + 1):
        points.setdefault(-(-k * horizon_tokens // (n_points * tokens_per_step)), []).append(k)
    return points


def token_point_steps(horizon_tokens, tokens_per_step, n_points=200):
    return sorted(token_points(horizon_tokens, tokens_per_step, n_points))


def group_norm(tensors):
    """Euclidean norm of a list of tensors taken together, on their device: per-tensor norms in the tensors' dtype
    (float32), combined in float64 (spec 0-4 sec. 3.5.7; 1e-5 relative is enough for these records)."""
    return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(tensors)).double())


def to_host(pairs):
    """{name: float or None} for (name, 0-d tensor or None) pairs, with one device-to-host transfer."""
    values = iter(torch.stack([t.double() for _, t in pairs if t is not None]).tolist()) if any(
        t is not None for _, t in pairs) else iter(())
    return {name: (next(values) if t is not None else None) for name, t in pairs}


class Diagnostics:
    """Records of spec 0-4: clipping (sec. 3.2), weight-decay totals (3.3), per-step update norms (3.4) and moment
    norms (3.5). Reads tensors only. Device values are accumulated on the device and moved to the host once per log
    point or moment point, never per step."""

    def __init__(self, model, routing, args, multiplier, start_step, device, opt=None):
        route = {r["name"]: r for r in routing}
        self.members = {c: [] for c in CATEGORIES}
        for name, p in model.named_parameters():
            self.members[param_category(name, p)].append((p, route[name]))
        self.params = {c: [p for p, _ in m] for c, m in self.members.items()}
        self.lr_wd = {}
        for c, m in self.members.items():
            pairs = {(r["lr"], r["weight_decay"]) for _, r in m}
            if len(pairs) != 1:
                raise RuntimeError(f"category {c} mixes learning rates or weight decays: {sorted(pairs)}")
            self.lr_wd[c] = pairs.pop()
        self.skipped = SKIPPED_UPDATES.get(args.optimizer, ())
        self.multiplier = multiplier
        self.clip_norm = args.clip_norm
        self.every = args.diag_every
        self.start_step = start_step
        # Decay totals cover every update since the start of training, including those before a resume.
        self.sum_lr_wd = {c: 0.0 for c in CATEGORIES}
        self.shrink = {c: 1.0 for c in CATEGORIES}
        for u in range(1, start_step + 1):
            self.add_decay(u)
        # Pre-clip gradient norm of every step of this process (a resumed run starts at its checkpoint's step).
        self.grad_norms = torch.zeros(max(args.max_steps - start_step, 0), dtype=torch.float32, device=device)
        self.interval_start = 0
        self.theta = {c: [torch.empty_like(p) for p in ps] for c, ps in self.params.items()} if self.every else None
        self.acc_sum = {c: torch.zeros(len(DIAG_QUANTITIES), dtype=torch.float64, device=device) for c in CATEGORIES}
        self.acc_max = {c: torch.zeros(len(DIAG_QUANTITIES), dtype=torch.float64, device=device)  # all >= 0
                        for c in CATEGORIES}
        self.acc_count = 0
        self.diag_now = False
        self.g_norm = None
        # KL-SOAP clamping rate (spec 0-6 sec. 3.2.7), read from the optimizer state at the diagnostic steps.
        self.opt = opt
        self.kl_params = [p for m in self.members.values() for p, r in m if r["optimizer"] == "klsoap"]
        self.clamp_sum = self.clamp_max = self.clamp_run_sum = torch.zeros((), dtype=torch.float64, device=device)
        self.clamp_count = self.clamp_run_count = 0

    def applied_lr_wd(self, u):
        """lr x wd of update u per category, as the optimizer applies it (0 in an update it skips)."""
        if u in self.skipped:
            return {c: 0.0 for c in CATEGORIES}
        mult = self.multiplier(u)
        return {c: lr * mult * wd for c, (lr, wd) in self.lr_wd.items()}

    def add_decay(self, u):
        lr_wd = self.applied_lr_wd(u)
        for c, x in lr_wd.items():
            self.sum_lr_wd[c] += x
            self.shrink[c] *= 1 - x
        return lr_wd

    @torch.no_grad()
    def before_step(self, u, grad_norm, moment_point):
        """After clipping, before opt.step(): keep the pre-clip norm, copy theta(t), and take ||g|| at a moment
        point now, because Muon overwrites p.grad inside opt.step()."""
        self.grad_norms[u - 1 - self.start_step] = grad_norm
        self.diag_now = self.every > 0 and u % self.every == 0
        if self.diag_now:
            for c in CATEGORIES:
                torch._foreach_copy_(self.theta[c], self.params[c])
        self.g_norm = {c: group_norm([p.grad for p in self.params[c]]) for c in CATEGORIES} if moment_point else None

    @torch.no_grad()
    def after_step(self, u):
        lr_wd = self.add_decay(u)
        if not self.diag_now:
            return
        for c in CATEGORIES:
            old, x = self.theta[c], lr_wd[c]
            param_norm = group_norm(old)
            torch._foreach_sub_(old, self.params[c])  # theta(t) - theta(t+1) = -delta
            delta_norm = group_norm(old)
            torch._foreach_mul_(old, x - 1)
            torch._foreach_add_(old, self.params[c], alpha=x)  # delta + lr*wd*theta(t)
            values = torch.stack([delta_norm, param_norm, param_norm * x, group_norm(old)])
            self.acc_sum[c] += values
            torch.maximum(self.acc_max[c], values, out=self.acc_max[c])
        self.acc_count += 1
        if self.kl_params:
            fraction = klsoap_clamp_fraction(self.opt.state.get(p, {}) for p in self.kl_params)
            if fraction is not None:
                self.clamp_sum = self.clamp_sum + fraction
                self.clamp_max = torch.maximum(self.clamp_max, fraction)
                self.clamp_run_sum = self.clamp_run_sum + fraction
                self.clamp_count += 1
                self.clamp_run_count += 1

    def interval_pairs(self, u):
        """Clipping and update statistics since the last log point, as device values; starts a new interval."""
        seg = self.grad_norms[self.interval_start:u - self.start_step]
        pairs = [("grad_norm", seg[-1]), ("grad_norm/mean", seg.mean()), ("grad_norm/max", seg.max()),
                 ("clip/rate", (seg > self.clip_norm).float().mean())]
        if self.acc_count:  # with --diag-every K > 1 an interval can hold no computed step
            for c in CATEGORIES:
                mean = self.acc_sum[c] / self.acc_count
                for i, q in enumerate(DIAG_QUANTITIES):
                    pairs += [(f"diag/{c}/{q}/mean", mean[i]), (f"diag/{c}/{q}/max", self.acc_max[c][i].clone())]
                self.acc_sum[c].zero_()
                self.acc_max[c].zero_()
        self.acc_count = 0
        if self.clamp_count:
            pairs += [("klsoap/clamp_fraction/mean", self.clamp_sum / self.clamp_count),
                      ("klsoap/clamp_fraction/max", self.clamp_max)]
            self.clamp_sum, self.clamp_max = torch.zeros_like(self.clamp_sum), torch.zeros_like(self.clamp_max)
            self.clamp_count = 0
        self.interval_start = u - self.start_step
        return pairs

    def clamp_fraction_run_mean(self):
        return float(self.clamp_run_sum / self.clamp_run_count) if self.clamp_run_count else None

    def decay_values(self):
        return {f"decay/{c}/{k}": v for c in CATEGORIES
                for k, v in (("sum_lr_wd", self.sum_lr_wd[c]), ("shrink", self.shrink[c]))}

    @torch.no_grad()
    def moment_pairs(self, opt, with_g):
        """Moment norms read from the optimizer state after opt.step(), and the number of parameters without that
        state yet. ||g|| is the one taken in before_step; with_g=False for a save that was not planned."""
        pairs, skipped = [], {}
        for c in CATEGORIES:
            ms, vs, n_skipped = [], [], 0
            for p, r in self.members[c]:
                m_key, v_key = MOMENT_KEYS[r["optimizer"]]
                state = opt.state.get(p, {})
                if m_key not in state:
                    n_skipped += 1
                    continue
                ms.append(state[m_key])
                if v_key is not None:
                    vs.append(state[v_key])
            m = group_norm(ms) if ms else None
            v = torch.stack([t.sum() for t in vs]).double().sum().sqrt() if vs else None
            g = self.g_norm[c] if with_g and self.g_norm is not None else None
            pairs += [(f"moment/{c}/m_norm", m), (f"moment/{c}/v_norm", v), (f"moment/{c}/g_norm", g),
                      (f"moment/{c}/m_over_g", m / g if m is not None and g is not None else None)]
            skipped[f"moment/{c}/skipped"] = n_skipped
        return pairs, skipped

    def save_grad_norms(self, path, step):
        norms = self.grad_norms[:step - self.start_step].cpu().numpy()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, norms)
        return norms


def resume_mismatches(saved, current):
    """Arguments outside RESUME_MAY_DIFFER whose checkpoint value differs from this run's (absent counts)."""
    saved = {**ARGS_BEFORE_SPEC_0_3, **saved}
    absent = object()
    show = lambda v: "absent" if v is absent else repr(v)
    diffs = []
    for key in sorted((set(saved) | set(current)) - RESUME_MAY_DIFFER):
        a, b = saved.get(key, absent), current.get(key, absent)
        if a != b:
            diffs.append(f"{key} (checkpoint {show(a)}, now {show(b)})")
    return diffs


def soap_refreshed(opt):
    """True if the last SOAP step recomputed the eigenbasis (state['step'] % frequency == 0). For a klsoap run it is
    given the KL-SOAP side, whose state has the same fields (kl_opt.py lines 240-242); the SOAP side refreshes at the
    same updates (spec 0-6 sec. 3.2.8)."""
    for state in opt.state.values():
        if "precondition_frequency" in state and state.get("step", 0) > 0:
            return state["step"] % state["precondition_frequency"] == 0
    return False


# ----------------------------------------------------------------------------- helpers

class Terminated(Exception):
    """Raised on SIGTERM so that the run is recorded as failed in the ledger before the process exits."""


def raise_on_sigterm(signum, frame):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # a second SIGTERM must not interrupt the ledger write
    raise Terminated("SIGTERM (Slurm time limit or scancel)")


def su_per_gpu_hour(gpu_model):
    """Bridges-2 service units charged per GPU-hour for this GPU model (None for CPU or an unknown GPU)."""
    for key, rate in SU_PER_GPU_HOUR.items():
        if key in gpu_model:
            return rate
    return None


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def read_code_version(role):
    """The commit this run executes, read before anything else (spec 0-7 sec. 3.1). Fails closed: a non-zero exit, any
    stderr (on Bridges-2 /jet git printed errors and still exited 0), a timeout or a malformed commit stops the run. A
    dirty tree is allowed for role test only and recorded as <commit>-dirty; any other role runs committed code."""
    out = {}
    for sub in (["rev-parse", "HEAD"], ["status", "--porcelain"]):
        cmd = ["git", "-C", str(REPO), "--no-optional-locks", *sub]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=GIT_TIMEOUT_S)
        except subprocess.TimeoutExpired as e:
            err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            raise RuntimeError(f"{' '.join(cmd)}: no answer within {GIT_TIMEOUT_S} s; "
                               f"stderr: {err.strip()!r}") from None
        except OSError as e:
            raise RuntimeError(f"{' '.join(cmd)}: {e!r}") from None
        if res.returncode != 0 or res.stderr:
            raise RuntimeError(f"{' '.join(cmd)}: exit {res.returncode}; stderr: {res.stderr.strip()!r}")
        out[sub[0]] = res.stdout
    commit = out["rev-parse"].strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError(f"git rev-parse HEAD gave {commit!r}, not a 40-character lowercase hex commit")
    changes = out["status"].strip().splitlines()
    if not changes:
        return commit
    if role != "test":
        raise RuntimeError(f"the working tree is not clean; role {role} runs committed code only (spec 0-7 sec. 3.1): "
                           + "; ".join(changes[:5]) + (f"; ... {len(changes) - 5} more" if len(changes) > 5 else ""))
    return commit + "-dirty"


def require_cuda(role):
    if not torch.cuda.is_available() and role != "test":
        raise RuntimeError(f"CUDA is not available; only role test runs on the CPU (role {role}; spec 0-7 sec. 3.2)")


def check_cap(args):
    # nan or inf would never trigger the GPU-hour stop (readiness 5-4).
    if not (math.isfinite(args.cap_gpu_hours) and args.cap_gpu_hours > 0):
        raise RuntimeError(f"--cap-gpu-hours {args.cap_gpu_hours} must be finite and > 0")


def iso_time(t):
    return datetime.datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")


def run_quiet(cmd):
    """stdout of cmd, or None if it is missing, fails or takes more than 5 s."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def gpu_identity(device):
    """Driver version and UUID of the GPU in use (first entry of CUDA_VISIBLE_DEVICES); nulls on CPU or failure."""
    none = dict(nvidia_driver=None, gpu_uuid=None)
    if device.type != "cuda":
        return none
    cmd = ["nvidia-smi", "--query-gpu=driver_version,uuid", "--format=csv,noheader"]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if visible:
        cmd += ["-i", visible]
    out = run_quiet(cmd)
    parts = [s.strip() for s in out.splitlines()[0].split(",")] if out and out.strip() else []
    return dict(nvidia_driver=parts[0], gpu_uuid=parts[1]) if len(parts) == 2 else none


def node_jobs():
    """(all jobs, own jobs) on this Slurm node from squeue; (None, None) outside Slurm or on failure."""
    node = os.environ.get("SLURMD_NODENAME")
    if not os.environ.get("SLURM_JOB_ID") or not node:
        return None, None

    def count(extra):
        out = run_quiet(["squeue", "-h", "-w", node, *extra])
        return None if out is None else len(out.splitlines())

    user = os.environ.get("USER")
    return count([]), (count(["-u", user]) if user else None)


def compile_cache_dirs(device):
    """Compile caches as this process resolves them. The cache stays shared (spec 0-2 sec. 6, Q1); it is only
    recorded. Defaults follow torch._inductor.runtime.cache_dir_utils without calling cache_dir(), which would
    set TORCHINDUCTOR_CACHE_DIR and create the directory."""
    inductor = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if inductor is None:
        try:
            from torch._inductor.runtime.cache_dir_utils import default_cache_dir
            inductor = default_cache_dir()
        except Exception:
            inductor = None
    triton = os.environ.get("TRITON_CACHE_DIR")
    if triton is None and inductor is not None:
        index = torch.cuda.current_device() if device.type == "cuda" else 0
        triton = os.path.join(os.path.abspath(inductor), "triton", str(index))
    return dict(TORCHINDUCTOR_CACHE_DIR=os.path.abspath(inductor) if inductor else None, TRITON_CACHE_DIR=triton)


def environment(device):
    """Software versions, GPU identity, node load and compile caches (handoff 2026-10-11 sec. 5)."""
    from importlib import metadata
    try:
        wandb_version = metadata.version("wandb")
    except metadata.PackageNotFoundError:
        wandb_version = None
    jobs, own_jobs = node_jobs()
    return dict(
        python=sys.version.split()[0], torch=torch.__version__, torch_cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), numpy=np.__version__, wandb=wandb_version,
        **gpu_identity(device),
        node_jobs_at_start=jobs, node_own_jobs_at_start=own_jobs, node_jobs_at_end=None, node_own_jobs_at_end=None,
        **compile_cache_dirs(device),
        # Set to "1" for an eager run of kl_opt.py's @torch.compile methods (the Mac, or a fallback; spec 0-6).
        TORCH_COMPILE_DISABLE=os.environ.get("TORCH_COMPILE_DISABLE"),
        # As train() set them; fp32 matmuls (including the optimizers' own) use TF32 when these are on (spec 0-7).
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
        muon_commit=installed_muon_commit(),
    )


def finite_or_null(obj, path, found):
    """Copy of obj with each non-finite number replaced by None; the dotted names of the replaced values go to found."""
    if isinstance(obj, (float, np.floating)) and not math.isfinite(obj):
        found.append(path)
        return None
    if isinstance(obj, dict):
        return {k: finite_or_null(v, f"{path}.{k}" if path else str(k), found) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite_or_null(v, f"{path}.{i}", found) for i, v in enumerate(obj)]
    return obj


def append_strict_jsonl(path, obj):
    """Append obj as one strict-JSON line: non-finite numbers become null and are listed in nonfinite_fields, as in
    write_ledger. The file is reopened for every line, so it survives a run killed by Slurm."""
    found = []
    clean = finite_or_null(obj, "", found)
    clean["nonfinite_fields"] = found
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(clean, default=str, allow_nan=False) + "\n")


def write_ledger(path, record, create=False):
    """Every ledger write goes through here. The file is strict JSON (spec 0-4 sec. 3.2.6): NaN and +-inf become null
    and their dotted names are set in record["nonfinite_fields"]; the record itself (printed to stdout) keeps its
    values. create=True makes the file and fails if it exists (run_id uniqueness); otherwise the file is replaced
    atomically, so a reader never sees a partial record."""
    found = []
    clean = finite_or_null({k: v for k, v in record.items() if k != "nonfinite_fields"}, "", found)
    record["nonfinite_fields"] = clean["nonfinite_fields"] = found
    text = json.dumps(clean, indent=2, default=str, allow_nan=False) + "\n"
    if create:
        with open(path, "x") as f:
            f.write(text)
    else:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, path)


def check_required_fields(record):
    missing = [k for k in REQUIRED_AT_START if record.get(k) is None]
    if missing:
        raise RuntimeError(f"ledger fields are null at the start of the run: {missing} (protocol sec. 13.2)")


def rng_state():
    state = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, model, opt, step, stream, tokens_seen, args):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), step=step,
                    cursor=stream.cursor, tokens_seen=tokens_seen, rng=rng_state(), args=vars(args)), tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, data, n_seq, micro_batch, device, precision):
    """Mean loss over the first n_seq sequences of data, in bf16 autocast or in fp32. fp32 also turns TF32 off for the
    evaluation only and restores the previous settings (spec 0-5 sec. 3.2.2). It reads the model and the data only:
    no RNG, no data cursor, and the model goes back to train mode."""
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    if precision == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model.eval()
    try:
        total, count = 0.0, 0
        for start in range(0, n_seq, micro_batch):
            idx = np.arange(start, min(start + micro_batch, n_seq))
            x, y = data.gather(idx)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
                loss = model(x.to(device), y.to(device))
            total += loss.item() * len(idx)
            count += len(idx)
    finally:
        model.train()
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    return total / count


# ----------------------------------------------------------------------------- main loop

def parse_args(argv=None):
    # No prefix matching: the removed --ledger must not be taken as --ledger-dir.
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    # run identity and ledger (protocol sec. 13.2)
    p.add_argument("--run-id", default=None, help="overrides the generated run_id")
    p.add_argument("--experiment", required=True, help="experiment id, e.g. exp01 (CLAUDE.md sec. 5)")
    p.add_argument("--run-tag", default=None, help="appended to run_id (two runs of one configuration in one job)")
    p.add_argument("--role", required=True, choices=["test", "pilot", "tune", "confirm", "probe", "intervention"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--seed-role", required=True, choices=["development", "confirmation", "test"])
    p.add_argument("--horizon-ot", type=float, required=True, help="nominal horizon in units of 20P tokens")
    p.add_argument("--est-gpu-hours", type=float, required=True)
    p.add_argument("--cap-gpu-hours", type=float, required=True, help="hard cap; the run saves and stops")
    p.add_argument("--ledger-dir", default=os.path.join(os.environ.get("PROJECT", "."), "ledger", "runs"),
                   help="one <run_id>.json per run")
    p.add_argument("--wandb-group", required=True,
                   help="starts with <experiment>-; part of the run name, so required even with --no-wandb")
    p.add_argument("--no-wandb", action="store_true")
    # data
    p.add_argument("--data-dir", default=os.path.join(os.environ.get("PROJECT", "."), "data", "fineweb_edu_gpt2_7B"))
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--data-in-memory", action=argparse.BooleanOptionalAction, default=True,
                   help="load train.bin into RAM (~14 GB); --no-data-in-memory reads via memmap as before")
    p.add_argument("--global-batch", type=int, required=True, help="sequences per optimizer step")
    p.add_argument("--micro-batch", type=int, default=64, help="sequences per forward/backward pass")
    p.add_argument("--max-steps", type=int, default=None,
                   help="default: the horizon S; required when --horizon-ot is 0")
    p.add_argument("--eval-every", type=int, default=0, help="0 = only at the end")
    p.add_argument("--eval-seqs", type=int, default=256, help="fixed subset at the start of dev.bin")
    p.add_argument("--eval-divisions", type=int, default=200,
                   help="with OT > 0, evaluate at k * horizon / D tokens, k = 1..D (--eval-every is then ignored)")
    p.add_argument("--eval-precision", choices=["bf16", "fp32"], default=None, help="default: --precision")
    p.add_argument("--eval-compile", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--eval-test-at-end", action="store_true",
                   help="evaluate the whole test.bin in fp32 once at the end (role confirm, seed role confirmation)")
    # model (protocol sec. 4.1)
    p.add_argument("--n-layer", type=int, default=8)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-head", type=int, default=6)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--vocab", type=int, default=50257)
    # optimizer
    p.add_argument("--optimizer", required=True, choices=["adamw", "soap", "muon", "klsoap"])
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--decay-frac", type=float, default=0.0, help="fraction f of the horizon with linear decay")
    p.add_argument("--final-lr-frac", type=float, default=None, help="multiplier m at the last update (f > 0)")
    p.add_argument("--beta1", type=float, default=None)
    p.add_argument("--beta2", type=float, default=None)
    p.add_argument("--eps", type=float, default=OPTIMIZER_DEFAULTS["adamw"]["eps"])
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--precondition-frequency", type=int, default=OPTIMIZER_DEFAULTS["soap"]["precondition_frequency"])
    p.add_argument("--max-precond-dim", type=int, default=OPTIMIZER_DEFAULTS["soap"]["max_precond_dim"])
    p.add_argument("--aux-lr-ratio", type=float, default=OPTIMIZER_DEFAULTS["muon"]["aux_lr_ratio"],
                   help="Muon: LR of the aux AdamW group (embedding, norm gains) = --lr x this ratio")
    p.add_argument("--aux-beta1", type=float, default=OPTIMIZER_DEFAULTS["muon"]["aux_beta1"])
    p.add_argument("--aux-beta2", type=float, default=OPTIMIZER_DEFAULTS["muon"]["aux_beta2"])
    p.add_argument("--aux-weight-decay", type=float, default=OPTIMIZER_DEFAULTS["muon"]["aux_weight_decay"])
    p.add_argument("--clip-norm", type=float, default=float("inf"),
                   help="clip the global gradient norm to this value before opt.step() (inf = never)")
    p.add_argument("--diag-every", type=int, default=5,
                   help="per-step update diagnostics every K steps (default 5, decided 2026-10-15 from P1 1-D); "
                        "1 = every step; 0 = off (roles pilot and test only)")
    # execution
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--measure-skip", type=int, default=20, help="steps excluded from throughput stats")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--ckpt-dir", default=os.path.join(os.environ.get("PROJECT", "."), "checkpoints"))
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--save-final", action="store_true")
    p.add_argument("--resume", default=None, help="checkpoint to continue from")
    args = p.parse_args(argv)

    # One reference recipe per method (notebook 2026-10-12): unset betas and weight decay take the method's recipe
    # values (OPTIMIZER_DEFAULTS, sources in DEFAULTS_SOURCE); the other recipe values are argparse defaults.
    for k, v in OPTIMIZER_DEFAULTS[args.optimizer].items():
        if k in ("beta1", "beta2", "weight_decay") and getattr(args, k) is None:
            setattr(args, k, v)
    if args.global_batch % args.micro_batch:
        p.error("--global-batch must be a multiple of --micro-batch")
    if not re.fullmatch(r"exp\d\d", args.experiment):
        p.error("--experiment must look like exp01")
    if not args.wandb_group.startswith(f"{args.experiment}-"):
        p.error(f"--wandb-group must start with {args.experiment}-")
    # Schedule rules that do not need the parameter count (spec 0-3 sec. 3.4); the rest are in check_schedule.
    if not 0 <= args.decay_frac < 1:
        p.error("--decay-frac must be in [0, 1)")
    if args.decay_frac > 0:
        if args.final_lr_frac is None or not 0 <= args.final_lr_frac <= 1:
            p.error("--decay-frac > 0 needs --final-lr-frac in [0, 1]")
    elif args.final_lr_frac is not None:
        p.error("--final-lr-frac is only allowed with --decay-frac > 0")
    if args.eval_precision is None:
        args.eval_precision = args.precision
    if args.eval_divisions < 1:
        p.error("--eval-divisions must be >= 1")
    # The test split is used once, at the end of confirmation-seed runs only (protocol sec. 7.2).
    if args.eval_test_at_end and not (args.role == "confirm" and args.seed_role == "confirmation"):
        p.error("--eval-test-at-end is allowed only with --role confirm and --seed-role confirmation")
    if args.diag_every < 0:
        p.error("--diag-every must be >= 0")
    if args.diag_every == 0 and args.role not in ("pilot", "test"):
        p.error("--diag-every 0 is allowed for roles pilot and test only")
    if args.horizon_ot == 0:
        if args.decay_frac > 0:
            p.error("--horizon-ot 0 allows only --decay-frac 0")
        if args.max_steps is None:
            p.error("--max-steps is required when --horizon-ot is 0")
    if args.run_id is None:
        args.run_id = run_name(args) + run_id_suffix(args.run_tag)
    return args


def run_name(args):
    """{group}_{method}_B{global_batch}_ot{horizon_ot}_s{seed} (CLAUDE.md sec. 5)."""
    return f"{args.wandb_group}_{args.optimizer}_B{args.global_batch}_ot{args.horizon_ot:g}_s{args.seed}"


def run_id_suffix(run_tag):
    """_j<job>[_a<task>] in Slurm, _local<time> outside it, then _<tag> if given."""
    job = os.environ.get("SLURM_JOB_ID")
    if job:
        suffix = f"_j{job}"
        task = os.environ.get("SLURM_ARRAY_TASK_ID")
        if task:
            suffix += f"_a{task}"
    else:
        suffix = f"_local{time.strftime('%Y%m%d-%H%M%S')}"
    return suffix + (f"_{run_tag}" if run_tag else "")


def train(args):
    # Slurm stops a job (time limit, scancel) with SIGTERM; record such runs in the ledger (protocol sec. 13).
    signal.signal(signal.SIGTERM, raise_on_sigterm)
    # Everything that can fail without train.bin is checked before it is read (spec 0-7 sec. 3.1-3.3), so that a run
    # that must stop stops before the 14 GB read: the code version first, then the device and the cap.
    code_version = read_code_version(args.role)
    require_cuda(args.role)
    check_cap(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = args.precision == "bf16"
    if args.compile is None:
        args.compile = device.type == "cuda"
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = not args.deterministic
    torch.backends.cudnn.allow_tf32 = not args.deterministic

    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)  # RNG states must stay on CPU
        diffs = resume_mismatches(ckpt["args"], vars(args))
        if diffs:
            raise RuntimeError("--resume: arguments differ from the checkpoint: " + "; ".join(diffs))

    data_dir = Path(args.data_dir)
    manifest_bytes = (data_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    # Refuse, before any compute is spent, a run that would need incomplete or repeated data (protocol sec. 4.2).
    if manifest.get("complete") is not True:
        raise RuntimeError(f"{data_dir / 'manifest.json'}: complete is not true")
    if args.eval_test_at_end and not (data_dir / "test.bin").exists():
        raise RuntimeError(f"--eval-test-at-end: {data_dir / 'test.bin'} does not exist")
    eval_every_ignored = args.horizon_ot > 0 and args.eval_every > 0
    if eval_every_ignored:
        print("note: --eval-every is ignored with --horizon-ot > 0; evaluation is at the token points "
              "(--eval-divisions)", file=sys.stderr, flush=True)
    train_bin = data_dir / "train.bin"
    n_seq = n_seq_from_size(train_bin, args.seq_len)
    max_steps_given = args.max_steps is not None
    if max_steps_given:
        check_data_amount(args, n_seq)

    # The model is built before the data is read: the data order uses numpy's own generator, so the torch RNG that
    # initializes the weights is in the same state as before spec 0-7.
    torch.manual_seed(args.seed)
    model = GPT(args.vocab, args.d_model, args.n_layer, args.n_head, args.d_ff, args.seq_len).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    # S needs the measured P, so these checks come after the model is built (still before the data is read).
    S, K = horizon_steps(n_params, args.global_batch, args.seq_len, args.horizon_ot, args.decay_frac)
    if not max_steps_given:
        args.max_steps = S
    check_schedule(args, S, K)
    if not max_steps_given:
        check_data_amount(args, n_seq)
    lr_schedule = schedule_block(args, S, K)
    opt, routing = build_optimizer(model, args)  # imports and pinned-version checks of the optimizers
    base_lrs = [g["lr"] for g in opt.param_groups]
    opt_cfg = optimizer_config(args)
    ledger_path = Path(args.ledger_dir) / f"{args.run_id}.json"
    if ledger_path.exists():  # the exclusive create below stays the final guard
        raise RuntimeError(f"{ledger_path} exists: run_id {args.run_id} is already used")

    stream = TokenStream(train_bin, args.seq_len, args.seed, in_memory=args.data_in_memory)
    if stream.n_seq != n_seq:
        raise RuntimeError(f"train.bin: {stream.n_seq} sequences read, {n_seq} expected from its size")
    dev = TokenStream(data_dir / "dev.bin", args.seq_len, 0)
    eval_seqs = min(args.eval_seqs, dev.n_seq)

    step, tokens_seen = 0, 0
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        step, tokens_seen, stream.cursor = ckpt["step"], ckpt["tokens_seen"], ckpt["cursor"]
        set_rng_state(ckpt["rng"])
    fwd = torch.compile(model) if args.compile else model

    accum = args.global_batch // args.micro_batch
    tokens_per_step = args.global_batch * args.seq_len
    diag = Diagnostics(model, routing, args, lambda u: lr_multiplier(u, args.warmup_steps, S, K, args.final_lr_frac),
                       start_step=step, device=device, opt=opt)
    grad_norms_path = Path(args.ckpt_dir) / args.run_id / "grad_norms.npy"
    eval_curve_path = Path(args.ckpt_dir) / args.run_id / "eval_curve.jsonl"
    # Evaluation points (spec 0-5 sec. 3.1): the token points of spec 0-4 with D = --eval-divisions when OT > 0.
    eval_k = token_points(lr_schedule["horizon_tokens"], tokens_per_step, args.eval_divisions) if S is not None else {}
    if S is not None:
        is_eval_point = lambda u: u in eval_k
    else:  # OT = 0: every --eval-every steps, as before spec 0-5
        is_eval_point = lambda u: args.eval_every > 0 and u % args.eval_every == 0 and u < args.max_steps
    eval_model = torch.compile(model) if args.eval_compile else model
    is_log_point = lambda u: u % args.log_every == 0 or u == 1
    # Moment points (sec. 3.5.1): token points with OT > 0, log points with OT = 0, and every planned save.
    point_k = token_points(lr_schedule["horizon_tokens"], tokens_per_step) if S is not None else {}
    moment_steps = set(point_k)
    if args.save_every:
        moment_steps.update(range(args.save_every, args.max_steps, args.save_every))
    if args.save_final:
        moment_steps.add(args.max_steps)
    is_moment_point = lambda u: u in moment_steps or (S is None and is_log_point(u))
    record = dict(
        run_id=args.run_id, protocol_revision=code_version, role=args.role, status="running",
        method=args.optimizer, horizon_ot=args.horizon_ot, global_sequences=args.global_batch,
        tokens_per_update=tokens_per_step, seed_role=args.seed_role, seed=args.seed,
        model_parameters=n_params, planned_tokens=args.max_steps * tokens_per_step,
        gpu_model=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        gpu_count=1 if device.type == "cuda" else 0,
        estimated_gpu_hours=args.est_gpu_hours, hard_gpu_hour_cap=args.cap_gpu_hours, actual_gpu_hours=None,
        parent_checkpoint=args.resume, data_manifest_hash=hashlib.sha256(manifest_bytes).hexdigest(),
        data_in_memory=args.data_in_memory,
        optimizer_config_hash=sha256_json(opt_cfg),
        lr_schedule_hash=sha256_json(lr_schedule),
        failure_reason=None, artifact_paths=[],
        slurm_job_id=os.environ.get("SLURM_JOB_ID"), host=socket.gethostname().split(".")[0],
    )
    record["su_per_gpu_hour"] = su_per_gpu_hour(record["gpu_model"])
    record["actual_su"] = None
    record.update(
        experiment=args.experiment, run_name=run_name(args), wandb_group=args.wandb_group,
        slurm_array_job_id=os.environ.get("SLURM_ARRAY_JOB_ID"),
        slurm_array_task_id=os.environ.get("SLURM_ARRAY_TASK_ID"),
        started_at=iso_time(PROCESS_START), ended_at=None, env=environment(device),
        # The settings behind optimizer_config_hash and the routing table, so the ledger alone records them (spec 0-7).
        optimizer_config=opt_cfg, routing=routing,
        train_seqs_available=stream.n_seq, train_seqs_consumed=None, unique_data_fraction=None,
        lr_schedule=lr_schedule, horizon_steps=S, truncated=args.max_steps < S if S is not None else None,
        horizon_fraction_reached=None,
        # inf is written as null so that the ledger stays strict JSON (spec 0-4 sec. 3.2.5).
        clip_norm=args.clip_norm if math.isfinite(args.clip_norm) else None, clipping=math.isfinite(args.clip_norm),
        clip_count=None, clip_rate=None, grad_norms_path=str(grad_norms_path), grad_norms_first_step=step + 1,
        g_kind="post_clip",
        decay_order=DECAY_ORDER[args.optimizer], decay_totals=None,
        skipped_updates=dict(method=args.optimizer, updates=list(SKIPPED_UPDATES.get(args.optimizer, ()))),
        diag_every=args.diag_every, klsoap_clamp_fraction_mean=None,
        eval_every_ignored=eval_every_ignored, final_val_loss_full_fp32=None, final_test_loss_full_fp32=None,
        final_eval_seconds=None, final_eval_error=None,
        peak_vram_before_final_eval_gb=None, peak_vram_after_final_eval_gb=None,
    )

    # The ledger file is created exclusively before W&B and the first step: an existing file means the run_id
    # is taken, and the run stops without touching it. A run killed before `finally` stays "running".
    check_required_fields(record)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_ledger(ledger_path, record, create=True)
    except FileExistsError:
        raise RuntimeError(f"{ledger_path} exists: run_id {args.run_id} is already used") from None

    run = None
    try:
        if not args.no_wandb:
            import wandb
            run = wandb.init(entity="hasegawa01-allegheny-college", project="soap-cbs", group=args.wandb_group,
                             name=args.run_id, job_type=args.role,
                             config=dict(vars(args), optimizer_config=opt_cfg, model_parameters=n_params,
                                         data_manifest=manifest, ledger=record, env=record["env"],
                                         lr_schedule=lr_schedule, decay_order=record["decay_order"],
                                         skipped_updates=record["skipped_updates"], g_kind=record["g_kind"],
                                         grad_accum_steps=accum, tokens_per_step=tokens_per_step))
            run.log({"routing": wandb.Table(columns=list(routing[0]),
                                            data=[list(r.values()) for r in routing])}, step=step)
        print(f"run {args.run_id}: P={n_params:,} params, {accum} micro-batches per step, "
              f"{tokens_per_step:,} tokens per step", flush=True)
    except (Exception, KeyboardInterrupt) as e:
        # The ledger file already exists; without this it would stay "running" for a run that never started.
        record.update(status="failed", failure_reason=repr(e), ended_at=iso_time(time.time()))
        write_ledger(ledger_path, record)
        raise

    step_times, opt_times, refresh_flags, eval_times, ckpt_times = [], [], [], [], []
    losses = []
    first_step_done_at = None
    final_val = None
    last_eval = None  # (step, subset loss) of the latest in-run evaluation
    logged_moment_step = None
    loop_start = time.time()

    def elapsed_gpu_hours():
        return (time.time() - PROCESS_START) / 3600 * max(record["gpu_count"], 1)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    def peak_vram_gb():
        return torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None

    def run_eval(kind, data, n_seq, precision, ks=None, loss_key="val/loss"):
        """One evaluation: the loss, one line in eval_curve.jsonl, and the W&B fields of spec 0-5 sec. 3.1.3."""
        t = time.time()
        loss = evaluate(eval_model, data, n_seq, args.micro_batch, device, precision)
        seconds = time.time() - t
        eval_times.append(seconds)
        fields = {"step": step, "tokens": tokens_seen, "k_first": ks[0] if ks else None,
                  "k_last": ks[-1] if ks else None, loss_key: loss, "eval_seqs": n_seq, "eval_precision": precision,
                  "eval_seconds": seconds}
        append_strict_jsonl(eval_curve_path, {"kind": kind, **fields})
        return loss, {k: v for k, v in fields.items() if v is not None and k != "step"}

    def checkpoint(tag):
        nonlocal logged_moment_step
        t = time.time()
        path = Path(args.ckpt_dir) / args.run_id / f"{tag}.pt"
        save_checkpoint(path, model, opt, step, stream, tokens_seen, args)
        diag.save_grad_norms(grad_norms_path, step)
        if logged_moment_step != step:
            # A save that was not planned (GPU-hour cap, early end): ||g|| was not taken before opt.step().
            pairs, skipped = diag.moment_pairs(opt, with_g=False)
            if run:
                run.log({**{k: v for k, v in to_host(pairs).items() if v is not None}, **skipped,
                         "moment/g_missing": "unplanned save", "tokens": tokens_seen}, step=step)
            logged_moment_step = step
        ckpt_times.append(time.time() - t)
        record["artifact_paths"].append(str(path))

    try:
        while step < args.max_steps:
            sync()
            t0 = time.time()
            multiplier = lr_multiplier(step + 1, args.warmup_steps, S, K, args.final_lr_frac)
            for g, base in zip(opt.param_groups, base_lrs):
                g["lr"] = base * multiplier
            x, y = stream.take(args.global_batch)
            loss_sum = 0.0
            for i in range(accum):
                xs = x[i * args.micro_batch:(i + 1) * args.micro_batch].to(device, non_blocking=True)
                ys = y[i * args.micro_batch:(i + 1) * args.micro_batch].to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    loss = fwd(xs, ys) / accum
                loss.backward()
                loss_sum += loss.detach()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)  # pre-clip norm
            moment_point = is_moment_point(step + 1)
            diag.before_step(step + 1, grad_norm, moment_point)
            sync()
            t1 = time.time()
            opt.step()  # exactly once per global batch
            opt.zero_grad(set_to_none=True)
            sync()
            t2 = time.time()
            step += 1
            diag.after_step(step)
            sync()  # so that the step time includes the diagnostics (their overhead is measured in pilot P1)
            t3 = time.time()
            tokens_seen += tokens_per_step
            loss_value = float(loss_sum)
            losses.append(loss_value)
            step_times.append(t3 - t0)
            opt_times.append(t2 - t1)
            refresh_flags.append(args.optimizer == "soap" and soap_refreshed(opt)
                                 or args.optimizer == "klsoap" and soap_refreshed(opt.parts[0]))
            if first_step_done_at is None:
                first_step_done_at = time.time()
            if not math.isfinite(loss_value):
                record["status"], record["failure_reason"] = "diverged", f"non-finite loss at step {step}"
                break
            log_point = is_log_point(step)
            pairs = diag.interval_pairs(step) if log_point else []
            skipped = {}
            if moment_point:
                moment, skipped = diag.moment_pairs(opt, with_g=True)
                pairs += moment
                logged_moment_step = step
            values = to_host(pairs) if pairs else {}  # the one transfer of this step, at log and moment points only
            metrics = {}
            if run and log_point:
                metrics.update({"train/loss": loss_value, "lr": opt.param_groups[0]["lr"], "lr_multiplier": multiplier,
                                "tokens": tokens_seen,
                                "data/unique_fraction": stream.cursor / stream.n_seq,
                                "data/cursor_seqs": stream.cursor,
                                "time/step_s": t3 - t0, "time/opt_step_s": t2 - t1, **diag.decay_values()})
            if run and values:
                metrics.update({k: v for k, v in values.items() if v is not None})
                if moment_point:
                    metrics.update(skipped, tokens=tokens_seen)
                    if step in point_k:  # every k measured at this step, as the consecutive range k_first..k_last
                        metrics.update({"moment/k_first": point_k[step][0], "moment/k_last": point_k[step][-1]})
            if is_eval_point(step):
                loss, fields = run_eval("point" if S is not None else "every", dev, eval_seqs, args.eval_precision,
                                        eval_k.get(step))
                last_eval = (step, loss)
                metrics.update(fields)
            if metrics and run:
                run.log(metrics, step=step)
            if args.save_every and step % args.save_every == 0 and step < args.max_steps:
                checkpoint(f"step_{step:07d}")
            if elapsed_gpu_hours() > args.cap_gpu_hours:
                record["status"], record["failure_reason"] = "stopped_cap", "hard GPU-hour cap reached"
                checkpoint(f"step_{step:07d}")
                break
        else:
            record["status"] = "complete"

        # final_val_loss is the subset value at the last step; a point evaluated at that step already gave it.
        if last_eval is not None and last_eval[0] == step:
            final_val = last_eval[1]
        else:
            final_val, fields = run_eval("final_subset", dev, eval_seqs, args.eval_precision)
            if run:
                run.log(fields, step=step)
        if args.save_final:
            checkpoint("final")
        if record["status"] == "complete":
            # After the checkpoint is saved, a failed final evaluation leaves the run complete (spec 0-5); the values
            # not obtained stay null. A SIGTERM still fails the run.
            record["peak_vram_before_final_eval_gb"] = peak_vram_gb()
            try:
                record["final_val_loss_full_fp32"], fields = run_eval("final_dev_full_fp32", dev, dev.n_seq, "fp32")
                record["final_eval_seconds"] = fields["eval_seconds"]
                if args.eval_test_at_end:
                    test = TokenStream(data_dir / "test.bin", args.seq_len, 0)
                    record["final_test_loss_full_fp32"], _ = run_eval("final_test_full_fp32", test, test.n_seq,
                                                                      "fp32", loss_key="test/loss")
            except Terminated:
                raise
            except Exception as e:
                record["final_eval_error"] = repr(e)
            finally:
                record["peak_vram_after_final_eval_gb"] = peak_vram_gb()
    except (Exception, KeyboardInterrupt) as e:  # Terminated (SIGTERM) is an Exception
        record["status"], record["failure_reason"] = "failed", repr(e)
        raise
    finally:
        measured = step_times[args.measure_skip:]
        refresh = [o for o, f in zip(opt_times[args.measure_skip:], refresh_flags[args.measure_skip:]) if f]
        plain = [o for o, f in zip(opt_times[args.measure_skip:], refresh_flags[args.measure_skip:]) if not f]
        stats = dict(
            steps_done=step, tokens_seen=tokens_seen, first_train_loss=losses[0] if losses else None,
            final_train_loss=losses[-1] if losses else None,
            final_val_loss=final_val,
            startup_s=(first_step_done_at - PROCESS_START) if first_step_done_at else None,
            import_s=IMPORTS_DONE - IMPORT_START,
            measured_steps=len(measured),
            tokens_per_s=(len(measured) * tokens_per_step / sum(measured)) if measured else None,
            step_time_median_s=float(np.median(measured)) if measured else None,
            step_time_p90_s=float(np.percentile(measured, 90)) if measured else None,
            opt_step_median_s=float(np.median(plain)) if plain else None,
            soap_refresh_opt_step_median_s=float(np.median(refresh)) if refresh else None,
            soap_refresh_count=len(refresh),
            peak_vram_allocated_gb=torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None,
            peak_vram_reserved_gb=torch.cuda.max_memory_reserved() / 2**30 if device.type == "cuda" else None,
            eval_time_total_s=sum(eval_times), checkpoint_time_total_s=sum(ckpt_times),
            wall_time_s=time.time() - PROCESS_START, loop_time_s=time.time() - loop_start,
        )
        record["actual_gpu_hours"] = elapsed_gpu_hours() if record["gpu_count"] else 0.0
        rate = record["su_per_gpu_hour"]
        record["actual_su"] = record["actual_gpu_hours"] * rate if rate is not None else None
        record["throughput"] = stats
        # Data is never repeated, so the unique fraction is also the epoch-equivalent consumption.
        record["train_seqs_consumed"] = stream.cursor
        record["unique_data_fraction"] = stream.cursor / stream.n_seq if stream.n_seq else None
        record["horizon_fraction_reached"] = step / S if S else None
        norms = diag.save_grad_norms(grad_norms_path, step)
        record["clip_count"] = int((norms > args.clip_norm).sum())
        record["clip_rate"] = record["clip_count"] / len(norms) if len(norms) else None
        record["decay_totals"] = {c: dict(sum_lr_wd=diag.sum_lr_wd[c], shrink=diag.shrink[c]) for c in CATEGORIES}
        record["klsoap_clamp_fraction_mean"] = diag.clamp_fraction_run_mean()
        jobs, own_jobs = node_jobs()
        record["env"].update(node_jobs_at_end=jobs, node_own_jobs_at_end=own_jobs)
        record["ended_at"] = iso_time(time.time())
        if run:
            record["wandb_url"] = run.url
        write_ledger(ledger_path, record)
        print(json.dumps(record, indent=2, default=str), flush=True)
        if run:
            run.save(str(grad_norms_path), base_path=str(grad_norms_path.parent), policy="now")
            if eval_curve_path.exists():
                run.save(str(eval_curve_path), base_path=str(eval_curve_path.parent), policy="now")
            run.summary.update({k: record[k] for k in ("final_val_loss_full_fp32", "final_test_loss_full_fp32")})
            run.summary.update({f"stats/{k}": v for k, v in stats.items()})
            run.summary.update(dict(status=record["status"], actual_gpu_hours=record["actual_gpu_hours"],
                                    actual_su=record["actual_su"]))
            run.finish(exit_code=0 if record["status"] in ("complete", "stopped_cap") else 1)
    return record


if __name__ == "__main__":
    train(parse_args())
