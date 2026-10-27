"""exp03 TODO7: the gradient noise scales of the saved states of TODO8's first runs (spec 10-6 sec. 3, todo/todo7.md).

    cd <work dir with data/fineweb10B> && GNS_MODE=pilot|run GNS_PARENT_RUN_ID=<TODO8 run_id> GNS_CKPT_DIR=<dir>
        GNS_STEPS=<s,...> GNS_OUT=<dir> [GNS_VAL_REPEAT=2 GNS_FP32=1] \
        torchrun --standalone --nproc_per_node=1 scripts/track3_gns_probe.py

For each saved step of the parent run (a TODO8 run of scripts/track3_sweep36_tuned.py whose K is dang_steps): load the
model (the optimizer state is dropped), measure the val loss as the training does, then take the raw gradients of
1024 microbatches of 64 sequences (16 blocks of 64 microbatches) from one fixed train region that no first run reads,
and estimate, over the 72 matrices Muon updates, the nuclear-norm GNS B_S1 (Naganuma et al. arXiv 2602.03001v2, eq.
21-22, Algorithm 3) and the simple GNS B_simple (McCandlish et al. arXiv 1812.06162), with the R check, the 16-block
jackknife, the lower denominator, the opposite side and the per-matrix values. One JSON per step in GNS_OUT
(point_step<step>.json). The pilot then records the same with a float32 forward over the first 256 microbatches
in fp32_step<step>.json; that record is written after the point and never stops the job or changes its exit code.
The data loader and the model are copied from scripts/track3_sweep36_tuned.py without a change (marked below); the
parent ledger is $PROJECT/ledger/runs/<GNS_PARENT_RUN_ID>.json.
Stop conditions (todo7.md; exit 2, the JSON of the steps before are kept and GNS_OUT/stopped.json says why): NaN or
Inf, a SHA-256 that differs, the val loss at an eval step of the parent that differs from the parent's by more than
5e-4, a negative eigenvalue of a covariance below -1e-10 x its largest, a train region that is short or overlaps a
first run, a save that cannot be read. A main time above 900 s per step is reported with exit 3, the results written.
"""
import hashlib
import json
import math
import os
import re
import socket
import sys
import time
from pathlib import Path

import torch
from torch import Tensor, nn
import torch.nn.functional as F
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import track3_sweep_common as sweep  # noqa: E402
import track3_tuned_hparams  # noqa: E402

# Spec 10-6 sec. 1: the files the parent runs were trained with (the same at ccd2698 and in the tree)
CODE_SHA256 = {
    "track3_sweep36_tuned.py": "4276e1a6d9a325157d9afb27be25ee704eb5db3920e29b678d8a278f6c2b79bf",
    "track3_sweep_common.py": "a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a",
    "track3_tuned_hparams.py": "47c8b04b1c17e5ecc7908d9f115f39bc8917dbfc5981cb1f35d21e2a279d24c2",
}
KNOWN = ("GNS_MODE", "GNS_PARENT_RUN_ID", "GNS_CKPT_DIR", "GNS_STEPS", "GNS_OUT", "GNS_VAL_REPEAT", "GNS_FP32")
TRAIN_PATTERN = "data/fineweb10B/fineweb_train_*.bin"
VAL_PATTERN = "data/fineweb10B/fineweb_val_*.bin"
SEQ = 1024
MBS = 64  # sequences per microbatch, as the training (#36 mbs)
N_MB = 1024  # microbatches: R = 1024 for the whole
BLOCK = 64  # microbatches per block
N_BLOCKS = N_MB // BLOCK  # 16
REGION_TOKENS = N_MB * MBS * SEQ + 1  # 67,108,865: inputs and targets shifted by one, as the training's buf
VAL_TOKENS = 20 * 524288  # track3_sweep36_tuned.py line 255
EVAL_TOKENS = 65_536_000  # the eval interval of TODO8
VAL_MATCH = 5e-4  # todo7.md: |probe val loss - parent's| at an eval step
NEG_EIG = -1e-10  # todo7.md: smallest / largest eigenvalue of a covariance below this stops
MAIN_SECONDS = 900  # todo7.md: the main time of one step
R_CHECK = ((0, 1, 2, 3), tuple(range(8)), tuple(range(N_BLOCKS)))  # R = 256, 512, 1024
HALF_A, HALF_B = tuple(range(8)), tuple(range(8, 16))
FP32_BLOCKS = (0, 1, 2, 3)  # pilot: the fp32 forward over the first 256 microbatches only
FP32_SPLITS = 2  # the fp32 forward in two parts of 32 sequences per microbatch (revision 1: its logits)
DENOM_RATIO = 2  # todo7.md: B_S1,low / B_S1 above this marks the point denominator_undetermined
# The quantities in sequences that also get a value in tokens (x 1024): the noise scales and the probe batch. The
# numerator sum tr C^{1/2} is not a batch size, so it has none.
TOKEN_KEYS = ("b_s1", "b_s1_low", "b_s1_col", "b_simple", "b_simple_corr", "probe_batch")
EXIT_STOP, EXIT_SLOW = 2, 3


class ProbeStop(Exception):
    """A stop condition of todo7.md."""


# ----- begin copy: scripts/track3_sweep36_tuned.py lines 31-56 (SHA-256 4276e1a6...), unchanged -----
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
# ----- end copy: scripts/track3_sweep36_tuned.py lines 31-56 -----


# ----- begin copy: scripts/track3_sweep36_tuned.py lines 63-160 (SHA-256 4276e1a6...), unchanged -----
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
# ----- end copy: scripts/track3_sweep36_tuned.py lines 63-160 -----


# ----------------------------------------------------------------------------- the estimators (sec. 3.4, 4-8)

def muon_matrices(model):
    """(names, parameters) of the matrices Muon updates, in the order of track3_sweep36_tuned.py line 299."""
    named = [(f"blocks.{n}", p) for n, p in model.blocks.named_parameters() if p.ndim >= 2]
    return [n for n, _ in named], [p for _, p in named]


def transposed(shape):
    """Algorithm 3 of Naganuma et al.: a matrix with more rows than columns is turned so that m <= n."""
    return shape[-2] > shape[-1]


def orient(g):
    return g.mT if transposed(g.shape) else g


class Sums:
    """Running sums of the oriented float64 microbatch gradients of the matrices, per block of `block` microbatches:
    S1 = sum g, S2 = sum (g - s)(g - s)^T, Q = sum |g - s|_F^2, and over all microbatches T = sum (g - s)^T (g - s)
    (the opposite side, if asked). s is the first microbatch's gradient: shifted sums keep the covariance accurate."""

    def __init__(self, n_blocks=N_BLOCKS, block=BLOCK, opposite=True):
        self.n_blocks, self.block, self.opposite = n_blocks, block, opposite
        self.count, self.shift, self.S1, self.S2, self.Q, self.T = 0, None, None, None, None, None
        self.transposed = None  # per matrix, set by gradients(): whether it was turned

    def add(self, grads):
        """grads: the oriented float64 gradients of one microbatch (the mean over its sequences), in matrix order."""
        k = self.count // self.block
        if k >= self.n_blocks:
            raise ValueError(f"more than {self.n_blocks} x {self.block} microbatches")
        if self.shift is None:
            self.shift = [g.clone() for g in grads]

            def zeros(shape_of):
                return [torch.zeros(shape_of(g), dtype=torch.float64, device=g.device) for g in grads]
            self.S1 = [zeros(lambda g: g.shape) for _ in range(self.n_blocks)]
            self.S2 = [zeros(lambda g: (g.shape[0], g.shape[0])) for _ in range(self.n_blocks)]
            self.Q = [zeros(lambda g: ()) for _ in range(self.n_blocks)]
            self.T = zeros(lambda g: (g.shape[1], g.shape[1])) if self.opposite else None
        for l, g in enumerate(grads):
            d = g - self.shift[l]
            self.S1[k][l] += g
            self.S2[k][l] += d @ d.mT
            self.Q[k][l] += (d * d).sum()
            if self.opposite:
                self.T[l] += d.mT @ d
        self.count += 1

    def full(self):
        return self.count == self.n_blocks * self.block


def covariance(sums, blocks):
    """(G list, C list, R, B in sequences) over the blocks: G = (1/R) sum S1, C = (B/(R-1)) (1/R) (sum S2 -
    R (G - s)(G - s)^T), the centred covariance of the microbatch gradients scaled to one sequence (B = MBS R)."""
    R = sums.block * len(blocks)
    B = MBS * R
    G, C = [], []
    for l, s in enumerate(sums.shift):
        g = sum(sums.S1[k][l] for k in blocks) / R
        d = g - s
        C.append((B / (R - 1)) * (1 / R) * (sum(sums.S2[k][l] for k in blocks) - R * (d @ d.mT)))
        G.append(g)
    return G, C, R, B


def by_shape(mats, fn):
    """fn applied to the matrices stacked by shape (one batched call per shape), the results in the input order."""
    out = [None] * len(mats)
    groups = {}
    for i, m in enumerate(mats):
        groups.setdefault(tuple(m.shape), []).append(i)
    for idx in groups.values():
        res = fn(torch.stack([mats[i] for i in idx]))
        for j, i in enumerate(idx):
            out[i] = res[j] if not isinstance(res, tuple) else tuple(r[j] for r in res)
    return out


def eigenvalues(mats):
    return by_shape(mats, torch.linalg.eigvalsh)


def sqrt_trace(lam):
    """tr X^{1/2} of a symmetric PSD matrix from its eigenvalues (negative rounding set to 0)."""
    return float(lam.clamp(min=0).sqrt().sum())


def eig_ratio(lam):
    """smallest / largest eigenvalue."""
    lo, hi = float(lam.min()), float(lam.max())
    if hi > 0:
        return lo / hi
    return 0.0 if lo == 0 else -math.inf


def nuclear_norms(G):
    """|G_l|_S1 = sum of the square roots of the eigenvalues of G G^T (Algorithm 3, line 14), float64."""
    return [sqrt_trace(lam) for lam in eigenvalues([g @ g.mT for g in G])]


def gns(num_s1, den_s1, tr_sigma, grad_sq, B):
    """B_S1, B_simple and B_simple,corr in sequences (None and the reason where a denominator is not positive)."""
    out = dict(b_s1_seq=num_s1 ** 2 / den_s1 ** 2 if den_s1 > 0 else None,
               b_simple_seq=tr_sigma / grad_sq if grad_sq > 0 else None)
    corr_den = grad_sq - tr_sigma / B
    out["b_simple_corr_seq"] = tr_sigma / corr_den if corr_den > 0 else None
    out["b_simple_corr_note"] = None if corr_den > 0 else f"|G|^2 - tr Sigma / B = {corr_den} <= 0"
    return out


def tokens(d):
    """d with a _tokens twin (x 1024) of each <TOKEN_KEYS>_seq value."""
    out = dict(d)
    for k, v in d.items():
        if k.endswith("_seq") and k[:-4] in TOKEN_KEYS:
            out[k[:-4] + "_tokens"] = None if v is None else v * SEQ
    return out


def estimate(sums, blocks, per_matrix=False, names=None):
    """The estimates over a set of blocks; the eigenvalue ratios of its covariances in min_eig_ratio."""
    G, C, R, B = covariance(sums, blocks)
    lam = eigenvalues(C)
    tr_half = [sqrt_trace(x) for x in lam]
    tr = [float(c.diagonal().sum()) for c in C]
    s1 = nuclear_norms(G)
    f2 = [float((g * g).sum()) for g in G]
    ratios = [eig_ratio(x) for x in lam]
    out = dict(R=R, probe_batch_seq=B, num_s1_seq=sum(tr_half), den_s1=sum(s1), tr_sigma=sum(tr), grad_sq=sum(f2),
               min_eig_ratio=min(ratios))
    out.update(gns(out["num_s1_seq"], out["den_s1"], out["tr_sigma"], out["grad_sq"], B))
    out = tokens(out)
    if per_matrix:
        flags = sums.transposed or [False] * len(G)
        out["matrices"] = [dict(name=name, shape=list(g.mT.shape if turned else g.shape), transposed=turned,
                                tr_c_half=th, tr_c=t, nuclear=n1, frob_sq=fs, min_eig_ratio=r)
                           for name, g, turned, th, t, n1, fs, r in zip(names, G, flags, tr_half, tr, s1, f2, ratios)]
    return out, G, C


def polar(X):
    """U V^T of the singular value decomposition, by shape."""
    def fn(stack):
        U, _, Vh = torch.linalg.svd(stack, full_matrices=False)
        return U @ Vh
    return by_shape(X, fn)


def lower_denominator(sums):
    """D_low = 1/2 sum_l (<G_A, polar(G_B)> + <G_B, polar(G_A)>) of the two halves of the blocks (R2): its expected
    value is at most sum_l |G_l|_S1."""
    GA = covariance(sums, HALF_A)[0]
    GB = covariance(sums, HALF_B)[0]
    PA, PB = polar(GA), polar(GB)
    return 0.5 * sum(float((a * pb).sum() + (b * pa).sum()) for a, b, pa, pb in zip(GA, GB, PA, PB))


def opposite_side(sums, G, R, B):
    """sum_l tr C_col^{1/2}, C_col = (B/(R-1)) (1/R) (T - R (G - s)^T (G - s)), its eigenvalue ratios, and the
    largest relative difference of tr C_col from tr C (they must agree)."""
    C_col = []
    for l, s in enumerate(sums.shift):
        d = G[l] - s
        C_col.append((B / (R - 1)) * (1 / R) * (sums.T[l] - R * (d.mT @ d)))
    lam = eigenvalues(C_col)
    return [sqrt_trace(x) for x in lam], [float(c.diagonal().sum()) for c in C_col], [eig_ratio(x) for x in lam]


def estimators_muon(sums, names):
    """Everything of sec. 3.4 steps 7-8 for one point from the sums of the 72 Muon matrices. ProbeStop if a
    covariance has an eigenvalue below NEG_EIG x its largest."""
    all_blocks = tuple(range(sums.n_blocks))
    main, G, C = estimate(sums, all_blocks, per_matrix=True, names=names)
    ratios = {"main": main["min_eig_ratio"]}
    r_check = []
    for blocks in R_CHECK:
        e = main if blocks == all_blocks else estimate(sums, blocks)[0]
        ratios[f"R{e['R']}"] = e["min_eig_ratio"]
        r_check.append({k: e[k] for k in ("R", "num_s1_seq", "den_s1", "tr_sigma", "grad_sq", "b_s1_seq",
                                          "b_s1_tokens", "b_simple_seq", "b_simple_tokens", "min_eig_ratio")})
    jack = []
    for k in all_blocks:
        e = estimate(sums, tuple(b for b in all_blocks if b != k))[0]
        ratios[f"jackknife_{k}"] = e["min_eig_ratio"]
        jack.append({key: e[key] for key in ("b_s1_seq", "b_s1_tokens", "b_simple_seq", "b_simple_tokens",
                                             "b_simple_corr_seq", "b_simple_corr_tokens")})
    d_low = lower_denominator(sums)
    b_low = main["num_s1_seq"] ** 2 / d_low ** 2 if d_low > 0 else None
    lower = dict(d_low=d_low, b_s1_low_seq=b_low, b_s1_low_tokens=None if b_low is None else b_low * SEQ,
                 ratio_low_to_main=None if b_low is None or main["b_s1_seq"] is None else b_low / main["b_s1_seq"],
                 note=None if d_low > 0 else f"D_low = {d_low} <= 0: no lower denominator")
    undetermined = lower["ratio_low_to_main"] is None or lower["ratio_low_to_main"] > DENOM_RATIO
    opposite = None
    if sums.opposite:
        tr_half_col, tr_col, col_ratios = opposite_side(sums, G, main["R"], main["probe_batch_seq"])
        ratios["opposite"] = min(col_ratios)
        num_col = sum(tr_half_col)
        tr_main = [m["tr_c"] for m in main["matrices"]]
        opposite = tokens(dict(num_s1_col_seq=num_col,
                               b_s1_col_seq=num_col ** 2 / main["den_s1"] ** 2 if main["den_s1"] > 0 else None,
                               tr_col_vs_tr_max_rel_diff=max(abs(a - b) / max(abs(b), 1e-300)
                                                             for a, b in zip(tr_col, tr_main)),
                               min_eig_ratio=ratios["opposite"]))
        for m, th in zip(main["matrices"], tr_half_col):
            m["tr_c_col_half"] = th
    bad = {k: v for k, v in ratios.items() if not v >= NEG_EIG}
    if bad:
        raise ProbeStop(f"a covariance has an eigenvalue below {NEG_EIG} x its largest: {bad}")
    values = [main[k] for k in ("num_s1_seq", "den_s1", "tr_sigma", "grad_sq")]
    if not all(math.isfinite(v) for v in values):
        raise ProbeStop(f"a sum is not finite: {values}")
    main = dict(main)
    matrices = main.pop("matrices")
    return dict(main=main, r_check=r_check, jackknife=jack, lower=lower, denominator_undetermined=undetermined,
                opposite=opposite, matrices=matrices, min_eig_ratios=ratios)


# ----------------------------------------------------------------------------- the gradients (sec. 3.4, 4-6)

def gradients(model, inputs, targets, sums, n_mb, mbs=MBS, splits=1):
    """The raw gradient of each microbatch j < n_mb (its loss sum / mbs), oriented, into sums; nothing else is kept.
    The model is in training mode; the gradients of the other parameters are computed and dropped. splits > 1 runs
    each microbatch as that many equal parts whose p.grad add up before the division (the loss is a sum, so the
    gradient is the same quantity); the main measurement uses 1 (spec 10-6 revision 1)."""
    if mbs % splits:
        raise ValueError(f"{mbs} sequences do not split into {splits} equal parts")
    part = mbs // splits
    names, params = muon_matrices(model)
    sums.transposed = [transposed(p.shape) for p in params]
    model.train()
    for j in range(n_mb):
        for i in range(j * mbs, (j + 1) * mbs, part):
            loss = model(inputs[i:i + part], targets[i:i + part])
            if not torch.isfinite(loss.detach()).all():
                raise ProbeStop(f"the loss of microbatch {j} is {float(loss)}")
            loss.backward()
        grads = []
        for name, p in zip(names, params):
            g = p.grad.detach().double() / mbs
            if not torch.isfinite(g).all():
                raise ProbeStop(f"the gradient of {name} in microbatch {j} is not finite")
            grads.append(orient(g))
        model.zero_grad(set_to_none=True)
        sums.add(grads)
    return names


def val_loss(model, val_inputs, val_targets, val_tokens=VAL_TOKENS, mbs=MBS):
    """The val loss as track3_sweep36_tuned.py lines 352-364 compute it."""
    model.eval()
    v = 0
    with torch.no_grad():
        assert len(val_inputs) % mbs == 0
        for i in range(len(val_inputs) // mbs):
            v += model(val_inputs[i*mbs:(i+1)*mbs], val_targets[i*mbs:(i+1)*mbs])
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(v, op=dist.ReduceOp.SUM)
    v /= val_tokens
    return float(v)


# ----------------------------------------------------------------------------- the inputs (sec. 3.2, 3.3)

def load_env(env=None):
    env = os.environ if env is None else env
    unknown = sorted(k for k in env if k.startswith("GNS_") and k not in KNOWN)
    if unknown:
        raise SystemExit(f"gns: unknown variables {unknown} (known: {', '.join(KNOWN)})")
    missing = [k for k in KNOWN[:5] if not env.get(k)]
    if missing:
        raise SystemExit(f"gns: {missing} are required")
    mode = env["GNS_MODE"]
    if mode not in ("pilot", "run"):
        raise SystemExit(f"gns: GNS_MODE must be pilot or run, not {mode!r}")
    if not re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*)*", env["GNS_STEPS"]):
        raise SystemExit(f"gns: GNS_STEPS must be comma-separated positive integers, not {env['GNS_STEPS']!r}")
    steps = [int(x) for x in env["GNS_STEPS"].split(",")]
    if steps != sorted(set(steps)):
        raise SystemExit(f"gns: GNS_STEPS must be ascending without repeats: {steps}")
    extra = (env.get("GNS_VAL_REPEAT"), env.get("GNS_FP32"))
    if mode == "pilot":
        if len(steps) != 1:
            raise SystemExit(f"gns: pilot measures one step, not {steps}")
        if extra != ("2", "1"):
            raise SystemExit(f"gns: pilot requires GNS_VAL_REPEAT=2 and GNS_FP32=1, not {extra}")
    elif extra != (None, None):
        raise SystemExit("gns: GNS_VAL_REPEAT and GNS_FP32 are for the pilot only")
    out = Path(env["GNS_OUT"])
    if out.exists():
        raise SystemExit(f"gns: GNS_OUT {out} exists; it is not reused")
    return dict(mode=mode, parent=env["GNS_PARENT_RUN_ID"], ckpt_dir=Path(env["GNS_CKPT_DIR"]), steps=steps, out=out,
                val_repeat=int(extra[0] or 1), fp32=extra[1] == "1")


def check_code():
    """The three files of the parent runs' training are those of sec. 1."""
    got = {name: sweep.sha256_file(HERE / name) for name in CODE_SHA256}
    if got != CODE_SHA256:
        raise ProbeStop(f"the training code differs from spec 10-6 sec. 1: {got}")
    return got


def first_runs():
    """(batch tokens, K) of the TODO8 first runs: the table's dang_steps."""
    return [(b, row.dang_steps) for b, row in sorted(track3_tuned_hparams.TABLE.items())]


def train_region(load_shard):
    """(inputs, targets as 1024 x 64 sequences, record) of the train region of sec. 3.3: the first REGION_TOKENS tokens
    of shard u, u = the largest shards_used of the first runs (0-based, name order). load_shard is the copied
    _load_data_shard (the tests give one without pin_memory)."""
    files = sorted(Path.cwd().glob(TRAIN_PATTERN))
    try:
        used = {f"{b}_{k}": sweep.shard_plan(TRAIN_PATTERN, b, k)["shards_used"] for b, k in first_runs()}
    except SystemExit as e:  # shard_plan stops this way when the shards run out: a stop condition here
        raise ProbeStop(f"the shard plan of the first runs: {e}") from None
    u = max(used.values())
    if not all(u >= n for n in used.values()):
        raise ProbeStop(f"shard {u} overlaps a first run: {used}")
    if u >= len(files):
        raise ProbeStop(f"{len(files)} train shards: none after the first runs (u = {u})")
    tokens = load_shard(files[u])
    if len(tokens) < REGION_TOKENS:
        raise ProbeStop(f"{files[u]} has {len(tokens)} tokens, fewer than {REGION_TOKENS}")
    buf = tokens[:REGION_TOKENS]
    record = dict(file=str(files[u]), shard_index=u, start=0, tokens=REGION_TOKENS, shards_used_by_first_runs=used,
                  sha256=hashlib.sha256(buf.numpy().tobytes()).hexdigest())
    return buf[:-1], buf[1:], record


def parent_ledger(project, run_id):
    path = Path(project) / "ledger" / "runs" / f"{run_id}.json"
    try:
        rec = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise ProbeStop(f"the parent ledger {path} cannot be read: {e}") from None
    if rec.get("run_id") != run_id:
        raise ProbeStop(f"{path} is the ledger of {rec.get('run_id')}, not {run_id}")
    return path, rec


def parent_evals(rec):
    """{step: val loss} of the parent's metrics.jsonl (its eval lines)."""
    path = Path(rec["sweep_out"]) / "metrics.jsonl"
    out = {}
    try:
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("kind") == "eval":
                    out[r["step"]] = r["val_loss"]
    except (OSError, ValueError) as e:
        raise ProbeStop(f"the parent's {path} cannot be read: {e}") from None
    return out


def check_eval_step(step, value, evals, B, K):
    """At an eval step of the parent: |value - the parent's| <= VAL_MATCH. Returns the record."""
    if step not in sweep.eval_steps(B, K, EVAL_TOKENS):
        return dict(eval_step=False)
    if step not in evals:
        raise ProbeStop(f"step {step} is an eval step of the parent, but its metrics.jsonl has no eval line there")
    diff = value - evals[step]
    if not abs(diff) <= VAL_MATCH:
        raise ProbeStop(f"step {step}: val loss {value} differs from the parent's {evals[step]} by {diff}")
    return dict(eval_step=True, parent_val_loss=evals[step], diff=diff)


def load_point(path, want_sha, step):
    """The model state_dict of a save; ProbeStop if it cannot be read or a SHA-256 differs."""
    digest = sweep.sha256_file(path) if path.is_file() else None
    if digest != want_sha:
        raise ProbeStop(f"{path}: SHA-256 {digest}, the parent ledger's save line says {want_sha}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # noqa: BLE001 - any failure to read is a stop condition
        raise ProbeStop(f"{path} cannot be read: {type(e).__name__}: {e}") from None
    got = (payload.get("code_sha256"), payload.get("common_sha256"), payload.get("step"))
    want = (CODE_SHA256["track3_sweep36_tuned.py"], CODE_SHA256["track3_sweep_common.py"], step)
    if got != want:
        raise ProbeStop(f"{path}: code, common SHA-256 and step {got}, {want} expected")
    return payload["model"]


def timed(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, time.perf_counter() - t


# ----------------------------------------------------------------------------- one point (sec. 3.4)

def measure(cfg, model, step, save_path, save_sha, region, val, parent, base):
    sd, t_load = timed(lambda: load_point(save_path, save_sha, step))
    _, t_copy = timed(lambda: model.load_state_dict(sd, strict=True))
    del sd
    t_load += t_copy
    v1, t_val = timed(lambda: val_loss(model, *val))
    if not math.isfinite(v1):
        raise ProbeStop(f"step {step}: val loss {v1}")
    eval_check = check_eval_step(step, v1, parent["evals"], parent["B"], parent["K"])
    repeat = None
    if cfg["val_repeat"] == 2:
        v2, t_val2 = timed(lambda: val_loss(model, *val))
        repeat = dict(val_loss_2=v2, diff=v2 - v1, seconds=t_val2)
    sums = Sums()
    names, t_grad = timed(lambda: gradients(model, region[0], region[1], sums, N_MB))
    result, t_eig = timed(lambda: estimators_muon(sums, names))
    del sums
    main_seconds = t_load + t_val + t_grad + t_eig
    out = dict(base, step=step, j=parent["save_steps"].index(step) + 1, save_path=str(save_path),
               save_sha256=save_sha, val_loss=v1, val_loss_check=eval_check, val_loss_repeat=repeat, **result,
               seconds=dict(load=t_load, val_loss=t_val, gradients=t_grad, eigen=t_eig, main=main_seconds),
               main_over_limit=main_seconds > MAIN_SECONDS)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def measure_fp32(model, point, region):
    """Record only (todo7.md, spec 10-6 revision 1), after the point's JSON is written: the same first 256
    microbatches with the embedding in float32, so that the whole forward is float32 (Linear casts its weight to the
    input's type; the copied definition is not changed), each microbatch in FP32_SPLITS parts to fit the float32
    logits. Any exception here (out of memory included) is caught and written as status failed; it never changes the
    point, the job's exit code or the ledger's status. The embedding is bfloat16 again afterwards in every case."""
    rec = dict(todo=point["todo"], mode=point["mode"], parent_run_id=point["parent_run_id"],
               batch_tokens=point["batch_tokens"], train_steps=point["train_steps"], step=point["step"], j=point["j"],
               probe_sha256=point["probe_sha256"], blocks=list(FP32_BLOCKS), splits=FP32_SPLITS,
               precision="float32 forward (the embedding cast to float32)")
    t0 = time.perf_counter()
    try:
        model.embed.float()
        fp = Sums(n_blocks=len(FP32_BLOCKS), opposite=False)
        _, t_grad = timed(lambda: gradients(model, region[0], region[1], fp, len(FP32_BLOCKS) * BLOCK,
                                            splits=FP32_SPLITS))
        est, t_eig = timed(lambda: estimate(fp, FP32_BLOCKS)[0])
        del fp
        values = dict(b_s1_tokens=est["b_s1_tokens"], b_simple_tokens=est["b_simple_tokens"],
                      min_eig_ratio=est["min_eig_ratio"])
        bad = {k: v for k, v in values.items() if v is not None and not math.isfinite(v)}
        if bad:  # the JSON is written without NaN or Inf
            raise ValueError(f"not finite: {bad}")
        bf = next(x for x in point["r_check"] if x["R"] == len(FP32_BLOCKS) * BLOCK)
        rec.update(status="ok", **values, bf16_b_s1_tokens=bf["b_s1_tokens"],
                   bf16_b_simple_tokens=bf["b_simple_tokens"],
                   seconds=dict(gradients=t_grad, eigen=t_eig, total=time.perf_counter() - t0))
    except Exception as e:  # noqa: BLE001 - the fp32 record must not stop the job (revision 1)
        rec.update(status="failed", error_type=type(e).__name__, error=str(e),
                   seconds=dict(total=time.perf_counter() - t0))
    finally:
        model.embed.bfloat16()
        model.zero_grad(set_to_none=True)  # a failed backward can leave gradients the next point would add to
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def write_json(path, obj):
    with open(path, "x") as f:
        f.write(json.dumps(obj, indent=1, allow_nan=False) + "\n")


def main():
    cfg = load_env()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    cfg["out"].mkdir(parents=True)
    done = []
    try:
        code = check_code()
        _, rec = parent_ledger(os.environ["PROJECT"], cfg["parent"])
        B, K = rec["batch_tokens"], rec["train_steps"]
        saves = {s["step"]: s for s in rec.get("saves") or []}
        save_steps = track3_tuned_hparams.save_steps(K)
        if sorted(saves) != save_steps or not set(cfg["steps"]) <= set(save_steps):
            raise ProbeStop(f"steps {cfg['steps']}: the parent saved {sorted(saves)}, {save_steps} expected")
        if cfg["mode"] == "run" and cfg["steps"] != save_steps:
            raise ProbeStop(f"a run measures the 8 saved steps {save_steps}, not {cfg['steps']}")
        parent = dict(B=B, K=K, evals=parent_evals(rec), save_steps=save_steps)
        inputs, targets, region = train_region(_load_data_shard)
        inputs = inputs.to(device=device, dtype=torch.int32).view(-1, SEQ)
        targets = targets.to(device=device, dtype=torch.int64).view(-1, SEQ)
        val = next(distributed_data_generator(VAL_PATTERN, VAL_TOKENS))
        model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
        model.compile(dynamic=False)
        base = dict(todo="todo7", mode=cfg["mode"], parent_run_id=cfg["parent"], parent_job_id=rec["job_id"],
                    batch_tokens=B, train_steps=K, data_region=region, precision="bf16 forward (as the training)",
                    torch=torch.__version__, gpu=torch.cuda.get_device_name(device), hostname=socket.gethostname(),
                    probe_sha256=sweep.sha256_file(Path(__file__)), training_code_sha256=code)
        run_steps(cfg, model, saves, (inputs, targets), val, parent, base, done)
    except ProbeStop as e:
        write_json(cfg["out"] / "stopped.json", dict(reason=str(e), points_written=[p["step"] for p in done]))
        print(f"gns: STOP: {e}", file=sys.stderr)
        return EXIT_STOP
    finally:
        dist.destroy_process_group()
    return exit_code(done)


def run_steps(cfg, model, saves, region, val, parent, base, done):
    """Each step: its point JSON first, then (pilot) the fp32 record in fp32_step<step>.json (spec 10-6 revision 1;
    the name does not start with point_step, which the ledger reads as points)."""
    for step in cfg["steps"]:
        point = measure(cfg, model, step, cfg["ckpt_dir"] / f"step{step:06d}.pt", saves[step]["sha256"], region, val,
                        parent, base)
        write_json(cfg["out"] / f"point_step{step:06d}.json", point)
        done.append(point)
        print(f"gns: step {step}: val loss {point['val_loss']:.6f}, B_S1 {point['main']['b_s1_tokens']} tokens, "
              f"B_simple {point['main']['b_simple_tokens']} tokens, main {point['seconds']['main']:.1f} s", flush=True)
        if cfg["fp32"]:
            fp = measure_fp32(model, point, region)
            write_json(cfg["out"] / f"fp32_step{step:06d}.json", fp)
            if fp["status"] == "ok":
                print(f"gns: step {step}: fp32 R=256 B_S1 {fp['b_s1_tokens']} tokens (bf16 {fp['bf16_b_s1_tokens']}), "
                      f"B_simple {fp['b_simple_tokens']} tokens (bf16 {fp['bf16_b_simple_tokens']}), "
                      f"{fp['seconds']['total']:.1f} s", flush=True)
            else:
                print(f"gns: step {step}: the fp32 record failed ({fp['error_type']}: {fp['error']}); the point "
                      "stands", file=sys.stderr, flush=True)


def exit_code(done):
    """From the main results only: 0, or EXIT_SLOW if a main time is above MAIN_SECONDS (the fp32 record has no
    say)."""
    slow = [p["step"] for p in done if p["main_over_limit"]]
    if slow:
        print(f"gns: the main time is above {MAIN_SECONDS} s at steps {slow}", file=sys.stderr)
        return EXIT_SLOW
    return 0


if __name__ == "__main__":
    sys.exit(main())
