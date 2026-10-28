"""Additions to the shared CBS estimators (spec 13-2): the fixed-size MuonH probe of stage 3, a cheaper record of the
training's groups, and the width of stage 2. Built on track3_cbs_estimators (spec 13-1), which is imported unchanged.

The probe: at the start of a training step (after the evaluation and the save, before the microbatches, so every
p.grad is None), estimate_due() tells whether the step just finished crossed a multiple m of the token interval. If so,
probe_data() reads block m - 1 of the reserved shards and ProbeRecorder.record_probe() runs the probe on it: one
backward per microbatch of mb_seq sequences, the matrices' p.grad copied to float64 and reset to None each time (as the
TODO7 probe does, so nothing accumulates in p.grad), the per-sequence group gradients summed into MuonHSums2, then the
estimates of sec. 5, the Algorithm 1 terms of sec. 6 and one line of <out_dir>/cbs_probe.jsonl.

The training's own groups: collector_v2() is 13-1's GroupCollector with MuonHSums2 in place of MuonHSums, and
ProbeRecorder.record_train() writes the same estimates to <out_dir>/cbs_train.jsonl.

Nothing here changes the training: the probe runs only when every p.grad is None and leaves them None (also on an
exception); the parameters, the optimizer state and the training's data loader are never touched; no random numbers
are drawn; an exception is caught and recorded as an invalid point. torch and the standard library only; the training
code is not imported (the model, its parameters and the shard loader are passed in).
"""
import hashlib
import json
import math
import struct
import time
import weakref
from pathlib import Path

import torch

import track3_cbs_estimators as E

SEQ = E.SEQ
PROBE_SEQS = 8192  # sec. 0: 1,024 microbatches of 8 sequences
PROBE_MB_SEQ = 8
EVAL_INTERVAL_TOKENS = 65_536_000  # TODO8's evaluation interval (sec. 9)
MAGIC, VERSION = 20240520, 1  # the shard header of #36's _load_data_shard
HEADER_BYTES = 256 * 4
GRAM_MODES = ("auto", "never", "always")
FORMS = ("up", "lo", "d0t0", "dit0")  # sec. 5.2
S1_FORMS = ("d0", "di")
PROBE_KEYS = tuple(f"muonh_{f}" for f in FORMS) + tuple(f"s1_{f}" for f in S1_FORMS)
LEVEL_FORMS = {"up": ("muonh", "up", "b_muonh_seq"), "lo": ("muonh", "lo", "b_muonh_seq"),
               "s1_d0": ("s1", "d0", "b_s1_seq"), "s1_di": ("s1", "di", "b_s1_seq")}
NO_BLOCK = "no probe block"
PROBE_FILE, TRAIN_FILE = "cbs_probe", "cbs_train"


def _add(timer, key, t0):
    if timer is not None:
        timer.add(key, time.perf_counter() - t0)


# ----------------------------------------------------------------------------- the running sums (sec. 4)

def col_method(shape, R, gram="auto"):
    """'gram' or 'direct' for the column side of a matrix. 'auto' takes the Helmert contrasts when the oriented
    m x n matrix has (R - 1) m < n (768 x 3072 at R = 2 and 4), where the n x n column covariance has rank (R - 1) m."""
    if gram not in GRAM_MODES:
        raise ValueError(f"gram must be one of {GRAM_MODES}, not {gram!r}")
    m, n = sorted(shape[-2:])
    if gram == "auto":
        return "gram" if (R - 1) * m < n else "direct"
    return "gram" if gram == "always" else "direct"


class MuonHSums2:
    """13-1's MuonHSums without the jackknife groups, R even (halves A = groups 0..R/2-1, B = R/2..R-1). A matrix whose
    column side is 'gram' keeps, in place of S_col, the R - 1 Helmert contrasts y_k = (sum_{j<k} d_j - k d_k) /
    sqrt(k (k + 1)) of d_j = g_j - s in float64 (Y[l], (R - 1) x m x n): an orthonormal basis of the centred groups, so
    sum_k y_k^T y_k is the centred column scatter and Y Y^T, (R - 1) m square, has its nonzero eigenvalues."""

    def __init__(self, shapes, R, b, gram="auto"):
        if gram not in GRAM_MODES:
            raise ValueError(f"gram must be one of {GRAM_MODES}, not {gram!r}")
        if R < 2 or R % 2:
            raise ValueError(f"R = {R}: the two halves need an even R >= 2")
        self.shapes = [tuple(s) for s in shapes]
        self.R, self.b, self.gram = R, b, gram
        self.jackknife, self.groups = False, None  # as 13-1's MuonHSums with jackknife=False
        self.count = 0
        L = len(self.shapes)
        self.col_method = [col_method(s, R, gram) for s in self.shapes]
        self.shift, self.S_row, self.S_col = [None] * L, [None] * L, [None] * L
        self.sum_a, self.sum_b = [None] * L, [None] * L
        self.Y, self.sum_d = [None] * L, [None] * L

    def add_group(self, grads):
        """grads: the per-sequence float64 gradients of one group, one per matrix, in the original shape."""
        if self.count >= self.R:
            raise ValueError(f"more than R = {self.R} groups")
        k = self.count
        half = "sum_a" if k < self.R // 2 else "sum_b"
        for l, g in enumerate(grads):
            if tuple(g.shape) != self.shapes[l]:
                raise ValueError(f"matrix {l}: shape {tuple(g.shape)}, expected {self.shapes[l]}")
            g = E.orient(g.to(torch.float64))
            gram = self.col_method[l] == "gram"
            if k == 0:
                self.shift[l] = g.clone()
                m, n = g.shape
                self.S_row[l] = torch.zeros(m, m, dtype=torch.float64, device=g.device)
                if gram:
                    self.Y[l] = torch.zeros(self.R - 1, m, n, dtype=torch.float64, device=g.device)
                    self.sum_d[l] = torch.zeros_like(g)
                else:
                    self.S_col[l] = torch.zeros(n, n, dtype=torch.float64, device=g.device)
                self.sum_a[l] = torch.zeros_like(g)
                self.sum_b[l] = torch.zeros_like(g)
            d = g - self.shift[l]
            self.S_row[l] += d @ d.mT
            if gram:
                if k > 0:
                    self.Y[l][k - 1] = (self.sum_d[l] - k * d) / math.sqrt(k * (k + 1))
                # kept as shifted sums rather than taken from sum_a + sum_b - k s, which would cancel
                self.sum_d[l] += d
            else:
                self.S_col[l] += d.mT @ d
            getattr(self, half)[l] += g
        self.count += 1

    @classmethod
    def from_groups(cls, groups, b, **kw):
        """The sums of a list of groups, each a list of per-sequence gradients (one per matrix)."""
        sums = cls([g.shape for g in groups[0]], len(groups), b, **kw)
        for grads in groups:
            sums.add_group(grads)
        return sums


# ----------------------------------------------------------------------------- per-matrix values and composite (sec. 5)

def _spectra(Cs, timer, batched):
    """E.eig_check of each symmetric matrix of the stack Cs. batched: one eigvalsh over the stack, with its rule."""
    if not batched:
        return [E.eig_check(C, timer) for C in Cs]
    lam = E._timed(timer, "svd", torch.linalg.eigvalsh, Cs)
    out = []
    for lo, hi, rho in zip(lam.min(-1).values.tolist(), lam.max(-1).values.tolist(),
                           lam.clamp(min=0).sqrt().sum(-1).tolist()):
        ratio = lo / hi if hi > 0 else (0.0 if lo == 0 else -math.inf)
        out.append((rho, ratio, not ratio >= E.NEG_EIG))
    return out


def _nuclear(Xs, timer, batched):
    if not batched:
        return [E.nuclear(X, timer) for X in Xs]
    return E._timed(timer, "svd", torch.linalg.svdvals, Xs).sum(-1).tolist()


def _polar(Xs, timer, batched):
    if not batched:
        return torch.stack([E.polar(X, timer) for X in Xs])
    U, _, Vh = E._timed(timer, "svd", torch.linalg.svd, Xs, False)
    return U @ Vh


def _group_values(sums, weights, ls, names, timer, batched):
    """The sec. 5.1 values of the matrices ls, which share their oriented shape and column method, from stacks."""
    R, b = sums.R, sums.b
    f = b / (R - 1)
    G = torch.stack([(sums.sum_a[l] + sums.sum_b[l]) / R for l in ls])
    GA = torch.stack([sums.sum_a[l] / (R // 2) for l in ls])
    GB = torch.stack([sums.sum_b[l] / (R // 2) for l in ls])
    dG = G - torch.stack([sums.shift[l] for l in ls])
    # in place, since the 3072-square stacks of the direct column side are about 2 GB on the GPU
    C_row = torch.stack([sums.S_row[l] for l in ls]).baddbmm_(dG, dG.mT, alpha=-R).mul_(f)
    if sums.col_method[ls[0]] == "gram":
        Y = torch.stack([sums.Y[l].flatten(0, 1) for l in ls])
        C_col = torch.bmm(Y, Y.mT).mul_(f)
        del Y
    else:
        C_col = torch.stack([sums.S_col[l] for l in ls]).baddbmm_(dG.mT, dG, alpha=-R).mul_(f)
    W = torch.stack([E.orient(weights[l].detach().to(device=G.device, dtype=torch.float64, copy=True)) for l in ls])
    w_frob = torch.linalg.matrix_norm(W)
    for l, w in zip(ls, w_frob.tolist()):
        if not w > 0:
            raise ValueError(f"{names[l]}: |W|_F = {w}, no radial direction")
    w_hat = W / w_frob[:, None, None]
    tr_row = C_row.diagonal(dim1=-2, dim2=-1).sum(-1).tolist()
    tr_col = C_col.diagonal(dim1=-2, dim2=-1).sum(-1).tolist()
    rows = _spectra(C_row, timer, batched)
    cols = _spectra(C_col, timer, batched)
    del C_row, C_col
    D0 = _nuclear(G, timer, batched)
    wn = _nuclear(w_hat, timer, batched)
    PA, PB = _polar(GA, timer, batched), _polar(GB, timer, batched)
    Di = (0.5 * ((GA * PB).sum((-2, -1)) + (GB * PA).sum((-2, -1)))).tolist()
    ip_a = (w_hat * GA).sum((-2, -1)).tolist()
    ip_b = (w_hat * GB).sum((-2, -1)).tolist()
    ip = (w_hat * G).sum((-2, -1)).tolist()
    frob_sq = (G * G).sum((-2, -1)).tolist()
    out = []
    for i in range(len(ls)):
        (rho_row, ratio_row, bad_row), (rho_col, ratio_col, bad_col) = rows[i], cols[i]
        out.append(dict(rho_row=rho_row, rho_col=rho_col, nu=min(rho_row, rho_col),
                        eig_ratio_row=ratio_row, eig_ratio_col=ratio_col, invalid=bad_row or bad_col,
                        tr_row=tr_row[i], tr_col=tr_col[i],
                        tr_rel_diff=abs(tr_row[i] - tr_col[i]) / max(abs(tr_row[i]), 1e-300),
                        D0=D0[i], Di=Di[i], ip_A=ip_a[i], ip_B=ip_b[i], ip=ip[i], wn=wn[i], frob_sq=frob_sq[i]))
    return out


def matrix_values2(sums, weights, names=None, timer=None, batched=True):
    """Sec. 5.1 from MuonHSums2: per matrix rho_row, rho_col (sec. 4), nu, the eigenvalue ratios and the invalid mark,
    tr_row, tr_col, D0, Di, ip_A, ip_B, ip, wn, frob_sq, c and col_method. weights: the matrices the gradients were
    taken at (read only). batched: the eigenvalues and singular values of the matrices of one shape in one call;
    otherwise one matrix at a time with 13-1's eig_check, nuclear and polar."""
    R = sums.R
    if sums.count != R:
        raise ValueError(f"{sums.count} of R = {R} groups")
    L = len(sums.shapes)
    names = names if names is not None else [f"m{l}" for l in range(L)]
    by = {}
    for l, shape in enumerate(sums.shapes):
        if tuple(weights[l].shape) != shape:
            raise ValueError(f"{names[l]}: weight shape {tuple(weights[l].shape)}, expected {shape}")
        key = (tuple(sums.shift[l].shape), sums.col_method[l]) if batched else l
        by.setdefault(key, []).append(l)
    mats = [None] * L
    for ls in by.values():
        for l, v in zip(ls, _group_values(sums, weights, ls, names, timer, batched)):
            shape = sums.shapes[l]
            mats[l] = dict(name=names[l], shape=list(shape), transposed=E.transposed(shape), c=E.scale_c(shape),
                           col_method=sums.col_method[l], **v)
    return mats


def composite2(mats, R, b, beta, K):
    """Sec. 5.2 from the per-matrix values (also usable on a recorded point): the four denominators up (main), lo,
    d0t0, dit0 with B_core and B_MuonH, the width B_MuonH(lo) / B_MuonH(up), the size of the radial terms, the S1
    control and the plain GNS."""
    B = R * b
    kappa_w = E.kappa_nes(beta, K)
    N = sum(m["c"] * m["nu"] for m in mats)
    N_s1 = sum(m["rho_row"] for m in mats)
    # the product of two independent halves: its mean is <w, G>^2, which |ip|^2 overshoots by the noise
    rad_up = [math.sqrt(max(m["ip_A"] * m["ip_B"], 0.0)) * m["wn"] for m in mats]
    rad_lo = [abs(m["ip"]) * m["wn"] for m in mats]
    D = dict(up=sum(m["c"] * (m["D0"] - r) for m, r in zip(mats, rad_up)),
             lo=sum(m["c"] * (m["Di"] - r) for m, r in zip(mats, rad_lo)),
             d0t0=sum(m["c"] * m["D0"] for m in mats),
             dit0=sum(m["c"] * m["Di"] for m in mats))
    muonh = {}
    for form in FORMS:
        d = D[form]
        core = N ** 2 / d ** 2 if d > 0 else None
        muonh[form] = dict(D=d, note=None if d > 0 else f"{E.SIGNAL_NOTE}: D = {d}", **E.seq_tok("b_core", core),
                           **E.seq_tok("b_muonh", None if core is None else kappa_w * core))
    up, lo = muonh["up"]["b_muonh_seq"], muonh["lo"]["b_muonh_seq"]
    rad_up_c = sum(m["c"] * r for m, r in zip(mats, rad_up))
    rad_lo_c = sum(m["c"] * r for m, r in zip(mats, rad_lo))
    radial = dict(up=rad_up_c, lo=rad_lo_c, up_over_d0=E.ratio_or_none(rad_up_c, D["d0t0"]),
                  lo_over_di=E.ratio_or_none(rad_lo_c, D["dit0"]))
    s1 = {}
    for form, key in zip(S1_FORMS, ("D0", "Di")):
        d = sum(m[key] for m in mats)
        s1[form] = dict(D=d, note=None if d > 0 else f"{E.SIGNAL_NOTE}: D_S1 = {d}",
                        **E.seq_tok("b_s1", N_s1 ** 2 / d ** 2 if d > 0 else None))
    tr = sum(m["tr_row"] for m in mats)
    f2 = sum(m["frob_sq"] for m in mats)
    corr_den = f2 - tr / B
    simple = dict(tr_sigma=tr, grad_sq=f2, **E.seq_tok("b_simple", E.ratio_or_none(tr, f2)),
                  **E.seq_tok("b_simple_corr", E.ratio_or_none(tr, corr_den)),
                  corr_note=None if corr_den > 0 else f"|G|^2 - tr Sigma / B = {corr_den} <= 0")
    invalid = [m["name"] for m in mats if m["invalid"]]
    return dict(R=R, b=b, B_seq=B, B_tokens=B * SEQ, beta=beta, K=K, kappa_w=kappa_w,
                kappa_stationary=E.kappa_nes_stationary(beta), N=N, N_s1=N_s1, muonh=muonh,
                width=lo / up if up is not None and lo is not None else None, radial=radial, s1=s1, simple=simple,
                matrices=mats, invalid=bool(invalid),
                invalid_reason=("eigenvalue ratio below %g: %s" % (E.NEG_EIG, ", ".join(invalid)) if invalid else None))


# ----------------------------------------------------------------------------- Algorithm 1 terms (sec. 6)

def alg1_terms2(est):
    """{estimator: (n, m, null note)} of one point for 13-1's Alg1Tracker with keys PROBE_KEYS: m = D^2 only for D > 0."""
    out = {}
    n_muonh = est["kappa_w"] * est["N"] ** 2
    for form in FORMS:
        e = est["muonh"][form]
        out[f"muonh_{form}"] = (n_muonh, e["D"] ** 2 if E.finite(e["D"]) and e["D"] > 0 else None, e["note"])
    for form in S1_FORMS:
        e = est["s1"][form]
        out[f"s1_{form}"] = (est["N_s1"] ** 2, e["D"] ** 2 if E.finite(e["D"]) and e["D"] > 0 else None, e["note"])
    return out


# ----------------------------------------------------------------------------- the probe's gradients (sec. 7)

class ProbeError(RuntimeError):
    """The probe cannot start (a p.grad is held) or must stop (a loss or a gradient is not finite)."""


class ProbeTimer(E.Timer):
    """E.Timer that also carries first_call, so a failed probe still records it."""

    def __init__(self):
        super().__init__()
        self.first_call = None


def probe_grads(model, params, inputs, targets, mb_seq, names=None, timer=None):
    """Generator: for each microbatch of mb_seq consecutive sequences of inputs and targets (sequences x seq_len), the
    summed-loss gradients of params as float64 copies in the original shape. The probe starts only if every parameter
    of the model has p.grad None (ProbeError otherwise, p.grad untouched) and resets them to None after each microbatch
    and at the end, also on an exception or when the consumer stops early (close() the generator)."""
    held = [n for n, p in model.named_parameters() if p.grad is not None]
    if held:
        raise ProbeError(f"p.grad is not None at the start ({len(held)} parameters, the first {held[0]}); "
                         "running would mix the probe's gradients into the training's")
    if inputs.ndim != 2 or inputs.shape != targets.shape or mb_seq < 1 or inputs.shape[0] % mb_seq:
        raise ValueError(f"inputs {tuple(inputs.shape)}, targets {tuple(targets.shape)}: not microbatches of "
                         f"{mb_seq} sequences")
    names = names if names is not None else [f"m{l}" for l in range(len(params))]
    device = params[0].device
    try:
        for j, i in enumerate(range(0, inputs.shape[0], mb_seq)):
            t0 = time.perf_counter()
            loss = model(inputs[i:i + mb_seq].to(device), targets[i:i + mb_seq].to(device))
            if not bool(torch.isfinite(loss.detach()).all()):
                raise ProbeError(f"the loss of microbatch {j} is {float(loss.detach())}")
            loss.backward()
            E._sync(loss)
            _add(timer, "forward_backward", t0)
            t0 = time.perf_counter()
            grads = []
            for l, p in enumerate(params):
                if p.grad is None:
                    raise ProbeError(f"{names[l]}: p.grad is None after the backward of microbatch {j}")
                grads.append(p.grad.detach().to(torch.float64, copy=True))
            ok = torch.stack([torch.isfinite(g).all() for g in grads])
            if not bool(ok.all()):
                bad = [names[l] for l in range(len(grads)) if not bool(ok[l])]
                raise ProbeError(f"the gradient of {', '.join(bad)} in microbatch {j} is not finite")
            model.zero_grad(set_to_none=True)
            _add(timer, "copy_accumulate", t0)
            yield grads
    finally:
        model.zero_grad(set_to_none=True)


def feed_many(targets, grads_iter, mb_seq, timer=None):
    """Each microbatch's gradients into several sums at once, [(sums, k), ...]: every k consecutive microbatches make
    one group of b = k mb_seq sequences (their sum divided by b). Each sums takes exactly R k microbatches; one more,
    or fewer at the end, is a ValueError. Returns the number of microbatches."""
    targets = list(targets)
    for i, (sums, k) in enumerate(targets):
        if k < 1 or sums.b != k * mb_seq:
            raise ValueError(f"sums {i}: b = {sums.b} is not k = {k} microbatches of {mb_seq} sequences")
    acc = [None] * len(targets)
    held = [0] * len(targets)
    n = 0
    for grads in grads_iter:
        t0 = time.perf_counter()
        for i, (sums, k) in enumerate(targets):
            if sums.count >= sums.R:
                raise ValueError(f"microbatch {n}: sums {i} already has its R = {sums.R} groups of k = {k}")
            # out of place: the same gradient tensors go to every sums
            acc[i] = list(grads) if acc[i] is None else [a + g for a, g in zip(acc[i], grads)]
            held[i] += 1
            if held[i] == k:
                sums.add_group([a / sums.b for a in acc[i]])
                acc[i], held[i] = None, 0
        n += 1
        E._sync(grads[0] if grads else None)
        _add(timer, "copy_accumulate", t0)
    for i, (sums, k) in enumerate(targets):
        if sums.count != sums.R or held[i]:
            raise ValueError(f"{n} microbatches: sums {i} has {sums.count} of R = {sums.R} groups of k = {k}"
                             + (f" and {held[i]} microbatches over" if held[i] else ""))
    return n


def feed(sums, grads_iter, k, mb_seq, timer=None):
    """feed_many with one sums."""
    return feed_many([(sums, k)], grads_iter, mb_seq, timer=timer)


# model -> the microbatch shapes it has run: a model compiled with dynamic=False compiles again for a new shape
_SEEN = weakref.WeakKeyDictionary()


def run_probe(model, params, names, inputs, targets, *, mb_seq, k=1, weights, beta, K, gram="auto", batched=True,
              timer=None):
    """The probe of one point (sec. 7): R = (sequences) / (k mb_seq) groups of b = k mb_seq sequences into MuonHSums2,
    then the sec. 5 values, with the seconds of the forward and backward, the copies and sums, the eigenvalue and
    singular value decompositions, the estimate (decompositions included) and the total, and first_call (the first run
    of this model with this microbatch shape in this process). Raises on any failure; record_probe catches."""
    t_start = time.perf_counter()
    timer = timer if timer is not None else ProbeTimer()
    n_seq = inputs.shape[0]
    if mb_seq < 1 or k < 1 or n_seq % (mb_seq * k):
        raise ValueError(f"{n_seq} sequences do not make groups of k = {k} microbatches of {mb_seq} sequences")
    R, b = n_seq // (mb_seq * k), mb_seq * k
    sums = MuonHSums2([p.shape for p in params], R, b, gram=gram)
    seen = _SEEN.setdefault(model, set())
    shape = (mb_seq,) + tuple(inputs.shape[1:])
    timer.first_call = shape not in seen
    grads = probe_grads(model, params, inputs, targets, mb_seq, names=names, timer=timer)
    try:
        feed(sums, grads, k, mb_seq, timer=timer)
    finally:
        grads.close()
        if "forward_backward" in timer.seconds:  # a forward and backward ran, so this shape is compiled now
            seen.add(shape)
    t0 = time.perf_counter()
    est = composite2(matrix_values2(sums, weights, names=names, timer=timer, batched=batched), R, b, beta, K)
    _add(timer, "estimate", t0)
    est["seconds"] = _probe_seconds(timer, time.perf_counter() - t_start)
    est["first_call"] = timer.first_call
    return est


def _probe_seconds(timer, total):
    sec = timer.seconds
    return dict(forward_backward=sec.get("forward_backward", 0.0), copy_accumulate=sec.get("copy_accumulate", 0.0),
                decomposition=sec.get("svd", 0.0), estimate=sec.get("estimate", 0.0), total=total)


# ----------------------------------------------------------------------------- the probe's data (sec. 8)

def header_tokens(path):
    """The token count in a shard's header, after checking its magic number and version."""
    with open(path, "rb") as f:
        head = f.read(HEADER_BYTES)
    if len(head) < HEADER_BYTES:
        raise ValueError(f"{path}: {len(head)} header bytes, {HEADER_BYTES} expected")
    magic, version, tokens = struct.unpack("<3i", head[:12])
    if magic != MAGIC or version != VERSION:
        raise ValueError(f"{path}: magic {magic}, version {version} ({MAGIC}, {VERSION} expected)")
    return tokens


def reserved_shards(files, n=2):
    """The last n shards in name order (the order of the training's loader), as (index from 0, path)."""
    files = sorted(Path(f) for f in files)
    if n < 1 or len(files) < n:
        raise ValueError(f"{len(files)} shards, {n} to reserve")
    return [(i, files[i]) for i in range(len(files) - n, len(files))]


def probe_blocks(reserved, seqs=PROBE_SEQS, seq_len=SEQ):
    """The blocks of the reserved shards, in order, each shard cut from its start into blocks of seqs seq_len tokens;
    a block reads seqs seq_len + 1 tokens (the targets are shifted by one) and never crosses into the next shard."""
    size = seqs * seq_len
    blocks = []
    for shard, path in reserved:
        n = header_tokens(path)
        pos = 0
        while pos + size + 1 <= n:
            blocks.append(dict(index=len(blocks), file=str(path), shard=shard, pos=pos, tokens=size))
            pos += size
    return blocks


def read_block(load_shard, block, seqs, seq_len):
    """(inputs int32, targets int64, record) of a block, both (seqs, seq_len), built as the training builds a batch
    (buf = tokens[pos:pos + size + 1], inputs = buf[:-1], targets = buf[1:]); the record has the file, the position,
    the token count and the SHA-256 of the tokens read. load_shard: the training copy's _load_data_shard."""
    size = seqs * seq_len
    if block["tokens"] != size:
        raise ValueError(f"block of {block['tokens']} tokens read as {seqs} x {seq_len}")
    tokens = load_shard(Path(block["file"]))
    pos = block["pos"]
    if pos + size + 1 > len(tokens):
        raise ValueError(f"{block['file']}: {len(tokens)} tokens, the block needs {pos + size + 1}")
    buf = tokens[pos:pos + size + 1]
    # the uint16 tokens as they lie in the file, so the hash can be checked against the shard itself
    sha = hashlib.sha256(buf.contiguous().numpy().tobytes()).hexdigest()
    inputs = buf[:-1].to(torch.int32).view(seqs, seq_len)
    targets = buf[1:].to(torch.int64).view(seqs, seq_len)
    record = dict(index=block["index"], file=str(block["file"]), shard=block["shard"], pos=pos, tokens=size + 1,
                  sha256=sha)
    return inputs, targets, record


def probe_data(load_shard, blocks, m, seqs=PROBE_SEQS, seq_len=SEQ):
    """The data of estimation point m (block m - 1); never raises: dict(inputs, targets, block (the read_block record),
    seqs, seq_len, seconds, error), error NO_BLOCK when the blocks have run out, or the read's exception."""
    t0 = time.perf_counter()
    out = dict(inputs=None, targets=None, block=None, seqs=seqs, seq_len=seq_len, error=None)
    try:
        if not 1 <= m <= len(blocks):
            out["error"] = NO_BLOCK
        else:
            out["inputs"], out["targets"], out["block"] = read_block(load_shard, blocks[m - 1], seqs, seq_len)
    except Exception as e:  # noqa: BLE001 - recorded, never stops the training
        out["error"] = f"data: {type(e).__name__}: {e}"
    out["seconds"] = time.perf_counter() - t0
    return out


def check_no_overlap(max_shards_used, first_reserved_index):
    """The training reads shards 0 .. max_shards_used - 1 (the largest shards_used of the planned runs' shard_plan);
    they must stay below the first reserved shard."""
    if max_shards_used > first_reserved_index:
        raise ValueError(f"the training uses {max_shards_used} shards, the reserved ones start at index "
                         f"{first_reserved_index}")


def assert_not_reserved(path, reserved):
    """For the training's loader: refuse to open a reserved shard."""
    p = Path(path).resolve()
    for i, r in reserved:
        if p == Path(r).resolve():
            raise ValueError(f"{path} is reserved for the probe (shard {i})")


# ----------------------------------------------------------------------------- the token interval (sec. 9)

def estimate_due(tokens_before, tokens_after, interval):
    """The m with m interval in (tokens_before, tokens_after] (the tokens consumed before and after one step), None if
    there is none; a ValueError if there are two or more."""
    if interval <= 0 or tokens_before < 0 or tokens_after < tokens_before:
        raise ValueError(f"interval {interval}, tokens ({tokens_before}, {tokens_after}]")
    lo, hi = tokens_before // interval, tokens_after // interval
    if hi - lo >= 2:
        raise ValueError(f"({tokens_before}, {tokens_after}] holds {hi - lo} multiples of {interval}")
    return int(hi) if hi > lo else None


def choose_interval(cost, budget_tokens, lr_mult_at, start_tokens, *, unit=EVAL_INTERVAL_TOKENS, max_overhead=0.10,
                    n_min=10, lr_floor=0.1):
    """Sec. 9. cost: per batch, (seconds of one estimate, training tokens per second), as a mapping or pairs. The
    overhead of an interval I is max over the batches of (seconds x tokens per second) / I; I_10 is the smallest
    multiple of unit with overhead <= max_overhead. I = I_10 if it gives n_min valid points (rule 'overhead'), else
    the first multiple of unit below I_10 that does ('n_min'), else unit ('unit_floor', flagged)."""
    pairs = list(cost.values() if hasattr(cost, "values") else cost)
    if not pairs:
        raise ValueError("no cost")
    worst = max(sec * tps for sec, tps in pairs)

    def overhead(I):
        return worst / I

    def n_points(I):
        return sum(1 for j in range(1, int(budget_tokens // I) + 1)
                   if j * I >= start_tokens and lr_mult_at(j * I) >= lr_floor)

    j = max(1, math.ceil(worst / (max_overhead * unit)))
    # settle the rounding of the division on the overhead itself
    while j > 1 and overhead((j - 1) * unit) <= max_overhead:
        j -= 1
    while overhead(j * unit) > max_overhead:
        j += 1
    I10 = j * unit
    if n_points(I10) >= n_min:
        I, rule = I10, "overhead"
    else:
        I, rule = unit, "unit_floor"
        for jj in range(j - 1, 0, -1):
            if n_points(jj * unit) >= n_min:
                I, rule = jj * unit, "n_min"
                break
    return dict(interval=I, overhead=overhead(I), n_points=n_points(I), rule=rule, interval_10=I10,
                flag=rule == "unit_floor")


# ----------------------------------------------------------------------------- the width of stage 2 (sec. 10)

def level_mean(points, form, eta_min=0.1):
    """The arithmetic mean of one level's B of a form over its points with LR multiplier >= eta_min, not invalid and
    with a value; the points left out are counted by the first of these reasons (invalid points are left out as they
    are from the Algorithm 1 EMA, 13-1 revision 1)."""
    group, key, field = LEVEL_FORMS[form]
    vals, n_lr, n_invalid, n_null = [], 0, 0, 0
    for p in points:
        if not p["lr_mult"] >= eta_min:
            n_lr += 1
        elif p.get("status") == "invalid":
            n_invalid += 1
        else:
            v = ((p.get("estimates") or {}).get(group) or {}).get(key, {}).get(field)
            if v is None:
                n_null += 1
            else:
                vals.append(v)
    return dict(mean=sum(vals) / len(vals) if vals else None, n=len(vals), n_below_eta_min=n_lr,
                n_invalid=n_invalid, n_null=n_null)


def level_ratio(points_x, points_base, form, eta_min=0.1):
    """mean(level x) / mean(base level) of the B of one form ('up', 'lo': B_MuonH; 's1_d0', 's1_di': B_S1)."""
    x, base = level_mean(points_x, form, eta_min), level_mean(points_base, form, eta_min)
    ok = x["mean"] is not None and base["mean"] is not None and base["mean"] > 0
    return dict(form=form, eta_min=eta_min, ratio=x["mean"] / base["mean"] if ok else None, x=x, base=base)


def level_width(points_x, points_base, eta_min=0.1):
    """The ratios of the up and the lo ends taken separately, and the width [min, max] of the two (None unless both
    exist); an up of one level is never divided by a lo of the other."""
    up = level_ratio(points_x, points_base, "up", eta_min)
    lo = level_ratio(points_x, points_base, "lo", eta_min)
    ends = [up["ratio"], lo["ratio"]]
    return dict(up=up, lo=lo, width=[min(ends), max(ends)] if None not in ends else None)


# ----------------------------------------------------------------------------- records (sec. 11)

def collector_v2(params, n_microbatches, k=1, mb_seq=E.MBS, names=None, gram="auto"):
    """13-1's GroupCollector (method 'muonh', no jackknife) with its sums replaced by MuonHSums2 before the first
    microbatch. An exception in the replacement is the collector's failure, recorded as in 13-1."""
    c = E.GroupCollector(params, n_microbatches, k=k, mb_seq=mb_seq, names=names, method="muonh", jackknife=False)
    if c.error is None:
        t0 = time.perf_counter()
        try:
            c.sums = MuonHSums2(c.shapes, c.R, c.b, gram=gram)
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            c._fail(e)
        c.seconds += time.perf_counter() - t0
    return c


class ProbeRecorder:
    """<out_dir>/<name>.jsonl, one line per point: PROBE_FILE ('cbs_probe') for the probe, TRAIN_FILE ('cbs_train')
    for the training's groups; separate from 13-1's cbs.jsonl. Created exclusively, so a record is never overwritten."""

    def __init__(self, out_dir, name):
        self.path = Path(out_dir) / f"{name}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, "x")

    def write(self, row):
        self.file.write(json.dumps(row) + "\n")
        self.file.flush()

    def close(self):
        self.file.close()

    def _finish(self, row, tracker, est, terms, invalid, lr_mult):
        alg1 = tracker.update(terms, lr_mult, invalid=invalid)
        status = "invalid" if invalid else ("no_estimate" if all(a["status"] == "no_estimate"
                                                                 for a in alg1.values()) else "ok")
        row.update(status=status, reason=invalid)
        if est is not None:
            row["estimates"] = {k: v for k, v in est.items() if k not in ("matrices", "seconds", "first_call")}
            row["matrices"] = est["matrices"]
        row["alg1_terms"] = None if terms is None else {k: dict(n=n, m=m, note=note)
                                                        for k, (n, m, note) in terms.items()}
        row["alg1"] = alg1

    def _write_safe(self, row):
        try:
            self.write(row)
        except Exception as e:  # noqa: BLE001
            row["write_error"] = f"{type(e).__name__}: {e}"
        return row

    def record_probe(self, model, params, names, tracker, data, *, step, tokens, m, lr_mult, weights, beta, K,
                     mb_seq, k=1, gram="auto", batched=True):
        """Run the probe of point m on data (probe_data's dict), update the tracker and write one line (kind
        'cbs_probe'); never raises. Not run, and invalid, when data has no block (NO_BLOCK) or failed, or its block
        is not block m - 1. Returns the row."""
        t_start = time.perf_counter()
        timer = ProbeTimer()
        seqs, b = data.get("seqs"), mb_seq * k
        row = dict(kind="cbs_probe", step=step, tokens=tokens, m=m, block=data.get("block"),
                   B_probe_seq=seqs, B_probe_tokens=None if seqs is None else seqs * SEQ,
                   R=seqs // b if seqs and b and seqs % b == 0 else None, b=b, mb_seq=mb_seq, k=k, lr_mult=lr_mult,
                   beta=beta, K=K)
        est, terms, invalid = None, None, data.get("error")
        try:
            row["kappa"] = dict(kappa_w=E.kappa_nes(beta, K), kappa_stationary=E.kappa_nes_stationary(beta))
            if invalid is None and data["block"]["index"] != m - 1:
                invalid = f"block {data['block']['index']} given for point m = {m} (block m - 1 expected)"
            if invalid is None:
                est = run_probe(model, params, names, data["inputs"], data["targets"], mb_seq=mb_seq, k=k,
                                weights=weights, beta=beta, K=K, gram=gram, batched=batched, timer=timer)
                invalid = est["invalid_reason"]
                terms = alg1_terms2(est)
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            invalid = f"probe: {type(e).__name__}: {e}"
        self._finish(row, tracker, est, terms, invalid, lr_mult)
        data_s = data.get("seconds") or 0.0
        row["seconds"] = dict(data=data.get("seconds"),
                              **_probe_seconds(timer, data_s + time.perf_counter() - t_start))
        row["first_call"] = timer.first_call
        return self._write_safe(row)

    def record_train(self, collector, tracker, *, step, tokens, lr_mult, weights, beta, K, ns_sources=None,
                     ns_fn=None, batched=True):
        """The sec. 5 and 6 values of collector_v2's groups, the tracker update and one line (kind 'cbs_train');
        never raises. ns_sources and ns_fn as 13-1's record_point (the Newton-Schulz input record, 13-1 sec. 5).
        Returns the row."""
        t_start = time.perf_counter()
        timer = E.Timer()
        row = dict(kind="cbs_train", step=step, tokens=tokens, B_seq=collector.B, B_tokens=collector.B * SEQ,
                   R=collector.R, b=collector.b, mb_seq=collector.mb_seq, k=collector.k, lr_mult=lr_mult, beta=beta,
                   K=K)
        est, terms, ns, invalid = None, None, None, None
        try:
            invalid = collector.check_complete()
            row["kappa"] = dict(kappa_w=E.kappa_nes(beta, K), kappa_stationary=E.kappa_nes_stationary(beta))
            if invalid is None:
                if ns_sources is not None:
                    ns = E.ns_stats_all(ns_sources, beta, ns_fn, timer)
                t0 = time.perf_counter()
                est = composite2(matrix_values2(collector.sums, weights, names=collector.names, timer=timer,
                                                batched=batched), collector.R, collector.b, beta, K)
                timer.add("estimate", time.perf_counter() - t0)
                invalid = est["invalid_reason"]
                terms = alg1_terms2(est)
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            invalid = f"estimate: {type(e).__name__}: {e}"
        self._finish(row, tracker, est, terms, invalid, lr_mult)
        if ns is not None:
            row["ns"] = [dict(name=n, **x) for n, x in zip(collector.names, ns)]
        sec = timer.seconds
        row["seconds"] = dict(collect=collector.seconds, estimate=sec.get("estimate", 0.0),
                              decomposition=sec.get("svd", 0.0), ns=sec.get("ns", 0.0),
                              total=collector.seconds + time.perf_counter() - t_start)
        return self._write_safe(row)
