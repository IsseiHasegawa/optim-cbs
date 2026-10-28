"""Shared CBS estimators for the training loop (spec 13-1): MuonH, the S1 control, KL-SOAP-H and Algorithm 1.

At an estimation step the training loop builds a GroupCollector right before its microbatch loop and calls
after_microbatch(i) right after each microbatch's backward. The collector takes each microbatch's gradient as the
difference of p.grad from its copy before that backward, sums k consecutive microbatches into one group of b = 64k
sequences (R groups, B = R b sequences) and keeps float64 shifted sums of the per-sequence group gradients. After the
microbatch loop and before opt.step(), CbsRecorder.record_point() computes the estimates (sec. 4-6), updates the
Algorithm 1 tracker (sec. 7) and writes one line of <out_dir>/cbs.jsonl (sec. 8).

Nothing here changes the training: p.grad, the parameters and the optimizer state are only read (every computation
runs on copies), no random numbers are drawn, and an exception inside the collector or the estimates is caught and
recorded as an invalid point. torch only; the training code is not imported (the Newton-Schulz function is passed in).

Units: the noise scales are in sequences, with a token twin (x SEQ). Sums of the token-summed loss are turned into one
sequence's gradient by dividing a group's gradient by its b sequences.
"""
import json
import math
import time
from pathlib import Path

import torch

SEQ = 1024  # tokens per sequence
MBS = 64  # sequences per microbatch, as the training (mbs)
NEG_EIG = -1e-10  # sec. 4.1: smallest / largest eigenvalue of a covariance below this marks the matrix invalid
NS_STEPS = 12  # zeropower_via_newtonschulz5 of #36: p(x) = 2x - 1.5x^3 + 0.5x^5, 12 times
NS_GRID = 20_001  # sec. 5: log-spaced points from s_min to 1
SMALL_S = (1e-3, 2.4e-4)  # sec. 5: counts of normalised singular values below these
DENOMS = ("D0", "Di", "Dii")
T_VARIANTS = ("t1", "t0", "tba2")  # sec. 4.2: t_l = 1 (main), 0, (b_l/a_l)^2
SIGNAL_NOTE = "signal <= 0"


# ----------------------------------------------------------------------------- shapes, kappas, small helpers

def transposed(shape):
    """A matrix with more rows (out) than columns (in) is turned so that m <= n (MuonH and S1 only)."""
    return shape[-2] > shape[-1]


def orient(g):
    return g.mT if transposed(g.shape) else g


def scale_c(shape):
    """c_l = sqrt(max(1, out/in)) of the original (out, in) shape: 2 for mlp.fc (3072 x 768), 1 for the others."""
    return math.sqrt(max(1.0, shape[-2] / shape[-1]))


def kappa_nes(beta, K):
    """kappa^Nes_{beta,K} (draft eq. muon-kappa): sum of the squared normalised Nesterov weights after K updates."""
    num = (1 - beta ** 2) ** 2 + (1 - beta) ** 2 * beta ** 4 * (1 - beta ** (2 * (K - 1))) / (1 - beta ** 2)
    return num / (1 - beta ** (K + 1)) ** 2


def kappa_nes_stationary(beta):
    return (1 - beta ** 2) ** 2 + (1 - beta) * beta ** 4 / (1 + beta)


def kappa_ema(beta, K):
    """kappa_{beta,K} of the plain EMA (the sentence after eq. muon-kappa)."""
    return (1 - beta) / (1 + beta) * (1 - beta ** (2 * K)) / (1 - beta ** K) ** 2


def kappa_ema_stationary(beta):
    return (1 - beta) / (1 + beta)


def seq_tok(name, v):
    return {f"{name}_seq": v, f"{name}_tokens": None if v is None else v * SEQ}


def ratio_or_none(num, den):
    return num / den if den > 0 else None


def finite(v):
    return v is not None and math.isfinite(v)


def _sync(t):
    if t is not None and t.is_cuda:
        torch.cuda.synchronize(t.device)


class Timer:
    """Seconds per category; CUDA work is synchronised so the times are real."""

    def __init__(self):
        self.seconds = {}

    def add(self, key, seconds):
        self.seconds[key] = self.seconds.get(key, 0.0) + seconds


def _timed(timer, key, fn, *args):
    if timer is None:
        return fn(*args)
    t0 = time.perf_counter()
    out = fn(*args)
    _sync(out if isinstance(out, torch.Tensor) else (out[0] if isinstance(out, tuple) else None))
    timer.add(key, time.perf_counter() - t0)
    return out


def eig_check(C, timer=None):
    """(tr C^{1/2}, smallest / largest eigenvalue, invalid) of a symmetric matrix: negative eigenvalues set to 0, the
    matrix marked invalid (no exception) when the ratio is below NEG_EIG or not a number."""
    lam = _timed(timer, "svd", torch.linalg.eigvalsh, C)
    lo, hi = float(lam.min()), float(lam.max())
    ratio = lo / hi if hi > 0 else (0.0 if lo == 0 else -math.inf)
    return float(lam.clamp(min=0).sqrt().sum()), ratio, not ratio >= NEG_EIG


def nuclear(X, timer=None):
    return float(_timed(timer, "svd", torch.linalg.svdvals, X).sum())


def polar(X, timer=None):
    """U V^T of the singular value decomposition."""
    U, _, Vh = _timed(timer, "svd", torch.linalg.svd, X, False)
    return U @ Vh


# ----------------------------------------------------------------------------- the running sums (sec. 3)

class MuonHSums:
    """Shifted float64 sums of the oriented per-sequence group gradients g_j (sec. 3): s = g_0, S_row = sum d d^T,
    S_col = sum d^T d with d = g - s, the sums of the two halves (groups 0..R/2-1 and R/2..R-1) and, for the
    jackknife, the groups themselves (stored as group_dtype on the device of the gradients or on the CPU)."""

    def __init__(self, shapes, R, b, jackknife=True, store_groups="gpu", group_dtype=torch.float32):
        if store_groups not in ("gpu", "cpu"):
            raise ValueError(f"store_groups must be 'gpu' or 'cpu', not {store_groups!r}")
        self.shapes = [tuple(s) for s in shapes]
        self.R, self.b, self.jackknife = R, b, jackknife
        self.store_groups, self.group_dtype = store_groups, group_dtype
        self.count = 0
        L = len(self.shapes)
        self.shift, self.S_row, self.S_col = [None] * L, [None] * L, [None] * L
        self.sum_a, self.sum_b = [None] * L, [None] * L
        self.groups = [[] for _ in range(L)] if jackknife else None

    def add_group(self, grads):
        """grads: the per-sequence float64 gradients of one group, one per matrix, in the original shape."""
        if self.count >= self.R:
            raise ValueError(f"more than R = {self.R} groups")
        half = "sum_a" if self.count < self.R // 2 else "sum_b"
        for l, g in enumerate(grads):
            if tuple(g.shape) != self.shapes[l]:
                raise ValueError(f"matrix {l}: shape {tuple(g.shape)}, expected {self.shapes[l]}")
            g = orient(g.to(torch.float64))
            if self.count == 0:
                self.shift[l] = g.clone()
                m, n = g.shape
                self.S_row[l] = torch.zeros(m, m, dtype=torch.float64, device=g.device)
                self.S_col[l] = torch.zeros(n, n, dtype=torch.float64, device=g.device)
                self.sum_a[l] = torch.zeros_like(g)
                self.sum_b[l] = torch.zeros_like(g)
            d = g - self.shift[l]
            self.S_row[l] += d @ d.mT
            self.S_col[l] += d.mT @ d
            getattr(self, half)[l] += g
            if self.jackknife:
                device = g.device if self.store_groups == "gpu" else torch.device("cpu")
                self.groups[l].append(g.to(device=device, dtype=self.group_dtype, copy=True))
        self.count += 1

    @classmethod
    def from_groups(cls, groups, b, **kw):
        """The sums of a list of groups, each a list of per-sequence gradients (one per matrix)."""
        sums = cls([g.shape for g in groups[0]], len(groups), b, **kw)
        for grads in groups:
            sums.add_group(grads)
        return sums


class KLSums:
    """Shifted float64 sums of the rotated per-sequence group gradients h_j = Q_L^T g_j Q_R in the original
    orientation (sec. 6): s = h_0, sum h and sum (h - s)^2 elementwise. Q is the optimizer's before opt.step()."""

    def __init__(self, states, R, b):
        self.R, self.b, self.count = R, b, 0
        self.Q = [[q.detach().to(torch.float64, copy=True) for q in st["Q"]] for st in states]
        L = len(states)
        self.shift, self.sum_h, self.sq_h = [None] * L, [None] * L, [None] * L

    def add_group(self, grads):
        if self.count >= self.R:
            raise ValueError(f"more than R = {self.R} groups")
        for l, g in enumerate(grads):
            q_left, q_right = self.Q[l]
            h = q_left.mT @ g.to(torch.float64) @ q_right
            if self.count == 0:
                self.shift[l] = h.clone()
                self.sum_h[l] = torch.zeros_like(h)
                self.sq_h[l] = torch.zeros_like(h)
            d = h - self.shift[l]
            self.sum_h[l] += h
            self.sq_h[l] += d * d
        self.count += 1

    @classmethod
    def from_groups(cls, groups, b, states):
        sums = cls(states, len(groups), b)
        for grads in groups:
            sums.add_group(grads)
        return sums


def klsoap_state_copy(state, group):
    """A copy of one KL-SOAP-H matrix's state before opt.step() (Q before its refresh, exp_avg_sq before this step's
    gradient), with its group's eps and beta1; None while the state is empty (the first step only creates it)."""
    if len(state) == 0:
        return None
    return dict(Q=[q.detach().clone() for q in state["Q"]], exp_avg_sq=state["exp_avg_sq"].detach().clone(),
                step=int(state["step"]), eps=float(group["eps"]), beta1=float(group["beta1"]))


def klsoap_state_copies(optimizers, params):
    """klsoap_state_copy of each parameter, in the order of params, looked up in the optimizers."""
    where = {}
    for opt in optimizers:
        for group in opt.param_groups:
            for p in group["params"]:
                where[p] = (opt, group)
    out = []
    for p in params:
        opt, group = where[p]
        out.append(klsoap_state_copy(opt.state[p], group))
    return out


# ----------------------------------------------------------------------------- the collector (sec. 8)

class GroupCollector:
    """Collects the groups of one estimation step. Build it right before the microbatch loop (p.grad still None or
    holding what the step started with) and call after_microbatch(i) right after the i-th microbatch's backward.
    method "muonh" keeps MuonHSums; "klsoap_h" keeps KLSums and needs klsoap_states (klsoap_state_copies, read now,
    before opt.step()). Any exception is caught: the collector stops and the point is recorded as invalid."""

    def __init__(self, params, n_microbatches, k=1, mb_seq=MBS, names=None, method="muonh", klsoap_states=None,
                 jackknife=True, store_groups="gpu", group_dtype=torch.float32):
        if method not in ("muonh", "klsoap_h"):
            raise ValueError(f"method must be 'muonh' or 'klsoap_h', not {method!r}")
        if k < 1 or n_microbatches % k:
            raise ValueError(f"{n_microbatches} microbatches cannot be grouped by k = {k}")
        if n_microbatches // k < 2:
            raise ValueError(f"R = {n_microbatches // k} groups; a covariance needs R >= 2")
        self.params, self.method = list(params), method
        self.names = list(names) if names is not None else [f"m{l}" for l in range(len(self.params))]
        self.shapes = [tuple(p.shape) for p in self.params]
        self.n_mb, self.k, self.mb_seq = n_microbatches, k, mb_seq
        self.R, self.b = n_microbatches // k, mb_seq * k
        self.B = self.R * self.b
        self.count_mb = 0
        self.error = None
        self.empty_state = False
        self.klsoap_states = None
        self.seconds = 0.0
        t0 = time.perf_counter()
        try:
            if method == "muonh":
                self.sums = MuonHSums(self.shapes, self.R, self.b, jackknife=jackknife, store_groups=store_groups,
                                      group_dtype=group_dtype)
            else:
                if klsoap_states is None or len(klsoap_states) != len(self.params):
                    raise ValueError("klsoap_h needs one state copy per matrix")
                self.klsoap_states = list(klsoap_states)
                self.empty_state = any(st is None for st in self.klsoap_states)
                self.sums = None if self.empty_state else KLSums(self.klsoap_states, self.R, self.b)
            self.prev = [None if p.grad is None else p.grad.detach().clone() for p in self.params]
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            self._fail(e)
        self.acc = [None] * len(self.params)
        self.seconds += time.perf_counter() - t0

    def _fail(self, e):
        self.error = f"collector: {type(e).__name__}: {e}"
        self.sums = self.prev = self.acc = None

    def after_microbatch(self, i):
        if self.error is not None:
            return
        t0 = time.perf_counter()
        try:
            if i != self.count_mb or i >= self.n_mb:
                raise ValueError(f"microbatch {i} where {self.count_mb} of {self.n_mb} was expected")
            for l, p in enumerate(self.params):
                if p.grad is None:
                    raise ValueError(f"{self.names[l]}: p.grad is None after a backward")
                cur = p.grad.detach()
                diff = cur.to(torch.float64, copy=True)
                if self.prev[l] is not None:
                    diff -= self.prev[l].to(torch.float64)
                self.acc[l] = diff if self.acc[l] is None else self.acc[l] + diff
                self.prev[l] = cur.clone()
            self.count_mb += 1
            if self.count_mb % self.k == 0:
                if self.sums is not None:
                    self.sums.add_group([a / self.b for a in self.acc])
                self.acc = [None] * len(self.params)
            _sync(self.params[0].grad)
        except Exception as e:  # noqa: BLE001
            self._fail(e)
        self.seconds += time.perf_counter() - t0

    def check_complete(self):
        """None if all the groups are in, else the reason the point is invalid."""
        if self.error is not None:
            return self.error
        if self.count_mb != self.n_mb:
            return f"collector: {self.count_mb} of {self.n_mb} microbatches"
        return None


# ----------------------------------------------------------------------------- MuonH and the S1 control (sec. 4)

def covariances(sums, l):
    """(G, C_row, C_col) of matrix l, oriented, per sequence (sec. 3): G = (1/R) sum g_j,
    C_row = (b/(R-1)) (sum d d^T - R (G - s)(G - s)^T), C_col the same with d^T d."""
    R, b = sums.R, sums.b
    G = (sums.sum_a[l] + sums.sum_b[l]) / R
    dG = G - sums.shift[l]
    C_row = (b / (R - 1)) * (sums.S_row[l] - R * (dG @ dG.mT))
    C_col = (b / (R - 1)) * (sums.S_col[l] - R * (dG.mT @ dG))
    return G, C_row, C_col


def muonh_estimates(sums, weights, beta, K, ns=None, names=None, timer=None):
    """Sec. 4 from the MuonHSums of the 72 matrices. weights: the matrices before this step's update (read only);
    beta: the momentum; K: the gradients in the momentum (step + 1); ns: the per-matrix ns_input_stats (for the
    t_l = (b_l/a_l)^2 variant). Every per-matrix value is returned so that any composite can be recomputed."""
    R, b = sums.R, sums.b
    if sums.count != R:
        raise ValueError(f"{sums.count} of R = {R} groups")
    names = names if names is not None else [f"m{l}" for l in range(len(sums.shapes))]
    mats = []
    for l, shape in enumerate(sums.shapes):
        if tuple(weights[l].shape) != shape:
            raise ValueError(f"{names[l]}: weight shape {tuple(weights[l].shape)}, expected {shape}")
        G, C_row, C_col = covariances(sums, l)
        rho_row, ratio_row, bad_row = eig_check(C_row, timer)
        rho_col, ratio_col, bad_col = eig_check(C_col, timer)
        tr_row, tr_col = float(C_row.diagonal().sum()), float(C_col.diagonal().sum())
        D0 = nuclear(G, timer)
        Di = None
        if R % 2 == 0:
            GA, GB = sums.sum_a[l] / (R // 2), sums.sum_b[l] / (R // 2)
            Di = 0.5 * float((GA * polar(GB, timer)).sum() + (GB * polar(GA, timer)).sum())
        Dii = None
        if sums.jackknife:
            loo = [nuclear((R * G - g.to(device=G.device, dtype=torch.float64)) / (R - 1), timer)
                   for g in sums.groups[l]]
            Dii = R * D0 - (R - 1) * sum(loo) / R
        W = orient(weights[l].detach().to(device=G.device, dtype=torch.float64, copy=True))
        w_frob = float(W.norm())
        if not w_frob > 0:
            raise ValueError(f"{names[l]}: |W|_F = {w_frob}, no radial direction")
        w_hat = W / w_frob
        mats.append(dict(
            name=names[l], shape=list(shape), transposed=transposed(shape), c=scale_c(shape),
            rho_row=rho_row, rho_col=rho_col, nu=min(rho_row, rho_col),
            eig_ratio_row=ratio_row, eig_ratio_col=ratio_col, invalid=bad_row or bad_col,
            tr_row=tr_row, tr_col=tr_col, tr_rel_diff=abs(tr_row - tr_col) / max(abs(tr_row), 1e-300),
            D0=D0, Di=Di, Dii=Dii, ip=float((w_hat * G).sum()), wn=nuclear(w_hat, timer),
            frob_sq=float((G * G).sum())))
    return muonh_composite(mats, R, b, beta, K, ns)


def muonh_composite(mats, R, b, beta, K, ns=None):
    """Sec. 4.2-4.4 from the per-matrix values (also usable on a recorded point)."""
    B = R * b
    kappa_w = kappa_nes(beta, K)
    invalid = [m["name"] for m in mats if m["invalid"]]
    N = sum(m["c"] * m["nu"] for m in mats)
    N_s1 = sum(m["rho_row"] for m in mats)
    t_ba2, t_ba2_note = None, None
    if ns is None:
        t_ba2_note = "no Newton-Schulz record"
    elif any(x["a"] is None or x["b"] is None for x in ns):
        t_ba2_note = "a or b null for " + ", ".join(m["name"] for m, x in zip(mats, ns) if x["a"] is None)
    else:
        t_ba2 = [(x["b"] / x["a"]) ** 2 for x in ns]
    muonh, s1 = {}, {}
    for key in DENOMS:
        missing = [m["name"] for m in mats if m[key] is None]
        if missing:
            why = "R odd" if key == "Di" else ("jackknife off" if key == "Dii" else "missing")
            note = f"{key} null ({why})"
            muonh[key] = {t: dict(DT=None, note=note, **seq_tok("b_core", None), **seq_tok("b_muonh", None))
                          for t in T_VARIANTS}
            s1[key] = dict(D=None, note=note, **seq_tok("b_s1", None))
            continue
        muonh[key] = {}
        for t in T_VARIANTS:
            if t == "tba2" and t_ba2 is None:
                muonh[key][t] = dict(DT=None, note=t_ba2_note, **seq_tok("b_core", None),
                                     **seq_tok("b_muonh", None))
                continue
            ts = [1.0] * len(mats) if t == "t1" else ([0.0] * len(mats) if t == "t0" else t_ba2)
            DT = sum(m["c"] * (m[key] - tl * abs(m["ip"]) * m["wn"]) for m, tl in zip(mats, ts))
            core = N ** 2 / DT ** 2 if DT > 0 else None
            muonh[key][t] = dict(DT=DT, note=None if DT > 0 else f"{SIGNAL_NOTE}: D^T = {DT}",
                                 **seq_tok("b_core", core), **seq_tok("b_muonh", None if core is None
                                                                       else kappa_w * core))
        D = sum(m[key] for m in mats)
        s1[key] = dict(D=D, note=None if D > 0 else f"{SIGNAL_NOTE}: D_S1 = {D}",
                       **seq_tok("b_s1", N_s1 ** 2 / D ** 2 if D > 0 else None))
    tr = sum(m["tr_row"] for m in mats)
    f2 = sum(m["frob_sq"] for m in mats)
    corr_den = f2 - tr / B
    simple = dict(tr_sigma=tr, grad_sq=f2, **seq_tok("b_simple", ratio_or_none(tr, f2)),
                  **seq_tok("b_simple_corr", ratio_or_none(tr, corr_den)),
                  corr_note=None if corr_den > 0 else f"|G|^2 - tr Sigma / B = {corr_den} <= 0")
    return dict(R=R, b=b, B_seq=B, B_tokens=B * SEQ, beta=beta, K=K, kappa_w=kappa_w,
                kappa_stationary=kappa_nes_stationary(beta), N=N, N_s1=N_s1, t_ba2_note=t_ba2_note,
                muonh=muonh, s1=s1, simple=simple, matrices=mats,
                invalid=bool(invalid), invalid_reason=("eigenvalue ratio below %g: %s" % (NEG_EIG, ", ".join(invalid))
                                                       if invalid else None))


# ----------------------------------------------------------------------------- Newton-Schulz input (sec. 5)

def nesterov_input(grad, momentum, mu):
    """(1 - mu) g + mu (mu m + (1 - mu) g): the two lerp_ of muon_update applied to copies."""
    m = momentum.detach().clone().lerp_(grad.detach(), 1 - mu)
    return grad.detach().clone().lerp_(m, mu)


def ns_poly(x, steps=NS_STEPS):
    """f = p composed `steps` times, p(x) = 2x - 1.5x^3 + 0.5x^5 (the coefficients of zeropower_via_newtonschulz5)."""
    for _ in range(steps):
        x = 2 * x - 1.5 * x ** 3 + 0.5 * x ** 5
    return x


def ns_gain(s_min):
    """(a, b, note): min and max of f over [s_min, 1] in float64 on NS_GRID log-spaced points and the two ends;
    a = b = None when s_min is not positive and finite (revision 2)."""
    if not math.isfinite(s_min):
        return None, None, "s_min not finite"
    if s_min <= 0:
        return None, None, "s_min<=0"
    grid = torch.logspace(math.log10(s_min), 0.0, NS_GRID, dtype=torch.float64)
    grid = torch.cat([grid, torch.tensor([s_min, 1.0], dtype=torch.float64)])
    f = ns_poly(grid)
    return float(f.min()), float(f.max()), None


def ns_input_stats(C, ns_fn):
    """Sec. 5 for one matrix: the normalised singular values s = sigma / |C|_F of the Newton-Schulz input (float32
    SVD, values only), a(s_min), b(s_min), and l = |NS(C)|_F of the training's own function on a copy (its dtype
    kept; the norm is taken in float32)."""
    Cf = C.detach().to(torch.float32, copy=True)
    s = (torch.linalg.svdvals(Cf) / Cf.norm()).to(torch.float64)
    s_min = float(s.min())
    q = torch.quantile(s, torch.tensor([0.001, 0.01], dtype=torch.float64, device=s.device))
    a, b, note = ns_gain(s_min)
    with torch.no_grad():
        out = ns_fn(C.detach().clone())
    ell = float(out.float().norm())
    r = min(C.shape[-2], C.shape[-1])
    ba = None if a is None or a <= 0 else b / a
    return dict(s_min=s_min, s_q001=float(q[0]), s_q01=float(q[1]),
                n_below_1e3=int((s < SMALL_S[0]).sum()), n_below_2_4e4=int((s < SMALL_S[1]).sum()),
                n_nonpositive=int((s <= 0).sum()), a=a, b=b, note=note, ell=ell, ell_over_sqrt_r=ell / math.sqrt(r),
                # (b/a)^2 is the t_l variant; (b/a)^2 rho_l^2 uses rho_l = b/a (full rank), as sec. 4.2
                ba_sq=None if ba is None else ba ** 2, ba_sq_rho_sq=None if ba is None else ba ** 4)


def ns_stats_all(sources, mu, ns_fn, timer=None):
    """ns_input_stats of each matrix from (grad, momentum) pairs read before opt.step() (one input at a time)."""
    out = []
    for grad, momentum in sources:
        t0 = time.perf_counter()
        out.append(ns_input_stats(nesterov_input(grad, momentum, mu), ns_fn))
        _sync(grad)
        if timer is not None:
            timer.add("ns", time.perf_counter() - t0)
    return out


# ----------------------------------------------------------------------------- KL-SOAP-H (sec. 6)

def klsoap_estimates(sums, states, names=None, timer=None):
    """Sec. 6 from the KLSums of the 72 matrices and their state copies (klsoap_state_copy, before opt.step())."""
    R, b = sums.R, sums.b
    if sums.count != R:
        raise ValueError(f"{sums.count} of R = {R} groups")
    names = names if names is not None else [f"m{l}" for l in range(len(states))]
    mats = []
    for l, st in enumerate(states):
        hbar = sums.sum_h[l] / R
        dh = hbar - sums.shift[l]
        var = (b / (R - 1)) * (sums.sq_h[l] - R * dh * dh)
        d = st["exp_avg_sq"].to(device=hbar.device, dtype=torch.float64).sqrt() + st["eps"]
        h2 = hbar * hbar
        mats.append(dict(name=names[l], shape=list(hbar.shape), transposed=False, step=st["step"], eps=st["eps"],
                         beta1=st["beta1"],
                         num=float((var / d).sum()), sig=float((h2 / d).sum()),
                         num_I=float((var / d ** 2).sum()), sig_I=float((h2 / d ** 2).sum()),
                         num_E=float(var.sum()), sig_E=float(h2.sum())))
    return klsoap_composite(mats, R, b)


def klsoap_composite(mats, R, b):
    """Sec. 6.2: sums over the matrices; B_{P,H} = sum num / (sum sig - sum num / B), K1 = kappa_1 B_{P,P}."""
    B = R * b
    beta1, K = mats[0]["beta1"], mats[0]["step"] + 1
    mixed = any(m["beta1"] != beta1 or m["step"] + 1 != K for m in mats)
    kappa_1 = kappa_ema(beta1, K)
    variants = {}
    for v, (kn, ks) in dict(P=("num", "sig"), I=("num_I", "sig_I"), E=("num_E", "sig_E")).items():
        num, sig = sum(m[kn] for m in mats), sum(m[ks] for m in mats)
        den = sig - num / B
        bph = ratio_or_none(num, den)
        variants[v] = dict(num=num, sig=sig, m=den, note=None if den > 0 else f"{SIGNAL_NOTE}: sig - num/B = {den}",
                           **seq_tok("b_ph", bph), **seq_tok("k1", None if bph is None else kappa_1 * bph))
    return dict(R=R, b=b, B_seq=B, B_tokens=B * SEQ, beta1=beta1, K=K, kappa_1=kappa_1,
                kappa_1_stationary=kappa_ema_stationary(beta1), variants=variants, matrices=mats,
                invalid=mixed, invalid_reason="beta1 or step differs across matrices" if mixed else None)


# ----------------------------------------------------------------------------- Algorithm 1 (sec. 7)

MUONH_KEYS = tuple(f"muonh_{d}" for d in DENOMS) + tuple(f"s1_{d}" for d in DENOMS)
KLSOAP_KEYS = ("klsoap_K1", "klsoap_PP")


def alg1_terms(method, est):
    """{estimator: (n, m, null note)} of one point (sec. 7): m is None where the estimator has no signal term."""
    out = {}
    if method == "muonh":
        n_muonh = est["kappa_w"] * est["N"] ** 2
        for d in DENOMS:
            e = est["muonh"][d]["t1"]
            out[f"muonh_{d}"] = (n_muonh, e["DT"] ** 2 if finite(e["DT"]) and e["DT"] > 0 else None, e["note"])
            e = est["s1"][d]
            out[f"s1_{d}"] = (est["N_s1"] ** 2, e["D"] ** 2 if finite(e["D"]) and e["D"] > 0 else None, e["note"])
    else:
        v = est["variants"]["P"]
        out["klsoap_K1"] = (est["kappa_1"] * v["num"], v["m"], v["note"])
        out["klsoap_PP"] = (v["num"], v["m"], v["note"])
    return out


def next_batch_size(N, M, theta, B_current):
    """The batch update of Algorithm 1, ceil(N / (theta^2 M)), only ever increasing (not called in this spec)."""
    return max(B_current, math.ceil(N / (theta ** 2 * M)))


class Alg1Tracker:
    """The EMAs of Algorithm 1 per estimator. A point updates N and M only if it is valid, its LR multiplier is at
    least lr_floor, n is finite and m is positive and finite (sec. 7, revision 1); otherwise N, M and the batch
    candidate N/M stay as they were and the reasons are written, each kind separately. The first valid point sets
    N = n and M = m."""

    def __init__(self, keys, beta_n=0.9, beta_m=0.9, lr_floor=0.1):
        self.keys, self.beta_n, self.beta_m, self.lr_floor = tuple(keys), beta_n, beta_m, lr_floor
        self.N = {k: None for k in self.keys}
        self.M = {k: None for k in self.keys}

    def update(self, terms, lr_mult, invalid=None):
        """terms: alg1_terms(...) or None (no estimate at all); invalid: the reason the point is invalid, or None."""
        out = {}
        for key in self.keys:
            n, m, note = terms[key] if terms is not None and key in terms else (None, None, None)
            reasons = []
            if invalid is not None:
                reasons.append(f"invalid: {invalid}")
            if not lr_mult >= self.lr_floor:
                reasons.append(f"lr below floor: {lr_mult} < {self.lr_floor}")
            if invalid is None:
                if m is None and note is not None and not note.startswith(SIGNAL_NOTE):
                    # no value at all (Di with R odd, Dii without the jackknife, an empty KL-SOAP-H state)
                    reasons.append(f"null: {note}")
                else:
                    if not finite(n):
                        reasons.append("n not finite")
                    if not (finite(m) and m > 0):
                        reasons.append(f"m <= 0 or not finite: {m}" + (f" ({note})" if note else ""))
            if not reasons:
                if self.N[key] is None:
                    self.N[key], self.M[key] = n, m
                else:
                    self.N[key] = self.beta_n * self.N[key] + (1 - self.beta_n) * n
                    self.M[key] = self.beta_m * self.M[key] + (1 - self.beta_m) * m
            Nk, Mk = self.N[key], self.M[key]
            cand = Nk / Mk if Nk is not None else None
            out[key] = dict(status="no_estimate" if reasons else "ok", reasons=reasons, n=n, m=m, N=Nk, M=Mk,
                            **seq_tok("b_cand", cand))
        return out


# ----------------------------------------------------------------------------- one point, recorded (sec. 8)

class CbsRecorder:
    """<out_dir>/cbs.jsonl, one line per estimation point (kind "cbs"); separate from metrics.jsonl. The file is
    created exclusively, so an existing record is never overwritten."""

    def __init__(self, out_dir):
        self.path = Path(out_dir) / "cbs.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, "x")

    def write(self, row):
        self.file.write(json.dumps(row) + "\n")
        self.file.flush()

    def close(self):
        self.file.close()

    def record_point(self, collector, tracker, *, step, tokens, lr_mult, weights=None, beta=None, K=None,
                     ns_sources=None, ns_fn=None):
        """Estimate, update the tracker and write one line; never raises. muonh: weights (the 72 matrices before
        this step's update), beta (momentum), K (step + 1), and optionally ns_sources ((grad, momentum) pairs before
        opt.step()) with ns_fn (the training's Newton-Schulz function). klsoap_h: the state copies the collector
        was given. Returns the row."""
        t_start = time.perf_counter()
        timer = Timer()
        method = collector.method
        row = dict(kind="cbs", method=method, step=step, tokens=tokens, B_seq=collector.B,
                   B_tokens=collector.B * SEQ, R=collector.R, b=collector.b, lr_mult=lr_mult)
        est, ns, invalid, terms = None, None, None, None
        try:
            invalid = collector.check_complete()
            if invalid is None and method == "muonh":
                t0 = time.perf_counter()
                if ns_sources is not None:
                    ns = ns_stats_all(ns_sources, beta, ns_fn, timer)
                est = muonh_estimates(collector.sums, weights, beta, K, ns=ns, names=collector.names, timer=timer)
                timer.add("estimate", time.perf_counter() - t0 - timer.seconds.get("ns", 0.0))
            elif invalid is None and not collector.empty_state:
                t0 = time.perf_counter()
                est = klsoap_estimates(collector.sums, collector.klsoap_states, names=collector.names, timer=timer)
                timer.add("estimate", time.perf_counter() - t0)
            if est is not None:
                invalid = est["invalid_reason"]
                terms = alg1_terms(method, est)
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            invalid = f"estimate: {type(e).__name__}: {e}"
        empty = invalid is None and est is None  # klsoap_h before its state exists
        if empty:
            row.update(K=None, status="no_estimate", reason="optimizer state empty (first step)")
            alg1 = tracker.update({k: (None, None, "optimizer state empty") for k in tracker.keys}, lr_mult)
        else:
            alg1 = tracker.update(terms, lr_mult, invalid=invalid)
            status = "invalid" if invalid else ("no_estimate" if all(a["status"] == "no_estimate"
                                                                     for a in alg1.values()) else "ok")
            row.update(K=est["K"] if est else K, status=status, reason=invalid)
        if est is not None:
            row["kappa"] = ({k: est[k] for k in ("kappa_w", "kappa_stationary")} if method == "muonh"
                            else {k: est[k] for k in ("kappa_1", "kappa_1_stationary")})
            row["estimates"] = {k: v for k, v in est.items() if k != "matrices"}
            row["matrices"] = est["matrices"]
        if ns is not None:
            row["ns"] = [dict(name=n, **x) for n, x in zip(collector.names, ns)]
        row["alg1"] = alg1
        sec = timer.seconds
        row["seconds"] = dict(collect=collector.seconds, estimate=sec.get("estimate", 0.0), svd=sec.get("svd", 0.0),
                              ns=sec.get("ns", 0.0), total=collector.seconds + time.perf_counter() - t_start)
        try:
            self.write(row)
        except Exception as e:  # noqa: BLE001
            row["write_error"] = f"{type(e).__name__}: {e}"
        return row
