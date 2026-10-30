"""exp03 stream K: stream K decision 8's composite of the 72 matrices, its descriptions, and the per-block sums for the
jackknife of the probe from a save (spec 12-1 sec. 5).

c_l = p_norm_l / max(u_norm_l, 1e-10), with p_norm_l and u_norm_l the values that the copy's scale_invariant_update_
computed in the first opt.step() that uses the point's state (#19 lines 164-168: the step multiplies the direction U_l
by lr p_norm / clamp(u_norm, 1e-10), so c_l is the real step's factor). The main weight is c_l^2; R_l / |U_l|_F^2
(R_l = p_norm_l) and no weight (all 1, 13-1's klsoap_composite) are described beside it. weighted_composite() takes
13-1's per-matrix values (klsoap_estimates' "matrices") and returns the shape of 13-1's klsoap_composite, so 13-1's
alg1_terms("klsoap_h", ...) gives its Algorithm 1 terms. Only the 72 matrices of KLSOAPH enter; the auxiliary AdamW's
parameters do not (decision 8, revision 4).

radial_terms() and describe_weights() are descriptions (decision 8 (A) and (C), revision 6), never used in a judgement.
KLBlockSums keeps 13-1's KLSums per block of groups with one shift for all, so that the whole and the
leave-one-block-out sums are exact sums of the blocks (revision R6).

Imports: torch, the standard library and track3_cbs_estimators only.
"""
import math
import statistics

import torch

import track3_cbs_estimators as E

C_EPS = 1e-10  # #19's scale_invariant_update_: torch.clamp(u_norm, min=eps), eps = 1e-10
N_MATRICES = 72
KINDS = ("attn.q", "attn.k", "attn.v", "attn.proj", "mlp.fc", "mlp.proj")
VARIANTS = dict(P=("num", "sig"), I=("num_I", "sig_I"), E=("num_E", "sig_E"))  # H = P, H = I, H = P^2


# ----------------------------------------------------------------------------- c_l and the weights (sec. 5.1)

def c_values(p_norms, u_norms):
    """c_l = p_norm_l / max(u_norm_l, 1e-10) of each matrix (floats)."""
    return [p / max(u, C_EPS) for p, u in zip(p_norms, u_norms)]


def weights_c2(c):
    """The main weights, c_l^2."""
    return [x * x for x in c]


def weights_r_over_u2(p_norms, u_norms):
    """The described weights R_l / |U_l|_F^2, R_l = p_norm_l (|U_l|_F clamped as in c_l)."""
    return [p / max(u, C_EPS) ** 2 for p, u in zip(p_norms, u_norms)]


# ----------------------------------------------------------------------------- the composite (sec. 5.2)

def weighted_composite(mats, weights, R, b, n_matrices=N_MATRICES):
    """Per variant P, I and E: num = sum w_l num_l, sig = sum w_l sig_l, m = sig - num / B (B = R b sequences),
    B_{P,H} = num / m (None, noted "signal <= 0", when m <= 0) and K1 = kappa_1 B_{P,H} with kappa_1 at the finite K
    (kappa_ema(beta1, K), K = step + 1) and stationary. The dict has the keys of 13-1's klsoap_composite, so
    E.alg1_terms("klsoap_h", ...) reads it (klsoap_K1: n = kappa_1 sum w_l num_l; klsoap_PP: n = sum w_l num_l; m of
    P). Invalid, with the reason, unless there are n_matrices matrices with one weight each, all finite, and the same
    beta1 and step."""
    reasons = []
    if len(mats) != n_matrices:
        reasons.append(f"{len(mats)} matrices, {n_matrices} expected")
    if len(weights) != len(mats):
        reasons.append(f"{len(weights)} weights for {len(mats)} matrices")
    if not all(math.isfinite(w) for w in weights):
        reasons.append("a weight is not finite")
    if not mats or reasons:
        return dict(R=R, b=b, B_seq=R * b, B_tokens=R * b * E.SEQ, weights=list(weights), invalid=True,
                    invalid_reason="; ".join(reasons or ["no matrices"]))
    B = R * b
    beta1, K = mats[0]["beta1"], mats[0]["step"] + 1
    if any(m["beta1"] != beta1 or m["step"] + 1 != K for m in mats):
        reasons.append("beta1 or step differs across matrices")  # 13-1's klsoap_composite
    kappa_1, kappa_st = E.kappa_ema(beta1, K), E.kappa_ema_stationary(beta1)
    variants = {}
    for v, (kn, ks) in VARIANTS.items():
        num = sum(w * m[kn] for w, m in zip(weights, mats))
        sig = sum(w * m[ks] for w, m in zip(weights, mats))
        den = sig - num / B
        bph = E.ratio_or_none(num, den)
        variants[v] = dict(num=num, sig=sig, m=den, note=None if den > 0 else f"{E.SIGNAL_NOTE}: sig - num/B = {den}",
                           **E.seq_tok("b_ph", bph), **E.seq_tok("k1", None if bph is None else kappa_1 * bph),
                           **E.seq_tok("k1_stationary", None if bph is None else kappa_st * bph))
    return dict(R=R, b=b, B_seq=B, B_tokens=B * E.SEQ, beta1=beta1, K=K, kappa_1=kappa_1,
                kappa_1_stationary=kappa_st, variants=variants, weights=list(weights), invalid=bool(reasons),
                invalid_reason="; ".join(reasons) if reasons else None)


# ----------------------------------------------------------------------------- descriptions (sec. 5.3)

def matrix_kind(name):
    """attn.q, attn.k, attn.v, attn.proj, mlp.fc or mlp.proj of a name blocks.<i>.<kind>.weight; None otherwise."""
    parts = name.split(".")
    if len(parts) == 5 and parts[0] == "blocks" and parts[-1] == "weight" and ".".join(parts[2:4]) in KINDS:
        return ".".join(parts[2:4])
    return None


def describe_weights(names, c):
    """The spread of c_l over the matrices: max / min, and the median per kind of matrix (description only)."""
    lo, hi = min(c), max(c)
    by = {}
    for name, x in zip(names, c):
        by.setdefault(matrix_kind(name), []).append(x)
    return dict(n=len(c), c_min=lo, c_max=hi, c_max_over_min=hi / lo if lo > 0 else None,
                c_median_by_kind={str(k): statistics.median(v) for k, v in by.items()})


def radial_terms(sums, states, weights_W):
    """Per matrix, in the rotated basis of the KLSums (its float64 copy of Q): W_hat = W / |W|_F (float64),
    W_rot = Q_L^T W_hat Q_R, h_bar = sum_h / R and d = sqrt(exp_avg_sq) + eps (as klsoap_estimates), and
    ip_g = <W_rot, h_bar> (= <W_hat, g_bar> with g_bar = Q_L h_bar Q_R^T), ip_pg = <W_rot, h_bar / d>
    (= <W_hat, P^-1 g_bar>), sig = sum h_bar^2 / d (klsoap_estimates' sig) and ip_g ip_pg / sig. weights_W: the
    matrices at the point, before this step's update (read only)."""
    R = sums.R
    if sums.count != R:
        raise ValueError(f"{sums.count} of R = {R} groups")
    out = []
    for l, (st, W) in enumerate(zip(states, weights_W)):
        q_left, q_right = sums.Q[l]
        hbar = sums.sum_h[l] / R
        d = st["exp_avg_sq"].to(device=hbar.device, dtype=torch.float64).sqrt() + st["eps"]
        w = W.detach().to(device=hbar.device, dtype=torch.float64, copy=True)
        w_frob = float(w.norm())
        if not w_frob > 0:
            raise ValueError(f"matrix {l}: |W|_F = {w_frob}, no radial direction")
        w_rot = q_left.mT @ (w / w_frob) @ q_right
        h2 = hbar * hbar
        sig = float((h2 / d).sum())
        ip_g, ip_pg = float((w_rot * hbar).sum()), float((w_rot * (hbar / d)).sum())
        out.append(dict(ip_g=ip_g, ip_pg=ip_pg, sig=sig, ratio=ip_g * ip_pg / sig if sig != 0 else None))
    return out


# ----------------------------------------------------------------------------- per-block sums (sec. 5.4)

class KLSumsView:
    """The attributes of 13-1's KLSums that klsoap_estimates and radial_terms read, all groups in."""

    def __init__(self, R, b, Q, shift, sum_h, sq_h):
        self.R, self.b, self.count = R, b, R
        self.Q, self.shift, self.sum_h, self.sq_h = Q, shift, sum_h, sq_h


class KLBlockSums:
    """13-1's KLSums cut into n_blocks blocks of R / n_blocks consecutive groups (group j in block j // (R / n_blocks)).
    One float64 copy of Q and one shift (the first group's h_0) for all; per block sum h and sum (h - h_0)^2 only.
    Since the shift is shared, the sums over the blocks are the whole's sums exactly, and the whole minus a block is
    the leave-one-block-out sums. add_group, R, b and count as KLSums, so track3_cbs_probe.feed fills it."""

    def __init__(self, states, R, b, n_blocks):
        if n_blocks < 1 or R < 1 or R % n_blocks:
            raise ValueError(f"R = {R} groups do not make {n_blocks} equal blocks")
        self.R, self.b, self.n_blocks, self.per, self.count = R, b, n_blocks, R // n_blocks, 0
        self.Q = [[q.detach().to(torch.float64, copy=True) for q in st["Q"]] for st in states]
        L = len(states)
        self.shift = [None] * L
        self.sum_h = [[None] * L for _ in range(n_blocks)]
        self.sq_h = [[None] * L for _ in range(n_blocks)]
        self._whole = None

    def add_group(self, grads):
        if self.count >= self.R:
            raise ValueError(f"more than R = {self.R} groups")
        k = self.count // self.per
        for l, g in enumerate(grads):
            q_left, q_right = self.Q[l]
            h = q_left.mT @ g.to(torch.float64) @ q_right
            if self.count == 0:
                self.shift[l] = h.clone()
            if self.sum_h[k][l] is None:
                self.sum_h[k][l] = torch.zeros_like(h)
                self.sq_h[k][l] = torch.zeros_like(h)
            d = h - self.shift[l]
            self.sum_h[k][l] += h
            self.sq_h[k][l] += d * d
        self.count += 1

    def _check(self):
        if self.count != self.R:
            raise ValueError(f"{self.count} of R = {self.R} groups")

    def merged(self):
        """The whole: sum_h and sq_h summed over the blocks, the shared shift, count R."""
        self._check()
        if self._whole is None:
            L = len(self.Q)
            self._whole = ([sum(self.sum_h[k][l] for k in range(self.n_blocks)) for l in range(L)],
                           [sum(self.sq_h[k][l] for k in range(self.n_blocks)) for l in range(L)])
        sum_h, sq_h = self._whole
        return KLSumsView(self.R, self.b, self.Q, self.shift, sum_h, sq_h)

    def leave_out(self, k):
        """The groups of every block but k: R - R / n_blocks groups, the whole's sums minus block k's, the same
        shift."""
        if not 0 <= k < self.n_blocks:
            raise ValueError(f"block {k} of {self.n_blocks}")
        whole = self.merged()
        return KLSumsView(self.R - self.per, self.b, self.Q, self.shift,
                          [s - x for s, x in zip(whole.sum_h, self.sum_h[k])],
                          [s - x for s, x in zip(whole.sq_h, self.sq_h[k])])
