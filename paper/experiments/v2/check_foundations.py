"""Numerical checks for paper_parts/v2/foundations.tex (T-FOUND).

(a) Lemma B(ii): nuclear-norm noise bound  E||E_B||_S1 <= tr((C_row/B)^{1/2}), and the column version.
(b) Theorem (exact Gaussian sign-descent crossover) vs Monte Carlo, vs the (1-sqrt(GNS/B))_+^2 lower bound,
    with and without an EMA momentum filter (kappa scaling).
(c) Basis proposition: sum_i sqrt((Q^T Sigma Q)_ii) >= tr(Sigma^{1/2}) with equality at the eigenbasis;
    Kronecker comparison with the nuclear bound and the zI counterexample.
(d) Exact Euclidean law  Delta*(B) = Delta*(inf) (1 + GNS_H/B)^{-1}.
Writes results/check_foundations.json.  Every assertion is a hard check; the script exits nonzero on failure.
"""
from __future__ import annotations
import json, os, sys, math
import numpy as np
from scipy.special import erf, erfinv

rng = np.random.default_rng(20261001)
# This machine's BLAS emits spurious overflow/invalid warnings for small matmuls; all results are checked finite below.
np.seterr(all="ignore")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "check_foundations.json")
res: dict = {}

def tr_sqrt(C):
    w = np.linalg.eigvalsh((C + C.T) / 2)
    return float(np.sqrt(np.clip(w, 0, None)).sum())

# ---------------------------------------------------------------- (a) nuclear-norm noise bound
res["a_nuclear_bound"] = []
N = 4000
for (m, n) in [(4, 6), (8, 3), (16, 16), (12, 40)]:
    L = rng.standard_normal((m, m)) @ np.diag(np.exp(rng.standard_normal(m)))   # non-isotropic rows
    Rm = rng.standard_normal((n, n)) @ np.diag(np.exp(0.5 * rng.standard_normal(n)))  # non-isotropic columns
    C_row = float(np.trace(Rm @ Rm.T)) * (L @ L.T)      # per-sample row covariance of E = L Z R
    C_col = float(np.trace(L @ L.T)) * (Rm.T @ Rm)
    for B in [1, 4, 16, 64]:
        Z = rng.standard_normal((N, m, n)) / math.sqrt(B)
        E = np.einsum("ij,njk,kl->nil", L, Z, Rm)
        s = np.linalg.svd(E, compute_uv=False).sum(axis=1)
        mc, se = float(s.mean()), float(s.std(ddof=1) / math.sqrt(N))
        b_row, b_col = tr_sqrt(C_row / B), tr_sqrt(C_col / B)
        bound = min(b_row, b_col)
        assert np.isfinite(mc) and np.isfinite(bound) and mc <= bound + 3 * se, (m, n, B, mc, bound)
        # the plain Frobenius (Euclidean) comparison for context: E||E||_F <= sqrt(tr C_row / B)
        res["a_nuclear_bound"].append(dict(shape=[m, n], B=B, mc_E_nuc=mc, se=se, bound_row=b_row, bound_col=b_col,
                                           bound=bound, tightness=mc / bound))
print("(a) nuclear bound: all MC means <= bound (+3SE); tightness range",
      min(r["tightness"] for r in res["a_nuclear_bound"]), max(r["tightness"] for r in res["a_nuclear_bound"]))

# ---------------------------------------------------------------- (b) exact sign-descent crossover
d = 50
sig = np.exp(0.3 * rng.standard_normal(d))
snr = np.where(np.arange(d) < 25, 1.0, 0.05)          # 25 signal-dominated, 25 noise-dominated coordinates
g = rng.choice([-1.0, 1.0], d) * snr * sig
h = np.exp(0.5 * rng.standard_normal(d))              # diagonal curvature
a_inf = np.abs(g).sum()
Dinf = a_inf ** 2 / (2 * h.sum())
gns_l1 = (sig.sum() / a_inf) ** 2
gns_gauss = (2 / math.pi) * gns_l1

def alpha_exact(B, kappa=1.0):
    return float((np.abs(g) * erf(np.sqrt(B / 2.0) * np.abs(g) / (np.sqrt(kappa) * sig))).sum())

Bs = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096]
beta, K = 0.9, 10
w = (1 - beta) * beta ** np.arange(K); w = w / w.sum()      # normalised finite EMA weights, newest first
kappa_w = float((w ** 2).sum())
NMC = 20000
res["b_sign_crossover"] = dict(d=d, gns_l1=gns_l1, gns_gauss=gns_gauss, kappa_w=kappa_w, beta=beta, K=K,
                               crossing_constant=float(2 * erfinv(0.9) ** 2), D_inf=Dinf, rows=[])
for B in Bs:
    # plain sign descent
    ghat = g + sig / math.sqrt(B) * rng.standard_normal((NMC, d))
    u = np.sign(ghat)
    align_mc = float((u @ g).mean()); align_se = float((u @ g).std(ddof=1) / math.sqrt(NMC))
    energy_mc = float(((u ** 2) * h).sum(axis=1).mean())
    D_mc = max(align_mc, 0) ** 2 / (2 * energy_mc)
    a_ex = alpha_exact(B)
    R_ex = (a_ex / a_inf) ** 2
    R_mc = D_mc / Dinf
    lb_l1 = max(0.0, 1 - math.sqrt(gns_l1 / B)) ** 2
    lb_gauss = max(0.0, 1 - math.sqrt(gns_gauss / B)) ** 2
    assert np.isfinite(align_mc) and abs(align_mc - a_ex) <= 4 * align_se + 1e-6 * a_inf, (B, align_mc, a_ex, align_se)
    assert abs(energy_mc - h.sum()) < 1e-9
    assert R_ex >= lb_gauss - 1e-12 and lb_gauss >= lb_l1 - 1e-12
    assert a_ex >= a_inf - math.sqrt(2 / math.pi) * sig.sum() / math.sqrt(B) - 1e-12
    # momentum (EMA of K iid Gaussian batches): exact = sigma^2 -> kappa_w sigma^2
    G = g + sig / math.sqrt(B) * rng.standard_normal((NMC, K, d))
    M = np.einsum("k,nkd->nd", w, G)
    um = np.sign(M)
    align_m_mc = float((um @ g).mean()); align_m_se = float((um @ g).std(ddof=1) / math.sqrt(NMC))
    a_m_ex = alpha_exact(B, kappa_w)
    assert np.isfinite(align_m_mc) and abs(align_m_mc - a_m_ex) <= 4 * align_m_se + 1e-6 * a_inf, (B, align_m_mc, a_m_ex)
    res["b_sign_crossover"]["rows"].append(dict(B=B, R_exact=R_ex, R_mc=R_mc, align_se=align_se, lb_l1=lb_l1,
                                                lb_gauss=lb_gauss, R_exact_momentum=(a_m_ex / a_inf) ** 2,
                                                align_momentum_mc=align_m_mc, align_momentum_exact=a_m_ex))
    print(f"(b) B={B:5d}  R_exact={R_ex:.4f}  R_mc={R_mc:.4f}  lb_l1={lb_l1:.4f}  lb_gauss={lb_gauss:.4f}  "
          f"R_exact(momentum)={(a_m_ex / a_inf) ** 2:.4f}")
# exact local 90% crossing vs bound-based CBS(0.9)
def first_cross(kappa=1.0, target=0.9):
    B = 1
    while (alpha_exact(B, kappa) / a_inf) ** 2 < target:
        B += 1
        if B > 10 ** 7: return None
    return B
res["b_sign_crossover"]["B90_local_exact"] = first_cross()
res["b_sign_crossover"]["B90_local_exact_momentum"] = first_cross(kappa_w)
res["b_sign_crossover"]["B90_bound_l1"] = gns_l1 / (1 - math.sqrt(0.9)) ** 2
res["b_sign_crossover"]["B90_bound_gauss"] = gns_gauss / (1 - math.sqrt(0.9)) ** 2
res["b_sign_crossover"]["B90_bound_gauss_momentum"] = kappa_w * gns_gauss / (1 - math.sqrt(0.9)) ** 2
print("(b) B90: local exact", res["b_sign_crossover"]["B90_local_exact"], "| momentum",
      res["b_sign_crossover"]["B90_local_exact_momentum"], "| bound l1", round(res["b_sign_crossover"]["B90_bound_l1"], 1),
      "| bound gauss", round(res["b_sign_crossover"]["B90_bound_gauss"], 1), "| kappa_w", round(kappa_w, 4))

# ---------------------------------------------------------------- (c) basis proposition
d = 8
A = rng.standard_normal((d, d)); Sigma = A @ A.T
lam, V = np.linalg.eigh(Sigma)
tr_half = float(np.sqrt(lam).sum())
vals = []
for _ in range(200):
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    vals.append(float(np.sqrt(np.diag(Q.T @ Sigma @ Q)).sum()))
at_eig = float(np.sqrt(np.diag(V.T @ Sigma @ V)).sum())
assert min(vals) >= tr_half - 1e-10 and abs(at_eig - tr_half) < 1e-10
# signal-term bounds
gg = rng.standard_normal(d)
sig_terms = [float(np.abs(np.linalg.qr(rng.standard_normal((d, d)))[0].T @ gg).sum()) for _ in range(200)]
assert min(sig_terms) >= np.linalg.norm(gg) - 1e-10 and max(sig_terms) <= math.sqrt(d) * np.linalg.norm(gg) + 1e-10
# Kronecker case: Sigma_vec = C_R (x) C_L  ->  tr Sigma^{1/2} = tr C_L^{1/2} tr C_R^{1/2} >= tr C_row^{1/2} = tr C_L^{1/2} sqrt(tr C_R)
m, n = 5, 7
CL = (lambda X: X @ X.T)(rng.standard_normal((m, m))); CR = (lambda X: X @ X.T)(rng.standard_normal((n, n)))
kron_tr_half = tr_sqrt(np.kron(CR, CL)); kron_row = tr_sqrt(CL) * math.sqrt(np.trace(CR)); kron_col = tr_sqrt(CR) * math.sqrt(np.trace(CL))
assert abs(kron_tr_half - tr_sqrt(CL) * tr_sqrt(CR)) < 1e-8 and kron_tr_half >= kron_row - 1e-10 and kron_tr_half >= kron_col - 1e-10
# counterexample to a general ordering: E = z I_2  -> tr Sigma_vec^{1/2} = sqrt(2) < tr C_row^{1/2} = 2
Ivec = np.eye(2).reshape(-1, 1); Sigma_zI = Ivec @ Ivec.T
assert abs(tr_sqrt(Sigma_zI) - math.sqrt(2)) < 1e-12 and abs(tr_sqrt(np.eye(2)) - 2) < 1e-12
res["c_basis"] = dict(d=d, tr_sqrt_Sigma=tr_half, min_over_random_Q=min(vals), max_over_random_Q=max(vals), at_eigenbasis=at_eig,
                      signal_l2=float(np.linalg.norm(gg)), signal_min_l1=min(sig_terms), signal_max_l1=max(sig_terms),
                      signal_upper=math.sqrt(d) * float(np.linalg.norm(gg)),
                      kron=dict(tr_sqrt_Sigma=kron_tr_half, nuclear_row_bound=kron_row, nuclear_col_bound=kron_col),
                      zI_counterexample=dict(tr_sqrt_Sigma=math.sqrt(2), nuclear_row_bound=2.0))
print(f"(c) basis: tr Sigma^1/2={tr_half:.4f}  min over 200 random Q={min(vals):.4f}  at eigenbasis={at_eig:.4f}")

# ---------------------------------------------------------------- (d) exact Euclidean law
d = 5
H = (lambda X: X @ X.T + 0.5 * np.eye(d))(rng.standard_normal((d, d)))
S = (lambda X: X @ X.T)(rng.standard_normal((d, d)))
g = rng.standard_normal(d)
Ls = np.linalg.cholesky(S)
gns_H = float(np.trace(H @ S) / (g @ H @ g))
Dinf = float((g @ g) ** 2 / (2 * g @ H @ g))
res["d_euclid"] = dict(gns_H=gns_H, rows=[])
for B in [1, 4, 16, 64]:
    ghat = g + (rng.standard_normal((40000, d)) @ Ls.T) / math.sqrt(B)
    align = float((ghat @ g).mean()); energy = float(np.einsum("ni,ij,nj->n", ghat, H, ghat).mean())
    D_mc = align ** 2 / (2 * energy)
    D_ex = Dinf / (1 + gns_H / B)
    etas = np.linspace(0, 2 * (g @ g) / (g @ H @ g), 4001)
    prog = etas * align - 0.5 * etas ** 2 * energy
    assert abs(D_mc / D_ex - 1) < 0.02 and abs(prog.max() - D_mc) < 1e-6 * max(1, D_mc)
    res["d_euclid"]["rows"].append(dict(B=B, R_exact=1 / (1 + gns_H / B), R_mc=D_mc / Dinf))
print("(d) Euclidean law: MC within 2% of exact for B in {1,4,16,64}")

with open(OUT, "w") as f:
    json.dump(res, f, indent=1)
print("wrote", OUT)
