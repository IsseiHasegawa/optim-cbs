"""Independent reviewer spot-checks (R-FOUND) for paper_parts/v2/foundations.tex.

Each block re-derives one formula of the part from scratch (sympy / mpmath / Monte Carlo) and asserts it.
Run:  python3 review_check_foundations.py   (exits nonzero on any failure)
"""
from __future__ import annotations
import math
import numpy as np
import sympy as sp
import mpmath as mp
from scipy.special import erf, erfinv
from scipy.stats import norm

rng = np.random.default_rng(7)
np.seterr(all="ignore")
ok = []

def check(name, cond, info=""):
    ok.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + ("  " + str(info) if info != "" else ""))

# ------------------------------------------------------------------ 1. optimal step and (1-sqrt(GNS/B))^2 form (sympy)
eta, gs, nu, B, L = sp.symbols("eta g_star nu_1 B L", positive=True)
lb = eta * (gs - nu / sp.sqrt(B)) - L / 2 * eta**2
eta_star = sp.solve(sp.diff(lb, eta), eta)[0]
val = sp.simplify(lb.subs(eta, eta_star))
frakB = nu**2 / gs**2
target = gs**2 / (2 * L) * (1 - sp.sqrt(frakB / B)) ** 2
check("1a eta* = (||g||_*-nu/sqrt B)/L", sp.simplify(eta_star - (gs - nu / sp.sqrt(B)) / L) == 0)
check("1b max value = ||g||_*^2/(2L) (1-sqrt(GNS/B))^2", sp.simplify(val - target) == 0)
kap = sp.symbols("kappa", positive=True)
Bc = sp.solve(sp.Eq((1 - sp.sqrt(frakB / B)), sp.sqrt(kap)), B)[0]
check("1c CBS = GNS/(1-sqrt kappa)^2", sp.simplify(Bc - frakB / (1 - sp.sqrt(kap)) ** 2) == 0)
# Euclidean exact law: kappa/(1-kappa) GNS
check("1d Euclid CBS", sp.simplify(sp.solve(sp.Eq(1 / (1 + frakB / B), kap), B)[0] - kap / (1 - kap) * frakB) == 0)

# ------------------------------------------------------------------ 2. erf identity E sign(ghat_i) = s_i erf(sqrt(B/2)|g_i|/sigma_i)
mp.mp.dps = 40
worst = 0.0
for g_i, s_i, Bv in [(0.3, 1.0, 5), (-0.7, 2.0, 3), (1e-3, 1.0, 1), (2.0, 0.5, 100), (-0.05, 1.3, 17)]:
    x = mp.mpf(g_i) * mp.sqrt(Bv) / mp.mpf(s_i)
    lhs = 2 * mp.ncdf(x) - 1                       # P(ghat>0) - P(ghat<0) for N(g, s^2/B)
    rhs = mp.sign(g_i) * mp.erf(mp.sqrt(mp.mpf(Bv) / 2) * abs(mp.mpf(g_i)) / mp.mpf(s_i))
    worst = max(worst, float(abs(lhs - rhs)))
check("2a 2Phi(sqrt(B) g/s)-1 == sign(g) erf(sqrt(B/2)|g|/s) (mpmath, 40 digits)", worst < 1e-35, worst)
# Monte Carlo of the full theorem on a random instance incl. a non-diagonal joint law, diagonal H
d = 6
g = rng.standard_normal(d); sig = np.exp(0.4 * rng.standard_normal(d)); h = np.exp(rng.standard_normal(d))
A = rng.standard_normal((d, d)); C = A @ A.T; Dm = np.sqrt(np.diag(C)); C = C / np.outer(Dm, Dm) * np.outer(sig, sig)
Lc = np.linalg.cholesky(C)
Bv, N = 3, 400000
e = (rng.standard_normal((N, d)) @ Lc.T) / math.sqrt(Bv)      # correlated Gaussian coordinates, Var = sig^2/B
u = np.sign(g + e)
mean_u = u.mean(0)
pred = np.sign(g) * erf(np.sqrt(Bv / 2) * np.abs(g) / sig)
check("2b E sign(ghat) MC vs erf (correlated noise)", np.max(np.abs(mean_u - pred)) < 4 / math.sqrt(N) + 1e-3, np.max(np.abs(mean_u - pred)))
energy = ((u**2) * h).sum(1).mean()
check("2c E[u^T H u] = sum h_i for diagonal H", abs(energy - h.sum()) < 1e-12)
# off-diagonal H: the formula E[u^T H u] = sum h_i is false; the blueprint's bound lambda_max(H) d holds
Hfull = (lambda X: X @ X.T)(rng.standard_normal((d, d)))
energy_full = np.einsum("ni,ij,nj->n", u, Hfull, u).mean()
check("2d off-diagonal H: E[u^T H u] != tr H in general (caveat needed)", abs(energy_full - np.trace(Hfull)) > 1e-3, (energy_full, np.trace(Hfull)))
check("2e off-diagonal H: E[u^T H u] <= lambda_max(H) d", energy_full <= np.linalg.eigvalsh(Hfull).max() * d + 1e-9)
# per-coordinate crossing constant
check("2f 2 erfinv(0.9)^2 ~ 2.706", abs(2 * erfinv(0.9) ** 2 - 2.706) < 5e-4, 2 * erfinv(0.9) ** 2)
# tail bound 1-erf(z) <= exp(-z^2)/(z sqrt pi)
zs = np.linspace(0.05, 6, 2000)
check("2g erfc(z) <= e^{-z^2}/(z sqrt pi)", np.all(1 - erf(zs) <= np.exp(-zs**2) / (zs * math.sqrt(math.pi)) + 1e-15))
# momentum: EMA kappa_w closed form vs the script's weights
beta, K = 0.9, 10
w = (1 - beta) * beta ** np.arange(K); w /= w.sum()
kappa_closed = (1 - beta) / (1 + beta) * (1 - beta ** (2 * K)) / (1 - beta**K) ** 2
check("2h kappa_w(EMA,K=10,beta=.9) closed form = 0.1090", abs((w**2).sum() - kappa_closed) < 1e-12 and abs(kappa_closed - 0.1090) < 5e-4, kappa_closed)
# momentum Gaussian variance with correlated coordinates and independent steps: Var(M_i) = kappa_w sig_i^2 / B
G = (rng.standard_normal((100000, K, d)) @ Lc.T) / math.sqrt(Bv)
M = np.einsum("k,nkd->nd", w, G)
check("2i Var(M_i) = kappa_w sigma_i^2/B", np.max(np.abs(M.var(0) / (kappa_closed * sig**2 / Bv) - 1)) < 0.03)

# ------------------------------------------------------------------ 3. reconciliation inequality |g| erf(.) >= |g| - sigma sqrt(2/(pi B))
gg = np.linspace(-3, 3, 601)[:, None]; ss = np.array([0.1, 0.5, 1, 3])[None, :]; BB = np.array([1, 2, 10, 100])[None, None, :]
lhs = np.abs(gg)[..., None] * erf(np.sqrt(BB / 2) * np.abs(gg)[..., None] / ss[..., None])
rhs = np.abs(gg)[..., None] - ss[..., None] * np.sqrt(2 / (math.pi * BB))
check("3a |g| erf >= |g| - sigma sqrt(2/(pi B)) on a grid", np.all(lhs >= rhs - 1e-12))
# exact value: |g| erf(.) = E|ghat| - E[sign(ghat) e]  (numerical integral), and E|ghat| >= |g|
g0, s0, B0 = 0.4, 1.0, 2.0
tau = s0 / math.sqrt(B0)
E_abs = mp.quad(lambda t: abs(t) * mp.npdf(t, g0, tau), [-mp.inf, 0, mp.inf])
E_sign_e = mp.quad(lambda t: mp.sign(t) * (t - g0) * mp.npdf(t, g0, tau), [-mp.inf, 0, mp.inf])
check("3b |g| erf = E|ghat| - E[sign(ghat) e]", abs(float(E_abs - E_sign_e) - g0 * math.erf(math.sqrt(B0 / 2) * g0 / s0)) < 1e-12)
check("3c E|ghat| >= |g| (Jensen)", float(E_abs) >= g0)

# ------------------------------------------------------------------ 4. variational nuclear-norm lemma and the concave-trace Jensen bound
m, n = 5, 3
E0 = rng.standard_normal((m, n))
M = (lambda X: X @ X.T)(E0); w_, U = np.linalg.eigh(M); Msq = U @ np.diag(np.sqrt(np.clip(w_, 0, None))) @ U.T
nuc = np.linalg.svd(E0, compute_uv=False).sum()
vals = []
for _ in range(3000):
    Y = (lambda X: X @ X.T + 1e-3 * np.eye(m))(rng.standard_normal((m, m)))
    vals.append(0.5 * (np.trace(Y) + np.trace(np.linalg.solve(Y, M))))
check("4a nuclear <= 1/2 {tr Y + tr(Y^-1 E E^T)} for random Y", min(vals) >= nuc - 1e-9)
check("4b infimum approached at Y = M + delta I (M rank-deficient: m>n)",
      abs(0.5 * (np.trace(Msq + 1e-6 * np.eye(m)) + np.trace(np.linalg.solve(Msq + 1e-6 * np.eye(m), M))) - nuc) < 1e-4)
# Lemma noise (ii) with singular C_row (boundary case the part mentions): E = L Z with rank-deficient L
Lr = rng.standard_normal((m, 2)) @ rng.standard_normal((2, m))   # rank 2
Crow = Lr @ Lr.T * n                                            # per-sample E[E E^T] for E = Lr Z, Z iid N(0,1) m x n
Z = rng.standard_normal((20000, m, n)); Es = np.einsum("ij,njk->nik", Lr, Z)
mc = np.linalg.svd(Es, compute_uv=False).sum(1)
wr = np.linalg.eigvalsh(Crow); bound = np.sqrt(np.clip(wr, 0, None)).sum()
check("4c E||E||_S1 <= tr(C_row^{1/2}) with singular C_row", mc.mean() <= bound + 3 * mc.std() / math.sqrt(len(mc)), (mc.mean(), bound))
# 'diagonal special case': E = diag(e)
sig_v = np.array([0.5, 1.0, 2.0]); ev = sig_v * rng.standard_normal((20000, 3))
Cd = np.diag(sig_v**2)
check("4d diag(e): ||diag e||_S1 = ||e||_1 and tr(C_row^{1/2}) = ||sigma||_1",
      abs(np.linalg.svd(np.einsum("ni,ij->nij", ev, np.eye(3)), compute_uv=False).sum(1).mean() - np.abs(ev).sum(1).mean()) < 1e-9
      and abs(np.sqrt(np.diag(Cd)).sum() - sig_v.sum()) < 1e-12)

# ------------------------------------------------------------------ 5. Schur-Horn step, incl. repeated eigenvalues
d = 6
lam = np.array([3.0, 3.0, 3.0, 1.0, 1.0, 0.0]); V, _ = np.linalg.qr(rng.standard_normal((d, d))); Sigma = V @ np.diag(lam) @ V.T
trh = np.sqrt(lam).sum()
# Q = V R with R block-orthogonal inside eigenspaces -> Q^T Sigma Q diagonal -> equality
R = np.zeros((d, d)); R[:3, :3], _ = np.linalg.qr(rng.standard_normal((3, 3))); R[3:5, 3:5], _ = np.linalg.qr(rng.standard_normal((2, 2))); R[5, 5] = 1
Q = V @ R
sq = lambda v: np.sqrt(np.clip(v, 0, None))   # clip 1e-16 eigen-noise (sqrt would give 1e-8 or NaN)
check("5a equality for Q rotating inside eigenspaces (repeated eigenvalues)", abs(sq(np.diag(Q.T @ Sigma @ Q)).sum() - trh) < 1e-6
      and np.max(np.abs(Q.T @ Sigma @ Q - np.diag(np.diag(Q.T @ Sigma @ Q)))) < 1e-10)
# Q mixing two eigenspaces -> strict inequality
th = 0.3; Rm = np.eye(d); Rm[2, 2] = Rm[3, 3] = math.cos(th); Rm[2, 3] = -math.sin(th); Rm[3, 2] = math.sin(th)
Q2 = V @ Rm
check("5b strict inequality when a column straddles eigenspaces", sq(np.diag(Q2.T @ Sigma @ Q2)).sum() > trh + 1e-6)
# doubly stochastic D and row-Jensen inequality, generic Q
Qg, _ = np.linalg.qr(rng.standard_normal((d, d))); Dm = (Qg.T @ V) ** 2
check("5c D doubly stochastic", np.allclose(Dm.sum(0), 1) and np.allclose(Dm.sum(1), 1))
check("5d (Q^T Sigma Q)_ii = sum_j D_ij lambda_j", np.allclose(np.diag(Qg.T @ Sigma @ Qg), Dm @ lam))
check("5e row-wise Jensen", np.all(np.sqrt(Dm @ lam) >= Dm @ np.sqrt(lam) - 1e-12))
# signal bounds
gv = rng.standard_normal(d); l1s = [np.abs(np.linalg.qr(rng.standard_normal((d, d)))[0].T @ gv).sum() for _ in range(500)]
check("5f ||g||_2 <= ||Q^T g||_1 <= sqrt d ||g||_2", min(l1s) >= np.linalg.norm(gv) - 1e-12 and max(l1s) <= math.sqrt(d) * np.linalg.norm(gv) + 1e-12)

# ------------------------------------------------------------------ 6. Kronecker proposition, vec convention, counterexample
m, n = 3, 4
CL = (lambda X: X @ X.T)(rng.standard_normal((m, m))); CR = (lambda X: X @ X.T)(rng.standard_normal((n, n)))
# sample E = CL^{1/2} Z CR^{1/2}: Cov(vec E) = CR (x) CL with column-major vec
def msqrt(C):
    w_, U = np.linalg.eigh(C); return U @ np.diag(np.sqrt(np.clip(w_, 0, None))) @ U.T
Es = np.einsum("ij,njk,kl->nil", msqrt(CL), rng.standard_normal((200000, m, n)), msqrt(CR))
vecs = Es.transpose(0, 2, 1).reshape(len(Es), -1)   # column-major vec
Cov_mc = vecs.T @ vecs / len(Es)
check("6a Cov(vec E) = C_R kron C_L (column-major vec)", np.max(np.abs(Cov_mc - np.kron(CR, CL))) < 0.08 * np.abs(np.kron(CR, CL)).max())
check("6b C_row = tr(C_R) C_L", np.max(np.abs(np.einsum("nij,nkj->ik", Es, Es) / len(Es) - np.trace(CR) * CL)) < 0.05 * np.abs(CL).max() * np.trace(CR))
check("6c C_col = tr(C_L) C_R", np.max(np.abs(np.einsum("nji,njk->ik", Es, Es) / len(Es) - np.trace(CL) * CR)) < 0.05 * np.abs(CR).max() * np.trace(CL))
tr_half = lambda C: np.sqrt(np.clip(np.linalg.eigvalsh(C), 0, None)).sum()
check("6d tr((C_R kron C_L)^{1/2}) = tr C_L^{1/2} tr C_R^{1/2}", abs(tr_half(np.kron(CR, CL)) - tr_half(CL) * tr_half(CR)) < 1e-8)
check("6e tr C^{1/2} >= sqrt(tr C), strict for rank>1", tr_half(CR) > math.sqrt(np.trace(CR)) + 1e-9 and abs(tr_half(np.outer([1, 2], [1, 2])) - math.sqrt(5)) < 1e-12)
# rank-one C_R gives equality with the row term
CR1 = np.outer(rng.standard_normal(n), np.ones(1)) ; CR1 = CR1 @ CR1.T
check("6f equality iff rank-one factor", abs(tr_half(CL) * tr_half(CR1) - tr_half(CL) * math.sqrt(np.trace(CR1))) < 1e-6)
# zI counterexample (not Kronecker): tr Sigma^{1/2} = sqrt2 < tr C_row^{1/2} = 2, and exact E||.|| values for context
Ivec = np.eye(2).reshape(-1, 1); S_zI = Ivec @ Ivec.T
check("6g zI_2: tr Sigma^{1/2} = sqrt 2, tr C_row^{1/2} = 2", abs(tr_half(S_zI) - math.sqrt(2)) < 1e-12 and abs(tr_half(np.eye(2)) - 2) < 1e-12)

# ------------------------------------------------------------------ 7. exact preconditioned Euclidean law with P != I, H != I (MC)
d = 4
P = (lambda X: X @ X.T + 0.3 * np.eye(d))(rng.standard_normal((d, d))); H = (lambda X: X @ X.T + 0.3 * np.eye(d))(rng.standard_normal((d, d)))
S = (lambda X: X @ X.T)(rng.standard_normal((d, d))); g = rng.standard_normal(d); Pi = np.linalg.inv(P)
A = Pi @ H @ Pi
gns = np.trace(A @ S) / (g @ A @ g); Dinf = (g @ Pi @ g) ** 2 / (2 * g @ A @ g)
for Bv in [1, 8]:
    ghat = g + (rng.standard_normal((200000, d)) @ np.linalg.cholesky(S).T) / math.sqrt(Bv)
    u = ghat @ Pi.T
    align = (u @ g).mean(); energy = np.einsum("ni,ij,nj->n", u, H, u).mean()
    D_mc = max(align, 0) ** 2 / (2 * energy)
    check(f"7 Euclidean law P,H general, B={Bv}", abs(D_mc / (Dinf / (1 + gns / Bv)) - 1) < 0.02, D_mc / (Dinf / (1 + gns / Bv)))
# blueprint's 'normalisation' remark: at H=I the exact GNS is tr(P^-2 Sigma)/||P^-1 g||^2, not tr(P^-1 Sigma)/||g||_{P^-1}^2
gns_HI = np.trace(Pi @ Pi @ S) / (g @ Pi @ Pi @ g); gns_bp = np.trace(Pi @ S) / (g @ Pi @ g)
check("7x part's GNS_{P,I} differs from blueprint's tr(P^-1 Sigma)/||g||_{P^-1}^2 (part is the exact one; equal when H=P)", abs(gns_HI - gns_bp) > 1e-6)

# ------------------------------------------------------------------ 8. numbers quoted in Remark 'two regimes' re-derived from the script's instance
rng2 = np.random.default_rng(20261001)
for (m_, n_) in [(4, 6), (8, 3), (16, 16), (12, 40)]:          # replay block (a) of check_foundations.py
    rng2.standard_normal((m_, m_)); rng2.standard_normal(m_); rng2.standard_normal((n_, n_)); rng2.standard_normal(n_)
    for _B in [1, 4, 16, 64]:
        rng2.standard_normal((4000, m_, n_))
d = 50
sig = np.exp(0.3 * rng2.standard_normal(d)); snr = np.where(np.arange(d) < 25, 1.0, 0.05); g = rng2.choice([-1.0, 1.0], d) * snr * sig
a_inf = np.abs(g).sum(); alpha = lambda Bv, k=1.0: (np.abs(g) * erf(np.sqrt(Bv / 2) * np.abs(g) / (np.sqrt(k) * sig))).sum()
R = lambda Bv, k=1.0: (alpha(Bv, k) / a_inf) ** 2
check("8a B^loc_0.9 = 7 (R(6)<0.9<=R(7))", R(6) < 0.9 <= R(7), (R(6), R(7)))
check("8b momentum crossing = 1", R(1, kappa_closed) >= 0.9, R(1, kappa_closed))
gns_l1 = (sig.sum() / a_inf) ** 2
check("8c B^bnd(0.9) ~ 1.4e3 (l1) and 8.7e2 (Gauss)", abs(gns_l1 / (1 - math.sqrt(0.9)) ** 2 / 1359.9 - 1) < 1e-3 and abs((2 / math.pi) * gns_l1 / (1 - math.sqrt(0.9)) ** 2 / 865.8 - 1) < 1e-3)
check("8d small-B expansion alpha ~ sqrt(2B/pi) sum g^2/sigma", abs(alpha(1e-4) / (math.sqrt(2e-4 / math.pi) * (g**2 / sig).sum()) - 1) < 1e-4)

# ------------------------------------------------------------------ 9. Lemma align equality claim: with nondegenerate l1 noise the bound is strict
gv = np.array([1.0, -0.5]); e = 0.3 * rng.standard_normal((200000, 2))
lhs = (np.sign(gv + e) @ gv).mean(); rhs = np.abs(gv).sum() - np.abs(e).sum(1).mean()
check("9 Jensen alignment bound strict for nondegenerate noise", lhs > rhs + 0.01, (lhs, rhs))

fails = [n_ for n_, c in ok if not c]
print("\n%d checks, %d failures%s" % (len(ok), len(fails), (": " + ", ".join(fails)) if fails else ""))
raise SystemExit(1 if fails else 0)
