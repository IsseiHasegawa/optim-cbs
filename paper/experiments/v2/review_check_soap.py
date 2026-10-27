"""Reviewer spot checks for soap_klsoap.tex (R-SOAP). Independent of check_soap.py except for ema_weights/kappas.

1. sympy: second-order Taylor expansion of m/sqrt(v) (coefficients -1/2, 3/2, -1) and M_K, c_K algebra.
2. Frozen-denominator law re-derived from exact moments (no MC) and the H=P / H=I reductions.
3. E u_i = 0 at mu_i = 0 under symmetric per-sample noise, finite K, for Rademacher / Student-t / Gaussian; and whether
   E u_i^2 depends on B for non-Gaussian noise (the proof claims it does not).
4. C_K <= kappa_{1,K} for beta1 <= beta2 on a fine grid and small K; where it fails for beta1 > beta2; stationary condition at finite K.
5. rho_K growth at beta1^2 = beta2 (claimed geometric).
6. R(1) and small-B R for the joint example (claim B^loc_.9 = 1 when c_K <= 0).
7. KL fixed point from random PD starts under a separable second moment -> proportional to (C_L, C_R).
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "cbs_emerging_opt"))
from cbs_opt.theory import ema_weights, kappas  # noqa: E402

out = {}

# 1. sympy Taylor
try:
    import sympy as sp
    mu, d1, d2, z, t = sp.symbols('mu d1 d2 z t', positive=True)
    m = mu + t * d1
    v = mu**2 + 2 * mu * t * d2 + t**2 * z   # z counts as degree 2
    expr = sp.series(m / sp.sqrt(v), t, 0, 3).removeO()
    expr = sp.expand(expr)
    c0 = expr.coeff(t, 0); c1 = expr.coeff(t, 1); c2 = expr.coeff(t, 2)
    target2 = -z / (2 * mu**2) + 3 * d2**2 / (2 * mu**2) - d1 * d2 / mu**2
    out['taylor_ok'] = bool(sp.simplify(c0 - 1) == 0 and sp.simplify(c1 - (d1 - d2) / mu) == 0 and sp.simplify(c2 - target2) == 0)
    print('1. Taylor coefficients match:', out['taylor_ok'], '| c2 =', sp.simplify(c2))
    # c_K algebra: ratio of (a + mb/B)^2 / (q + (2 s'Hb + trHV)/B) over a^2/q to first order
    a, q, mb, sHb, trHV, Binv = sp.symbols('a q mb sHb trHV Binv')
    D = (a + mb * Binv)**2 / (2 * (q + (2 * sHb + trHV) * Binv))
    R = sp.series(D / (a**2 / (2 * q)), Binv, 0, 2).removeO()
    cK = -sp.expand(R).coeff(Binv, 1)
    print('   c_K from series =', sp.simplify(cK), ' (expect (2 sHb + trHV)/q - 2 mb/a)')
    out['cK_algebra'] = str(sp.simplify(cK - ((2 * sHb + trHV) / q - 2 * mb / a)))
except Exception as e:  # pragma: no cover
    print('sympy unavailable:', e)

# 2. frozen law from exact moments
rng = np.random.default_rng(0)
def spd(rng, d, floor=0.2):
    A = rng.standard_normal((d, d)); return A @ A.T / d + floor * np.eye(d)
d = 5
P, H, Sigma = spd(rng, d), spd(rng, d), spd(rng, d)
g = rng.standard_normal(d)
Pi = np.linalg.inv(P)
beta1, K = 0.9, 10
w1 = ema_weights(beta1, K); kap = float((w1**2).sum())
BPH = np.trace(Pi @ H @ Pi @ Sigma) / (g @ Pi @ H @ Pi @ g)
for B in (1, 3, 10, 100):
    Eu = Pi @ g
    Cov_u = kap * Pi @ Sigma @ Pi / B           # exact
    energy = Eu @ H @ Eu + np.trace(H @ Cov_u)
    Dstar = (g @ Eu)**2 / (2 * energy)
    Dinf = (g @ Pi @ g)**2 / (2 * g @ Pi @ H @ Pi @ g)
    assert abs(Dstar / Dinf - 1 / (1 + kap * BPH / B)) < 1e-13
print('2. frozen law R(B)=(1+kappa B_PH/B)^-1 reproduced from exact moments; ',
      'H=P reduction =', np.trace(Pi @ Sigma) / (g @ Pi @ g), ' vs B_{P,P} =', np.trace(Pi @ P @ Pi @ Sigma) / (g @ Pi @ P @ Pi @ g),
      '| H=I gives', np.trace(Pi @ Pi @ Sigma) / (g @ Pi @ Pi @ g), '(not tr(P^-1 Sigma)/|g|^2_{P^-1})')

# 3. E u_i at mu=0 under symmetric noise; E u^2 vs B
beta1, beta2, K = 0.9, 0.98, 20
w1, w2 = ema_weights(beta1, K), ema_weights(beta2, K)
N = 400_000
res3 = {}
for name in ('rademacher', 'student_t3', 'gaussian', 'two_point_asym'):
    for B in (1, 4, 64):
        r = np.random.default_rng(7)
        if name == 'rademacher':
            X = (2.0 * r.binomial(B, 0.5, size=(N, K)) - B) / B
        elif name == 'student_t3':
            X = r.standard_t(3, size=(N, K, B)).mean(-1) if B <= 4 else r.standard_t(3, size=(N, K, 4)).mean(-1) if False else r.standard_t(3, size=(N * K * B)).reshape(N, K, B).mean(-1)
        elif name == 'gaussian':
            X = r.standard_normal((N, K)) / np.sqrt(B)
        else:  # zero-mean but asymmetric per-sample: values {-1, 2} with probs {2/3, 1/3}
            X = np.where(r.random((N, K, B)) < 2 / 3, -1.0, 2.0).mean(-1)
        m = X @ w1; v = (X**2) @ w2
        u = m / np.sqrt(v)
        res3[(name, B)] = (u.mean(), u.std() / np.sqrt(N), (u**2).mean())
        print(f'3. {name:15s} B={B:3d}  E u = {u.mean():+.5f} +- {u.std()/np.sqrt(N):.5f}   E u^2 = {(u**2).mean():.4f}')
out['Eu_symmetric'] = {f'{k[0]}_B{k[1]}': v for k, v in res3.items()}

# 4. C_K <= kappa1 scans
grid = np.linspace(0.01, 0.999, 400)
for Kc in (2, 3, 5, 20, 100, None):
    worst = -np.inf; worst_at = None; fails_stat_cond = 0; n_stat = 0
    for b1 in grid:
        for b2 in grid:
            k = kappas(b1, b2, Kc)
            diff = k['C'] - k['kappa1']
            if b1 <= b2 and diff > worst:
                worst, worst_at = diff, (b1, b2)
            if b1 <= (1 + 2 * b2) / (2 + b2):
                n_stat += 1
                if diff > 1e-12:
                    fails_stat_cond += 1
    print(f'4. K={Kc}: max(C-kappa1 | b1<=b2) = {worst:+.3e} at {worst_at};  violations of C<=kappa1 under stationary condition b1<=(1+2b2)/(2+b2): {fails_stat_cond}/{n_stat}')
    out[f'C_le_kappa1_K{Kc}'] = (float(worst), fails_stat_cond)
# where does it fail at finite K? (b1 > b2)
k = kappas(0.95, 0.5, 20); print('   example b1=.95,b2=.5,K=20: C-kappa1 =', k['C'] - k['kappa1'])
k = kappas(0.999, 0.9, None); print('   example b1=.999,b2=.9,stationary: C-kappa1 =', k['C'] - k['kappa1'], ' cond value (1+2b2)/(2+b2)=', (1 + 1.8) / 2.9)

# 5. rho_K growth at beta1^2 = beta2
def rho2(b1, b2, K):
    w1, w2 = ema_weights(b1, K), ema_weights(b2, K); return float((w1**2 / w2).sum())
b1 = 0.95; b2 = b1**2
vals = {K: rho2(b1, b2, K) for K in (100, 200, 400, 800, 1600)}
print('5. beta1^2 = beta2 =', b2, ': rho_K^2 =', {K: round(v, 3) for K, v in vals.items()}, ' ratios rho^2(2K)/rho^2(K):', [round(vals[2 * K] / vals[K], 3) for K in (100, 200, 400, 800)])
out['rho_eq_case'] = vals
b2 = 0.9
vals2 = {K: rho2(0.95, 0.9, K) for K in (50, 100, 200, 400, 800)}
print('   beta1^2 > beta2 (.95,.9): rho_K =', {K: round(np.sqrt(v), 3) for K, v in vals2.items()})

# 6. small-B R for the joint example
mu = np.array([1.0, 0.5, -0.8, 2.0]); d1 = np.array([0.45, 0.22, -0.3, 0.9]); d2 = np.array([0.35, -0.2, 0.4, 0.8])
rng0 = np.random.default_rng(123); Hm = spd(rng0, 4)
w1, w2 = ema_weights(0.9, 20), ema_weights(0.98, 20)
s = np.sign(mu); a = np.abs(mu).sum(); q = s @ Hm @ s; Dinf = a**2 / (2 * q)
print('6. joint example, R(B) at small B (MC 400k):')
for B in (1, 2, 4, 8, 16):
    r = np.random.default_rng(99 + B)
    z1 = (2.0 * r.binomial(B, 0.5, size=(N, 20)) - B) / B
    z2 = (2.0 * r.binomial(B, 0.5, size=(N, 20)) - B) / B
    X = mu[None, None, :] + z1[..., None] * d1 + z2[..., None] * d2
    U = (np.einsum('k,nkd->nd', w1, X)) / np.sqrt(np.einsum('k,nkd->nd', w2, X**2))
    align = (U @ mu).mean(); energy = np.einsum('nd,de,ne->n', U, Hm, U).mean()
    R = align**2 / (2 * energy) / Dinf
    print(f'   B={B:3d}: R = {R:.5f}   B(1-R) = {B*(1-R):+.5f}')
    out[f'R_B{B}'] = float(R)

# 7. KL fixed point under separable Xi from random starts
m_, n_ = 3, 4
rng = np.random.default_rng(3)
CL = spd(rng, m_); CR = spd(rng, n_)
# sample G with E[vec G vec G^T] = CR (x) CL : G = CL^{1/2} Z CR^{1/2}, Z iid N(0,1) -> E[G M G^T] = CL tr(CR M); use exact expectations
def E_GMGt(M): return CL * np.trace(CR @ M)
def E_GtMG(M): return CR * np.trace(CL @ M)
for trial in range(3):
    A = spd(rng, m_); Bm = spd(rng, n_)
    for it in range(2000):
        A_new = E_GMGt(np.linalg.inv(Bm)) / n_
        B_new = E_GtMG(np.linalg.inv(A_new)) / m_
        c = n_ / np.trace(B_new); B_new, A_new = B_new * c, A_new / c
        err = max(abs(A_new - A).max(), abs(B_new - Bm).max()); A, Bm = A_new, B_new
        if err < 1e-13: break
    alpha = np.trace(A) / np.trace(CL)
    print(f'7. trial {trial}: iters={it}, |A - alpha CL| = {abs(A - alpha*CL).max():.2e}, |B - CR/alpha| = {abs(Bm - CR/alpha).max():.2e}')

print('done')
