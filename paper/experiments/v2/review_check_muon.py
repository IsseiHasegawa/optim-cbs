"""Independent reviewer re-derivation for paper_parts/v2/muon.tex (R-MUON). Pure numpy/sympy, ~5 s.
(1) Nesterov filter: simulate the implemented recurrence with iid N(0,1) scalar inputs and compare the
    variance ratio Var(C_K)/(sum w)^2 with the closed-form kappa^Nes_{beta,K} and its stationary limit.
(2) NS5 gain constants a_NS,b_NS on [s_min,1] from a fine grid; positivity of f; arg min/max.
(3) Theorem constants: maximise eta*A - eta^2 b^2 Lambda/2 symbolically and numerically; check (b/a)^2 factor.
(4) Rank-deficiency remark: NS5 gain on noise directions at B=1024 (is p_NS a partial isometry in practice?).
"""
import numpy as np, sympy as sp
rng = np.random.default_rng(1)
# ---------------------------------------------------------------- (1) Nesterov filter variance ratio
def kappa_nes(beta, K=None):
    if K is None: return (1 - beta**2)**2 + (1 - beta) * beta**4 / (1 + beta)
    return ((1 - beta**2)**2 + (1 - beta)**2 * beta**4 * (1 - beta**(2*(K-1))) / (1 - beta**2)) / (1 - beta**(K+1))**2
for beta, K in [(0.95, 50), (0.95, 400), (0.9, 10)]:
    ntr = 400_000
    g = rng.standard_normal((K, ntr)); M = np.zeros(ntr); C = None
    for t in range(K):
        M = beta * M + (1 - beta) * g[t]; C = (1 - beta) * g[t] + beta * M
    wsum = 1 - beta**(K+1)                      # closed-form weight sum from the lemma
    ratio = C.var() / wsum**2                   # = sum wbar_k^2 since inputs are iid unit variance
    print(f"(1) beta={beta} K={K}: MC kappa={ratio:.5f}  closed-form={kappa_nes(beta,K):.5f}  stationary={kappa_nes(beta):.5f}  "
          f"rel.err={abs(ratio/kappa_nes(beta,K)-1):.1e} (MC se ~{np.sqrt(2/ntr):.1e})")
# ---------------------------------------------------------------- (2) NS5 gain table
a, b, c = 3.4445, -4.7750, 2.0315
phi = lambda s: a*s + b*s**3 + c*s**5
def f(s):
    for _ in range(5): s = phi(s)
    return s
s = np.linspace(0, 1, 2_000_001); fs = f(s)
print(f"(2) f>0 on (0,1]: {bool((fs[1:] > 0).all())};  f(1)={f(1.0):.4f};  global max={fs.max():.4f} at s={s[fs.argmax()]:.4f};  "
      f"disc of a+b x+c x^2: {b*b-4*a*c:.3f} (<0 => phi>0 for s>0)")
for smin in (1e-3, 1e-2, 0.05, 0.1, 0.2, 0.3):
    m = s >= smin; i0 = m.argmax()
    amin, bmax = fs[m].min(), fs[m].max()
    print(f"    s_min={smin:<6g} a_NS={amin:.4f} (at s={s[i0+fs[m].argmin()]:.4f})  b_NS={bmax:.4f} (at s={s[i0+fs[m].argmax()]:.4f})  (b/a)^2={(bmax/amin)**2:.3f}")
# ---------------------------------------------------------------- (3) theorem constants (symbolic + numeric)
eta, A, bb, Lam, aa, Gn, kap, nu, B = sp.symbols('eta A b Lambda a G kappa nu B', positive=True)
Q = eta*A - eta**2*bb**2*Lam/2
eta_star = sp.solve(sp.diff(Q, eta), eta)[0]; val = sp.simplify(Q.subs(eta, eta_star))
print(f"(3) eta*={eta_star}, value={val}")
Alin = aa*Gn - bb*sp.sqrt(kap)*nu/sp.sqrt(B)
GNS = (bb/aa)**2 * kap * nu**2 / Gn**2
lhs = val.subs(A, Alin); rhs = aa**2*Gn**2/(2*bb**2*Lam) * (1 - sp.sqrt(GNS/B))**2
print(f"    value(A) == Delta_inf*(1-sqrt(GNS/B))^2 with GNS=(b/a)^2 kappa nu^2/G^2 : {sp.simplify(lhs - rhs) == 0}")
GNS_wrong = (bb/aa) * kap * nu**2 / Gn**2
rhs_w = aa**2*Gn**2/(2*bb**2*Lam) * (1 - sp.sqrt(GNS_wrong/B))**2
print(f"    same with (b/a)^1 instead: {sp.simplify(lhs - rhs_w) == 0}  (expected False)")
# numeric sanity on the paper's full-rank instance (a,b from table at s_min=0.01 vs script's global-max b)
Gnuc, nu1, kK, r = 6.663994608, 43.116036773, 0.035213985, 16
for lab, (ag, bg, kw) in {"polar": (1, 1, 1), "ns5 (b on [0.01,1])": (0.6818, 1.1344, 1), "ns5 (b global max)": (0.6818, 1.2024, 1), "nesterov+polar": (1, 1, kK)}.items():
    gns = (bg/ag)**2 * kw * nu1**2 / Gnuc**2
    print(f"    {lab:22s} GNS={gns:8.3f}  B_CBS^bnd(0.9)={gns/(1-np.sqrt(0.9))**2:10.1f}")
# ---------------------------------------------------------------- (4) rank-deficiency remark: NS5 gain on noise directions
m_, n_, rank = 32, 16, 4
U_, _ = np.linalg.qr(rng.standard_normal((m_, m_))); V_, _ = np.linalg.qr(rng.standard_normal((n_, n_)))
sv = np.zeros(n_); sv[:rank] = 1/np.sqrt(np.arange(1, rank+1)); G = U_[:, :n_] @ np.diag(sv) @ V_.T
cp = np.exp(rng.uniform(np.log(0.05), np.log(1.5), size=m_)) * 0.6
for Bv in (64, 1024, 1e6, 1e8):
    E = (np.sqrt(cp)[:, None] * rng.standard_normal((m_, n_))) / np.sqrt(Bv); Cm = G + E
    sn = np.linalg.svd(Cm, compute_uv=False) / np.linalg.norm(Cm)
    print(f"(4) rank-4 G, B={Bv:>9.0f}: normalised noise s.v. in [{sn[rank:].min():.2e},{sn[rank:].max():.2e}], "
          f"NS5 gain f on them in [{f(sn[rank:]).min():.3f},{f(sn[rank:]).max():.3f}]  (signal gains in [{f(sn[:rank]).min():.3f},{f(sn[:rank]).max():.3f}])")
print("    => p_NS suppresses noise directions only when their normalised s.v. << 1e-3 (f'(0)=%.0f); at B<=1e6 it acts like the full-rank polar factor." % (a**5))
