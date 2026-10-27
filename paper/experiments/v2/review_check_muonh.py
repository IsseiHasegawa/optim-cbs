"""Independent reviewer re-derivation for paper_parts/v2/muonh.tex (R-MUONH).

(1) Lemma lem:muonh-expansion: re-derive the second-order expansion of the Hyperball
    retraction with sympy, WITHOUT the rotation trick of check_muonh.py (general w, u in
    R^4 with norm constraints imposed symbolically), and compare term by term, including
    the coefficients 1 + eta c + eta^2 (3/2 c^2 - 1/2) of the inverse norm quoted in the proof.
(2) Prop prop:muonh-scale-invariant: W+ = R (W - eta_eff u)/||W - eta_eff u||_F exactly
    (pure rescaling), numerically on random instances; the scalar is positive.
(3) Prop prop:muonh-magnitude: the closed forms D_base, D_norm from the quadratic model,
    the covariance iff-condition, and the rho bounds; plus a counterexample showing the
    bounds fail without A >= 0 (so the hypothesis is needed).
(4) Thm thm:muonh-cbs: the duality step |<w,u>| <= ||w||_S1 ||u||_Sinf, the bound
    ||P_T u||_Sinf <= b (1 + ||w||_S1 ||w||_Sinf), the optimised quadratic giving
    (a ||G||^T - b nu)^2/(2 Lambda), and the resulting B_MuonH; a numeric check of the
    inequality |<w,u>| <= b ||w||_S1 on random NS5 outputs.
(5) The CBS form: Lambda cancels in B_CBS and the Lambda bound of the proof is reproduced.
"""
from __future__ import annotations

import math

import numpy as np
import sympy as sp

rng = np.random.default_rng(123)
ok = True


def report(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")


# ---------------------------------------------------------------- (1) Lemma re-derivation
eta = sp.symbols("eta", real=True)
c = sp.symbols("c", real=True)
# inverse-norm coefficients quoted in the proof
inv = sp.series((1 - 2 * eta * c + eta**2) ** sp.Rational(-1, 2), eta, 0, 3).removeO()
inv_claimed = 1 + eta * c + eta**2 * (sp.Rational(3, 2) * c**2 - sp.Rational(1, 2))
report("inverse norm series 1+eta c+eta^2(3/2c^2-1/2)", sp.simplify(inv - inv_claimed) == 0)

# general vectors in R^4, unit norms imposed via the last coordinate
w1, w2, w3, u1, u2, u3 = sp.symbols("w1 w2 w3 u1 u2 u3", real=True)
w = sp.Matrix([w1, w2, w3, sp.sqrt(1 - w1**2 - w2**2 - w3**2)])
u = sp.Matrix([u1, u2, u3, sp.sqrt(1 - u1**2 - u2**2 - u3**2)])
cc = (w.T * u)[0]
PTu = u - cc * w
num = w - eta * u
nrm2 = sp.expand((num.T * num)[0])
# use the exact algebraic identity ||w-eta u||^2 = 1 - 2 eta c + eta^2 (holds because ||w||=||u||=1)
nrm2_claim = 1 - 2 * eta * cc + eta**2
report("||w-eta u||^2 = 1-2 eta c + eta^2", sp.simplify(nrm2 - nrm2_claim) == 0)
step = num * sp.series(nrm2_claim ** sp.Rational(-1, 2), eta, 0, 3).removeO()
step = step.applyfunc(lambda e: sp.expand(e))
pred = w - eta * PTu - eta**2 * (sp.Rational(1, 2) * (1 - cc**2) * w + cc * PTu)
resid = (step - pred).applyfunc(lambda e: sp.simplify(sp.expand(e)))
# drop O(eta^3) from the product
resid = resid.applyfunc(lambda e: sp.series(e, eta, 0, 3).removeO())
resid = resid.applyfunc(sp.simplify)
report("Lemma expansion residual (general R^4, through eta^2)", all(r == 0 for r in resid), str(list(resid)))

# radial / tangential decomposition of the second-order term: <w, term> = -(1/2)(1-c^2), <PTu, term> = -c ||PTu||^2
term2 = -(sp.Rational(1, 2) * (1 - cc**2) * w + cc * PTu)
report("second-order radial part -(1-c^2)/2", sp.simplify((w.T * term2)[0] + sp.Rational(1, 2) * (1 - cc**2)) == 0)
# the exact retraction keeps unit norm: check that ||w - eta PTu + eta^2 term2||^2 = 1 + O(eta^3)
x = w - eta * PTu + eta**2 * term2
n2 = sp.series(sp.expand((x.T * x)[0]), eta, 0, 3).removeO()
report("expansion stays on the sphere through eta^2", sp.simplify(n2 - 1) == 0)

# finite-difference: remainder is O(eta^3) with ratio ~8 per halving, random dim 7
wv = rng.standard_normal(7); wv /= np.linalg.norm(wv)
uv = rng.standard_normal(7); uv /= np.linalg.norm(uv)
cv = wv @ uv; PT = uv - cv * wv
errs = []
for h in [2e-2, 1e-2, 5e-3, 2.5e-3]:
    ex = (wv - h * uv) / np.linalg.norm(wv - h * uv)
    ap = wv - h * PT - h**2 * (0.5 * (1 - cv**2) * wv + cv * PT)
    errs.append(np.linalg.norm(ex - ap))
rat = [errs[i] / errs[i + 1] for i in range(3)]
report("FD remainder ratio per halving ~ 8", all(7.5 < r < 8.5 for r in rat), str(np.round(rat, 3)))

# ---------------------------------------------------------------- (2) exact rescaling
for trial in range(5):
    m, n = rng.integers(3, 9, size=2)
    W = rng.standard_normal((m, n)); R = np.linalg.norm(W)
    u = rng.standard_normal((m, n)); ell = np.linalg.norm(u)
    for et in [1e-3, 0.3, 2.0, 50.0]:
        Wt = W - et * R * u / ell
        Wp = R * Wt / np.linalg.norm(Wt)
        eta_eff = et * R / ell
        Z = W - eta_eff * u
        # pure rescaling test: Wp = s Z with s = R/||Z|| > 0
        s = R / np.linalg.norm(Z)
        err = np.linalg.norm(Wp - s * Z) / R
        assert err < 1e-12 and s > 0, (err, s)
report("W+ = (R/||W-eta_eff u||) (W-eta_eff u), positive scalar, all eta", True)

# ---------------------------------------------------------------- (3) magnitude-alignment
h, et = sp.symbols("h eta", positive=True)
EA, ElA, El2 = sp.symbols("EA ElA El2", positive=True)
# base: E<g,u> = E[l A], E||u||^2 = E l^2 ; optimise eta*ElA - h eta^2/2 El2
obj_base = et * ElA - h * et**2 / 2 * El2
eta_b = sp.solve(sp.diff(obj_base, et), et)[0]
D_base = sp.simplify(obj_base.subs(et, eta_b))
report("D_base = (E[lA])^2/(2h E l^2)", sp.simplify(D_base - ElA**2 / (2 * h * El2)) == 0)
obj_norm = et * EA - h * et**2 / 2
eta_n = sp.solve(sp.diff(obj_norm, et), et)[0]
D_norm = sp.simplify(obj_norm.subs(et, eta_n))
report("D_norm = (EA)^2/(2h)", sp.simplify(D_norm - EA**2 / (2 * h)) == 0)
# iff condition: D_norm >= D_base  <=>  EA sqrt(El2) >= ElA  (both numerators positive)
# covariance form: ElA - EA*El <= EA (sqrt(El2) - El)  <=> ElA <= EA sqrt(El2). trivially equivalent.
# rho bound by Monte Carlo over many random distributions with A>=0, l in [lmin,lmax]
worst_lo, worst_hi, worst_rel = np.inf, 0.0, 0.0
for trial in range(2000):
    k = rng.integers(2, 6)
    p = rng.dirichlet(np.ones(k))
    lmin, lmax = sorted(rng.uniform(0.2, 3.0, size=2))
    if lmax / lmin < 1.0001:
        continue
    l = rng.uniform(lmin, lmax, size=k)
    l[0], l[1] = lmin, lmax
    A = rng.uniform(0, 2, size=k)  # A >= 0
    EA_ = p @ A; ElA_ = p @ (l * A); El2_ = p @ l**2
    if EA_ <= 0 or ElA_ <= 0:
        continue
    rho = lmax / lmin
    ratio = ElA_**2 / (EA_**2 * El2_)
    rel = abs(1 / ratio - 1)  # |D_norm - D_base|/D_base
    worst_lo = min(worst_lo, ratio * rho**2)
    worst_hi = max(worst_hi, ratio / rho**2)
    worst_rel = max(worst_rel, rel / (rho**2 - 1))
report("rho^-2 <= D_base/D_norm <= rho^2 with A>=0 (MC)", worst_lo >= 1 - 1e-12 and worst_hi <= 1 + 1e-12,
       f"min ratio*rho^2={worst_lo:.4f}, max ratio/rho^2={worst_hi:.4f}")
report("|D_norm-D_base|/D_base <= rho^2-1 with A>=0 (MC)", worst_rel <= 1 + 1e-12, f"max rel/(rho^2-1)={worst_rel:.4f}")
# the relative difference bound: D_base/D_norm = x in [rho^-2, rho^2]; |D_norm-D_base|/D_base = |1/x - 1|
# max over x of |1/x-1| is attained at x = rho^-2 giving rho^2 - 1 (vs 1 - rho^-2 at x = rho^2). rho^2-1 >= 1-rho^-2 always.
xs = sp.symbols("x", positive=True)
rho_s = sp.symbols("rho", positive=True)
report("rho^2-1 >= 1-rho^-2 for rho>=1 (difference = (rho^2-1)^2/rho^2)",
       sp.simplify((rho_s**2 - 1) - (1 - rho_s**-2) - (rho_s**2 - 1)**2 / rho_s**2) == 0)
# Counterexample WITHOUT A >= 0: two atoms, A = +1 with l = lmin, A = -1+delta with l = lmax: EA>0, E[lA] can be negative.
# A>=0 is needed because E[lA] can then be far below lmin EA (even negative); the Prop assumes E[lA]>0 but still
# ratio can exceed rho^2 without A>=0:
p_ = np.array([0.5, 0.5]); l_ = np.array([1.0, 2.0]); A_ = np.array([-1.0, 1.2])
EA_ = p_ @ A_; ElA_ = p_ @ (l_ * A_); El2_ = p_ @ l_**2
ratio = ElA_**2 / (EA_**2 * El2_); rho = 2.0
report("A>=0 is NEEDED: counterexample violates ratio <= rho^2", ratio > rho**2,
       f"EA={EA_:.2f}, E[lA]={ElA_:.2f}, ratio={ratio:.3f} > rho^2={rho**2}")

# ---------------------------------------------------------------- (4) theorem ingredients
# nuclear/spectral duality: |<w,u>| <= ||w||_S1 ||u||_Sinf, and NS5 ||u||_Sinf <= b_NS

def ns5(G, steps=5):
    a, b, c_ = (3.4445, -4.7750, 2.0315)
    X = G.astype(np.float64)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    X = X / (np.linalg.norm(X) + 1e-7)
    with np.errstate(all="ignore"):   # Accelerate BLAS emits spurious warnings on this Mac; values are checked finite below
        for _ in range(steps):
            A = X @ X.T
            X = a * X + (b * A + c_ * A @ A) @ X
    return X.T if tr else X


def phi5(s):
    a, b, c_ = (3.4445, -4.7750, 2.0315)
    for _ in range(5):
        s = a * s + b * s**3 + c_ * s**5
    return s


grid = np.linspace(1e-3, 1, 200001)
fg = phi5(grid)
worst = 0.0
for trial in range(200):
    m, n = 24, 12
    W = rng.standard_normal((m, n)); what = W / np.linalg.norm(W)
    C = rng.standard_normal((m, n))
    u = ns5(C)
    assert np.isfinite(u).all()
    s = np.linalg.svd(C / np.linalg.norm(C), compute_uv=False)
    smin = s[s > 1e-12].min()
    b_ns = fg[grid >= smin].max() if smin >= 1e-3 else fg.max()
    lhs = abs((what * u).sum())
    w_s1 = np.linalg.svd(what, compute_uv=False).sum()
    u_sinf = np.linalg.svd(u, compute_uv=False).max()
    assert lhs <= w_s1 * u_sinf + 1e-12
    assert u_sinf <= b_ns + 1e-6, (u_sinf, b_ns)
    worst = max(worst, lhs / (b_ns * w_s1))
    # tangential spectral bound ||P_T u||_Sinf <= b(1 + ||w||_S1 ||w||_Sinf)
    PTu_m = u - (what * u).sum() * what
    w_sinf = np.linalg.svd(what, compute_uv=False).max()
    assert np.linalg.svd(PTu_m, compute_uv=False).max() <= b_ns * (1 + w_s1 * w_sinf) + 1e-9
report("|<w,u>| <= b_NS ||w||_S1 and ||P_T u||_Sinf <= b(1+||w||_S1||w||_Sinf), NS5 random", True,
       f"max |<w,u>|/(b||w||_S1) = {worst:.3f}")

# optimised quadratic: max_eta eta S - eta^2/2 Lam = S_+^2/(2 Lam)
S, Lam, aa, bb, nu, GT, kap, trC, B = sp.symbols("S Lambda a b nu GT kappa trC B", positive=True)
obj = et * S - et**2 / 2 * Lam
eta_s = sp.solve(sp.diff(obj, et), et)[0]
report("max_eta (eta S - eta^2 Lam/2) = S^2/(2 Lam)", sp.simplify(obj.subs(et, eta_s) - S**2 / (2 * Lam)) == 0)
# factoring: (a GT - b nu)^2/(2 Lam) = a^2 GT^2/(2 Lam) (1 - b nu/(a GT))^2 ; nu = sqrt(kappa) trC/sqrt(B)
expr = (aa * GT - bb * sp.sqrt(kap) * trC / sp.sqrt(B))**2 / (2 * Lam)
BH = (bb / aa)**2 * kap * trC**2 / GT**2
expr2 = aa**2 * GT**2 / (2 * Lam) * (1 - sp.sqrt(BH / B))**2
report("Delta^* bound = Delta(inf) (1 - sqrt(B_MuonH/B))^2 with B_MuonH=(b/a)^2 kappa trC^2/GT^2",
       sp.simplify(expr - expr2) == 0)
# NOTE: Delta_lower(inf) here = a^2 (||G||^T)^2/(2 Lambda) -- it is NOT Muon's a^2||G||_S1^2/(2 b^2 Lambda_Muon).
# Lambda cancels in the ratio, so B_CBS = B_MuonH/(1-sqrt(kappa'))^2 does not depend on Lambda:
kp = sp.symbols("kappap", positive=True)
Bsol = sp.solve(sp.Eq((1 - sp.sqrt(BH / B))**2, kp), B)
report("B_CBS = B_MuonH/(1-sqrt(kappa'))^2, Lambda-free", any(sp.simplify(bs - BH / (1 - sp.sqrt(kp))**2) == 0 for bs in Bsol),
       str(Bsol))

# ---------------------------------------------------------------- (5) Lambda bound of the proof: sphere term
# second-order sphere term in progress: (eta_eff^2 l^2/R)[ (1/2)(1-c^2)<G,w> + c <G,PT u_hat> ] ; |.| <= (eta_eff^2/2) * S_sphere
# with S_sphere = (2 l^2/R)[ (1/2)|<G,w>| + ||G||_S1 ||PT u_hat||_Sinf ], ||PT u_hat||_Sinf <= b(1+||w||_S1||w||_Sinf)/l,
# l^2 <= r b^2, 1/l <= 1/(sqrt r a). So S_sphere <= (2 r b^2/R)[ (1/2)|<G,w>| + ||G||_S1 b (1+..)/(sqrt r a) ].
# The paper's Lambda uses b/a * ||G||_S1 (1+..) with NO 1/sqrt r : (r b^2/R)*(b/a)/l*... hmm: check which is right.
r_, bq, aq, Rq, Gw, G1, K = sp.symbols("r b a R Gw G1 K", positive=True)   # K = 1 + ||w||_S1||w||_Sinf
ell = sp.symbols("ell", positive=True)
sphere_abs = (2 * ell**2 / Rq) * (sp.Rational(1, 2) * Gw + G1 * bq * K / ell)
# worst case over ell in [sqrt r a, sqrt r b]: first term increasing in ell -> ell = sqrt r b ; second term = 2 ell G1 b K/R, increasing in ell -> sqrt r b
worst_sphere = sphere_abs.subs(ell, sp.sqrt(r_) * bq)
paper_sphere = (2 * r_ * bq**2 / Rq) * (sp.Rational(1, 2) * Gw + (bq / aq) * G1 * K)
# paper's term >= worst_sphere ? difference:
diff = sp.simplify(paper_sphere - worst_sphere)
print("   paper Lambda_sphere - tight worst-case over ell =", diff)
# paper's: 2 r b^2/R * (b/a) G1 K ; tight: 2 sqrt(r) b^2 G1 K / R. paper >= tight iff b sqrt(r)/a >= 1, true since b>=a, r>=1.
report("paper's sphere constant dominates the true worst case (valid but loose by sqrt(r) b/a)",
       sp.simplify(diff.subs({r_: 4, bq: 1.13, aq: 0.68, Rq: 1, Gw: 1, G1: 1, K: 2})) >= 0)

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
