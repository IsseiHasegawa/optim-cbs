"""Numerical checks for the MuonH part (overleaf/paper_parts/v2/muonh.tex).

(a) sympy verification of the second-order expansion of the Hyperball retracted step
    W+ = R (w - eta u)/||w - eta u||,  ||w|| = ||u|| = 1, c = <w,u>:
    W+/R = w - eta P_T u - eta^2 [ (1/2)(1-c^2) w + c P_T u ] + O(eta^3).
(b) Frobenius-norm fluctuation of the NS5 output on random full-rank matrices and on
    rank-4 signal + Gaussian noise/sqrt(B) matrices.
(c) Scale-invariant layer: exact polar Muon vs MuonH (true retracted step, true loss):
    optimised one-step progress must coincide for every B (same batches).
    Also NS5-based directions, where ||u||_F fluctuates, so the two differ slightly.
(d) Non-scale-invariant quadratic layer with a radial gradient component: Muon vs MuonH
    difference and the radial contamination term.
Writes overleaf/experiments/v2/results/check_muonh.json.  Runtime: well under 3 minutes on CPU.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import sympy as sp
import torch

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "check_muonh.json")
res: dict = {}
t0 = time.time()

# ----------------------------------------------------------------------------------------------
# (a) symbolic second-order expansion of the retraction
# ----------------------------------------------------------------------------------------------
eta = sp.symbols("eta", real=True)
u1, u2, u3 = sp.symbols("u1 u2 u3", real=True)
w = sp.Matrix([1, 0, 0])                       # unit vector (any unit vector after rotation)
u = sp.Matrix([u1, u2, u3])
unit = {u3: sp.sqrt(1 - u1**2 - u2**2)}        # enforce ||u|| = 1
c = (w.T * u)[0]
step = (w - eta * u) / sp.sqrt(((w - eta * u).T * (w - eta * u))[0])
step = step.subs(unit)
series = step.applyfunc(lambda e: sp.series(e, eta, 0, 3).removeO())
PTu = (u - c * w).subs(unit)
cs = c.subs(unit)
predicted = (w - eta * PTu - eta**2 * (sp.Rational(1, 2) * (1 - cs**2) * w + cs * PTu))
diff = (series - predicted).applyfunc(lambda e: sp.simplify(sp.expand(e)))
res["a_sympy_second_order_residual"] = [str(d) for d in diff]
assert all(d == 0 for d in diff), diff
# numeric finite-difference confirmation of the expansion
rng = np.random.default_rng(0)
wv = rng.standard_normal(5); wv /= np.linalg.norm(wv)
uv = rng.standard_normal(5); uv /= np.linalg.norm(uv)
cv = wv @ uv
PT_uv = uv - cv * wv
errs = []
for h in [1e-2, 5e-3, 2.5e-3]:
    exact = (wv - h * uv) / np.linalg.norm(wv - h * uv)
    approx = wv - h * PT_uv - h**2 * (0.5 * (1 - cv**2) * wv + cv * PT_uv)
    errs.append(float(np.linalg.norm(exact - approx)))
res["a_numeric_remainder_norms_h"] = [1e-2, 5e-3, 2.5e-3]
res["a_numeric_remainder_norms"] = errs
ratios = [errs[i] / errs[i + 1] for i in range(2)]
res["a_numeric_remainder_ratio_per_halving"] = ratios  # ~8 for an O(h^3) remainder
assert all(6.5 < r < 9.5 for r in ratios), ratios

# ----------------------------------------------------------------------------------------------
# NS5 (float32 as in the precision-control arm; coefficients from KellerJordan/Muon)
# ----------------------------------------------------------------------------------------------
def ns5(G: torch.Tensor, steps: int = 5, dtype=torch.float32) -> torch.Tensor:
    a, b, c_ = (3.4445, -4.7750, 2.0315)
    X = G.to(dtype)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        Bm = b * A + c_ * A @ A
        X = a * X + Bm @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


def polar(G: torch.Tensor) -> torch.Tensor:
    U, S, Vh = torch.linalg.svd(G, full_matrices=False)
    return U @ Vh


# ----------------------------------------------------------------------------------------------
# (b) NS5 Frobenius-norm fluctuation
# ----------------------------------------------------------------------------------------------
torch.manual_seed(0)
m, n = 64, 32
r = min(m, n)
nrep = 400
stats = {}
norms = torch.stack([ns5(torch.randn(m, n)).norm() / math.sqrt(r) for _ in range(nrep)])
stats["gaussian_full_rank"] = dict(mean=norms.mean().item(), std=norms.std().item(), min=norms.min().item(), max=norms.max().item())
Gsig = torch.randn(m, 4) @ torch.randn(4, n) / math.sqrt(4)
Gsig = Gsig / Gsig.norm() * math.sqrt(m * n)      # unit RMS entries
for B in [1, 16, 256]:
    nb = torch.stack([ns5(Gsig + torch.randn(m, n) / math.sqrt(B)).norm() / math.sqrt(r) for _ in range(nrep)])
    stats[f"rank4_plus_noise_B{B}"] = dict(mean=nb.mean().item(), std=nb.std().item(), min=nb.min().item(), max=nb.max().item())
# exact polar is deterministic in norm:
pn = torch.stack([polar(Gsig + torch.randn(m, n)).norm() / math.sqrt(r) for _ in range(50)])
stats["exact_polar_full_rank"] = dict(mean=pn.mean().item(), std=pn.std().item())
assert pn.std().item() < 1e-10
res["b_ns5_frobenius_norm_over_sqrt_r"] = stats


# ----------------------------------------------------------------------------------------------
# helpers for one-step optimised progress
# ----------------------------------------------------------------------------------------------
def optimise_eta(progress_fn, etas: np.ndarray):
    """progress_fn(eta) -> mean progress over batches; coarse grid + local golden refinement."""
    vals = np.array([progress_fn(float(e)) for e in etas])
    j = int(np.argmax(vals))
    lo = etas[max(j - 1, 0)]
    hi = etas[min(j + 1, len(etas) - 1)]
    # golden-section refinement on [lo, hi]
    gr = (math.sqrt(5) - 1) / 2
    a_, b_ = float(lo), float(hi)
    x1 = b_ - gr * (b_ - a_)
    x2 = a_ + gr * (b_ - a_)
    f1, f2 = progress_fn(x1), progress_fn(x2)
    for _ in range(40):
        if f1 < f2:
            a_, x1, f1 = x1, x2, f2
            x2 = a_ + gr * (b_ - a_)
            f2 = progress_fn(x2)
        else:
            b_, x2, f2 = x2, x1, f1
            x1 = b_ - gr * (b_ - a_)
            f1 = progress_fn(x1)
    xbest = (a_ + b_) / 2
    return float(max(vals.max(), progress_fn(xbest))), float(xbest)


# ----------------------------------------------------------------------------------------------
# (c) scale-invariant layer: logits = tau * W x / ||W x||, cross-entropy
# ----------------------------------------------------------------------------------------------
torch.manual_seed(1)
n_in, n_cls, N = 32, 16, 4096
tau = 8.0
X = torch.randn(N, n_in)
Wstar = torch.randn(n_cls, n_in)
with torch.no_grad():
    y = torch.argmax(X @ Wstar.T + 0.5 * torch.randn(N, n_cls), dim=1)
W0 = 0.3 * Wstar + torch.randn(n_cls, n_in)   # a point away from the teacher
R = W0.norm().item()


def loss_si(W: torch.Tensor, idx=None) -> torch.Tensor:
    Xi, yi = (X, y) if idx is None else (X[idx], y[idx])
    z = Xi @ W.T
    z = tau * z / z.norm(dim=1, keepdim=True)
    return torch.nn.functional.cross_entropy(z, yi)


def grad_si(W: torch.Tensor, idx=None) -> torch.Tensor:
    Wg = W.clone().requires_grad_(True)
    return torch.autograd.grad(loss_si(Wg, idx), Wg)[0]


# sanity: scale invariance and <W, grad> = 0
L0 = loss_si(W0).item()
assert abs(loss_si(2.5 * W0).item() - L0) < 1e-10
Gfull = grad_si(W0)
res["c_radial_gradient_scale_invariant"] = float((W0 * Gfull).sum().item())
assert abs(res["c_radial_gradient_scale_invariant"]) < 1e-9

etas = np.logspace(-4, 2.5, 60)


def run_scale_invariant(direction_fn, Bs, nbatch):
    out = {}
    # noise-free reference
    u_inf = direction_fn(Gfull)

    def prog_muon_inf(e):
        return L0 - loss_si(W0 - e * u_inf).item()

    def prog_muonh_inf(e):
        Wt = W0 - e * R * u_inf / u_inf.norm()
        return L0 - loss_si(R * Wt / Wt.norm()).item()

    D_inf_muon, _ = optimise_eta(prog_muon_inf, etas)
    D_inf_muonh, _ = optimise_eta(prog_muonh_inf, etas)
    out["D_inf_muon"], out["D_inf_muonh"] = D_inf_muon, D_inf_muonh
    out["per_B"] = {}
    for B in Bs:
        g = torch.Generator().manual_seed(100 + B)
        us = []
        for _ in range(nbatch):
            idx = torch.randint(0, N, (B,), generator=g)
            us.append(direction_fn(grad_si(W0, idx)))
        us = torch.stack(us)
        ell = us.flatten(1).norm(dim=1)

        def prog_muon(e):
            return float(np.mean([L0 - loss_si(W0 - e * u_).item() for u_ in us]))

        def prog_muonh(e):
            vals = []
            for u_, l_ in zip(us, ell):
                Wt = W0 - e * R * u_ / l_
                vals.append(L0 - loss_si(R * Wt / Wt.norm()).item())
            return float(np.mean(vals))

        Dm, em = optimise_eta(prog_muon, etas)
        Dh, eh = optimise_eta(prog_muonh, etas)
        out["per_B"][str(B)] = dict(D_muon=Dm, D_muonh=Dh, R_muon=Dm / D_inf_muon, R_muonh=Dh / D_inf_muonh,
                                     eta_muon=em, eta_muonh=eh, ell_mean=ell.mean().item(), ell_std=ell.std().item(),
                                     ell_min=ell.min().item(), ell_max=ell.max().item())
    return out


Bs = [1, 4, 16, 64, 256]
c_polar = run_scale_invariant(polar, Bs, nbatch=96)
c_ns5 = run_scale_invariant(lambda G: ns5(G), Bs, nbatch=96)
res["c_scale_invariant_exact_polar"] = c_polar
res["c_scale_invariant_ns5"] = c_ns5
res["c_R"] = R
res["c_sqrt_r_over_R"] = math.sqrt(n_cls) / R
res["c_eta_ratio_muonh_over_muon_exact_polar"] = {B: v["eta_muonh"] / v["eta_muon"] for B, v in c_polar["per_B"].items()}
# Prop. (scale-invariant layer): eta*_MuonH = eta*_Muon * sqrt(r)/R exactly when ||u||_F = sqrt(r) is deterministic
for B, ratio in res["c_eta_ratio_muonh_over_muon_exact_polar"].items():
    assert abs(ratio - math.sqrt(n_cls) / R) < 1e-6 * math.sqrt(n_cls) / R, (B, ratio)
res["c_max_abs_R_diff_exact_polar"] = max(abs(v["R_muon"] - v["R_muonh"]) for v in c_polar["per_B"].values())
res["c_max_abs_R_diff_ns5"] = max(abs(v["R_muon"] - v["R_muonh"]) for v in c_ns5["per_B"].values())
res["c_max_rel_D_diff_exact_polar"] = max(abs(v["D_muon"] - v["D_muonh"]) / v["D_muon"] for v in c_polar["per_B"].values())
res["c_max_rel_D_diff_ns5"] = max(abs(v["D_muon"] - v["D_muonh"]) / v["D_muon"] for v in c_ns5["per_B"].values())
# exact polar: the two optimised progresses coincide (same batches, deterministic ||u||_F = sqrt r)
assert res["c_max_rel_D_diff_exact_polar"] < 1e-6, res["c_max_rel_D_diff_exact_polar"]
# NS5 bound from the paper: |D_norm - D_base|/D_base <= (rho+1)(rho-1), rho = ell_max/ell_min (requires A>=0; report only)
res["c_ns5_rho_bound_check"] = {B: dict(rel_diff=abs(v["D_muon"] - v["D_muonh"]) / v["D_muon"],
                                        bound=(v["ell_max"] / v["ell_min"]) ** 2 - 1)
                                for B, v in c_ns5["per_B"].items()}

# ----------------------------------------------------------------------------------------------
# (d) non-scale-invariant quadratic layer with a radial gradient component
#     L(W) = 1/2 ||W - W*||_F^2, H = I, per-sample gradient G + noise with row covariance C_row.
# ----------------------------------------------------------------------------------------------
torch.manual_seed(2)
mq, nq = 24, 12
rq = min(mq, nq)
Wq = torch.randn(mq, nq)
Rq = Wq.norm().item()
what = Wq / Rq
Tdir = torch.randn(mq, nq)
Tdir = Tdir - (Tdir * what).sum() * what      # tangent direction
Tdir = Tdir / Tdir.norm()
Crow_sqrt = torch.linalg.cholesky(torch.diag(torch.linspace(0.2, 3.0, mq)))   # non-isotropic row covariance
noise_scale = 1.0


def quad_case(radial_coeff: float, Bs, nbatch=400):
    G = 1.0 * Tdir + radial_coeff * what          # population gradient with prescribed radial part
    Wstar_q = Wq - G                              # so that grad = W - W* = G at Wq
    L0q = 0.5 * (Wq - Wstar_q).norm() ** 2

    def loss_q(Wm):
        return 0.5 * (Wm - Wstar_q).norm() ** 2

    out = dict(radial_gradient=float((what * G).sum()), G_nuc=float(torch.linalg.matrix_norm(G, "nuc")),
               G_nuc_tangential_signal=float(torch.linalg.matrix_norm(G, "nuc") - abs((what * G).sum()) * torch.linalg.matrix_norm(what, "nuc")),
               what_nuc=float(torch.linalg.matrix_norm(what, "nuc")),
               rho_w=float(abs((what * G).sum()) * torch.linalg.matrix_norm(what, "nuc")))
    u_inf = polar(G)
    etas_q = np.logspace(-3, 2, 50)

    def pm_inf(e):
        return float(L0q - loss_q(Wq - e * u_inf))

    def ph_inf(e):
        Wt = Wq - e * Rq * u_inf / u_inf.norm()
        return float(L0q - loss_q(Rq * Wt / Wt.norm()))

    out["D_inf_muon"], _ = optimise_eta(pm_inf, etas_q)
    out["D_inf_muonh"], _ = optimise_eta(ph_inf, etas_q)
    out["per_B"] = {}
    g = torch.Generator().manual_seed(7)
    for B in Bs:
        E = noise_scale * (Crow_sqrt @ torch.randn(nbatch, mq, nq, generator=g)) / math.sqrt(B)
        us = torch.stack([polar(G + E[i]) for i in range(nbatch)])
        radial_term = float(((what * G).sum() * (us * what).sum(dim=(1, 2))).mean())   # E <w,G><w,u>

        def pm(e):
            return float((L0q - 0.5 * ((Wq - e * us) - Wstar_q).flatten(1).norm(dim=1) ** 2).mean())

        def ph(e):
            Wt = Wq - e * Rq * us / math.sqrt(rq)
            Wp = Rq * Wt / Wt.flatten(1).norm(dim=1)[:, None, None]
            return float((L0q - 0.5 * (Wp - Wstar_q).flatten(1).norm(dim=1) ** 2).mean())

        Dm, em = optimise_eta(pm, etas_q)
        Dh, eh = optimise_eta(ph, etas_q)
        out["per_B"][str(B)] = dict(D_muon=Dm, D_muonh=Dh, R_muon=Dm / out["D_inf_muon"], R_muonh=Dh / out["D_inf_muonh"],
                                     E_radial_term=radial_term,
                                     E_align_full=float((G * us).sum(dim=(1, 2)).mean()),
                                     E_align_tangent=float(((G - (what * G).sum() * what) * us).sum(dim=(1, 2)).mean()))
    return out


res["d_quadratic_radial_zero"] = quad_case(0.0, Bs)
res["d_quadratic_radial_pos"] = quad_case(1.0, Bs)
res["d_quadratic_radial_neg"] = quad_case(-1.0, Bs)
# With zero radial gradient the tangential alignment equals the full alignment; with a radial gradient
# Muon's first-order alignment exceeds MuonH's tangential alignment by exactly E<w,G><w,u> (the radial term).
# The radial term E<w,G><w,u> is NOT sign-determined by <w,G> (polar factors are not monotone in that
# sense); the theorem only bounds its magnitude by |<w,G>| ||w||_{S1} b_NS (b_NS = 1 for exact polar).
for key in ["d_quadratic_radial_zero", "d_quadratic_radial_pos", "d_quadratic_radial_neg"]:
    for B, v in res[key]["per_B"].items():
        assert abs((v["E_align_full"] - v["E_align_tangent"]) - v["E_radial_term"]) < 1e-9
        assert abs(v["E_radial_term"]) <= res[key]["rho_w"] + 1e-12
res["d_radial_term_sign_follows_radial_gradient"] = {
    key: all((v["E_radial_term"] > 0) == (res[key]["radial_gradient"] > 0) for v in res[key]["per_B"].values())
    for key in ["d_quadratic_radial_pos", "d_quadratic_radial_neg"]}
res["runtime_sec"] = time.time() - t0
with open(OUT, "w") as f:
    json.dump(res, f, indent=1)

print("(a) sympy residual:", res["a_sympy_second_order_residual"], "| FD remainder ratios:", [round(x, 2) for x in ratios])
print("(b) NS5 ||p||_F/sqrt(r):")
for k, v in stats.items():
    print(f"   {k:28s} " + " ".join(f"{kk}={vv:.4f}" for kk, vv in v.items()))
print("(c) scale-invariant layer, exact polar: max rel |D_muon-D_muonh|/D =", f"{res['c_max_rel_D_diff_exact_polar']:.2e}", "R=", round(R, 4), "sqrt(r)/R=", round(math.sqrt(n_cls)/R, 6), "eta ratios:", {B: round(x, 6) for B, x in res['c_eta_ratio_muonh_over_muon_exact_polar'].items()})
for B, v in c_polar["per_B"].items():
    print(f"   B={B:>4s} R_muon={v['R_muon']:.4f} R_muonh={v['R_muonh']:.4f} ell={v['ell_mean']:.4f}+-{v['ell_std']:.1e}")
print("(c) scale-invariant layer, NS5: max rel diff =", f"{res['c_max_rel_D_diff_ns5']:.2e}")
for B, v in c_ns5["per_B"].items():
    print(f"   B={B:>4s} R_muon={v['R_muon']:.4f} R_muonh={v['R_muonh']:.4f} ell/sqrt(r)={v['ell_mean']/math.sqrt(n_cls):.4f}+-{v['ell_std']/math.sqrt(n_cls):.1e} "
          f"rel_diff={res['c_ns5_rho_bound_check'][B]['rel_diff']:.2e} bound={res['c_ns5_rho_bound_check'][B]['bound']:.2e}")
print("(d) quadratic layer:")
for key in ["d_quadratic_radial_zero", "d_quadratic_radial_pos", "d_quadratic_radial_neg"]:
    d = res[key]
    print(f"   {key}: <w,G>={d['radial_gradient']:+.3f} rho_w={d['rho_w']:.3f} ||G||_S1={d['G_nuc']:.4f} ||G||^T_S1={d['G_nuc_tangential_signal']:.4f} D_inf muon={d['D_inf_muon']:.4f} muonh={d['D_inf_muonh']:.4f}")
    for B, v in d["per_B"].items():
        print(f"      B={B:>4s} D_muon={v['D_muon']:.4f} D_muonh={v['D_muonh']:.4f} R_muon={v['R_muon']:.4f} R_muonh={v['R_muonh']:.4f} E<w,G><w,u>={v['E_radial_term']:+.4f}")
print(f"runtime {res['runtime_sec']:.1f}s -> {OUT}")
