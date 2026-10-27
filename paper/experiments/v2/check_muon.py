"""Numerical checks for paper_parts/v2/muon.tex (agent T-MUON).

(a) Nesterov-momentum filter weights and kappa (finite K from zero, and stationary) vs direct simulation.
(b) NS5 gain constants a_NS(s_min)=min f, b_NS=max f on [s_min,1]; empirical singular values of NS5 outputs.
(c) Synthetic matrix problem (H=I quadratic): exact one-step optimised progress Delta*(B) by Monte Carlo for
    exact polar, NS5, Nesterov-momentum+polar; comparison with the bound-based curve and CBS.

Writes overleaf/experiments/v2/results/check_muon.json.  Runtime ~1-2 min on CPU.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "check_muon.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
rng = np.random.default_rng(0)
A_NS, B_NS, C_NS = 3.4445, -4.7750, 2.0315
results: dict = {}

# ------------------------------------------------------------------ (a) filter weights
def nesterov_weights(beta: float, K: int) -> np.ndarray:
    """Unnormalised lag weights of C_K=(1-b)g_K+b M_K, M from zero: w_0=1-b^2, w_k=(1-b)b^{k+1}, k=1..K-1."""
    w = np.empty(K)
    w[0] = 1 - beta ** 2
    for k in range(1, K):
        w[k] = (1 - beta) * beta ** (k + 1)
    return w


def kappa_nesterov(beta: float, K: int | None) -> float:
    if K is None:
        return (1 - beta ** 2) ** 2 + (1 - beta) * beta ** 4 / (1 + beta)
    num = (1 - beta ** 2) ** 2 + (1 - beta) ** 2 * beta ** 4 * (1 - beta ** (2 * (K - 1))) / (1 - beta ** 2)
    return num / (1 - beta ** (K + 1)) ** 2


def kappa_ema(beta: float, K: int | None) -> float:
    if K is None:
        return (1 - beta) / (1 + beta)
    return (1 - beta) / (1 + beta) * (1 - beta ** (2 * K)) / (1 - beta ** K) ** 2


def simulate_lag_weights(beta: float, K: int, nesterov: bool) -> np.ndarray:
    """Run the implemented recurrence on unit-impulse gradient sequences to read off lag weights."""
    w = np.zeros(K)
    for j in range(K):  # impulse at step j (0-based), read coefficient at step K-1
        M = 0.0
        C = 0.0
        for t in range(K):
            g = 1.0 if t == j else 0.0
            M = beta * M + (1 - beta) * g
            C = (1 - beta) * g + beta * M if nesterov else M
        w[K - 1 - j] = C
    return w


filt = {}
for beta in (0.9, 0.95):
    for K in (10, 50, 200):
        w_sim = simulate_lag_weights(beta, K, True)
        w_th = nesterov_weights(beta, K)
        assert np.allclose(w_sim, w_th, atol=1e-12), (beta, K)
        kap_sim = float((w_sim ** 2).sum() / w_sim.sum() ** 2)
        kap_th = kappa_nesterov(beta, K)
        assert abs(kap_sim - kap_th) < 1e-12
        w_sim_e = simulate_lag_weights(beta, K, False)
        kap_sim_e = float((w_sim_e ** 2).sum() / w_sim_e.sum() ** 2)
        assert abs(kap_sim_e - kappa_ema(beta, K)) < 1e-12
        filt[f"beta={beta},K={K}"] = {"kappa_nesterov": kap_th, "kappa_ema": kappa_ema(beta, K),
                                     "weight_sum_nesterov": float(w_sim.sum()), "max_abs_weight_err": float(np.abs(w_sim - w_th).max())}
    filt[f"beta={beta},stationary"] = {"kappa_nesterov": kappa_nesterov(beta, None), "kappa_ema": kappa_ema(beta, None),
                                       "effective_window_nesterov": 1 / kappa_nesterov(beta, None), "effective_window_ema": 1 / kappa_ema(beta, None)}
    assert abs(kappa_nesterov(beta, 400) - kappa_nesterov(beta, None)) < 1e-6 * kappa_nesterov(beta, None) * 10
results["filter"] = filt

# ------------------------------------------------------------------ (b) NS5 gain
def phi(s):
    return A_NS * s + B_NS * s ** 3 + C_NS * s ** 5


def f_ns5(s, steps: int = 5):
    x = np.asarray(s, dtype=np.float64)
    for _ in range(steps):
        x = phi(x)
    return x


grid = np.linspace(0, 1, 200001)
fg = f_ns5(grid)
gain = {}
for smin in (1e-3, 1e-2, 0.05, 0.1, 0.2, 0.3):
    m = grid >= smin
    gain[f"{smin:g}"] = {"a_NS": float(fg[m].min()), "b_NS": float(fg[m].max()), "ratio_sq": float((fg[m].max() / fg[m].min()) ** 2)}
gain["global_max_on_[0,1]"] = float(fg.max())
gain["f(1)"] = float(f_ns5(1.0))
gain["argmin_on_[0.1,1]"] = float(grid[grid >= 0.1][np.argmin(fg[grid >= 0.1])])
gain["argmax_on_[0,1]"] = float(grid[np.argmax(fg)])
# f is the NS5 output singular value for a normalised singular value s: check with random matrices
def ns5(G: np.ndarray, steps: int = 5) -> np.ndarray:
    X = np.ascontiguousarray(G, dtype=np.float64)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = np.ascontiguousarray(X.T)
    X = X / np.linalg.norm(X)  # implementation adds 1e-7 to the norm; omitted here for an exact comparison
    for _ in range(steps):
        A = X @ X.T
        Bm = B_NS * A + C_NS * A @ A
        X = A_NS * X + Bm @ X
    return X.T if transposed else X


def polar(G: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(G, full_matrices=False)
    return U @ Vt


emp = []
for _ in range(50):
    G = rng.standard_normal((32, 16)) * rng.uniform(0.2, 2.0, size=(1, 16))
    s = np.linalg.svd(G, compute_uv=False) / np.linalg.norm(G)
    out = np.linalg.svd(ns5(G), compute_uv=False)
    emp.append((s.min(), out.min(), out.max(), np.abs(np.sort(out) - np.sort(f_ns5(s))).max()))
emp = np.array(emp)
gain["random_matrix_check"] = {"min_normalised_sv": float(emp[:, 0].min()), "min_out_sv": float(emp[:, 1].min()),
                               "max_out_sv": float(emp[:, 2].max()), "max_abs_dev_from_f": float(emp[:, 3].max())}
assert emp[:, 3].max() < 1e-6
results["ns5_gain"] = gain

# ------------------------------------------------------------------ (c) synthetic matrix problem
def tr_sqrt(C: np.ndarray) -> float:
    ev = np.clip(np.linalg.eigvalsh((C + C.T) / 2), 0, None)
    return float(np.sqrt(ev).sum())


def exact_progress(G: np.ndarray, Us: np.ndarray):
    """Exact optimised one-step progress for H=I quadratic: [E<G,U>]_+^2 / (2 E||U||_F^2), with MC standard errors."""
    al = np.einsum("ij,nij->n", G, Us)
    en = np.einsum("nij,nij->n", Us, Us)
    a, e = al.mean(), en.mean()
    D = max(a, 0.0) ** 2 / (2 * e)
    # delta-method SE
    n = len(al)
    cov = np.cov(al, en)
    grad = np.array([2 * a / (2 * e), -a ** 2 / (2 * e ** 2)])
    se = float(np.sqrt(grad @ cov @ grad / n))
    return float(D), se, float(a), float(e)


def run_problem(m: int, n: int, rank: int, label: str, n_mc: int = 3000, K: int = 50, beta: float = 0.95):
    # signal G with prescribed spectrum (full rank or rank-deficient)
    Ug, _ = np.linalg.qr(rng.standard_normal((m, m)))
    Vg, _ = np.linalg.qr(rng.standard_normal((n, n)))
    svals = np.zeros(min(m, n))
    svals[:rank] = 1.0 / np.sqrt(np.arange(1, rank + 1))
    G = Ug[:, : min(m, n)] @ np.diag(svals) @ Vg[:, : min(m, n)].T
    # per-sample noise: E_xi = Cp^{1/2} Z, Z iid N(0,1) m x n  =>  C_row = n Cp,  C_col = tr(Cp) I_n
    cp_diag = np.exp(rng.uniform(np.log(0.05), np.log(1.5), size=m)) * 0.6
    Cp = np.diag(cp_diag)
    Cp_half = np.sqrt(Cp)
    C_row = n * Cp
    C_col = np.trace(Cp) * np.eye(n)
    nu_row, nu_col = tr_sqrt(C_row), tr_sqrt(C_col)
    nu1 = min(nu_row, nu_col)
    G_nuc = float(np.linalg.svd(G, compute_uv=False).sum())
    r = min(m, n)
    gns_s1 = nu1 ** 2 / G_nuc ** 2
    kapK = kappa_nesterov(beta, K)
    wK = nesterov_weights(beta, K)
    wK = wK / wK.sum()

    Bs = [2 ** k for k in range(0, 11)]
    curves = {"polar": [], "ns5": [], "nesterov_polar": []}
    smin_real = {"polar": 1.0, "ns5": 1.0, "nesterov_polar": 1.0}
    e_nuc = []
    noise_gain_log = {}
    for B in Bs:
        Z = rng.standard_normal((n_mc, m, n))
        E = np.einsum("ij,njk->nik", Cp_half, Z) / np.sqrt(B)  # batch-mean noise, exact for Gaussian per-sample noise
        Ghat = G[None] + E
        e_nuc.append(float(np.mean([np.linalg.svd(E[i], compute_uv=False).sum() for i in range(min(n_mc, 500))])))
        Up = np.stack([polar(Ghat[i]) for i in range(n_mc)])
        if rank < min(m, n):
            svn = np.stack([np.linalg.svd(Ghat[i], compute_uv=False) for i in range(200)])
            svn = svn / np.linalg.norm(Ghat[:200], axis=(1, 2))[:, None]
            noise_sv = svn[:, rank:]
            gains = f_ns5(noise_sv)
            out_tmp = {"normalised_noise_sv_min": float(noise_sv.min()), "normalised_noise_sv_max": float(noise_sv.max()),
                       "ns_gain_min": float(gains.min()), "ns_gain_max": float(gains.max())}
        else:
            out_tmp = None
        Un = np.stack([ns5(Ghat[i]) for i in range(n_mc)])
        sv = np.stack([np.linalg.svd(Ghat[i], compute_uv=False) for i in range(n_mc)])
        smin_real["ns5"] = min(smin_real["ns5"], float((sv.min(1) / np.linalg.norm(Ghat, axis=(1, 2))).min()))
        # Nesterov momentum: C = sum_k w_k Ghat_k over K iid batches (fresh Gaussian batch means)
        Zk = rng.standard_normal((n_mc, K, m, n))
        Ek = np.einsum("ij,nkjl->nkil", Cp_half, Zk) / np.sqrt(B)
        Ck = G[None, None] + Ek
        Cm = np.einsum("k,nkij->nij", wK, Ck)
        Um = np.stack([polar(Cm[i]) for i in range(n_mc)])
        for key, U in (("polar", Up), ("ns5", Un), ("nesterov_polar", Um)):
            D, se, a, e = exact_progress(G, U)
            curves[key].append({"B": B, "Delta": D, "se": se, "align": a, "energy": e})
        if out_tmp is not None:
            noise_gain_log[str(B)] = out_tmp
    # noise-free references
    ref = {"polar": exact_progress(G, polar(G)[None])[0], "ns5": exact_progress(G, ns5(G)[None])[0]}
    ref["nesterov_polar"] = ref["polar"]
    out = {"m": m, "n": n, "rank": rank, "G_nuclear": G_nuc, "nu_row": nu_row, "nu_col": nu_col, "nu1": nu1,
           "GNS_S1": gns_s1, "kappa_nesterov_K": kapK, "GNS_momentum": kapK * gns_s1, "r_min_mn": r,
           "E_noise_nuclear_MC": dict(zip([str(b) for b in Bs], e_nuc)),
           "jensen_bound_nuclear": {str(b): nu1 / np.sqrt(b) for b in Bs},
           "jensen_tightness_ratio": {str(b): e_nuc[i] / (nu1 / np.sqrt(b)) for i, b in enumerate(Bs)},
           "Delta_ref_noise_free": ref, "curves": {}}
    a_ns_real = float(f_ns5(np.linspace(max(smin_real["ns5"], 1e-6), 1, 20001)).min())
    b_ns_real = float(f_ns5(np.linspace(max(smin_real["ns5"], 1e-6), 1, 20001)).max())  # b on [s_min,1] as in the lemma
    b_ns_global = float(f_ns5(np.linspace(0, 1, 20001)).max())  # distribution-free bound on ||p_NS||_{S_inf}
    out["ns5_realised_smin"] = smin_real["ns5"]
    out["ns5_a_b_realised"] = [a_ns_real, b_ns_real]
    out["ns5_b_global"] = b_ns_global
    out["ns5_noise_direction_gains"] = noise_gain_log
    # large-B extrapolation of the NS gain on noise directions (Gaussian noise; normalised s.v. scale like 1/sqrt(B))
    if rank < min(m, n):
        ext = {}
        for Bx in (1e4, 1e6, 1e8):
            Zx = rng.standard_normal((50, m, n))
            Ex = np.einsum("ij,njk->nik", Cp_half, Zx) / np.sqrt(Bx)
            Gx = G[None] + Ex
            svx = np.stack([np.linalg.svd(Gx[i], compute_uv=False) for i in range(50)]) / np.linalg.norm(Gx, axis=(1, 2))[:, None]
            gx = f_ns5(svx[:, rank:])
            ext[f"{Bx:.0e}"] = {"normalised_noise_sv_max": float(svx[:, rank:].max()), "ns_gain_min": float(gx.min()), "ns_gain_max": float(gx.max())}
        out["ns5_noise_direction_gains_largeB"] = ext
    for key, cur in curves.items():
        if key == "polar":
            a_g, b_g, kap = 1.0, 1.0, 1.0
        elif key == "ns5":
            a_g, b_g, kap = a_ns_real, b_ns_real, 1.0
        else:
            a_g, b_g, kap = 1.0, 1.0, kapK
        gns = (b_g / a_g) ** 2 * kap * gns_s1
        Dinf_bnd = a_g ** 2 * G_nuc ** 2 / (2 * b_g ** 2 * r)
        rows = []
        viol = 0.0
        min_ratio, min_margin_se = np.inf, np.inf
        for c in cur:
            B = c["B"]
            R = c["Delta"] / ref[key]
            bnd_abs = Dinf_bnd * max(1 - np.sqrt(gns / B), 0) ** 2
            rows.append({**c, "R": R, "bound_abs": bnd_abs, "bound_curve": max(1 - np.sqrt(gns / B), 0) ** 2})
            viol = max(viol, bnd_abs - (c["Delta"] + 3 * c["se"]))
            if bnd_abs > 0:
                min_ratio = min(min_ratio, c["Delta"] / bnd_abs)
                min_margin_se = min(min_margin_se, (c["Delta"] - bnd_abs) / c["se"])
        assert viol <= 0, (key, viol)  # absolute lower bound must hold (3 SE tolerance)
        Rs = np.array([rw["R"] for rw in rows])
        B90 = next((rw["B"] for rw in rows if rw["R"] >= 0.9), None)
        B_cbs_bnd = gns / (1 - np.sqrt(0.9)) ** 2
        out["curves"][key] = {"GNS": gns, "a_NS": a_g, "b_NS": b_g, "kappa": kap, "Delta_inf_bound": Dinf_bnd,
                              "B90_loc_first_crossing": B90, "B_CBS_bound_0.9": B_cbs_bnd,
                              "ratio_B90loc_over_Bcbs_bnd": (B90 / B_cbs_bnd) if B90 else None,
                              "R_at_Bmax": float(Rs[-1]), "max_abs_bound_violation": float(viol),
                              "min_ratio_Delta_over_bound": (float(min_ratio) if np.isfinite(min_ratio) else None),
                              "min_margin_in_SE": (float(min_margin_se) if np.isfinite(min_margin_se) else None), "rows": rows}
    return out


t0 = time.time()
results["problem_fullrank"] = run_problem(32, 16, 16, "full-rank signal")
results["problem_rank4"] = run_problem(32, 16, 4, "rank-4 signal", n_mc=1500)
results["runtime_sec"] = time.time() - t0

with open(OUT, "w") as fh:
    json.dump(results, fh, indent=1)

# ------------------------------------------------------------------ report
print("== (a) Nesterov kappa ==")
for k, v in filt.items():
    print(f"  {k}: {v}")
print("== (b) NS5 gains ==")
for k, v in gain.items():
    print(f"  s_min={k}: {v}")
for key in ("problem_fullrank", "problem_rank4"):
    p = results[key]
    print(f"== (c) {key}: m={p['m']} n={p['n']} rank={p['rank']} ||G||_*={p['G_nuclear']:.4f} nu1={p['nu1']:.4f} "
          f"GNS_S1={p['GNS_S1']:.4f} kappa_K={p['kappa_nesterov_K']:.4f} realised s_min={p['ns5_realised_smin']:.4g} a,b={p['ns5_a_b_realised']}")
    print("   Jensen tightness E||E||_*/bound:", {b: round(v, 3) for b, v in p["jensen_tightness_ratio"].items()})
    print("   b_global", p["ns5_b_global"], "noise-direction NS gains:", p.get("ns5_noise_direction_gains", {}).get("1024"), p.get("ns5_noise_direction_gains_largeB"))
    for name, c in p["curves"].items():
        print(f"   {name:15s} GNS={c['GNS']:.4f} B90loc={c['B90_loc_first_crossing']} Bcbs_bnd(.9)={c['B_CBS_bound_0.9']:.1f} "
              f"ratio={c['ratio_B90loc_over_Bcbs_bnd']} R(Bmax)={c['R_at_Bmax']:.4f} viol={c['max_abs_bound_violation']:.2e} "
              f"minDelta/bound={c['min_ratio_Delta_over_bound']} minMarginSE={c['min_margin_in_SE']}")
        print("      B    :", [rw["B"] for rw in c["rows"]])
        print("      R    :", [round(rw["R"], 4) for rw in c["rows"]])
        print("      bound:", [round(rw["bound_curve"], 4) for rw in c["rows"]])
print(f"runtime {results['runtime_sec']:.1f}s -> {OUT}")
