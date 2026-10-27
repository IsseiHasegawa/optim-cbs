"""Numerical checks for the SOAP / KL-SOAP part (overleaf/paper_parts/v2/soap_klsoap.tex).

(a) frozen-denominator exact law  R(B) = (1 + kappa_{1,K} B_{P,H} / B)^{-1}  vs Monte Carlo
(b) joint-moment coefficient c_K (Theorem, signal regime) vs Monte Carlo B(1-R) at large B, general H, correlated coords
(c) rho_max bound |m|/sqrt(v) <= rho_max over heavy-tailed random histories; growth when beta1^2 >= beta2
(d) SOAP vs KL-SOAP population bases on a non-separable finite-support matrix distribution: rotated-l1 GNS of both
(e) separable second moment: SOAP and KL bases coincide (assert)

Run from anywhere:  python3 overleaf/experiments/v2/check_soap.py
Output: overleaf/experiments/v2/results/check_soap.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "cbs_emerging_opt"))
from cbs_opt.theory import CoordinateStats, coefficient, ema_weights, kappas  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "check_soap.json"
report: dict = {"script": "overleaf/experiments/v2/check_soap.py", "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z")}


def spd(rng, d, floor=0.2):
    A = rng.standard_normal((d, d))
    return A @ A.T / d + floor * np.eye(d)


# ----------------------------------------------------------------------------------------------
# (a) frozen denominator = preconditioned Euclidean: exact law vs Monte Carlo
# ----------------------------------------------------------------------------------------------
def check_frozen(seed=0, d=6, beta1=0.9, K=10, N=200_000):
    rng = np.random.default_rng(seed)
    P, H, Sigma = spd(rng, d), spd(rng, d), spd(rng, d)
    g = rng.standard_normal(d)
    Pinv = np.linalg.inv(P)
    L = np.linalg.cholesky(Sigma)
    w1 = ema_weights(beta1, K)
    kap = float((w1 ** 2).sum())
    assert abs(kap - kappas(beta1, beta1, K)["kappa1"]) < 1e-12
    align_inf = float(g @ Pinv @ g)
    energy_inf = float(g @ Pinv @ H @ Pinv @ g)
    B_PH = float(np.trace(Pinv @ H @ Pinv @ Sigma)) / energy_inf
    D_inf = align_inf ** 2 / (2 * energy_inf)
    rows = []
    for B in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
        R_exact = 1.0 / (1.0 + kap * B_PH / B)
        # history: K batch gradients, each g + L z / sqrt(B); filtered M = sum_k w1_k ghat_k
        Z = rng.standard_normal((N, K, d))
        E = Z @ L.T / np.sqrt(B)  # (N,K,d) batch-mean noise
        M = g[None, :] + np.einsum("k,nkd->nd", w1, E)
        U = M @ Pinv.T
        align = float((U @ g).mean())
        energy = float(np.einsum("nd,de,ne->n", U, H, U).mean())
        D_mc = align ** 2 / (2 * energy)
        R_mc = D_mc / D_inf
        rows.append({"B": B, "R_exact": R_exact, "R_mc": R_mc, "abs_err": abs(R_exact - R_mc)})
    # reductions
    red_HI = float(np.trace(Pinv @ Pinv @ Sigma) / (g @ Pinv @ Pinv @ g))  # H = I
    red_HP = float(np.trace(Pinv @ Sigma) / (g @ Pinv @ g))  # H = P
    red_PI = float(np.trace(Sigma) / (g @ g))  # P = I, H = I: Euclidean GNS
    # check the general formula reproduces these
    def B_gen(Pm, Hm):
        Pi = np.linalg.inv(Pm)
        return float(np.trace(Pi @ Hm @ Pi @ Sigma) / (g @ Pi @ Hm @ Pi @ g))
    assert abs(B_gen(P, np.eye(d)) - red_HI) < 1e-12
    assert abs(B_gen(P, P) - red_HP) < 1e-12
    assert abs(B_gen(np.eye(d), np.eye(d)) - red_PI) < 1e-12
    kappa_sat = 0.9
    return {
        "d": d, "beta1": beta1, "K": K, "N_histories": N, "kappa_1K": kap, "B_PH": B_PH,
        "max_abs_err_R": max(r["abs_err"] for r in rows), "rows": rows,
        "reduction_H_eq_I": red_HI, "reduction_H_eq_P": red_HP, "reduction_P_eq_I_H_eq_I_euclidean_gns": red_PI,
        "B_loc_0.9_exact": kappa_sat / (1 - kappa_sat) * kap * B_PH,
    }


# ----------------------------------------------------------------------------------------------
# (b) joint moments: c_K vs Monte Carlo B(1-R)
# ----------------------------------------------------------------------------------------------
def check_joint(beta1=0.9, beta2=0.98, K=20, N=400_000, seeds=(0, 1, 2)):
    mu = np.array([1.0, 0.5, -0.8, 2.0])
    d1 = np.array([0.45, 0.22, -0.3, 0.9])
    d2 = np.array([0.35, -0.2, 0.4, 0.8])
    assert np.all(np.abs(d1) + np.abs(d2) < np.abs(mu))  # fixed sign, bounded away from zero
    rng0 = np.random.default_rng(123)
    H = spd(rng0, 4)
    Sigma = np.outer(d1, d1) + np.outer(d2, d2)  # per-sample covariance (two independent Rademacher sources)
    stats = CoordinateStats(mu=mu, var=np.diag(Sigma), cov=Sigma, H=H)
    th = coefficient(stats, beta1, beta2, K, model="joint")
    th_pop = coefficient(stats, beta1, beta2, K, model="population")
    # current-batch-only, frozen incoming denominator: variance factor is the squared weight of the current batch, w_{1,0}^2.
    # theory.py's 'frozen' model uses the unnormalised convention (1-beta1)^2; with the bias-corrected weights of the paper
    # it is (1-beta1)^2/(1-beta1^K)^2.  Both are reported.
    th_frz_unnorm = coefficient(stats, beta1, beta2, K, model="frozen")
    w1, w2 = ema_weights(beta1, K), ema_weights(beta2, K)
    w10sq = float(w1[0] ** 2)
    frz_c = w10sq * th_frz_unnorm["variance_term"] / th_frz_unnorm["C_factor"]
    s = np.sign(mu)
    a = np.abs(mu).sum()
    q = float(s @ H @ s)
    D_inf = a ** 2 / (2 * q)
    rows = []
    small = []
    for B in [1, 2, 4, 8, 16, 64, 256, 1024, 4096]:
        vals, Rs = [], []
        for sd in seeds:
            rng = np.random.default_rng(1000 * sd + B)
            z1 = (2.0 * rng.binomial(B, 0.5, size=(N, K)) - B) / B
            z2 = (2.0 * rng.binomial(B, 0.5, size=(N, K)) - B) / B
            X = mu[None, None, :] + z1[..., None] * d1 + z2[..., None] * d2
            m = np.einsum("k,nkd->nd", w1, X)
            v = np.einsum("k,nkd->nd", w2, X ** 2)
            U = m / np.sqrt(v)
            align = float((U @ mu).mean())
            energy = float(np.einsum("nd,de,ne->n", U, H, U).mean())
            D = align ** 2 / (2 * energy)
            Rs.append(D / D_inf)
            vals.append(B * (1 - D / D_inf))
        if B >= 64:
            rows.append({"B": B, "B_times_1_minus_R_mean": float(np.mean(vals)), "B_times_1_minus_R_sd": float(np.std(vals, ddof=1))})
        else:
            small.append({"B": B, "R_mc_mean": float(np.mean(Rs)), "R_mc_sd": float(np.std(Rs, ddof=1))})
    tau = 0.9  # saturation level
    B_loc_observed = min(r["B"] for r in small + [{"B": rr["B"], "R_mc_mean": 1 - rr["B_times_1_minus_R_mean"] / rr["B"]} for rr in rows] if r["R_mc_mean"] >= tau)
    return {
        "mu": mu.tolist(), "H": H.tolist(), "Sigma": Sigma.tolist(), "beta": [beta1, beta2], "K": K, "N_histories": N,
        "c_K_joint": th["c"], "variance_term": th["variance_term"], "mean_shift_term": th["mean_shift_term"],
        "C_K": th["C_factor"], "M_K": th["M_factor"], "kappa_1K": th["kappa1"], "kappa_2K": th["kappa2"], "kappa_12K": th["kappa12"],
        "c_population_denominator": th_pop["c"],
        "c_frozen_incoming_denominator_biascorrected_w10sq": frz_c, "frozen_incoming_factor_w10sq": w10sq,
        "c_frozen_incoming_denominator_unnormalised_(1-beta1)^2": th_frz_unnorm["c"], "frozen_incoming_factor_(1-beta1)^2": (1 - beta1) ** 2,
        "rows": rows, "small_B_rows": small, "saturation_level_tau": tau,
        "B_loc_tau_observed_mc": int(B_loc_observed),
        "note": "B_loc is an observed Monte Carlo first crossing of R(B) >= tau on the grid, not a consequence of the expansion",
        "asymptotic_B_loc_as_tau_to_1_if_cK_positive": "c_K/(1-tau) (1+o(1)); here c_K<0 so B_loc stays bounded as tau->1",
        "C_K_le_kappa1_plus_kappa2": bool(th["C_factor"] <= th["kappa1"] + th["kappa2"] + 1e-15),
        "C_K_le_kappa1": bool(th["C_factor"] <= th["kappa1"] + 1e-15),
    }


def check_filter_inequalities():
    """C_K <= kappa_1K + kappa_2K always; stationary C <= kappa_1 whenever beta1 <= (1+2beta2)/(2+beta2) (proved); finite K scanned."""
    worst_fin = -np.inf
    worst_stat = -np.inf
    grid = np.linspace(0.05, 0.995, 60)
    for b1 in grid:
        for b2 in grid:
            kst = kappas(b1, b2, None)
            assert kst["C"] <= kst["kappa1"] + kst["kappa2"] + 1e-14
            assert kst["C"] >= -1e-14
            if b1 <= (1 + 2 * b2) / (2 + b2):
                worst_stat = max(worst_stat, kst["C"] - kst["kappa1"])
            for K in (2, 5, 20, 100):
                kf = kappas(b1, b2, K)
                assert kf["C"] <= kf["kappa1"] + kf["kappa2"] + 1e-14
                assert kf["C"] >= -1e-14
                if b1 <= b2:
                    worst_fin = max(worst_fin, kf["C"] - kf["kappa1"])
    # equal decays -> C = 0
    for b in (0.5, 0.9, 0.99):
        for K in (2, 10, None):
            assert abs(kappas(b, b, K)["C"]) < 1e-14
    return {"max_(C-kappa1)_stationary_under_proved_condition": float(worst_stat),
            "max_(C-kappa1)_finiteK_beta1_le_beta2_scanned": float(worst_fin), "C_zero_at_equal_decays": True}


# ----------------------------------------------------------------------------------------------
# (c) rho_max bound
# ----------------------------------------------------------------------------------------------
def rho_max_sq(beta1, beta2, K):
    w1, w2 = ema_weights(beta1, K), ema_weights(beta2, K)
    return float((w1 ** 2 / w2).sum())


def check_rho(beta1=0.9, beta2=0.98, K=200, N=100_000, seed=7):
    rng = np.random.default_rng(seed)
    w1, w2 = ema_weights(beta1, K), ema_weights(beta2, K)
    rho = np.sqrt(rho_max_sq(beta1, beta2, K))
    rho_stat = np.sqrt((1 - beta1) ** 2 / ((1 - beta2) * (1 - beta1 ** 2 / beta2)))
    X = rng.standard_t(2.5, size=(N, K))  # heavy tails, symmetric, zero mean
    X[: N // 2] += 0.3  # half the histories with a small mean (noise-dominated-with-signal)
    m = X @ w1
    v = (X ** 2) @ w2
    ratio = np.abs(m) / np.sqrt(v)
    growth = {str(k): float(np.sqrt(rho_max_sq(0.95, 0.9, k))) for k in (50, 100, 200, 400)}  # beta1^2 = .9025 > .9 = beta2
    growth_eq = {str(k): float(rho_max_sq(0.95, 0.9025, k)) for k in (100, 200, 400, 800)}  # beta1^2 == beta2: rho^2 linear in K
    # E u_i^2 at mu_i = 0: Gaussian limit (CLT as B -> infinity) and finite-B Rademacher / Student-t values, K=20, beta=(.9,.98)
    w1s, w2s = ema_weights(0.9, 20), ema_weights(0.98, 20)
    rng2 = np.random.default_rng(3)
    Zg = rng2.standard_normal((200_000, 20))
    eu2_gauss = float((((Zg @ w1s) ** 2) / ((Zg ** 2) @ w2s)).mean())
    eu2_rad = {}
    for B in (1, 4, 64):
        Zr = (2.0 * rng2.binomial(B, 0.5, size=(200_000, 20)) - B) / np.sqrt(B)
        eu2_rad[str(B)] = float((((Zr @ w1s) ** 2) / ((Zr ** 2) @ w2s)).mean())
    rho20sq = rho_max_sq(0.9, 0.98, 20)
    return {"beta": [beta1, beta2], "K": K, "N": N, "rho_max_K": float(rho), "rho_max_stationary": float(rho_stat),
            "max_observed_ratio": float(ratio.max()), "max_observed_over_bound": float(ratio.max() / rho),
            "bound_holds": bool(ratio.max() <= rho * (1 + 1e-12)),
            "rho_max_K_growth_when_beta1sq_gt_beta2_(0.95,0.9)": growth,
            "rho_max_K_sq_when_beta1sq_eq_beta2_(0.95,0.9025)_linear_in_K": growth_eq,
            "Eu2_at_mu0_gaussian_limit_K20_beta(.9,.98)": eu2_gauss, "Eu2_at_mu0_rademacher_K20_by_B": eu2_rad,
            "rho_K_sq_K20_beta(.9,.98)": float(rho20sq)}


# ----------------------------------------------------------------------------------------------
# (d),(e) SOAP vs KL-SOAP population bases
# ----------------------------------------------------------------------------------------------
def vecF(G):
    return G.flatten(order="F")


def kl_fixed_point(support, probs, iters=5000, tol=1e-13):
    """Idealised KL-Shampoo stationarity: A = (1/n) E[G B^{-1} G^T], Bm = (1/m) E[G^T A^{-1} G] (Lin et al.).
    Gauge freedom (A,Bm) -> (cA, Bm/c) fixed by tr(Bm) = n."""
    m, n = support[0].shape
    A, Bm = np.eye(m), np.eye(n)
    for it in range(iters):
        Bi = np.linalg.inv(Bm)
        A_new = sum(p * G @ Bi @ G.T for p, G in zip(probs, support)) / n
        Ai = np.linalg.inv(A_new)
        B_new = sum(p * G.T @ Ai @ G for p, G in zip(probs, support)) / m
        c = n / np.trace(B_new)
        B_new, A_new = B_new * c, A_new / c
        err = max(np.abs(A_new - A).max(), np.abs(B_new - Bm).max())
        A, Bm = A_new, B_new
        if err < tol:
            break
    return A, Bm, it, err


def soap_marginals(support, probs):
    EL = sum(p * G @ G.T for p, G in zip(probs, support))
    ER = sum(p * G.T @ G for p, G in zip(probs, support))
    return EL, ER


def eigbasis(Mx):
    vals, vecs = np.linalg.eigh((Mx + Mx.T) / 2)
    return vecs[:, ::-1], vals[::-1]


def rotated_gns(QL, QR, support, probs):
    m, n = support[0].shape
    Q = np.kron(QR, QL)  # column-major vec: Q^T vec(G) = vec(QL^T G QR)
    G0 = support[0]
    assert np.allclose(Q.T @ vecF(G0), vecF(QL.T @ G0 @ QR))
    vecs = np.stack([vecF(G) for G in support])  # (S, d)
    g = probs @ vecs
    Xi = (vecs * probs[:, None]).T @ vecs
    Sigma = Xi - np.outer(g, g)
    # elementwise reduction instead of a BLAS product: some NumPy/BLAS builds emit spurious overflow warnings for tiny matmuls
    diagQ = np.einsum("ij,ij->j", Sigma @ Q, Q)
    sigma_Q = np.sqrt(np.clip(diagQ, 0, None))
    mu_Q = Q.T @ g
    gns = float(sigma_Q.sum() ** 2 / np.abs(mu_Q).sum() ** 2)
    return {"sigma_Q_l1": float(sigma_Q.sum()), "mu_Q_l1": float(np.abs(mu_Q).sum()), "gns_Q1": gns}, Sigma, g


def basis_match(Q1, Q2):
    """Return max over columns of (1 - max_j |<q1_i, q2_j>|): zero iff the bases coincide up to signs and permutation."""
    Mx = np.abs(Q1.T @ Q2)
    return float((1 - Mx.max(axis=1)).max()), float((1 - Mx.max(axis=0)).max())


def check_bases_nonseparable():
    # m = n = 3 finite support, four rank-one matrices with correlated row/column factors, plus a common mean
    rng = np.random.default_rng(11)
    ls = [rng.standard_normal(3) for _ in range(4)]
    rs = [rng.standard_normal(3) for _ in range(4)]
    G_mean = 0.6 * rng.standard_normal((3, 3))
    support = [G_mean + np.outer(l, r) for l, r in zip(ls, rs)]
    probs = np.array([0.4, 0.3, 0.2, 0.1])
    EL, ER = soap_marginals(support, probs)
    QL_s, _ = eigbasis(EL)
    QR_s, _ = eigbasis(ER)
    A, Bm, it, err = kl_fixed_point(support, probs)
    QL_k, _ = eigbasis(A)
    QR_k, _ = eigbasis(Bm)
    soap, Sigma, g = rotated_gns(QL_s, QR_s, support, probs)
    kl, _, _ = rotated_gns(QL_k, QR_k, support, probs)
    d = Sigma.shape[0]
    ev = np.clip(np.linalg.eigvalsh(Sigma), 0, None)
    tr_sqrt = float(np.sqrt(ev).sum())
    # Sigma-eigenbasis (not Kronecker in general): noise term attains tr Sigma^{1/2}
    Qsig, _ = eigbasis(Sigma)
    sig_noise = float(np.sqrt(np.clip(np.diag(Qsig.T @ Sigma @ Qsig), 0, None)).sum())
    gns_sigbasis = float(sig_noise ** 2 / np.abs(Qsig.T @ g).sum() ** 2)
    # separability test: KL fixed point is not proportional to the marginals
    propL = np.linalg.norm(A / np.trace(A) - EL / np.trace(EL))
    propR = np.linalg.norm(Bm / np.trace(Bm) - ER / np.trace(ER))
    mismatchL = basis_match(QL_s, QL_k)
    mismatchR = basis_match(QR_s, QR_k)
    # random Kronecker bases: check lower bound and that SOAP/KL are not the minimiser of the noise term
    lb = tr_sqrt ** 2 / (d * float(g @ g))
    worst = []
    for _ in range(300):
        QL = np.linalg.qr(rng.standard_normal((3, 3)))[0]
        QR = np.linalg.qr(rng.standard_normal((3, 3)))[0]
        r, _, _ = rotated_gns(QL, QR, support, probs)
        assert r["sigma_Q_l1"] >= tr_sqrt - 1e-10
        assert r["gns_Q1"] >= lb - 1e-10
        worst.append(r["gns_Q1"])
    assert soap["gns_Q1"] >= lb and kl["gns_Q1"] >= lb
    return {
        "support_shape": [3, 3], "n_support": len(support), "probs": probs.tolist(), "kl_iters": int(it), "kl_err": float(err),
        "soap": soap, "klsoap": kl, "gns_ratio_KL_over_SOAP": kl["gns_Q1"] / soap["gns_Q1"],
        "tr_Sigma_half_(min_noise_term_over_all_orthogonal_Q)": tr_sqrt, "sigma_eigenbasis_noise_term": sig_noise,
        "sigma_eigenbasis_gns": gns_sigbasis, "lower_bound_trSigmaHalf^2/(d|g|^2)": lb,
        "random_kronecker_gns_min_max": [float(min(worst)), float(max(worst))],
        "KL_factor_vs_SOAP_marginal_normalised_fro_distance": [float(propL), float(propR)],
        "basis_mismatch_(L,R)_1-max_overlap": [mismatchL, mismatchR],
        "B_CBS_bound_0.9_soap": soap["gns_Q1"] / (1 - np.sqrt(0.9)) ** 2, "B_CBS_bound_0.9_klsoap": kl["gns_Q1"] / (1 - np.sqrt(0.9)) ** 2,
    }


def check_bases_separable():
    rng = np.random.default_rng(5)
    ls = [rng.standard_normal(3) for _ in range(3)]
    rs = [rng.standard_normal(3) for _ in range(3)]
    pl = np.array([0.5, 0.3, 0.2])
    pr = np.array([0.5, 0.3, 0.2])
    support, probs = [], []
    for i, l in enumerate(ls):
        for j, r in enumerate(rs):
            support.append(np.outer(l, r))
            probs.append(pl[i] * pr[j])
    probs = np.array(probs)
    # second moment is E[r r^T] (x) E[l l^T]: separable by independence
    EL, ER = soap_marginals(support, probs)
    A, Bm, it, err = kl_fixed_point(support, probs)
    QL_s, _ = eigbasis(EL)
    QR_s, _ = eigbasis(ER)
    QL_k, _ = eigbasis(A)
    QR_k, _ = eigbasis(Bm)
    mL, mR = basis_match(QL_s, QL_k), basis_match(QR_s, QR_k)
    assert max(mL) < 1e-7 and max(mR) < 1e-7, (mL, mR)
    propL = float(np.linalg.norm(A / np.trace(A) - EL / np.trace(EL)))
    propR = float(np.linalg.norm(Bm / np.trace(Bm) - ER / np.trace(ER)))
    assert propL < 1e-7 and propR < 1e-7
    soap, _, _ = rotated_gns(QL_s, QR_s, support, probs)
    kl, _, _ = rotated_gns(QL_k, QR_k, support, probs)
    assert abs(soap["gns_Q1"] - kl["gns_Q1"]) < 1e-8
    return {"kl_iters": int(it), "basis_mismatch_(L,R)": [mL, mR], "KL_factor_prop_to_marginal_distance": [propL, propR],
            "gns_soap": soap["gns_Q1"], "gns_klsoap": kl["gns_Q1"], "coincide": True}


if __name__ == "__main__":
    np.seterr(over="ignore", invalid="ignore", divide="ignore")  # spurious BLAS RuntimeWarnings on tiny matmuls (this build)
    t0 = time.time()
    report["a_frozen_denominator"] = check_frozen()
    print("(a) frozen: max |R_exact - R_mc| =", report["a_frozen_denominator"]["max_abs_err_R"])
    assert report["a_frozen_denominator"]["max_abs_err_R"] < 5e-3
    report["b_joint_moments"] = check_joint()
    b = report["b_joint_moments"]
    print("(b) joint: c_K =", b["c_K_joint"], "(var", b["variance_term"], "shift", b["mean_shift_term"], ") pop", b["c_population_denominator"], "frozen(w10^2)", b["c_frozen_incoming_denominator_biascorrected_w10sq"], "frozen((1-b1)^2)", b["c_frozen_incoming_denominator_unnormalised_(1-beta1)^2"])
    print("    small B:", [(r["B"], round(r["R_mc_mean"], 4), round(r["R_mc_sd"], 4)) for r in b["small_B_rows"]], "B_loc_obs", b["B_loc_tau_observed_mc"])
    print("    MC rows:", [(r["B"], round(r["B_times_1_minus_R_mean"], 4), round(r["B_times_1_minus_R_sd"], 4)) for r in report["b_joint_moments"]["rows"]])
    report["b_filter_inequalities"] = check_filter_inequalities()
    report["c_rho_max"] = check_rho()
    c = report["c_rho_max"]
    print("(c) rho:", c["rho_max_K"], c["max_observed_ratio"], c["bound_holds"], "Eu2 gauss", c["Eu2_at_mu0_gaussian_limit_K20_beta(.9,.98)"], "rad", c["Eu2_at_mu0_rademacher_K20_by_B"], "rho20^2", c["rho_K_sq_K20_beta(.9,.98)"], "eq-growth", c["rho_max_K_sq_when_beta1sq_eq_beta2_(0.95,0.9025)_linear_in_K"])
    assert report["c_rho_max"]["bound_holds"]
    report["d_bases_nonseparable"] = check_bases_nonseparable()
    print("(d) nonseparable: SOAP gns", report["d_bases_nonseparable"]["soap"]["gns_Q1"], "KL gns", report["d_bases_nonseparable"]["klsoap"]["gns_Q1"])
    report["e_bases_separable"] = check_bases_separable()
    print("(e) separable: coincide", report["e_bases_separable"]["coincide"])
    report["runtime_sec"] = time.time() - t0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1))
    print("wrote", OUT, "runtime", round(report["runtime_sec"], 1), "s")
