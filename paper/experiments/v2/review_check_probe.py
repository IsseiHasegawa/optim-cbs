#!/usr/bin/env python3
"""Reviewer re-analysis (R-EXP) of results/probe_main.json produced by exp_checkpoint_probe.py.

Cheap checks only (no re-run of the 390 s probe):
  A. kappa factors recomputed independently (EMA closed form; Nesterov by impulse response of the implemented recurrence).
  B. bound-based / exact-law B90 recomputed from the stored GNS and constants; table numbers of experiments.tex.
  C. B90 recomputed from the stored R_eval curves; bootstrap CIs recomputed from the raw held-out decreases,
     plus bootstrap CIs of the momentum ratios sign/Signum and Muon0/Muon (not reported in the tex).
  D. From the saved checkpoint + regenerated data (CPU, ~1 min): per-sample statistics recomputed, erf crossings
     recomputed, Hutchinson tr(H) and E[u_B^T H u_B] for sign/Signum at several B (tests the "diagonal-H" explanation),
     composite-scaled nuclear GNS (Muon c_l factors), and the batch-learned-basis SOAP rule's OWN B->infinity reference.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
spec = importlib.util.spec_from_file_location("probe", HERE / "exp_checkpoint_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

d = json.loads((RES / "probe_main.json").read_text())
cfg = d["config"]; K = cfg["K"]; Bs = cfg["B_grid"]
out = {}
t0 = time.time()


def section(s):
    print(f"\n===== {s} =====")


# ------------------------------------------------------------------------------------------------------- A. kappas
section("A. kappa factors")
beta = cfg["beta_signum"]
w_ema = np.array([(1 - beta) * beta ** k for k in range(K)]); w_ema /= w_ema.sum()
k_ema = float((w_ema ** 2).sum())
k_ema_closed = (1 - beta) / (1 + beta) * (1 - beta ** (2 * K)) / (1 - beta ** K) ** 2
# Nesterov: impulse response of M_t = b M_{t-1} + (1-b) g_t ; C_t = (1-b) g_t + b M_t, K steps from zero
bn = cfg["beta_muon"]
imp = np.zeros(K)
for j in range(K):  # unit impulse at step j (0-based), read C at step K-1 ; lag k = K-1-j
    g = np.zeros(K); g[j] = 1.0
    M = 0.0; C = 0.0
    for t in range(K):
        M = bn * M + (1 - bn) * g[t]
        C = (1 - bn) * g[t] + bn * M
    imp[K - 1 - j] = C
w_nes = imp / imp.sum(); k_nes = float((w_nes ** 2).sum())
k_nes_closed = ((1 - bn ** 2) ** 2 + (1 - bn) ** 2 * bn ** 4 * (1 - bn ** (2 * (K - 1))) / (1 - bn ** 2)) / (1 - bn ** (K + 1)) ** 2
k_nes_stat = (1 - bn ** 2) ** 2 + (1 - bn) * bn ** 4 / (1 + bn)
print(f"EMA beta={beta} K={K}: weights-sum {k_ema:.6f}  closed {k_ema_closed:.6f}  JSON {d['kappas']['ema_signum_K']:.6f}  -> 1/kappa={1/k_ema:.2f}")
print(f"Nesterov beta={bn} K={K}: impulse {k_nes:.6f}  closed(muon.tex) {k_nes_closed:.6f}  JSON {d['kappas']['nesterov_muon_K']:.6f}  -> 1/kappa={1/k_nes:.2f}; stationary {k_nes_stat:.6f} JSON {d['kappas']['nesterov_muon_stationary']:.6f}")
print(f"Nesterov weights w0={imp[0]:.5f} (1-b^2={1-bn**2:.5f}), w1={imp[1]:.5f} ((1-b)b^2={(1-bn)*bn**2:.5f}), sum={imp.sum():.5f} (1-b^(K+1)={1-bn**(K+1):.5f})")
assert abs(k_ema - d["kappas"]["ema_signum_K"]) < 1e-9 and abs(k_nes - d["kappas"]["nesterov_muon_K"]) < 1e-9
out["kappa"] = dict(ema=k_ema, nes=k_nes, nes_stat=k_nes_stat, inv_ema=1 / k_ema, inv_nes=1 / k_nes)

# --------------------------------------------------------------------------------------- B. predictions from stored GNS
section("B. bound-based / exact-law predictions from stored totals")
tot = d["totals"]; gns = d["gns"]; h = d["hessian"]
cb = 1 / (1 - math.sqrt(0.9)) ** 2; ce = 9.0
re_gns = {"l2": tot["trS"] / tot["g2"], "l2_H": h["trHSigma_mean"] / h["gHg"], "l1": tot["s1"] ** 2 / tot["g1"] ** 2,
          "S1": tot["nuS1"] ** 2 / tot["gS1"] ** 2, "Q1": tot["sQ1"] ** 2 / tot["gQ1"] ** 2,
          "S1_muonh": tot["nuS1"] ** 2 / (tot["gS1"] - tot["radial_gain"]) ** 2}
for k_, v_ in re_gns.items():
    print(f"GNS {k_:9s} recomputed {v_:10.3f}  JSON {gns[k_]:10.3f}")
    assert abs(v_ - gns[k_]) < 1e-6 * max(1, gns[k_])
print(f"(1-sqrt.9)^-2 = {cb:.4f}; kappa/(1-kappa) = {ce}")
pred_re = {"sgd_H": ce * gns["l2_H"], "sgd_HI": ce * gns["l2"], "sign": cb * gns["l1"], "signum": cb * k_ema * gns["l1"],
           "muon0": cb * gns["S1"], "muon": cb * k_nes * gns["S1"], "muonh": cb * k_nes * gns["S1_muonh"],
           "soap": cb * k_ema * gns["Q1"], "sign_gauss": cb * 2 / math.pi * gns["l1"]}
P = d["predictions"]
cmp = {"sgd_H": P["sgd"]["B90_euclid_H"], "sgd_HI": P["sgd"]["B90_euclid_HI"], "sign": P["sign"]["B90_bound"],
       "signum": P["signum"]["B90_bound"], "muon0": P["muon0"]["B90_bound"], "muon": P["muon"]["B90_bound"],
       "muonh": P["muonh"]["B90_bound"], "soap": P["soap_fixedQ"]["B90_bound"], "sign_gauss": P["sign"]["B90_bound_gauss"]}
for k_ in pred_re:
    print(f"B90 pred {k_:10s} recomputed {pred_re[k_]:12.1f}  JSON {cmp[k_]:12.1f}")
    assert abs(pred_re[k_] - cmp[k_]) < 1e-6 * cmp[k_]
# composite Muon GNS with the c_l = sqrt(max(1, m/n)) block scales that the probe's update actually applies
bs = d["block_stats"]
cl = {b: math.sqrt(max(1, bs[b]["shape"][0] / bs[b]["shape"][1])) for b in bs}
S1_comp = sum(cl[b] * bs[b]["nu_S1"] for b in bs) ** 2 / sum(cl[b] * bs[b]["gS1"] for b in bs) ** 2
print(f"composite nuclear GNS with c_l={cl}: {S1_comp:.1f} vs unweighted {gns['S1']:.1f} (ratio {S1_comp/gns['S1']:.3f})")
print(f"radial term: sum|<w,G>| ||w||_S1 = {tot['radial_gain']:.3f} vs sum||G||_S1 = {tot['gS1']:.3f} (ratio {tot['radial_gain']/tot['gS1']:.2f}); "
      f"raw |<w,G>|/||G||_S1 per block: " + ", ".join(f"{b}:{abs(bs[b]['radial'])/bs[b]['gS1']:.3f}" for b in bs))
dpar = sum(bs[b]["shape"][0] * bs[b]["shape"][1] for b in bs)
print(f"number of parameters d = {dpar} (log says 81920)")
out["pred"] = dict(pred_re, S1_composite=S1_comp, B90_muon_composite=cb * k_nes * S1_comp, d=dpar)
qr = d["quadratic_model_Delta_inf"]
for o in qr:
    print(f"quadratic-model Delta*(inf) {o:12s} {qr[o]:.4f}  measured {d['summary'][o]['Delta_inf']:.4f}  ratio {qr[o]/d['summary'][o]['Delta_inf']:.3f}")

# ------------------------------------------------------------------------ C. crossings and bootstraps from stored curves
section("C. B90 from stored R curves; bootstrap; momentum-ratio CIs")
S = d["summary"]; raw = d["raw"]; nsel = cfg["n_batches"] // 2
for o in S:
    b90, how = probe.first_crossing(Bs, S[o]["R_eval"], 0.9)
    print(f"{o:13s} B90 recomputed {b90:9.2f} ({how})  JSON {S[o]['B90']:9.2f} ({S[o]['B90_how']})  Delta_inf {S[o]['Delta_inf']:.4f}")
    assert (math.isnan(b90) and math.isnan(S[o]["B90"])) or abs(b90 - S[o]["B90"]) < 1e-6
rng = np.random.default_rng(12345)
nboot = 2000
held = {o: {B: np.array(raw[o][str(B)]["dl"])[nsel:, raw[o][str(B)]["j_sel"]] for B in Bs} for o in S}
boot_b90 = {o: np.zeros(nboot) for o in S}
for r in range(nboot):
    for o in S:
        Rr = [held[o][B][rng.integers(0, len(held[o][B]), len(held[o][B]))].mean() / S[o]["Delta_inf"] for B in Bs]
        boot_b90[o][r] = probe.first_crossing(Bs, Rr, 0.9)[0]
ci = {}
for o in S:
    fin = boot_b90[o][np.isfinite(boot_b90[o])]
    ci[o] = (float(np.percentile(fin, 2.5)), float(np.percentile(fin, 97.5))) if len(fin) > 10 else None
    print(f"{o:13s} bootstrap CI (2000 resamples) {ci[o]}  JSON {S[o]['B90_ci']}  frac beyond grid {1-len(fin)/nboot:.3f}")
ratio_ss = boot_b90["sign"] / boot_b90["signum"]; ratio_mm = boot_b90["muon0"] / boot_b90["muon"]
print(f"sign/Signum ratio: point {S['sign']['B90']/S['signum']['B90']:.2f}, bootstrap 95% CI [{np.percentile(ratio_ss,2.5):.1f}, {np.percentile(ratio_ss,97.5):.1f}], predicted 1/kappa = {1/k_ema:.2f}")
print(f"Muon0/Muon  ratio: point {S['muon0']['B90']/S['muon']['B90']:.2f}, bootstrap 95% CI [{np.percentile(ratio_mm,2.5):.1f}, {np.percentile(ratio_mm,97.5):.1f}], predicted 1/kappa = {1/k_nes:.2f}")
out["ratio_ci"] = dict(sign_signum=[float(np.percentile(ratio_ss, 2.5)), float(np.percentile(ratio_ss, 97.5))],
                       muon0_muon=[float(np.percentile(ratio_mm, 2.5)), float(np.percentile(ratio_mm, 97.5))])
# erf-based momentum ratios (should equal 1/kappa by construction)
print(f"erf ratio sign/signum = {P['sign']['B90_erf']/P['signum']['B90_erf']:.3f}; SOAP erf stateless/with-kappa = {P['soap_fixedQ']['B90_erf_stateless']/P['soap_fixedQ']['B90_erf']:.3f}")
dm = np.array(S["muon"]["R_eval"]) - np.array(S["muonh"]["R_eval"])
se = np.hypot(np.array(S["muon"]["Delta_eval_se"]) / S["muon"]["Delta_inf"], np.array(S["muonh"]["Delta_eval_se"]) / S["muonh"]["Delta_inf"])
print("Muon - MuonH R_eval differences: " + " ".join(f"{x:+.3f}" for x in dm) + f"  (max |diff| {np.abs(dm).max():.3f}; max |diff|/se {np.abs(dm/se).max():.2f})")
gap = np.abs(np.array(S["sgd"]["R_sel"]) - np.array(S["sgd"]["R_eval"]))
print("max |R_sel - R_eval| over optimizers and grid: " + ", ".join(f"{o}:{np.abs(np.array(S[o]['R_sel'])-np.array(S[o]['R_eval'])).max():.3f}" for o in S))
print("learned-basis SOAP R_eval: " + " ".join(f"{B}:{r:.3f}" for B, r in zip(Bs, S["soap_learnedQ"]["R_eval"])))
print("fixed-basis  SOAP R_eval>1 at: " + ", ".join(f"{B}:{r:.3f}" for B, r in zip(Bs, S["soap_fixedQ"]["R_eval"]) if r > 1))
# reference search sanity: did the parabola refinement move off the coarse grid?
for o in ["sgd", "sign", "muon0", "muonh", "soap_fixedQ"]:
    print(f"ref {o:12s} eta_inf {S[o]['eta_inf']:.4e}  on-coarse-grid? {min(abs(math.log10(S[o]['eta_inf']) - x) for x in np.linspace(-6, 2, 49)) < 1e-9}")
for o in S:
    js = [raw[o][str(B)]["j_sel"] for B in Bs]
    print(f"{o:13s} j_sel per B: {js}  (0 or 13 = grid edge; 14 = parabolic refinement)")

# --------------------------------------------------------------- D. recomputation from checkpoint (per-sample stats, HVPs)
section("D. checkpoint-based checks (CPU)")
torch.set_num_threads(8)
ck = torch.load(RES / "probe_main_checkpoint.pt")
p = {b: ck["params"][b] for b in probe.BLOCKS}
x, y = probe.make_data(cfg["seed"] + 1, cfg["n_train"])
with torch.no_grad():
    L = float(probe.loss_fn(p, x, y))
print(f"checkpoint loss recomputed {L:.4f} (JSON {d['checkpoint']['loss_ckpt']:.4f})")
g, var, EGG, EGTG, Crow, Ccol, first = probe.per_sample_stats(p, x, y)
QL = {b: torch.linalg.eigh(EGG[b]).eigenvectors for b in probe.BLOCKS}
QR = {b: torch.linalg.eigh(EGTG[b]).eigenvectors for b in probe.BLOCKS}
varQ = probe.rotated_var(p, x, y, QL, QR, g)
gQ = {b: QL[b].T @ g[b] @ QR[b] for b in probe.BLOCKS}
s1 = sum(float(var[b].sqrt().sum()) for b in probe.BLOCKS); g1 = sum(float(g[b].abs().sum()) for b in probe.BLOCKS)
print(f"per-sample stats recomputed: ||sigma||_1 {s1:.3f} (JSON {tot['s1']:.3f}), ||g||_1 {g1:.4f} (JSON {tot['g1']:.4f}), trSigma {sum(float(var[b].sum()) for b in probe.BLOCKS):.3f} (JSON {tot['trS']:.3f})  [{time.time()-t0:.0f}s]")
mu_all = torch.cat([g[b].flatten() for b in probe.BLOCKS]).numpy(); sig_all = torch.cat([var[b].sqrt().flatten() for b in probe.BLOCKS]).numpy()
muQ_all = torch.cat([gQ[b].flatten() for b in probe.BLOCKS]).numpy(); sigQ_all = torch.cat([varQ[b].sqrt().flatten() for b in probe.BLOCKS]).numpy()
erf_sign = probe.erf_crossing(mu_all, sig_all); erf_signum = probe.erf_crossing(mu_all, math.sqrt(k_ema) * sig_all)
erf_soap = probe.erf_crossing(muQ_all, math.sqrt(k_ema) * sigQ_all)
print(f"erf B90 recomputed: sign {erf_sign:.1f} (JSON {P['sign']['B90_erf']:.1f}), signum {erf_signum:.1f} (JSON {P['signum']['B90_erf']:.1f}), SOAP rotated {erf_soap:.1f} (JSON {P['soap_fixedQ']['B90_erf']:.1f})")
# independent erf implementation (scipy) with the stated definition
from scipy.special import erf as _erf
def R_erf(B, mu, sig):
    a = np.abs(mu); return float((a * _erf(np.sqrt(B / 2) * a / np.maximum(sig, 1e-30))).sum() / a.sum()) ** 2
print(f"R_erf(sign) at JSON crossing: {R_erf(P['sign']['B90_erf'], mu_all, sig_all):.5f}; at measured 469: {R_erf(469, mu_all, sig_all):.3f}; at 2*469: {R_erf(938, mu_all, sig_all):.3f}")
# per-sample noise non-Gaussianity: excess kurtosis of the first 64 per-sample gradients is too few; use the per-coordinate
# ratio E|G_i - g_i| / sigma_i (Gaussian: sqrt(2/pi)=.798) over a 2048-sample subset
from torch.func import grad, vmap
psg = vmap(grad(probe.loss_fn), in_dims=(None, 0, 0))
gs = psg(p, x[:2048].unsqueeze(1), y[:2048].unsqueeze(1))
mad = torch.cat([(gs[b].double() - g[b]).abs().mean(0).flatten() for b in probe.BLOCKS]).numpy()
kurt = torch.cat([(((gs[b].double() - g[b]) ** 4).mean(0) / ((gs[b].double() - g[b]) ** 2).mean(0).clamp_min(1e-30) ** 2).flatten() for b in probe.BLOCKS]).numpy()
wmask = sig_all > 0
print(f"per-coordinate E|e|/sigma (Gaussian .798): sigma-weighted mean {np.average(mad[wmask]/sig_all[wmask], weights=sig_all[wmask]):.3f}; "
      f"per-coordinate kurtosis (Gaussian 3): median {np.median(kurt[wmask]):.1f}, sigma-weighted mean {np.average(kurt[wmask], weights=sig_all[wmask]):.1f}  [{time.time()-t0:.0f}s]")
out["noise"] = dict(mad_over_sigma=float(np.average(mad[wmask] / sig_all[wmask], weights=sig_all[wmask])), kurt_median=float(np.median(kurt[wmask])))

# Hessian: Hutchinson tr(H), s^T H s, and E[u_B^T H u_B] for sign / Signum at several B
hvp = probe.hvp_factory(p, x, y)
gf = {b: g[b].float() for b in probe.BLOCKS}
s_dir = {b: torch.sign(gf[b]) for b in probe.BLOCKS}
sHs = probe.quad(hvp, s_dir); gHg = probe.quad(hvp, gf)
gen = torch.Generator().manual_seed(999)
trH = [probe.quad(hvp, {b: (torch.randint(0, 2, gf[b].shape, generator=gen).float() * 2 - 1) for b in probe.BLOCKS}) for _ in range(24)]
trH = np.array(trH)
print(f"s^T H s {sHs:.1f} (JSON {h['sHs']:.1f}); g^T H g {gHg:.4f}; Hutchinson tr(H) = {trH.mean():.1f} +- {trH.std(ddof=1)/math.sqrt(len(trH)):.1f}  -> s^T H s / tr H = {sHs/trH.mean():.2f}  [{time.time()-t0:.0f}s]")
prober = probe.Prober(p, x, y, "cpu")
genb = torch.Generator().manual_seed(2024)
uHu = {}
for B in [1, 4, 16, 64, 256, 1024, 4096]:
    vals_s, vals_m = [], []
    for rep in range(4):
        hist = [prober.batch_grad(torch.randint(cfg["n_train"], (B,), generator=genb)) for _ in range(K)]
        u = {b: torch.sign(hist[-1][b]) for b in probe.BLOCKS}
        vals_s.append(probe.quad(hvp, u))
        m = probe.ema_hist(hist, beta, False)
        vals_m.append(probe.quad(hvp, {b: torch.sign(m[b]) for b in probe.BLOCKS}))
    uHu[B] = (float(np.mean(vals_s)), float(np.std(vals_s, ddof=1) / 2), float(np.mean(vals_m)), float(np.std(vals_m, ddof=1) / 2))
    print(f"B={B:5d}: E[u^T H u] sign {uHu[B][0]:9.1f}+-{uHu[B][1]:.1f}   Signum {uHu[B][2]:9.1f}+-{uHu[B][3]:.1f}   (s^T H s = {sHs:.1f})")
# curvature-corrected erf law: R(B) = alpha(B)^2/||g||_1^2 * (s^T H s)/E[u_B^T H u_B], crossing by log-interp on the sampled B
Bq = sorted(uHu)
Rc_sign = [R_erf(B, mu_all, sig_all) * sHs / uHu[B][0] for B in Bq]
Rc_signum = [R_erf(B, mu_all, math.sqrt(k_ema) * sig_all) * sHs / uHu[B][2] for B in Bq]
print("curvature-corrected erf R(B) sign  : " + " ".join(f"{B}:{r:.3f}" for B, r in zip(Bq, Rc_sign)) + f"  -> crossing {probe.first_crossing(Bq, Rc_sign, 0.9)}")
print("curvature-corrected erf R(B) Signum: " + " ".join(f"{B}:{r:.3f}" for B, r in zip(Bq, Rc_signum)) + f"  -> crossing {probe.first_crossing(Bq, Rc_signum, 0.9)}")
print("plain erf R(B) sign at the same B: " + " ".join(f"{B}:{R_erf(B, mu_all, sig_all):.3f}" for B in Bq))
out["hessian"] = dict(trH=float(trH.mean()), trH_se=float(trH.std(ddof=1) / math.sqrt(len(trH))), sHs=sHs, uHu=uHu,
                      corrected_erf_B90_sign=probe.first_crossing(Bq, Rc_sign, 0.9)[0], corrected_erf_B90_signum=probe.first_crossing(Bq, Rc_signum, 0.9)[0])

# learned-basis SOAP: its own B->infinity reference (constant history = population gradient) and the basis at B=16384
section("D2. batch-learned-basis SOAP: own reference")
QLd = {b: QL[b].float() for b in probe.BLOCKS}; QRd = {b: QR[b].float() for b in probe.BLOCKS}
refs = probe.reference_directions(gf, QLd, QRd, cfg["eps"])
e_pop, v_pop, _ = probe.search_reference(prober, refs["soap_fixedQ"], False)
print(f"population-basis reference: eta {e_pop:.4e} Delta_inf {v_pop:.5f} (JSON {S['soap_fixedQ']['Delta_inf']:.5f})")
QLl, QRl = probe.learned_basis([gf] * K, cfg["beta_shampoo"])
dir_own = probe.soap_moments([gf] * K, QLl, QRl, cfg["beta1"], cfg["beta2"], cfg["eps"])
e_own, v_own, _ = probe.search_reference(prober, dir_own, False)
print(f"learned-basis rule on a CONSTANT history (its own B->inf limit): eta {e_own:.4e} Delta_inf {v_own:.5f} = {v_own/v_pop:.3f} x population-basis reference")
print(f"  compare: measured plateau R_eval(learnedQ) at B>=4096 = {np.mean(S['soap_learnedQ']['R_eval'][-3:]):.3f} relative to the population reference")
for b in probe.BLOCKS:
    ev = torch.linalg.eigvalsh(sum((gf[b] @ gf[b].T).double() for _ in range(1)))
    print(f"  {b}: rank of G G^T (|eig|>1e-12 max) = {int((ev > 1e-12*ev.max()).sum())} of {gf[b].shape[0]}; G shape {tuple(gf[b].shape)}")
# replay one actual B=16384 held-out history (probe generator seed+100) and check its stored decrease, then its own-basis reference
genr = torch.Generator().manual_seed(cfg["seed"] + 100)
target_B = Bs[-1]; target_bi = nsel
hist_idx = None
for B in Bs:
    for bi in range(cfg["n_batches"]):
        idxs = [torch.randint(cfg["n_train"], (B,), generator=genr) for _ in range(K)]
        if B == target_B and bi == target_bi:
            hist_idx = idxs
hist = [prober.batch_grad(i) for i in hist_idx]
dirs = probe.directions(hist, cfg, QLd, QRd)
rawB = raw["soap_learnedQ"][str(target_B)]
eta_j = rawB["etas"][rawB["j_sel"]]
dec = prober.decrease(dirs["soap_learnedQ"], float(eta_j), False)
print(f"replayed history bi={target_bi} at B={target_B}: decrease {dec:.5f} at eta_sel {eta_j:.3e}; stored (MPS) {rawB['dl'][target_bi][rawB['j_sel']]:.5f}")
QLb, QRb = probe.learned_basis(hist, cfg["beta_shampoo"])
dir_b = probe.soap_moments([gf] * K, QLb, QRb, cfg["beta1"], cfg["beta2"], cfg["eps"])
e_b, v_b, _ = probe.search_reference(prober, dir_b, False)
print(f"rotated-sign of the POPULATION gradient in the basis learned from this B={target_B} history: Delta* {v_b:.5f} = {v_b/v_pop:.3f} x population-basis reference")
# basis distance: how much of ||Q^T g||_1 is kept in the learned basis
print(f"||Q^T g||_1 population basis {sum(float((QLd[b].T @ gf[b] @ QRd[b]).abs().sum()) for b in probe.BLOCKS):.3f}; learned@B={target_B} {sum(float((QLb[b].T @ gf[b] @ QRb[b]).abs().sum()) for b in probe.BLOCKS):.3f}; constant-history {sum(float((QLl[b].T @ gf[b] @ QRl[b]).abs().sum()) for b in probe.BLOCKS):.3f}")
out["learnedQ"] = dict(pop_ref=v_pop, own_ref_constant_history=v_own, own_ref_B16384_basis=v_b, replay_decrease=dec, stored_decrease=rawB["dl"][target_bi][rawB["j_sel"]])

# ------------------------------------------------- E. eta-window check: SOAP rules selected eta at the upper grid edge
section("E. eta-window truncation check for the SOAP rules (j_sel = 13 = upper edge)")
want = {(16, nsel), (16, nsel + 1), (16, nsel + 2), (256, nsel), (256, nsel + 1), (256, nsel + 2),
        (16384, nsel), (16384, nsel + 1), (16384, nsel + 2)}
genr = torch.Generator().manual_seed(cfg["seed"] + 100)
hists = {}
for B in Bs:
    for bi in range(cfg["n_batches"]):
        idxs = [torch.randint(cfg["n_train"], (B,), generator=genr) for _ in range(K)]
        if (B, bi) in want:
            hists[(B, bi)] = idxs
eta_inf = S["soap_fixedQ"]["eta_inf"]
wide = np.logspace(np.log10(eta_inf / 3000), np.log10(eta_inf * 300), 60)
res_E = {}
for B in [16, 256, 16384]:
    for o in ["soap_fixedQ", "soap_learnedQ"]:
        rB = raw[o][str(B)]; js = rB["j_sel"]; eta_s = rB["etas"][js]
        stored, wide_max, wide_arg, at_stored = [], [], [], []
        for bi in [nsel, nsel + 1, nsel + 2]:
            hist = [prober.batch_grad(i) for i in hists[(B, bi)]]
            dd = probe.directions(hist, cfg, QLd, QRd)[o]
            vals = np.array([prober.decrease(dd, float(e), False) for e in wide])
            stored.append(rB["dl"][bi][js]); at_stored.append(prober.decrease(dd, float(eta_s), False))
            wide_max.append(vals.max()); wide_arg.append(wide[int(vals.argmax())])
        Dinf = S[o]["Delta_inf"]
        res_E[f"{o}_B{B}"] = dict(stored_R=float(np.mean(stored) / Dinf), wide_R=float(np.mean(wide_max) / Dinf), argmax_eta=[float(a) for a in wide_arg], eta_sel=eta_s)
        print(f"{o:13s} B={B:5d}: stored held-out R (3 hist) {np.mean(stored)/Dinf:.3f} [replay {np.mean(at_stored)/Dinf:.3f}] at eta_sel {eta_s:.3e} (j_sel={js}); "
              f"wide-window max R {np.mean(wide_max)/Dinf:.3f} at eta {np.mean(wide_arg):.3e} (= {np.mean(wide_arg)/eta_inf:.1f} x eta_inf; window edge = 3 x eta_inf)")
out["eta_window"] = res_E
print(f"[done {time.time()-t0:.0f}s]")
(RES / "review_check_probe.json").write_text(json.dumps(out, indent=1, default=float))
