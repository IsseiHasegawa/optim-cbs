#!/usr/bin/env python3
"""Main-text figures for the fixed-checkpoint probe, from results/probe_main.json (and, for the curvature-corrected
erf curves, the reviewer's E[u^T H u](B) values in results/review_check_probe.json). No probe re-run.

Outputs: overleaf/figures/v2/probe_R_curves_2x2.{pdf,png}, overleaf/figures/v2/probe_B90_bars_main.{pdf,png}
"""
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import erf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FIG = ROOT / "overleaf" / "figures" / "v2"
d = json.loads((HERE / "results" / "probe_main.json").read_text())
rv_path = HERE / "results" / "review_check_probe.json"
rv = json.loads(rv_path.read_text()) if rv_path.exists() else None

KAPPA = d["config"]["kappa"]
gns, kap = d["gns"], d["kappas"]
S = d["summary"]
Bs = np.array(S["sgd"]["B_grid"], float)
Bf = np.logspace(0, np.log10(Bs.max()), 300)

# per-coordinate statistics for the erf curves are not stored in the JSON; recompute from the saved checkpoint data
import sys
sys.argv = ["x"]
sys.path.insert(0, str(HERE))
import exp_checkpoint_probe as E  # noqa: E402

ck = __import__("torch").load(HERE / "results" / "probe_main_checkpoint.pt")
cfg = ck["cfg"]
x, y = E.make_data(cfg["seed"] + 1, cfg["n_train"])
p = ck["params"]
g, var, EGG, EGTG, Crow, Ccol, _ = E.per_sample_stats(p, x, y)
mu_all = np.concatenate([g[b].flatten().numpy() for b in E.BLOCKS])
sig_all = np.concatenate([var[b].sqrt().flatten().numpy() for b in E.BLOCKS])


def erf_R(mu, sig, B):
    mu = np.abs(mu)
    return float((mu * erf(np.sqrt(B / 2.0) * mu / np.maximum(sig, 1e-30))).sum() / mu.sum()) ** 2


def bound(gns_val, B):
    return max(0.0, 1 - math.sqrt(gns_val / B)) ** 2


NAMES = {"sign": "sign descent (no momentum)", "signum": "Signum (EMA $\\beta=0.9$)", "muon0": "Muon without momentum",
         "muon": "Muon (Nesterov $\\beta=0.95$)", "muonh": "MuonH (Hyperball retraction)",
         "soap_fixedQ": "SOAP, population basis", "soap_learnedQ": "SOAP, basis estimated from the batch-$B$ history"}
COL = {"sign": "C0", "signum": "C1", "muon0": "C0", "muon": "C1", "muonh": "C2", "soap_fixedQ": "C0", "soap_learnedQ": "C3"}


def measured(ax, o, color, label=None):
    s = S[o]
    ax.fill_between(Bs, s["R_ci_lo"], s["R_ci_hi"], alpha=.2, color=color, lw=0)
    ax.plot(Bs, s["R_eval"], "o-", color=color, ms=4, label=label or NAMES[o] + " (measured)")


fig, axes = plt.subplots(2, 2, figsize=(11, 10.2), sharey=True)
# (a) sign / Signum
ax = axes[0, 0]
for o, kk in (("sign", 1.0), ("signum", kap["ema_signum_K"])):
    c = COL[o]
    measured(ax, o, c)
    ax.plot(Bf, [erf_R(mu_all, math.sqrt(kk) * sig_all, B) for B in Bf], "-", color=c, lw=1.2, alpha=.8,
            label=("exact Gaussian crossover, diagonal curvature" if o == "sign" else "same, $\\sigma^2\\to\\kappa\\sigma^2$"))
    ax.plot(Bf, [bound(kk * gns["l1"], B) for B in Bf], ":", color=c, lw=1.2,
            label=("lower bound $(1-\\sqrt{\\mathcal{B}_{\\ell_1}/B})_+^2$" if o == "sign" else "lower bound, $\\kappa\\mathcal{B}_{\\ell_1}$"))
    if rv is not None:
        uHu = rv["hessian"]["uHu"]; sHs = rv["hessian"]["sHs"]
        Bq = sorted(int(b) for b in uHu)
        idx = 0 if o == "sign" else 2
        Rc = [erf_R(mu_all, math.sqrt(kk) * sig_all, B) * sHs / uHu[str(B)][idx] for B in Bq]
        ax.plot(Bq, Rc, "s--", color=c, ms=4, mfc="none", lw=1,
                label=("curvature-corrected crossover" if o == "sign" else "curvature-corrected, with momentum"))
ax.set_title("(a) $\\ell_\\infty$ geometry: sign descent and Signum")
# (b) Muon with / without momentum
ax = axes[0, 1]
for o, kk in (("muon0", 1.0), ("muon", kap["nesterov_muon_K"])):
    c = COL[o]
    measured(ax, o, c)
    ax.plot(Bf, [bound(kk * gns["S1"], B) for B in Bf], ":", color=c, lw=1.2,
            label=("lower bound $(1-\\sqrt{\\mathcal{B}_{\\mathcal{S}_1}/B})_+^2$" if o == "muon0" else "lower bound, $\\kappa^{\\rm Nes}\\mathcal{B}_{\\mathcal{S}_1}$"))
ax.set_title("(b) $\\mathcal{S}_\\infty$ geometry: Muon with and without momentum")
# (c) MuonH vs Muon
ax = axes[1, 0]
measured(ax, "muon", COL["muon"])
measured(ax, "muonh", COL["muonh"])
ax.plot(Bf, [bound(kap["nesterov_muon_K"] * gns["S1"], B) for B in Bf], ":", color=COL["muon"], lw=1.2, label="lower bound, Muon")
ax.plot(Bf, [bound(kap["nesterov_muon_K"] * gns["S1_muonh"], B) for B in Bf], ":", color=COL["muonh"], lw=1.2, label="lower bound, MuonH (radial term)")
ax.set_title("(c) Hyperball retraction: MuonH versus Muon")
# (d) SOAP population basis vs batch-estimated basis
ax = axes[1, 1]
measured(ax, "soap_fixedQ", COL["soap_fixedQ"])
measured(ax, "soap_learnedQ", COL["soap_learnedQ"])
ax.plot(Bf, [bound(kap["ema_beta1_K"] * gns["Q1"], B) for B in Bf], ":", color=COL["soap_fixedQ"], lw=1.2, label="lower bound, rotated $\\ell_1$, $\\kappa_{\\beta_1}\\mathcal{B}_{Q,1}$")
ax.set_title("(d) SOAP: fixed population basis versus batch-estimated basis")
for ax in axes.flat:
    ax.axhline(KAPPA, color="gray", lw=.8, ls="--")
    ax.set_xscale("log"); ax.set_ylim(-0.02, 1.08); ax.grid(alpha=.25)
    ax.legend(fontsize=7.4, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
for ax in axes.flat:
    ax.set_xlabel("batch size $B$")
for ax in axes[:, 0]:
    ax.set_ylabel("relative one-step progress $R(B)$")
fig.suptitle("Local batch response at a fixed checkpoint (held-out step size; bands: 95% bootstrap over histories)", fontsize=11)
fig.tight_layout()
fig.savefig(FIG / "probe_R_curves_2x2.pdf"); fig.savefig(FIG / "probe_R_curves_2x2.png", dpi=140)

# ---- bar chart: measured vs predicted B90
opts = ["sgd", "sign", "signum", "muon0", "muon", "muonh", "soap_fixedQ", "soap_learnedQ"]
labels = ["SGD", "sign", "Signum", "Muon\n(no mom.)", "Muon", "MuonH", "SOAP\n(pop. basis)", "SOAP\n(batch basis)"]
fig, ax = plt.subplots(figsize=(10.5, 4.2))
xs = np.arange(len(opts)); w = 0.2
meas = [S[o]["B90"] for o in opts]
cis = [S[o]["B90_ci"] for o in opts]
for i, (m, ci) in enumerate(zip(meas, cis)):
    if m == m:
        err = [[m - ci[0]], [ci[1] - m]] if ci else None
        ax.bar(xs[i] - 1.5 * w, m, w, color="C0", yerr=err, capsize=2, label="measured $B_{90}^{\\rm loc}$ (95% CI)" if i == 0 else None)
    else:
        ax.text(xs[i] - 1.5 * w, 1.3, "no\ncrossing", ha="center", va="bottom", fontsize=7, color="C0", rotation=90)
pred = {o: S[o]["predictions"] for o in opts}
series = [("bound", "bound-based CBS (matching GNS, momentum-scaled; SGD: exact law, HVP $H$)", "C1",
           lambda o: pred[o].get("B90_bound", pred[o].get("B90_euclid_H"))),
          ("gauss", "bound with Gaussian factor (SGD: exact law, $H=I$)", "C2",
           lambda o: pred[o].get("B90_bound_gauss", pred[o].get("B90_euclid_HI"))),
          ("erf", "exact Gaussian crossover (SOAP: rotated-Signum heuristic)", "C3", lambda o: pred[o].get("B90_erf"))]
for j, (key, lab, col, fn) in enumerate(series):
    vals = [fn(o) for o in opts]
    xpos = xs + (j - 0.5) * w
    ax.bar([xp for xp, v in zip(xpos, vals) if v is not None], [v for v in vals if v is not None], w, color=col, label=lab)
if rv is not None:
    ax.plot([xs[1] - 1.5 * w, xs[2] - 1.5 * w], [rv["hessian"]["corrected_erf_B90_sign"], rv["hessian"]["corrected_erf_B90_signum"]],
            "k_", ms=14, mew=2, label="curvature-corrected crossover (sign, Signum)")
ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8.5); ax.set_yscale("log"); ax.set_ylim(1, 5e8)
ax.set_ylabel("$B_{90}$"); ax.grid(axis="y", alpha=.25)
ax.legend(fontsize=7.5, loc="upper left", ncol=2)
ax.set_title("First 90% crossing: measured versus predicted", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "probe_B90_bars_main.pdf"); fig.savefig(FIG / "probe_B90_bars_main.png", dpi=140)
print("wrote", FIG / "probe_R_curves_2x2.pdf", "and", FIG / "probe_B90_bars_main.pdf")
