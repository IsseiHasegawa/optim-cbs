"""Generate publication-quality PDF figures for the manuscript.

Run from the repo root:
    uv run --with matplotlib --with pandas --with numpy python \
        overleaf/archive/displacement_law/figures/make_figures.py

Data sources (all under experiments/):
  - out/r4_b90.csv, out/r4_probes.csv, out/r4_metrics.json   (fig_overshoot)
  - out/r2_w1_curves_w1.csv, lm/out/r6/r6_shares.json        (fig_history)
  - out/r4_curves.csv, out/r4_sm.csv, lm/out/r5/summary.json (fig_ratio)
  - out/r46_guard_stability.csv                              (fig_guards)
  - lm/out/r2/confirm.csv, lm/out/r2/selected_lrs.json       (fig_lm_sweep)
"""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- paths
ROOT = str(Path(__file__).resolve().parents[4])  # cbs_emerging_opt repository root
EXP = os.path.join(ROOT, "experiments")
OUT = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- style
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "axes.linewidth": 0.6,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "lines.linewidth": 1.1,
        "lines.markersize": 3.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"  # Muon / predictor
C_SKY = "#56B4E9"  # Muon hyper
C_VERM = "#D55E00"  # KL-SOAP / baseline
C_ORAN = "#E69F00"  # KL-SOAP hyper
C_GREEN = "#009E73"
C_GRAY = "#7F7F7F"

METHOD_STYLE = {
    "muon-base": dict(color=C_BLUE, marker="o", label="Muon"),
    "muon-hyper": dict(color=C_SKY, marker="s", label="Muon-hyper"),
    "klsoap-base": dict(color=C_VERM, marker="^", label="KL-SOAP"),
    "klsoap-hyper": dict(color=C_ORAN, marker="D", label="KL-SOAP-hyper"),
}


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", path)


# ================================================================ fig 1
def fig_overshoot():
    b90 = pd.read_csv(os.path.join(EXP, "out/r4_b90.csv"))
    pr = pd.read_csv(os.path.join(EXP, "out/r4_probes.csv"))
    key = ["seed", "shape", "pilot", "method", "mode"]
    df = b90.merge(pr, on=key, how="left")
    ok = df[df.flag == "ok"]  # prefix-guard primary, n=484

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6))
    lims = (3, 2000)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*lims)
        ax.set_ylim(*lims)
        ax.plot(lims, lims, ls="--", lw=0.8, color="0.25", zorder=1)
        # factor-2 band
        xx = np.array(lims)
        ax.fill_between(xx, xx / 2, xx * 2, color="0.92", zorder=0)
        ax.set_aspect("equal")
        ax.set_xlabel("measured $B_{90}$")
    axes[0].set_ylabel("predicted $B_{90}$")

    # (a) raw Euclidean GNS baseline: constant B90 = 9 x 64 = 576
    ax = axes[0]
    for fam, sty in (("muon", C_BLUE), ("klsoap", C_VERM)):
        sub = ok[ok.method.str.startswith(fam)]
        ax.scatter(
            sub.b90_meas,
            sub.b90_base_a,
            s=5,
            alpha=0.35,
            color=sty,
            edgecolors="none",
            rasterized=True,
        )
    med_a = np.abs(np.log(ok.b90_base_a / ok.b90_meas)).median()
    ax.text(
        0.04,
        0.96,
        "(a) raw Euclidean GNS\n"
        "$B_{90}=9\\times64=576$ (constant)\n"
        f"median $|\\log$ err$|$ = {med_a:.2f} ($\\approx${np.exp(med_a):.0f}$\\times$ over)",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7,
    )

    # (b) state- and mean-aware predictor (covered cells)
    ax = axes[1]
    cov = ok[(ok.rejected == 0) & ok.b90_pred.notna()]
    for fam, sty in (("muon", C_BLUE), ("klsoap", C_VERM)):
        sub = cov[cov.method.str.startswith(fam)]
        ax.scatter(
            sub.b90_meas,
            sub.b90_pred,
            s=5,
            alpha=0.45,
            color=sty,
            edgecolors="none",
            label="Muon" if fam == "muon" else "KL-SOAP",
            rasterized=True,
        )
    med_p = np.abs(np.log(cov.b90_pred / cov.b90_meas)).median()
    fac2 = (np.abs(np.log(cov.b90_pred / cov.b90_meas)) <= np.log(2)).mean()
    ax.text(
        0.04,
        0.96,
        "(b) state-marginalized predictor\n"
        f"median $|\\log$ err$|$ = {med_p:.2f} ({np.exp(med_p):.2f}$\\times$)\n"
        f"{fac2 * 100:.0f}% within factor 2 ($n$={len(cov)})",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7,
    )
    ax.legend(loc="lower right", markerscale=1.6, handletextpad=0.1, borderaxespad=0.2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_overshoot.pdf")


# ================================================================ fig 2
def fig_history():
    # synthetic dev shares at B=1024 (ROUND2 W1, median/sd over 12 cells)
    c = pd.read_csv(os.path.join(EXP, "out/r2_w1_curves_w1.csv"))
    at = c[c.B == 1024]
    g = at.groupby(["arm", "mode"])["hist_share"]

    def syn(arm, mode):
        v = g.median().loc[(arm, mode)]
        return v, g.std().loc[(arm, mode)]

    # real-LM shares (ROUND6)
    s = json.load(open(os.path.join(EXP, "lm/out/r6/r6_shares.json")))

    def lm(cells, arm):
        v = [c[arm]["hist_share"] for c in cells]
        return float(np.mean(v)), float(np.std(v))

    mid = [c for c in s if "mid" in c["cell"] and "pilot" not in c["cell"]]
    fin = [c for c in s if "final" in c["cell"]]
    allc = [c for c in s if "pilot" not in c["cell"]]

    groups = [
        ("synthetic,\nrandom hist.", syn("muon", "random"), syn("klsoap", "random")),
        ("synthetic,\nfixed hist. (control)", syn("muon", "fixed"), syn("klsoap", "fixed")),
        ("real LM,\nmid ckpt", lm(mid, "muon-bf16"), lm(mid, "klsoap")),
        ("real LM,\nfinal ckpt", lm(fin, "muon-bf16"), lm(fin, "klsoap")),
        ("real LM,\nFP32-matched", lm(allc, "muon-fp32ns"), lm(allc, "klsoap")),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    x = np.arange(len(groups))
    w = 0.36
    for i, (lab, (m, me), (k, ke)) in enumerate(groups):
        ax.bar(i - w / 2, m, w, yerr=me, color=C_BLUE, error_kw=dict(lw=0.7, capsize=1.5))
        ax.bar(i + w / 2, k, w, yerr=ke, color=C_VERM, error_kw=dict(lw=0.7, capsize=1.5))
        mlab = f"{m:.2f}" if abs(m) >= 0.005 else "$\\approx$0"
        klab = f"{k:.2f}" if abs(k) >= 0.005 else "$\\approx$0"
        ax.text(i - w / 2, max(m, 0) + me + 0.02, mlab, ha="center", fontsize=6, color=C_BLUE)
        ax.text(i + w / 2, max(k, 0) + ke + 0.02, klab, ha="center", fontsize=6, color=C_VERM)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=6.3)
    ax.set_ylim(-0.06, 1.0)
    ax.set_ylabel("between-history share of update variance")
    ax.axhline(0, color="0.25", lw=0.6)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=C_BLUE),
        plt.Rectangle((0, 0), 1, 1, color=C_VERM),
    ]
    ax.legend(handles, ["Muon", "KL-SOAP"], loc="upper left", ncol=1, handlelength=1.2)
    ax.set_title("(a) history share across settings", fontsize=8, loc="left")

    # (b) component ablation (ROUND2 dev, random mode, B=1024)
    ax = axes[1]
    arms = [
        ("klsoap-mom0", "KL-SOAP, momentum off", C_VERM),
        ("klsoap-freezev", "KL-SOAP, 2nd-moment frozen", C_VERM),
        ("klsoap-freezebasis", "KL-SOAP, basis frozen", C_VERM),
        ("klsoap", "KL-SOAP, as-is", C_VERM),
        ("muon-mom0", "Muon, momentum off", C_BLUE),
        ("muon-nonest", "Muon, no Nesterov", C_BLUE),
        ("muon", "Muon, as-is", C_BLUE),
    ]
    y = np.arange(len(arms))
    for i, (arm, lab, col) in enumerate(arms):
        v, sd = syn(arm, "random")
        ax.barh(i, v, 0.62, color=col, alpha=0.9 if "as-is" in lab else 0.55)
        ax.text(v + 0.015, i, f"{v:.2f}", va="center", fontsize=6.3)
    ax.set_yticks(y)
    ax.set_yticklabels([a[1] for a in arms], fontsize=6.3)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("history share @ $B=1024$ (synthetic, random)")
    ax.set_title("(b) component ablation: momentum carries the share", fontsize=8, loc="left")
    fig.tight_layout(w_pad=1.4)
    save(fig, "fig_history.pdf")


# ================================================================ fig 3
def fig_ratio():
    cur = pd.read_csv(os.path.join(EXP, "out/r4_curves.csv"))
    sm = pd.read_csv(os.path.join(EXP, "out/r4_sm.csv"))

    cells = [
        # (method, seed, shape, pilot, color, marker, label)
        ("muon-base", 21, "4x8", 0, C_BLUE, "o", "Muon cell"),
        ("klsoap-base", 22, "8x8", 0, C_VERM, "s", "KL-SOAP cell"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6))
    ax = axes[0]
    bb = np.geomspace(1, 1024, 200)
    ax.axvspan(64, 1024, color="0.93", zorder=0)
    ax.text(250, 0.06, "unobserved by\npredictor ($B>64$)", fontsize=6.3, ha="center", color="0.35")
    ax.axhline(0.9, color="0.25", lw=0.7, ls=":")
    ax.text(1.15, 0.905, "0.9 ($B_{90}$ threshold)", fontsize=6, va="bottom", color="0.25")
    for method, seed, shape, pilot, col, mk, lab in cells:
        cc = cur[
            (cur.seed == seed)
            & (cur["shape"] == shape)
            & (cur.pilot == pilot)
            & (cur.method == method)
            & (cur["mode"] == "random")
        ].sort_values("B")
        row = sm[
            (sm.seed == seed)
            & (sm["shape"] == shape)
            & (sm.pilot == pilot)
            & (sm.method == method)
            & (sm["mode"] == "random")
        ].iloc[0]
        ax.errorbar(
            cc.B,
            cc.ratio,
            yerr=1.96 * cc.ratio_se,
            fmt=mk,
            ms=2.8,
            color=col,
            lw=0,
            elinewidth=0.5,
            capsize=1.0,
            alpha=0.85,
            label=f"{lab} (measured)",
        )
        ax.plot(
            bb,
            1 - row.c_sm / bb,
            color=col,
            lw=1.1,
            label=f"predictor $1-\\hat c/B$, $\\hat c$={row.c_sm:.1f}",
        )
    ax.set_xscale("log")
    ax.set_xlim(1, 1024)
    ax.set_ylim(0, 1.15)
    ax.set_xticks([1, 4, 16, 64, 256, 1024])
    ax.set_xticklabels(["1", "4", "16", "64", "256", "1024"])
    ax.set_xlabel("batch size $B$")
    ax.set_ylabel("ratio $D^*(B)/D_\\infty$")
    ax.legend(fontsize=5.8, loc="lower left", handlelength=1.4, borderaxespad=0.1)
    ax.set_title("(a) synthetic held-out cells: measured vs predicted", fontsize=8, loc="left")

    # (b) real LM: predicted vs measured at unseen B in {64,128,256}
    ax = axes[1]
    s5 = json.load(open(os.path.join(EXP, "lm/out/r5/summary.json")))
    marks = {64: "o", 128: "s", 256: "^"}
    errs = []
    for cell in s5:
        if cell["rejected"]:
            continue
        col = METHOD_STYLE[cell["method"]]["color"]
        for B in (64, 128, 256):
            ax.scatter(
                cell[f"meas_{B}"],
                cell[f"pred_{B}"],
                s=11,
                marker=marks[B],
                color=col,
                alpha=0.85,
                edgecolors="white",
                linewidths=0.3,
            )
            errs.append(abs(cell[f"pred_{B}"] - cell[f"meas_{B}"]))
    lims = (0.84, 1.22)
    ax.plot(lims, lims, ls="--", lw=0.8, color="0.25")
    ax.set_xlim(*lims)
    ax.set_ylim(*lims)
    ax.set_aspect("equal")
    ax.set_xlabel("measured ratio $D^*(B)/D_\\infty$")
    ax.set_ylabel("predicted ratio")
    ax.text(
        0.04,
        0.96,
        f"median $|$err$|$ = {np.median(errs) * 100:.1f}%",
        transform=ax.transAxes,
        va="top",
        fontsize=7,
    )
    # legends: methods (color) and B (marker)
    hm = [
        plt.Line2D([], [], marker="o", ls="", color=METHOD_STYLE[m]["color"], label=METHOD_STYLE[m]["label"])
        for m in ("muon-base", "muon-hyper", "klsoap-base", "klsoap-hyper")
    ]
    leg1 = ax.legend(handles=hm, loc="lower right", fontsize=5.8, handletextpad=0.1, borderaxespad=0.2)
    ax.add_artist(leg1)
    hb = [
        plt.Line2D([], [], marker=marks[B], ls="", color="0.35", label=f"$B={B}$")
        for B in (64, 128, 256)
    ]
    ax.legend(handles=hb, loc="upper left", bbox_to_anchor=(0.0, 0.72), fontsize=5.8, handletextpad=0.1)
    ax.set_title("(b) real LM, unseen $B\\in\\{64,128,256\\}$", fontsize=8, loc="left")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_ratio.pdf")


# ================================================================ fig 4
def fig_guards():
    g = pd.read_csv(os.path.join(EXP, "out/r46_guard_stability.csv"))
    labels = {
        "prefix": "prefix (primary)",
        "all": "all-pairs",
        "prefix_tol0.005": "prefix tol 0.5%",
        "prefix_tol0.01": "prefix tol 1%",
        "prefix_tol0.02": "prefix tol 2%",
        "prefix_se_tol0.005": "prefix SE+tol 0.5%",
        "prefix_se_tol0.01": "prefix SE+tol 1%",
        "prefix_se_tol0.02": "prefix SE+tol 2%",
        "trunc": "truncation",
        "raw": "raw (no guard)",
        "isotonic": "isotonic",
    }
    g = g.copy()
    g["label"] = g.guard.map(labels)
    g["frac_ok"] = g.flag_ok / 512.0
    # order: baseline median descending (top = largest baseline error)
    g = g.sort_values("best_base_med", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(
        1, 2, figsize=(5.5, 3.0), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]}
    )
    ax = axes[0]
    y = np.arange(len(g))
    for i, r in g.iterrows():
        ax.plot([r.pred_med, r.best_base_med], [i, i], color="0.75", lw=0.9, zorder=1)
    ax.scatter(g.pred_med, y, s=16, color=C_BLUE, zorder=2, label="state-marg. predictor")
    ax.scatter(g.best_base_med, y, s=16, color=C_VERM, zorder=2, label="best baseline (9$\\times$GNS(64))")
    ax.set_yticks(y)
    ax.set_yticklabels(g.label, fontsize=6.5)
    ax.set_xlabel("median $|\\log\\, B_{90}\\ \\mathrm{error}|$ (pooled)")
    ax.set_xlim(0.1, 0.85)
    ax.legend(loc="lower right", fontsize=6.3)
    ax.set_title("(a) predictor is guard-insensitive; baseline is not", fontsize=8, loc="left")
    # annotate predictor spread
    ax.axvspan(g.pred_med.min(), g.pred_med.max(), color=C_BLUE, alpha=0.08, zorder=0)

    ax2 = axes[1]
    ax2.barh(y, g.frac_ok, 0.62, color="0.55")
    for i, r in g.iterrows():
        ax2.text(r.frac_ok + 0.015, i, f"{r.frac_ok * 100:.0f}%", va="center", fontsize=6.3)
    ax2.axvline(0.5, color=C_VERM, lw=0.9, ls="--")
    ax2.text(0.64, 1.4, "50% censored", fontsize=6.3, color=C_VERM)
    ax2.set_xlim(0, 1.12)
    ax2.set_xlabel("fraction of 512 cells retained")
    ax2.set_title("(b) cells surviving each guard", fontsize=8, loc="left")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_guards.pdf")


# ================================================================ fig 5
def fig_lm_sweep():
    cf = pd.read_csv(os.path.join(EXP, "lm/out/r2/confirm.csv"))
    sel = json.load(open(os.path.join(EXP, "lm/out/r2/selected_lrs.json")))["selected"]

    agg = cf.groupby(["method", "B"]).final_val.agg(["mean", "std"]).reset_index()
    Bs = [4, 8, 16, 32, 64]

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6))
    ax = axes[0]
    for m in ("muon-base", "muon-hyper", "klsoap-base", "klsoap-hyper"):
        st = METHOD_STYLE[m]
        sub = agg[agg.method == m].sort_values("B")
        ax.errorbar(
            sub.B,
            sub["mean"],
            yerr=sub["std"],
            color=st["color"],
            marker=st["marker"],
            ms=3.2,
            lw=1.1,
            elinewidth=0.5,
            capsize=1.2,
            label=st["label"],
        )
    ax.set_xscale("log")
    ax.set_xticks(Bs)
    ax.set_xticklabels([str(b) for b in Bs])
    ax.set_xlabel("batch size $B$ (fixed $2^{20}$-token budget)")
    ax.set_ylabel("final validation loss (nats/token)")
    ax.set_ylim(1.65, 2.55)
    ax.legend(fontsize=6.0, loc="upper left")
    ax.set_title("(a) monotone degradation with $B$; Muon best at $B\\geq8$", fontsize=8, loc="left")

    ax = axes[1]
    for m in ("muon-base", "muon-hyper", "klsoap-base", "klsoap-hyper"):
        st = METHOD_STYLE[m]
        lrs = [sel[f"{m}|{b}"]["lr"] for b in Bs]
        ax.plot(
            Bs,
            lrs,
            color=st["color"],
            marker=st["marker"],
            ms=3.2,
            lw=1.4 if m == "muon-base" else 0.9,
            alpha=1.0 if m == "muon-base" else 0.75,
            label=st["label"],
        )
    # highlight muon-base upward shift
    ax.annotate(
        "Muon: noise-relaxation\nLR shift $\\uparrow$",
        xy=(16, 0.04),
        xytext=(5.2, 0.055),
        fontsize=6.3,
        color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.7),
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(Bs)
    ax.set_xticklabels([str(b) for b in Bs])
    ax.set_xlabel("batch size $B$")
    ax.set_ylabel("selected learning rate (dev seed)")
    ax.legend(fontsize=6.0, loc="lower right")
    ax.set_title("(b) selected LR vs $B$", fontsize=8, loc="left")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_lm_sweep.pdf")


if __name__ == "__main__":
    fig_overshoot()
    fig_history()
    fig_ratio()
    fig_guards()
    fig_lm_sweep()
