#!/usr/bin/env python3
"""Print a markdown summary (comparison table + key statistics) of a probe_<tag>.json produced by exp_checkpoint_probe.py."""
import json
import math
import sys
from pathlib import Path

tag = sys.argv[1] if len(sys.argv) > 1 else "main"
d = json.loads((Path(__file__).resolve().parent / "results" / f"probe_{tag}.json").read_text())


def f(v, nd=1):
    if v is None:
        return "—"
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return "∞" if math.isinf(v) else "nan"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


c = d["checkpoint"]; g = d["gns"]; k = d["kappas"]; rg = d["regime_split"]
print(f"Checkpoint: loss init {c['loss_init']:.3f} → ckpt {c['loss_ckpt']:.3f}, train acc {c['train_acc']:.3f}; runtime {d['runtime_s']:.0f}s; "
      f"config n_batches={d['config']['n_batches']}, K={d['config']['K']}, n_eta={d['config']['n_eta']}, device={d['config']['device']}")
print("\n| GNS | value |\n|---|---|")
for kk, vv in g.items():
    print(f"| {kk} | {vv:.1f} |")
# composite nuclear GNS with the block scales c_l = sqrt(max(1, m/n)) that the Muon update applies (the JSON's S1 uses c_l = 1)
bs = d["block_stats"]
cl = {b: math.sqrt(max(1.0, s["shape"][0] / s["shape"][1])) for b, s in bs.items()}
S1c = sum(cl[b] * s["nu_S1"] for b, s in bs.items()) ** 2 / sum(cl[b] * s["gS1"] for b, s in bs.items()) ** 2
cbc = 1.0 / (1 - math.sqrt(d["config"]["kappa"])) ** 2
print(f"| S1 with block scales c_l = sqrt(max(1,m/n)) ({', '.join(f'{b}: {c:g}' for b, c in cl.items())}) | {S1c:.1f} |")
print(f"\nBound-based B90 for Muon with the c_l-weighted composite: {cbc * d['kappas']['nesterov_muon_K'] * S1c:.1f} (vs {cbc * d['kappas']['nesterov_muon_K'] * g['S1']:.1f} with c_l = 1).")
print(f"\nκ (finite-history, K={d['config']['K']}): EMA β=.9 {k['ema_signum_K']:.4f}; Nesterov β=.95 {k['nesterov_muon_K']:.4f} (stationary {k['nesterov_muon_stationary']:.4f}); EMA β1=.9 {k['ema_beta1_K']:.4f}")
print("\nRegime split (|μ_i| / (σ_i/√B) > 3): " + "; ".join(f"{n}: {v['frac_coords']*100:.1f}% coords, {v['frac_l1_mass']*100:.1f}% of ℓ1 mass" for n, v in rg.items()))
h = d["hessian"]
print(f"\nHessian: gᵀHg={h['gHg']:.4g}, sᵀHs={h['sHs']:.4g}, pᵀHp={h['pHp']:.4g}, qᵀHq={h['qHq']:.4g}, tr(HΣ)≈{h['trHSigma_mean']:.4g}±{h['trHSigma_se']:.2g}")
print("\n| optimizer | Δ*(∞) | B90 measured (held-out η) | 95% CI | bound-based B90 (matching GNS, κ-scaled; SGD: exact law with HVP H) | bound, Gaussian factor (SGD: exact law, H=I) | exact Gaussian erf B90 (SOAP: rotated-Signum heuristic, denominator ignored) | erf, stateless (κ=1) | measured/erf | measured/bound |")
print("|---|---|---|---|---|---|---|---|---|---|")
for o, s in d["summary"].items():
    p = s["predictions"]
    bnd = p.get("B90_bound", p.get("B90_euclid_H"))
    gau = p.get("B90_bound_gauss", p.get("B90_euclid_HI"))
    erf = p.get("B90_erf")
    erf0 = p.get("B90_erf_stateless")
    m = s["B90"]
    ci = s["B90_ci"]
    r_erf = m / erf if (erf and m == m) else None
    r_bnd = m / bnd if (bnd and m == m) else None
    mtxt = f"{f(m)} ({s['B90_how']})" if m == m else "none (non-monotone; plateau ≈0.75, 0.760 at B=16384)"
    print(f"| {o} | {s['Delta_inf']:.4f} | {mtxt} | {f(ci[0]) + '–' + f(ci[1]) if ci else '—'} | {f(bnd)} | {f(gau)} | {f(erf)} | {f(erf0)} | {f(r_erf, 2)} | {f(r_bnd, 3)} |")
print("\nNotes: the SOAP 'erf' entries treat SOAP as rotated Signum (κ_{β1} applied to the rotated per-coordinate variance; the second-moment denominator is ignored) and are a heuristic, not a theorem-level prediction; "
      "the 'erf, stateless' column is the rotated-sign (κ=1) crossover for the stateless limit, which is also the reference direction. Neither the frozen-denominator law nor the joint-moment law was evaluated in the probe. "
      "For the batch-estimated-basis SOAP the measured B90 is undefined: the curve is non-monotone relative to the population-basis reference (its own B→∞ limit achieves only 0.33 of that reference).")
print("\nR_eval(B) per optimizer:")
Bs = d["summary"]["sgd"]["B_grid"]
print("| optimizer | " + " | ".join(str(B) for B in Bs) + " |")
print("|---|" + "---|" * len(Bs))
for o, s in d["summary"].items():
    print(f"| {o} | " + " | ".join(f"{r:.3f}" for r in s["R_eval"]) + " |")
