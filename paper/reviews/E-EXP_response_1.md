# E-EXP response to reviewer R-EXP, round 1

Date: 2026-10-02. The 390 s probe was **not** re-run; all changes are figures, summary labels, and log text.
Reviewer re-analysis used: `overleaf/experiments/v2/results/review_check_probe.json` (E[uᵀHu](B), tr H, ratio CIs, ‖Qᵀg‖₁ sequence, η-window replay).

| Defect | Change made | Where |
|---|---|---|
| D1 (SOAP "exact erf" is a rotated-Signum heuristic) | Column relabelled "exact Gaussian erf B90 (SOAP: rotated-Signum heuristic, denominator ignored)"; new column "erf, stateless (κ=1)" shows 20248 for SOAP; note added that neither the frozen-denominator nor the joint-moment law was evaluated in the probe; log conclusion 5 now says "sign-type rules" = sign and Signum only (0.24, 0.21) and gives SOAP's 0.27 as the heuristic ratio. | `summarize_probe.py`, `results/probe_main_summary.md`, `EXPERIMENT_LOG.md` §Results 5 |
| D2 ("rank-one basis"; ">16 384" misleading) | Wording replaced by "collapses toward the singular basis of the block gradient G (rank ≤ min(m,n); numerical ranks 160/256, 253/256, 16/16), degenerate on its complement"; reviewer's ‖Qᵀg‖₁ sequence 24.1 → 7.9 → 3.3 cited; the rule's own B→∞ limit (0.134 = 0.33× the population-basis reference) and the non-monotone shape (peak .825 at 256, min .731 at 2048, .760 at 16384) stated; table entry is now "none (non-monotone; plateau ≈0.75, 0.760 at B=16384)". Bar chart shows a "no crossing" marker instead of a NaN bar. | `EXPERIMENT_LOG.md` §Results 7, `summarize_probe.py`, `make_probe_figures.py` |
| D3 ("within 22%" overstates) | Conclusion 2 rewritten as "consistent with": ratios 16.7 [10.7, 23.8] and 19.4 [15.3, 22.6] vs predicted 14.9 and 15.9; the Muon prediction sits at the lower edge of its interval. (The abstract/intro wording is the integrator's file; this log no longer supports "within 22%".) | `EXPERIMENT_LOG.md` §Results 2 |
| D4 (MuonH "agree at every B"; wrong proposition) | Max paired |ΔR| corrected to 0.022 (at B=2); systematic +0.012…+0.022 (B≤32) / −0.005…−0.008 (B≥128) with SE ≈ 0.002 stated; Δ*(∞) 8% difference noted as evidence the layer is not scale-invariant; references now the general-layer theorem + step-map invariance; limited power (‖u_l‖_F/‖W_l‖_F ≈ 0.84 for all blocks) stated. | `EXPERIMENT_LOG.md` §Results 3 |
| D5 (SGD: report both laws) | Both 326 (HVP H) and 1172 (H=I) kept in the table and log; quadratic-model error (predicted Δ*(∞) 0.165 vs measured 0.133, +24%) added. | `EXPERIMENT_LOG.md` §Results 6, summary table |
| D6 (no number for the curvature term) | Reviewer's tr H = 43 ± 3, E[u_BᵀHu_B] range (1.1×10³ → 2.9×10⁴ for sign), and the curvature-corrected crossings 320 (sign) / 34 (Signum) added to the log; the curvature-corrected erf curves are drawn in panel (a) of the new figure and as black ticks in the bar chart. The probe JSON itself was not extended (no re-run). | `EXPERIMENT_LOG.md` §Results 5, `probe_R_curves_2x2.pdf`, `probe_B90_bars_main.pdf` |
| D7 (η window hits the upper edge for SOAP) | Documented in "What is NOT shown / caveats": edge hits for the batch-estimated-basis SOAP at every B and for the population-basis SOAP at B=2–64; reviewer's wide-window replay (ΔR ≤ 0.015, B90 unaffected) cited; a rerun should widen the window and assert an interior argmax. Script not changed (would require a re-run to take effect). | `EXPERIMENT_LOG.md` caveats |
| D8 (nuclear GNS ignores c_l) | `summarize_probe.py` now prints the c_l-weighted composite (1380.0 vs 1291.4; Muon bound 33.0k vs 30.9k) and the log states the omission in the JSON. | `summarize_probe.py`, `EXPERIMENT_LOG.md` caveats |
| D9 (unsaved scan numbers) | Log marks the GNS-vs-step scan as qualitative/unsaved. | `EXPERIMENT_LOG.md` caveats |
| D10 (.75 vs .760) | Table/log now say "0.760 at B=16384; ≈0.75 for B ≥ 4096". | summary, log |
| D11 (MPS, one seed) | Log states "probe loop on Apple MPS (GPU), 390 s, one seed" in the results header and the caveats. | `EXPERIMENT_LOG.md` |
| D12 (nits: d) | d corrected to 86016 (256·64 + 256·256 + 16·256). | `EXPERIMENT_LOG.md` §Results 5 |

New main-text figure: `overleaf/figures/v2/probe_R_curves_2x2.pdf` (generator `overleaf/experiments/v2/make_probe_figures.py`):
(a) sign and Signum — held-out R(B) with 95% bootstrap bands, exact Gaussian crossover (diagonal curvature; momentum via σ²→κσ²), the (1−√(𝔅/B))₊² lower bounds, and the curvature-corrected crossover (reviewer's E[u_BᵀHu_B]) as open squares;
(b) Muon without and with Nesterov momentum — measured curves and the nuclear-norm lower bounds with/without κ^Nes;
(c) MuonH vs Muon overlaid — measured curves and both lower bounds (Muon; MuonH with the radial term);
(d) SOAP with the fixed population basis vs the basis estimated from the batch-B history — measured curves and the rotated-ℓ₁ lower bound with κ_{β₁}.
Legends sit in the empty upper-left region of each panel; titles contain no code identifiers.
