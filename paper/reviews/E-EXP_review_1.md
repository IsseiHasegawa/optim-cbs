# Review of the fixed-checkpoint probe (E-EXP) — reviewer R-EXP, round 1

Date: 2026-10-02. Scope: `overleaf/experiments/v2/exp_checkpoint_probe.py`, `summarize_probe.py`,
`results/probe_main.{json,log}`, `results/probe_main_summary.md`, `figures/v2/probe_*_main.pdf`,
`research/v2/EXPERIMENT_LOG.md`, and `paper_parts/v2/experiments.tex` §"Fixed-checkpoint probe" (Table `tab:probe`,
"Results" paragraph), checked against `research/v2/THEORY_BLUEPRINT.md` and `foundations/muon/muonh/soap_klsoap.tex`.
Re-analysis script: `overleaf/experiments/v2/review_check_probe.py` (CPU, 39 s; log in
`results/review_check_probe.log`, numbers in `results/review_check_probe.json`). The 390 s probe was not re-run.

## Verdict: **minor revision** (no re-run required; three "major" items are textual corrections)

Every stored number was reproduced from the JSON or from the saved checkpoint, the per-sample statistics, the
κ factors, every prediction, every crossing and every CI recompute exactly, and a replayed held-out history reproduces
the stored MPS loss decrease to 1e-4 on CPU. The experimental protocol (η selection/evaluation split, reference
Δ*(∞), interpolation, bootstrap) is sound. The defects are in attribution and wording of three of the four
observations and in the η-window of the SOAP rules; none changes a reported number or conclusion.

## Numbered defects

### D1 (major, text) — SOAP's "exact erf" column is a heuristic, not Theorem `thm:found-erf`
*Location:* `experiments.tex` Design para ("for sign-type rules, the exact Gaussian crossover prediction of
Theorem thm:found-erf"), Table `tab:probe` caption and the two SOAP rows (1361), Results (iii) "(.21–.27)".
*What is wrong:* the SOAP number 1361 is `erf_crossing(muQ, sqrt(κ_β1) σ_Q)` (script line 456), i.e. SOAP treated as
*rotated Signum* with the second-moment denominator ignored. The log says so ("treats SOAP as rotated Signum — the
second-moment denominator is ignored"); the tex does not. By the paper's own hierarchy (Props. `soap-stateless`,
`soap-frozen`, Thm. `soap-joint`) the live-moment rule is not sign-type, and the theorem-level object for the
stateless limit (which is also the reference direction) is the κ=1 crossing, stored as `B90_erf_stateless = 20248`
but shown nowhere. Including .27 in "sign-type rules" is a misattribution.
*Fix:* label the SOAP entry "rotated-Signum heuristic (denominator ignored)" in the caption or a footnote, drop SOAP
from "sign-type rules" in (iii) (".21–.24"), and either show the stateless value 20248 or say that neither the
frozen-denominator law nor the joint-moment law was evaluated in the probe.

### D2 (major, text) — Observation (iv): "rank-one signal basis" is wrong and ">16,384" is misleading
*Location:* Results (iv); Table `tab:probe` last row; `EXPERIMENT_LOG.md` conclusion 7 ("rank-one matrix gg^T").
*What is wrong:* (a) For a matrix block, G Gᵀ has rank min(m,n) (64, 256, 16 here; my check: numerical ranks
160/256 (float32), 253/256, 16/16), so the basis statistic collapses toward the *singular basis of G* (a rank-r core,
polar-like, with an arbitrary basis on the complement where the noise lives), not toward a rank-one basis. (b) The
mechanism itself is confirmed quantitatively: ‖Qᵀg‖₁ is 24.1 in the population basis, 7.9 in the basis learned
from an actual B=16,384 history, 3.3 (≈‖G‖_S1) for a constant history. (c) "Never saturates" is reference-dependent,
as the log admits: the learned-basis rule's own B→∞ limit (constant history) gives Δ* = 0.134 = 0.33× the
population-basis reference (and it is numerically fragile: sign of ~0 rotated coordinates against ε), so *relative to
its own limit* the rule is at R ≈ 2.3 at B=16,384. The honest statement is that B^loc_κ is undefined for a rule whose
basis moves with B: the curve is non-monotone (peak .825 at 256, min .731 at 2048, .760 at 16,384) and its B→∞
direction is worse than its finite-B direction. The table entry ">16,384" wrongly suggests an eventual crossing.
*Fix:* "rank-one" → "the rank-min(m,n) singular basis of G, degenerate on the complement"; table entry → "none
(non-monotone, plateau .75)"; add one sentence that the rule's own B→∞ limit makes only .33 of the population-basis
progress, so the plateau is a property of the reference while the non-monotone shape is not. Also write GGᵀ, not ggᵀ,
for matrix blocks (tex, abstract, intro).

### D3 (major, text; abstract + intro) — "confirms the momentum reduction to within 22%" overstates the precision
*Location:* `paper_en.tex` abstract ("to within 22%"), `intro_related_discussion_intro.tex`, Results (i).
*What is wrong:* point ratios 16.7 (sign/Signum) and 19.4 (Muon0/Muon) vs predicted 14.9 and 15.9 are indeed 12% and
22% off, but the bootstrap 95% intervals of the *ratios* (2000 resamples, `review_check_probe.py` §C) are
[10.7, 23.8] and [15.3, 22.6]; the Muon prediction sits at the lower edge of its interval. The data are consistent
with 1/κ; they do not pin it to 22%.
*Fix:* "consistent with the predicted factors (17 and 19 measured, bootstrap intervals [11,24] and [15,23], against
15 and 16)"; drop "to within 22%" from the abstract or replace by "consistent with".

### D4 (minor) — Observation (ii): "curves agree at every batch size" and "as the scale-invariance proposition predicts"
*Location:* Results (ii).
*What is wrong:* the paired Muon−MuonH differences in R are +0.012…+0.022 for B ≤ 32 and −0.005…−0.008 for B ≥ 128
with SEs ≈ 0.002 (|diff|/se up to 9): small but systematic and significant (the log's "at most 0.014" is also wrong;
max is 0.022 at B=2). The layer is not scale-invariant (the Design para does not say so; the log does): Δ*(∞) differs
by 8% (.364 vs .336), which a loss-neutral retraction cannot produce. The correct citations are the general-layer
theorem (radial term) and the invariance of R(B) under deterministic step maps. Note also that near init
‖u_l‖_F/‖W_l‖_F ≈ 0.84 for all three blocks, so the Hyperball step is Muon's step with one common rescale up to
the retraction; the probe therefore has limited power to separate the two, which should be said.
*Fix:* "coincide at the level of B^loc (121 vs 127, overlapping intervals); the curves differ by at most 0.02 in R";
cite Thm. (general layer) + step-map invariance, not Prop. `muonh-scale-invariant`; mention Δ*(∞) differs by 8%.

### D5 (minor) — SGD: report the H=I law too and qualify "exact"
*Location:* Table `tab:probe` SGD row (326), Results (iii) "within a factor 1.6".
*What is wrong:* the exact law is exact only under the quadratic model; its Δ*(∞) prediction ‖g‖⁴/(2gᵀHg)=0.165 is
24% above the measured 0.133 (sign 15%, Muon 46%, SOAP 22% — `quadratic_model_Delta_inf`), so a 1.6× gap in B90 is
expected. The H=I version is 1172 (factor 2.3 the other way); the measurement lies between. tr(HΣ) uses 64 samples
(SE 5%). The summary and log report both; the tex only the favourable one.
*Fix:* give both numbers (326 with HVP H, 1172 with H=I) and one clause on the quadratic-model error.

### D6 (minor) — "trace-weighted curvature" has no number anywhere
*Location:* Results (iii) "sᵀHs = 3.1×10⁴ far exceeds the trace-weighted curvature".
*What is wrong:* the JSON stores no tr(H). My Hutchinson estimate (24 Rademacher HVPs) gives tr(H) = 43 ± 3, so
sᵀHs/tr(H) ≈ 720; the measured E[u_BᵀHu_B] for sign rises from 1.1×10³ (B=1) to 2.9×10⁴ (B=4096), and the
curvature-corrected erf law R(B) = (α(B)/‖g‖₁)²·sᵀHs/E[u_BᵀHu_B] crosses .9 at 320 (sign; measured 469, CI 367–606)
and 34 (Signum; measured 28, CI 22–41) instead of 1969 / 132. The explanation is right and can be made quantitative.
(The noise is also strongly non-Gaussian: per-coordinate kurtosis median 31, E|e|/σ = .45 vs .80 Gaussian; the log's
alternative (a) is real but the curvature term already closes most of the gap.)
*Fix:* add tr(H) (and optionally E[u_BᵀHu_B] at a few B) to the probe JSON and cite the numbers in (iii).

### D7 (minor, script) — η window too narrow for the SOAP rules; selection sits on the grid edge
*Location:* `exp_checkpoint_probe.py` main(), `grids = logspace(eta/3000, 3*eta, 14)`; `refine_parabola`.
*What is wrong:* `j_sel = 13` (the upper edge, 3η*_∞, no parabolic refinement possible) for `soap_learnedQ` at every
B and for `soap_fixedQ` at B = 2…64. Replaying three held-out histories with a 100× wider window (§E of the check)
raises R by ≤ 0.015 (learnedQ: .513→.527 at B=16, .807→.805 at 256, .759→.759 at 16,384; fixedQ: .545→.547 at 16),
so no conclusion changes and B90(soap_fixedQ) is unaffected (interior η at the crossing). Still a protocol flaw.
*Fix:* widen the window (e.g. [η*/3000, 30η*]) or make it per-rule, and assert `0 < j_sel < n_eta` (or log edge hits).

### D8 (minor, script) — nuclear GNS ignores the block scales c_l that the update applies
*Location:* `exp_checkpoint_probe.py` lines 417–441 (`gns["S1"]`); `polar_ns` applies c_l = √max(1,m/n) (=2 for W1).
*What is wrong:* the composite statement (muon.tex, Corollary with c_l) weights ν_{1,l} and ‖G_l‖_S1 by c_l; the
script uses c_l = 1. With c_l the GNS is 1380 instead of 1291 (+7%), bound 33.1k instead of 30.9k. Does not affect any
conclusion (bound is 200–400× off anyway).
*Fix:* use c_l-weighted sums, or state the omission.

### D9 (minor) — unsaved numbers in the tex
*Location:* Design para: "noise scale grows from 40 at initialization to above 2,700 after 300 steps".
*What is wrong:* file header says all numbers come from `results/*.json`; these are from an ad-hoc scan not saved
(log admits it).
*Fix:* save the scan (`probe_scan.json`) or mark the sentence as qualitative.

### D10 (minor) — numeric mismatch in (iv)
*Location:* Results (iv) "declines to .75 at B=16,384". JSON: .760 at 16,384 (.750 at 4096, .749 at 8192, min .731 at
2048). *Fix:* ".76 at 16,384" or "about .75 for B ≥ 4096".

### D11 (minor) — scope/honesty wording
*Location:* `experiments.tex` §intro "runs on a single desktop CPU in minutes": the probe loop ran on Apple MPS (GPU),
390 s. The probe subsection never says "one seed" (the discussion does). *Fix:* "desktop (CPU statistics, MPS probe
loop), seven minutes"; add "one seed" to the Design para. The early-checkpoint, SOAP re-implementation and KL-SOAP
statements are present and honest.

### D12 (nit) — small inconsistencies
* `EXPERIMENT_LOG.md`: d = 81920 → 86016 (W3 omitted); "curves differ by at most 0.014" → 0.022.
* `probe_B90_bars_main.png`: measured and bound-based bars share colour C0; the learned-basis NaN is drawn as a bar at
  32,768 as if measured (not used in the tex; fix if it is).
* `soap_fixedQ` reaches R = 1.015 at B ≥ 8192; this is the c_K < 0 / |m|/√v < 1 effect the SOAP part predicts and
  deserves one sentence.
* Bootstrap CIs do not resample the η selection (fixed j_sel); the in-sample/held-out gap ≤ 0.084 suggests the
  omitted selection noise is small — say so in the caption.
* Reference η* for sign, muonh, soap lies exactly on the coarse 49-point grid (refinement did not move it); second-order
  effect on Δ*(∞), fine.

## What I verified as correct

* **Per-sample statistics** (`per_sample_stats`, `rotated_var`): float64 streaming over all 16,384 samples; σ_i² =
  E[G²]−g² (population form); C_row = E[GGᵀ]−ggᵀ, C_col = E[GᵀG]−gᵀg (correct centring); SOAP population basis =
  eigenvectors of the uncentred E[GGᵀ], E[GᵀG] (Shampoo convention); rotated variance σ_Q,i² = E[(QLᵀGQR)²]−(QLᵀgQR)²
  is (QᵀΣQ)_ii in the Kronecker basis. Recomputed from the checkpoint: ‖σ‖₁ = 2084.728, ‖g‖₁ = 115.618, trΣ = 80.726,
  identical to the JSON.
* **Hessian quantities**: exact full-data HVPs; tr(HΣ) from 64 centred per-sample gradients (42.0 ± 2.2); sᵀHs reproduced.
* **GNS formulas**: ℓ₂, ℓ₂-H, ℓ₁ = (Σ‖σ_l‖₁)²/(Σ‖g_l‖₁)², S₁ with ν₁ = min(trC_row^{1/2}, trC_col^{1/2}) per block,
  Q₁, MuonH radial variant — all match blueprint §2–§5 and the tex (modulo D8).
* **κ factors**: EMA w_k ∝ (1−β)β^k, normalised; κ(.9, K=20) = 0.067200 (closed form 0.067200). Nesterov weights from
  the impulse response of M_t = βM_{t−1}+(1−β)g_t, C_t = (1−β)g_t+βM_t: w₀ = 1−β² = .0975, w_k = (1−β)β^{k+1},
  Σw = 1−β^{K+1} = .65944; κ(.95, K=20) = 0.063048 = muon.tex eq. (muon-kappa); stationary 0.030391. The implemented
  `nesterov_hist` matches the repository's `muon_direction` (lerp then (1−β)g+βM).
* **Predictions**: (1−√.9)⁻² = 379.74; κ/(1−κ) = 9; every bound/erf/Gaussian-factor B90 in the JSON recomputed to
  1e-6; erf crossings recomputed from the checkpoint (1968.9 / 132.3 / 1360.7) with an independent scipy implementation
  of ((Σ|μ_i| erf(√(B/2)|μ_i|/(√κσ_i)))/Σ|μ_i|)² = .9; momentum enters as σ→√κσ (ratio exactly 1/κ by construction).
* **Update rules**: sign; Signum = sign(EMA β=.9 from zero, no bias correction — scale-free); Muon0 = NS5(ĝ)·c_l;
  Muon = NS5(Nesterov β=.95)·c_l in float32 (repo NS5); MuonH = same direction, per-block û = u/‖u‖_F, W−ηRû, retract
  to ‖W‖_F = R, true loss after retraction; SOAP = rotate → bias-corrected Adam moments (.9,.98), ε=1e-8 → unrotate;
  learned basis = eigh of EMA(.95) of GGᵀ, GᵀG over the same 20 batches.
* **η protocol**: 14 log-spaced η per B plus one parabolic refinement computed from the 24 selection histories only;
  argmax on histories 0–23, evaluation on 24–47; no leakage (the window centre η*_∞ comes from the population gradient).
* **Reference Δ*(∞)**: same rule on the population gradient; for every stateful rule with a fixed basis a constant
  history gives exactly the stateless direction (Signum→sign(g); Nesterov→polar(g) by scale invariance; SOAP→
  g/(|g|+ε) in rotated coordinates), so this is the correct B→∞ limit of the fixed-parameter protocol. Only the
  learned-basis rule lacks a well-defined limit (D2).
* **R(B), crossing, bootstrap**: R = Δ_eval/Δ*(∞); first crossing of .9 linear in R vs log B (28.1 for Signum
  recomputed by hand); bootstrap over the 24 held-out histories per B; my 2000-resample CIs agree with the stored
  300-resample ones to a few percent (e.g. SGD 433–664 vs 444–654).
* **Table `tab:probe` and Results numbers**: all 8 rows (Δ*(∞), B90, CI, bound, erf) match the JSON/summary;
  17×/19× vs 15/16 ✓; 121 vs 127 ✓; 1.6 ✓; .21–.27 ✓ (but see D1); sᵀHs = 3.1×10⁴ ✓; 1.4% / 30% ✓; .83 at 256 ✓;
  only ".75 at 16,384" is off (D10). Bound conservative by 198× (SOAP) to 430× (MuonH) — "two to three orders" ✓.
* **Reproducibility**: replaying history 24 at B=16,384 from seed 100 on CPU gives decrease 0.30519 vs stored 0.30529 (MPS).
* **Scope statements**: early checkpoint (and why), one seed (discussion), SOAP re-implementation, KL-SOAP not probed,
  no training-level claim — all present and accurate; the log is candid about the learned-basis reference issue.

## Summary of the four observations
(i) supported, with wide ratio intervals (D3). (ii) supported at the B90 level; wording and citation to fix (D4).
(iii) supported and now quantitatively backed by tr(H) = 43 ± 3 and the curvature-corrected erf crossing (D6);
SOAP must be removed from "sign-type" (D1); add the H=I SGD number (D5). (iv) mechanism right, "rank-one" wrong,
"never saturates" must be stated as reference-dependent with the own-limit number (D2); not an η-window artefact (D7).
