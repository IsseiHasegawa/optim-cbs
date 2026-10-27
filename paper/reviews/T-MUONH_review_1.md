# Review R-MUONH (round 1): `paper_parts/v2/muonh.tex`

Reviewer: independent mathematical reviewer (R-MUONH). Date: 2026-10-02.
Files reviewed: `overleaf/paper_parts/v2/muonh.tex`, `overleaf/experiments/v2/check_muonh.py`, `results/check_muonh.json`, `results/check_muonh.log`; dependencies `muon.tex`, `foundations.tex`; spec `research/v2/THEORY_BLUEPRINT.md` section 7.
Reviewer artefacts: `overleaf/experiments/v2/review_check_muonh.py` (independent sympy/numeric re-derivation, all checks pass); `check_muonh.py` was rerun and reproduces the committed JSON exactly (max relative discrepancy 0.0, runtime 44 s on this machine).

## Verdict: MAJOR revision

The Lemma, the scale-invariance Proposition and the magnitude-alignment Proposition are correct as stated. The general-layer Theorem is correct for the exact polar factor (deterministic update norm) but its proof does not go through for the Newton-Schulz case it is written for, because the effective step eta_eff = eta R/ell is random and is pulled out of the expectation; the O(eta^3) remainder is also interchanged with the maximisation over the step without justification. Two further statements in the surrounding text are factually wrong or misapplied (the explanation of the B=1 number; applying Prop. 3 to the cross-entropy layer), and the symbol kappa is used with two meanings. All fixes are local; nothing is blocking.

## Defects

### D1 [major] Theorem `thm:muonh-cbs`, proof, first display and "First order" paragraph: random eta_eff pulled out of the expectation
Location: lines 83-89.
What is wrong: eta_eff = eta R/ell with ell = ||p_NS(C_hat)||_F. For the exact polar factor ell = sqrt(r) is deterministic, but then a_NS = b_NS = 1 and every b/a factor in the theorem is trivial. For NS5 (the case the theorem is written for, with gains a_NS <= f <= b_NS) ell fluctuates with the batch (JSON: ell_std up to 0.13 at B=4,16). The proof writes L(W) - L(W^+) = eta_eff <G,P_T u> + ... per realisation, then bounds E<G,P_T u> and multiplies by eta_eff as if it were a constant. For a deterministic angular step eta, the true first-order term is eta R E[<G,P_T u>/ell], and E[X/ell] is not E[X]/ell nor even bounded below by E[X]/ell_max when X takes both signs (toy: ell in {0.7,1.1}, X in {-1,+2} each w.p. 1/2 gives E[X/ell] = 0.195 < E[X]/ell_max = 0.455). The same issue affects the second-order term (eta_eff^2 random), though there a worst-case bound would suffice since the term is negative.
Concrete fix (either):
(a) State the theorem under "ell almost surely constant" (as Prop. 2 item 1 already does) and say explicitly that for NS5 this is an approximation; or, better,
(b) keep the deterministic angular step eta and work with u_hat = u/ell directly, with ell in [ell_min, ell_max] subset of [sqrt(r) a, sqrt(r) b] a.s.: <C_hat,u_hat> >= a ||C_hat||_S1/ell_max, |<E,u_hat>| <= b ||E||_S1/ell_min, |<w_hat,u_hat>| <= b ||w_hat||_S1/ell_min, ||P_T u_hat||_Sinf <= b(1+K)/ell_min. This yields
  L(W) - E L(W^+) >= eta R [ (a/ell_max)||G||_S1 - (b/ell_min)(nu_B + |<w_hat,G>| ||w_hat||_S1) ] - (eta R)^2 Lambda'/2 + rem,
  B_MuonH = (b/a)^2 rho_ell^2 kappa_w tr(C_row^{1/2})^2 / ( ||G||_S1 - (b/a) rho_ell |<w_hat,G>| ||w_hat||_S1 )_+^2, rho_ell = ell_max/ell_min (<= b/a).
This reduces to the present statement when rho_ell = 1 (exact polar) and ties in with Prop. 3's rho. The sentence "when <W,G>=0, B_MuonH = B_Muon" must then be qualified by rho_ell = 1.

### D2 [major] Theorem `thm:muonh-cbs`, eq. (muonh-progress) -> (muonh-gns): O(eta^3) remainder vs. maximisation over the step
Location: lines 72-77 and 95 ("so that, up to the O(eta^3) remainder ... Maximising the right-hand side over eta_eff >= 0 gives (muonh-gns)").
What is wrong: the maximiser of the quadratic is eta_eff^* = (a||G||^T - b nu_B)/Lambda = O(1), so the dropped remainder is not small at the point where the bound is evaluated. Interchanging "up to O(eta^3)" with max over eta is not justified, and (muonh-gns) is therefore not a statement about Delta^*(B) as defined in the foundations part. Muon's Theorem has no such gap because its quadratic model is exact in the step; here the nonlinearity of the retraction is the new ingredient and must be controlled, not dropped. The O(eta^3) constant must also be uniform over realisations of u_hat for the expectation to be taken (it is, but this is not said).
Concrete fix: the remainder is explicitly controllable. ||w_hat - eta u_hat||^{-1} = (1 - 2 eta c + eta^2)^{-1/2} = sum_k P_k(c) eta^k (Legendre generating function; the proof's coefficients 1, c, (3c^2-1)/2 are P_0, P_1, P_2), with |P_k(c)| <= 1. Hence for 0 <= eta <= 1/2,
  || W^+/R - [w_hat - eta P_T u_hat - eta^2(...)] ||_F <= sum_{k>=3} eta^k + sum_{k>=2} eta^{k+1} = 2 eta^3/(1-eta) <= 4 eta^3,
uniformly in (w_hat,u_hat). With this, either (i) carry an explicit -C_3 eta^3 term (C_3 from ||G||_F, lambda, R and the above) and state Delta^*(B) >= max_{eta <= 1/2}[quadratic - C_3 eta^3], or (ii) define the second-order (small-angular-step) lower bound as the object whose saturation defines the bound-based CBS, and say so in the theorem statement instead of "up to the O(eta^3) remainder".

### D3 [major] Symbol kappa has two meanings; nu_B does not match the Muon part
Location: lines 34-35 (B^loc_kappa, kappa = saturation level), lines 63, 78, 80 (kappa = filter factor), line 80 (kappa' = saturation level).
What is wrong: `muon.tex` reserves kappa for the saturation level ("filter factors carry a subscript (kappa_w, kappa^Nes)"); this part uses B^loc_kappa in Prop. 2 and then kappa as the filter factor in the Theorem, with kappa' for the saturation level. The filter factor kappa is never defined in this part. Also nu_B uses tr(C_row^{1/2}) only, while Theorem `thm:muon-cbs` uses nu_1 = min{tr C_row^{1/2}, tr C_col^{1/2}}, so "B_MuonH = B_Muon when <W,G>=0" is literally false whenever the column bound is the smaller.
Concrete fix: replace kappa by kappa_w (= kappa^Nes_{beta,K} of eq. muon-kappa) in lines 63, 78, 80; write B^bnd_CBS(kappa) as in `muon.tex`; use nu_1 in nu_B and in B_MuonH.

### D4 [major] Wrong explanation of ell/sqrt(r) = .17 at B = 1
Location: line 60, last sentence ("the small-B regime where the normalised momentum is dominated by many small singular values ... the a_NS(s_min) -> 0 caveat").
What is wrong: (i) there is no momentum in the scale-invariant test of `check_muonh.py` (direction_fn is applied to the raw batch gradient). (ii) A single-sample cross-entropy gradient is exactly rank one (G = delta x^T), so p_NS has one nonzero singular value f(1) = 0.6964 and ell/sqrt(r) = 0.6964/4 = 0.1741 exactly (JSON: ell_mean = 0.69644, ell_std = 4e-7; I verified rank(G) = 1 at B = 1, rank 4 at B = 4, rank 16 at B = 16 with the script's seed). This is the rank-deficiency effect of Remark `rem:muon-rank` (ell in [sqrt(rank) a, sqrt(rank) b], rank <= B), not the a_NS(s_min) -> 0 caveat, and it also explains ell/sqrt(r) = .48 at B = 4.
Concrete fix: rewrite the sentence: "At B < r the batch gradient has rank at most B, so ell = (sum of f(s_i)^2 over the B nonzero singular values)^{1/2} is at most sqrt(B) b_NS; at B = 1 the gradient is rank one and ell/sqrt(r) = f(1)/sqrt(r) = .17 exactly. This is the rank-deficiency effect of Remark rem:muon-rank, not a Hyperball effect." Correspondingly, line 44 and the Theorem's proof use ell >= sqrt(r) a_NS, which requires all r singular values nonzero; say "full rank" or use rank rho.

### D5 [major] Prop. 3 applied outside its hypotheses
Location: line 60, first sentence ("so (muonh-rho-bound) bounds the MuonH-Muon difference by the realised norm spread") and "far inside the bound".
What is wrong: Prop. 3 is stated for an isotropic quadratic hI and needs A >= 0 a.s.; the test is a cross-entropy layer with non-isotropic Hessian, and <G,u> >= 0 is not guaranteed for noisy batches. The script itself notes "requires A>=0; report only". The comparison with the numbers is heuristic, not an instance of the proposition.
Concrete fix: (a) generalise Prop. 3's rho-bounds to any quadratic model with H >= 0 at zero cost: D_base = (E[ell A])^2/(2 E[ell^2 v^T H v]), D_norm = (E A)^2/(2 E[v^T H v]); since E[ell^2 Q] lies in [ell_min^2, ell_max^2] E[Q] for Q = v^T H v >= 0, rho^{-2} <= D_base/D_norm <= rho^2 holds verbatim (only the covariance iff-form is specific to hI). (b) Reword line 60: "under the quadratic model with A >= 0, (muonh-rho-bound) bounds ...; the measured difference ... is consistent with this".

### D6 [minor] Theorem statement: Lambda's dependence and undefined Delta_lower(infinity)
Location: lines 70, 76-77.
Lambda also depends on a_NS and r (both appear in the formula at line 92-93). Delta_lower(infinity) is used in (muonh-gns) but not defined in this part; in `muon.tex` it is a^2||G||^2_S1/(2 b^2 Lambda_Muon), a different quantity. Define Delta_lower_MuonH(infinity) := a^2 (||G||^T_S1)_+^2/(2 Lambda). State the convention when ||G||^T_S1 <= 0 (B_MuonH = infinity, bound trivial).

### D7 [minor] The "collecting" step for Lambda does not produce the displayed Lambda
Location: lines 90-94.
The displayed steps (ell^2 <= r b^2, |<G,P_T u_hat>| <= ||G|| b(1+K)/ell, ell >= sqrt(r) a) give a sphere constant (2/R)[ r b^2 |<G,w_hat>|/2 + sqrt(r) b^3/a ||G||_S1 (1+K) ], whereas the written Lambda has r b^3/a in the second term, i.e. larger by sqrt(r). The written Lambda is therefore still a valid (looser) bound (verified in `review_check_muonh.py`), but it is not what the steps yield. Better: bound ell^2 (1/ell) = ell <= sqrt(r) b directly, giving Lambda_sphere = (2 r b^2/R)[ |<G,w_hat>|/2 + ||G||_S1 (1+K)/sqrt(r) ], which needs no lower bound on ell (hence no full-rank assumption). Harmless for the CBS since Lambda cancels.

### D8 [minor] Radius-independence over-claimed
Location: line 98, last sentence.
On a non-scale-invariant layer R enters the sphere term (ell^2/R), so the exact Delta^*(B), R(B) and B^loc do depend on R; only the bound-based B_MuonH (R cancels) and the scale-invariant case are radius-free. Restrict the sentence accordingly.

### D9 [minor] Prop. 2 wording
Location: lines 34-35.
"If ell is deterministic given the batch-size distribution" -> "if ell is almost surely constant (the constant may depend on B)". "every GNS or bound-based CBS of MuonH coincide" is too sweeping; say "the bound-based quantities of Theorem thm:muonh-cbs computed for MuonH coincide with those of the base update (<W,G> = 0, ell constant)". Nit: W~ must be nonzero (fails only if eta = 1 and u_hat = w_hat).

### D10 [minor] Lemma: remainder uniformity
Location: lines 12-21.
State that the O(eta^3) constant is uniform over unit (w_hat, u_hat), since the Theorem takes expectations; the Legendre bound 2 eta^3/(1-eta) from D2 gives this in one line.

### D11 [minor] Numbers reported but not in the JSON
Location: line 41 ("eta^*_MuonH = eta^*_Muon sqrt(r)/R as predicted"), line 98 ("3.19 against ||G||_S1").
R and the step-size ratio are not recorded; I reproduced R = 24.225 and eta_muonh/eta_muon = 0.165117 = sqrt(16)/R at all five B, so the claim is true, but the script should store and assert it. Line 98 should give ||G||_S1 = 4.50 (4.51 for the negative case), so ||G||^T_S1 = 1.31 > 0 (bound non-vacuous).

### D12 [nit] Line 25: HW = -G is derived but never used; either use it or drop it.

### D13 [nit] Cross-references to the Muon/foundations parts are in prose ("the Muon part gives ...", "Jensen alignment bound with gains"); the labels lem:muon-ns, thm:muon-cbs, lem:found-noise, prop:found-gns exist, use \ref.

### D14 [nit] LaTeX: standalone compile (`_test_muonh.tex`, lualatex) is clean except two overfull hboxes: eq. (muonh-gns) at line 79 (41.8 pt) and the proof display at line 88 (19.5 pt). Split (muonh-gns) with `gathered` as in `muon.tex` eq. (muon-cbs).

## Verified as correct

- Lemma `lem:muonh-expansion`: re-derived with sympy for general unit vectors in R^4 (no rotation trick); the inverse-norm coefficients 1 + eta c + eta^2(3c^2/2 - 1/2), the product, the decomposition u_hat = P_T u_hat + c w_hat, and the final second-order term all check; the truncated expansion stays on the sphere to O(eta^2); the second-order radial component is -(1-c^2)/2; finite-difference remainder ratios 7.97-7.99 per halving (paper: 8.02, 8.01).
- Prop. `prop:muonh-scale-invariant`: W^+ = (R/||W - eta_eff u||_F)(W - eta_eff u) with a positive scalar for every eta (numerically on random shapes); L(W^+) = L(W - eta_eff u) is exact; ||U V^T||_F^2 = tr(V U^T U V^T) = r for full-rank thin factors; eta -> eta_eff is a bijection when ell is constant; the rerun of `check_muonh.py` reproduces the committed JSON bit-for-bit, relative error 1.4e-15 at all B, ell = 4 with std ~1e-15.
- Prop. `prop:muonh-magnitude`: D_base and D_norm re-derived from the quadratic objective; the covariance iff-condition is equivalent to E A sqrt(E ell^2) >= E[ell A] (both numerators positive by hypothesis); rho^{-2} <= D_base/D_norm <= rho^2 and |D_norm - D_base|/D_base <= rho^2 - 1 verified on 2000 random distributions with A >= 0; max{rho^2 - 1, 1 - rho^{-2}} = rho^2 - 1 (difference (rho^2-1)^2/rho^2); A >= 0 is necessary and is stated (counterexample without it: ratio 19.6 > rho^2 = 4).
- Theorem `thm:muonh-cbs` (modulo D1, D2): <G,P_T u> = <G,u> - <w_hat,G><w_hat,u>; |<w_hat,u>| <= ||w_hat||_S1 ||u||_Sinf <= b_NS ||w_hat||_S1 (nuclear/spectral duality plus Lemma lem:muon-ns; checked on 200 random NS5 outputs, max ratio 0.18); the radial term enters the optimised progress with the factor b/a as in ||G||^T_S1 (the blueprint's 1/a is indeed wrong, b/a is right); ||P_T u||_Sinf <= b(1 + ||w_hat||_S1 ||w_hat||_Sinf); the optimised quadratic gives (a||G||^T - b nu_B)_+^2/(2 Lambda) and factors to (1 - sqrt(B_MuonH/B))^2 with the stated B_MuonH; Lambda cancels in B^bnd_CBS, so the sphere term does not affect the bound-based CBS; the written Lambda dominates the true worst case; reduction to (b/a)^2 kappa B_S1 when <W,G> = 0.
- Prose claims checked against the JSON: 8.0 per halving; 1.4e-15; 16x32; B in {1,4,16,64,256}; ell = 4; NS5 norms .841/.011/[.803,.882] and .884/.942/.903 with std < .01; 4.5e-3; .17 at B=1; 24x12; 3.19; identity E_align_full - E_align_tangent = E<w_hat,G><w_hat,u> at every B; "sign not fixed by the sign of <w_hat,G>" (JSON: true for +1, false for -1). The blueprint's "sign follows the radial term" claim is correctly dropped.
- Citations `hyperball`, `hypertransfer` exist in `references_reframed.bib`; all labels defined and referenced consistently within the part.
