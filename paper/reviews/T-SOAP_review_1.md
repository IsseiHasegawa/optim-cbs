# R-SOAP review 1 — `overleaf/paper_parts/v2/soap_klsoap.tex` (+ `experiments/v2/check_soap.py`)

Reviewer: R-SOAP (independent). Date: 2026-10-01.
Reproductions: `python3 overleaf/experiments/v2/check_soap.py` (14.4 s, exit 0, all asserts pass) and the reviewer script
`python3 overleaf/experiments/v2/review_check_soap.py` (sympy Taylor check, exact-moment re-derivation of the frozen law,
Monte Carlo of E u_i at mu_i = 0 for Rademacher / Student-t3 / Gaussian / asymmetric two-point noise, 400x400 beta-grid scan of
C_K <= kappa_{1,K} for K in {2,3,5,20,100,inf}, rho_K growth at beta1^2 = beta2, R(B) for B in {1,2,4,8,16} in the joint example,
KL fixed point from random PD starts under a separable second moment).

## Verdict: **minor revision** (no blocking defect; one major logical overreach in Corollary `cor:soap-factors`; the rest are
proof-precision, scope and wording fixes).

The mathematics of the three laws (stateless = rotated sign descent, frozen denominator = preconditioned Euclidean with factor
kappa_{1,K}, live joint moments = c_K expansion), the rho_K bound and the basis theorem are correct as far as I can verify, and every
number quoted in the text reproduces from `check_soap.json`. The part correctly refrains from the false blueprint §4.6 identification
"rotated-l1 minimum = nuclear noise term" (Theorem `thm:soap-basis`(i) says explicitly they are different quantities).

## Defects

1. **[major] Corollary `cor:soap-factors`, display for B^loc_kappa and the sentence "uses that R(B) >= 1 for all large B when c_K < 0".**
   The theorem is an asymptotic expansion as B -> infinity at fixed kappa. It cannot determine B^loc_kappa = inf{B : R(B) >= kappa}
   at a fixed kappa in (0,1): (a) when c_K > 0 the formula c_K/(1-kappa) is often < 1 (in the paper's own example a positive c_K of
   order 10^-2 would give B^loc_{.9} ~ 0.05, not a batch size), and the "o(1)" has no limiting variable; (b) when c_K <= 0 the
   expansion only says R(B) >= kappa for all B >= B_0(kappa), it says nothing about B = 1,...,B_0 - 1, so "B^loc_kappa = 1" does not
   follow. (It happens to be true numerically in the example: my MC gives R(1) = 0.9972, R(2) = 0.9998, R(4) = 1.0002, so
   B^loc_{.9} = 1 there, but that is a Monte Carlo fact, not a corollary of the theorem.)
   *Fix.* State the rigorous content: "as kappa -> 1, B^loc_kappa = c_K/(1-kappa) (1+o(1)) if c_K > 0; if c_K < 0, B^loc_kappa stays
   bounded as kappa -> 1 (R(B) > 1 for all B >= B_0)". Report "B^loc_{.9} = 1 for the live update" after the MC numbers as an observed
   value (add R(1) = .997 to the check / JSON), not as a consequence of the corollary. Also fix `check_soap.py` key
   `B_loc_0.9_signal_regime` = c/(1-kappa) = -0.0237, which is meaningless as printed.

2. **[minor] Proposition `prop:soap-rho`, proof, sentence "the ratio is invariant under rescaling the noise, so its second moment does not
   depend on B through the noise amplitude".** This is only true when the batch-mean law is a scale family (Gaussian). For general
   symmetric per-sample laws the shape of the batch-mean law changes with B, and E u_i^2 does depend on B: reviewer MC
   (beta = (.9,.98), K = 20): Rademacher E u_i^2 = .0674 (B=1), .0669 (B=4), .0668 (B=64); Student-t3 .0659 -> .0663; Gaussian .0666 at
   all B. The *conclusion* ("does not vanish as B -> infinity") is correct: the ratio is bounded by rho_K, the K-vector of batch means
   converges in law to a Gaussian vector (CLT), so E u_i^2 -> E[(sum_k w_{1,k} xi_k)^2 / sum_k w_{2,k} xi_k^2] > 0 with xi iid N(0,1).
   *Fix.* Replace the sentence by the CLT argument (one line). Optionally note that this Gaussian limit (.067 here) is far below
   rho_K^2 = 2.83, so the displayed lower bound on Delta^* with rho_K^2 in the denominator is loose by a large factor.

3. **[minor] Proposition `prop:soap-rho`, "rho_K -> infinity geometrically if beta_1^2 >= beta_2".** At equality the summands
   (beta_1^2/beta_2)^k are constant, so rho_K^2 grows linearly in K (reviewer check: beta_1 = .95, beta_2 = .9025 gives rho_K^2 =
   2.60, 5.13, 10.26, 20.51, 41.03 at K = 100, 200, 400, 800, 1600 — exact doubling), i.e. rho_K ~ sqrt(K), not geometric.
   *Fix.* "geometrically if beta_1^2 > beta_2 and like sqrt(K) if beta_1^2 = beta_2".

4. **[minor] Corollary `cor:soap-factors` and the "frozen incoming denominator predicts +.0043" sentence; `check_soap.py` model
   `frozen` (Cf = (1-beta_1)^2).** With the bias-corrected weights of eq. `eq:soap-recurrence` the weight of the current batch is
   w_{1,0} = (1-beta_1)/(1-beta_1^K), not (1-beta_1); the corollary says "for the same filter weights" and then uses (1-beta_1)^2.
   For K = 20, beta_1 = .9 the factor is w_{1,0}^2 = .01297 instead of .0100, so the quoted +.0043 becomes +.0056 (sign and
   conclusion unchanged).
   *Fix.* Write w_{1,0}^2 ("= (1-beta_1)^2 without bias correction") and update the number, or state that the current-batch model uses
   the unnormalised recurrence.

5. **[minor] Theorem `thm:soap-basis`(iii), "the two population bases coincide".** Eigenvector matrices are determined only up to a
   signed permutation, and, for repeated eigenvalues of C_L or C_R, up to a rotation inside each eigenspace. The three laws are invariant
   under signed permutations of the columns of Q (I checked: u = Q(m/sqrt v) is unchanged) but not under rotations inside an eigenspace.
   *Fix.* Add "when C_L and C_R have simple spectra; in general the eigenspaces coincide, and any common choice of eigenvectors gives
   identical laws". Also state that fixed points are sought among positive definite pairs (B^{-1} must exist).

6. **[minor] Theorem `thm:soap-basis`(ii)-(iii) and the sentence after eq. `eq:soap-klfixed`.** The actual SOAP/KL-SOAP estimators
   average *batch* gradients, whose second moment is Xi_B = g g^T + Sigma/B, while the theorem's hypothesis is separability of the
   single-sample Xi = g g^T + Sigma. Separability of Xi does not imply separability of Xi_B for B > 1 (unless g g^T and Sigma are
   separately Kronecker). The text flags the eigenvector issue but then (iii) concludes "the three batch-response laws ... are identical"
   at a general B.
   *Fix.* State the hypothesis as "Xi_B = g g^T + Sigma/B is separable for the batch size in use" (this is what the proof actually
   needs; the proof is unchanged with C_L, C_R those of Xi_B), or restrict (iii) to the per-sample statement.

7. **[minor] Theorem `thm:soap-basis`(i), "is at least the nuclear noise term max{tr C_row^{1/2}, tr C_col^{1/2}} of spectral
   descent".** In `foundations.tex` the nuclear noise term used in Prop. `prop:found-gns` is nu_1 = min{...} (Lemma
   `lem:found-noise`(ii)); Prop. `prop:found-kron` proves the stronger ">= max{...}". Calling max{...} "the nuclear noise term of
   spectral descent" is inconsistent with the foundations' definition.
   *Fix.* "... is at least max{...} >= min{...}, the latter being the nuclear noise term nu_1 of Proposition `prop:found-gns`".

8. **[minor] Remark `rem:soap-scope` / Proposition `prop:soap-rho` scope.** The proposition covers only coordinates with mu_i = 0
   exactly and a symmetric per-sample law; the remark says it "bounds the cost of the complementary regime", but the intermediate
   regime 0 < |mu_i| <~ sigma_i/sqrt(B) (the one the blueprint item 4 names) is not covered: there E u_i != 0 and neither expansion
   applies. (The reviewer MC also confirms that symmetry, not just zero mean, is needed: an asymmetric zero-mean two-point law gives
   E u_i = -.019 at B = 1, -.008 at B = 4, -.002 at B = 64.)
   *Fix.* Say "the exactly-zero-mean symmetric part of the complementary regime"; the Gaussian-noise case could be handled exactly
   per coordinate as in Theorem `thm:found-erf` only for the stateless filter, so leave the intermediate regime explicitly open.

9. **[nit] Proof of Theorem `thm:soap-joint`.** (a) The display `(a+2a mu^T b/(2a) * 1/B)^2` is `(a + mu^T b/B)^2`; write the latter.
   (b) The covariance step needs the L^2 norm of the remainder, ||rho_i||_{L^2} = O(B^{-3/2}) (available from the L^p bounds with
   p = 6), not only E|rho_i|; say so. (c) The hypothesis "beta_1, beta_2 in (0,1)" excludes beta_j = 0, which the proof also covers.

10. **[nit] Notation clash.** In Prop. `prop:soap-frozen`, B^loc_kappa = kappa/(1-kappa) kappa_{1,K} B_{P,H} uses kappa both as the
    saturation level and as the filter factor kappa_{1,K} (inherited from foundations). Consider a different symbol for the level
    (e.g. tau or kappa_sat) across the v2 parts.

11. **[nit] Bibliography.** `\citep{soap,lin}` and `\citep{naganuma}` resolve only in `references_reframed.bib`; the keys are absent
    from `references_v2.bib`, which the blueprint names as the integrator's bib file. The standalone test harness compiles (see below)
    only if it points at the reframed bib.

12. **[nit] `check_soap.py` output.** Harmless but noisy RuntimeWarnings ("divide by zero encountered in matmul") from the BLAS build on
    tiny matmuls; suppress with `np.errstate` or einsum as already done in `rotated_gns`.

## Verified as correct (with how)

- **(a) Stateless limit.** K = 1 or beta_1 = beta_2 = 0 gives w_{j,0} = 1 so m/sqrt(v) = sign(x); the rotated-l_infty geometry has dual
  ||Q^T .||_1 and the Lemma `lem:found-noise`(iii) constant ||sigma_Q||_1 inserted in Prop. `prop:found-gns` gives exactly the displayed
  bound, B_{Q,1} and B^bnd. The Gaussian diagonal-H_Q exact law follows from Theorem `thm:found-erf` in rotated coordinates (u^T H u =
  sum h_{Q,i} since sign^2 = 1). Consistent with foundations.
- **(b) Frozen-denominator law.** Re-derived: u = P^{-1} m_amb with P = Q diag(sqrt v) Q^T, E u = P^{-1} g, Cov(m_amb) =
  sum_k w_{1,k}^2 Sigma/B = kappa_{1,K} Sigma/B, so E[u^T H u] = g^T P^{-1} H P^{-1} g + kappa_{1,K} tr(P^{-1} H P^{-1} Sigma)/B and
  Delta^* = (g^T P^{-1} g)^2 / (2 g^T P^{-1} H P^{-1} g) (1 + kappa_{1,K} B_{P,H}/B)^{-1}: exact, positive part inactive. B_{P,H}
  is the foundations' definition; the reductions are right as printed: H = P gives tr(P^{-1} Sigma)/||g||^2_{P^{-1}} (the Euclidean GNS
  in the P^{-1} metric), H = I gives tr(P^{-2} Sigma)/||P^{-1} g||_2^2, P = H = I gives tr Sigma/||g||^2. (The task brief's
  "reduces to tr(P^{-1}Sigma)/||g||^2_{P^{-1}} at H = I" is a slip in the brief, not in the part.) Numerics: kappa_{1,K} = .1090,
  B_{P,H} = 1.061, max MC error 4.3e-4, B^loc_{.9} = 1.04 reproduce; reviewer exact-moment check agrees to 1e-13.
- **(c) Joint-moment theorem.** sympy confirms the second-order expansion of m/sqrt(v) with coefficients (d_1 - d_2)/mu, -z/(2 mu^2),
  3 d_2^2/(2 mu^2), -d_1 d_2/mu^2; taking expectations gives M_K = -1 + 3 kappa_{2,K} - 2 kappa_{12,K}; the linear part is A(d_1 - d_2)
  so Cov = C_K A Sigma_Q A/B with C_K = kappa_1 + kappa_2 - 2 kappa_12 = sum (w_1 - w_2)^2; the first-order expansion of the ratio gives
  c_K = (2 s^T H b + tr HV)/q - 2 mu^T b/a, which is eq. `eq:soap-ck` (sympy). The condensed proof matches the v1 full proof
  (`archive/.../proofs_en.tex`) step for step; the remainder bound under bounded fixed-sign support and the O_{L^2}(B^{-1}) covariance
  argument are sound. Numbers: kappa_{1,K} = .0672, kappa_{2,K} = .0507, kappa_{12,K} = .0533, C_K = .0112, M_K = -.955,
  c_K = -.00237 = .00483 - .00721; population-denominator +.0214 and frozen +.0043 reproduce from the stated substitutions; MC rows
  reproduce.
- **(c) Corollary inequalities.** 0 <= C_K <= kappa_1 + kappa_2 (kappa_12 >= 0); C_K = 0 iff beta_1 = beta_2 for K >= 2 (ratio
  w_{j,1}/w_{j,0} = beta_j); stationary C <= kappa_1 iff kappa_2 <= 2 kappa_12 iff beta_1(2 + beta_2) <= 1 + 2 beta_2, and
  (1 + 2 beta_2)/(2 + beta_2) >= beta_2 iff beta_2^2 <= 1: all algebra re-derived. Finite-K scan (reviewer, 400x400 grid in
  [.01,.999]^2, K in {2,3,5,20,100,inf}): max(C_K - kappa_{1,K}) under beta_1 <= beta_2 is -1/K-ish (-.5, -.33, -.2, -.05, -.01,
  -5e-4), and the stationary condition beta_1 <= (1 + 2 beta_2)/(2 + beta_2) also gave zero violations at every finite K scanned.
  The part's "-1.0e-2" (largest over K in {2,5,20,100}) is reproduced.
- **(d) rho_K bound.** Cauchy-Schwarz step correct and tight (equality when |x_{K-k}| proportional to w_{1,k}/w_{2,k} with common sign);
  stationary closed form (1-beta_1)^2/((1-beta_2)(1-beta_1^2/beta_2)) correct; rho_200 = 1.683, rho_inf = 1.698 reproduce; growth
  1.25 -> 4.28 for (.95,.9) reproduces. E u_i = 0 under symmetry: the sign flip of the whole i-th coordinate history is a symmetry
  of its joint law (products of symmetric iid samples), m_i is odd, v_i even, |u_i| <= rho_K integrable, so the argument is valid
  (marginal symmetry of the rotated coordinate suffices since u_i depends only on that coordinate's history). MC: |E u_i| < 1e-3
  (within 2 s.e.) for Rademacher, Student-t3 and Gaussian at B in {1,4,64}, nonzero for asymmetric zero-mean noise.
- **(e) Basis theorem.** E[G M G^T] = C_L tr(C_R M) and E[G^T M G] = tr(C_L M) C_R under Xi = C_R (x) C_L (column-major indices
  checked); fixed-point family (alpha C_L, alpha^{-1} C_R) with alpha free and no other PD solutions; reviewer iteration from three
  random PD starts lands on the family in one step (error < 1e-15). Non-separable example numbers reproduce: SOAP (4.393, 5.050,
  .757), KL (3.752, 3.999, .880), B^bnd_{.9} = 287 / 334, tr Sigma^{1/2} = 2.608, Sigma-eigenbasis GNS .302, lower bound .190,
  random Kronecker range [.474, 1.220], basis mismatch .34 / .19, KL converged in 520 iterations. Separable check: mismatch < 1e-15,
  GNS 27.50 for both.
- **(f) LaTeX.** All 17 `\ref` targets resolve (foundations or this part); macros (\E, \Cov, \tr, \diag, \sign, \norm) match
  foundations; the "\mathsf B is not a batch size" disambiguation is helpful; labels follow the `*:soap-*` convention. Standalone compile:
  `lualatex -interaction=nonstopmode -halt-on-error paper_parts/v2/_test_soap.tex` (run from `overleaf/`) exits 0 with no errors and no
  overfull boxes on the first pass (undefined refs/cites on that pass are the usual no-aux/no-bibtex noise; see defect 11 for the bib keys).
