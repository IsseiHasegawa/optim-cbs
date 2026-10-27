# T-SOAP response to review 1 (`reviews/T-SOAP_review_1.md`)

Date: 2026-10-02. Files changed: `overleaf/paper_parts/v2/soap_klsoap.tex`, `overleaf/experiments/v2/check_soap.py`,
`overleaf/experiments/v2/results/check_soap.json` (regenerated, 17 s, all asserts pass).
Standalone build `overleaf/paper_parts/v2/_test_soap.tex` (foundations + muon + soap): lualatex → bibtex → lualatex ×2, exit 0,
15 pages, no errors, no overfull boxes or undefined references in the SOAP part; aux files removed.

| # | Defect | Change |
|---|---|---|
| 1 (major) | `cor:soap-factors`: `B^loc_κ = c_K/(1−κ)+o(1)` meaningless; `B^loc=1` for `c_K≤0` not implied | Restated as a statement as κ→1: `B^loc_κ = c_K/(1−κ)(1+o(1))` if `c_K>0`; `sup_{κ<1} B^loc_κ < ∞` if `c_K<0`. Proof rewritten accordingly and ends with "the expansion says nothing about B<B_0 … has to be measured". `B^loc_.9 = 1` is now reported after the MC numbers as an observed first crossing with `R(1)=.9971±.0001`, `R(2)=.9997`, `R(4)=1.0002` (new `small_B_rows` in check (b), seeds × 4e5 histories). JSON key `B_loc_0.9_signal_regime` removed; replaced by `B_loc_tau_observed_mc` (=1) plus an explicit note and the asymptotic statement string. |
| 2 | `prop:soap-rho` proof: scale-invariance sentence valid only for Gaussian noise | Replaced by the CLT argument: common rescaling of the K batch means + convergence in law of `(√B x_{K−k,i})_k` to iid Gaussians, bounded continuous ratio ⇒ `E u_i² → E[(Σ w1 ξ)²/Σ w2 ξ²] > 0`. Added looseness note: `ρ_K² = 1.214` (K=20, β=(.9,.98)) vs Gaussian-limit `E u_i² = .0669` and Rademacher `.0674/.0668/.0666` at B=1/4/64 (new JSON keys). |
| 3 | growth at `β₁² = β₂` is linear in K, not geometric | Text: "`ρ_K²` grows geometrically if `β₁²>β₂` and linearly in K if `β₁²=β₂`"; JSON adds `rho_max_K_sq_when_beta1sq_eq_beta2_(0.95,0.9025)_linear_in_K` = 2.59, 5.13, 10.26, 20.51 at K=100…800 (exact doubling). |
| 4 | current-batch factor is `w_{1,0}²`, not `(1−β₁)²` | Corollary and proof now use `w_{1,0}² = (1−β₁)²/(1−β₁^K)²` ("`(1−β₁)²` for the unnormalised recurrence"). Number updated: frozen-incoming prediction `+.0056` with `w_{1,0}²=.0130`; the unnormalised convention of `cbs_opt/theory.py` (`+.0043`, factor `.0100`) is mentioned; that repo was not edited. Script reports both (`c_frozen_incoming_denominator_biascorrected_w10sq`, `..._unnormalised_(1-beta1)^2`). |
| 5 | "coincide" only up to signed permutation; simple spectrum; PD fixed points | (iii) now: eigenspaces coincide; simple spectra ⇒ bases coincide up to signed column permutations, under which the update is invariant (invariance argued in the proof); in general any common eigenvector choice gives identical laws. "every positive definite solution" stated. |
| 6 | hypothesis must be on `Ξ_B = ggᵀ+Σ/B` | (ii) defines `Ξ_B`; (iii) assumes `Ξ_B = C_R⊗C_L` for the batch size in use, with the explicit caveat that separability of `Ξ` does not imply separability of `Ξ_B`; proof uses batch gradients. Sentence after `eq:soap-klfixed` reworded. |
| 7 | nuclear noise term in foundations is `ν₁ = min{…}` | (i) now: "… ≥ max{…} ≥ min{…}, the latter being the nuclear noise term ν₁ of Proposition `prop:found-gns`". |
| 8 | noise-regime scope | Proposition states `μ_i=0` exactly + symmetric law; added "an asymmetric zero-mean law can give `E u_i ≠ 0`" and "the intermediate regime `0<|μ_i|≲σ_{Q,i}/√B` … is left open"; remark reworded to "exactly-zero-mean symmetric part of the complementary regime; the intermediate regime is open". |
| 9 (nits) | display `(a+2aμᵀb/(2a)·1/B)²`; `‖ρ_i‖_{L²}`; `β_j∈(0,1)` | Display is now `(a+μᵀb/B)²`; proof states `‖ρ_i‖_{L²}=O(B^{−3/2})` from the `p=6` bounds; hypothesis is `β₁,β₂∈[0,1)`. |
| 10 (nit) | κ clash | Kept κ for the saturation level to stay consistent with `foundations.tex` (which this part `\ref`s); added once, in `prop:soap-frozen`, "the saturation level κ∈(0,1) is unrelated to the filter factors κ_{j,K}". A global rename is the integrator's call. |
| 11 (nit) | bib keys absent from `references_v2.bib` | Not changed here (integrator owns `references_v2.bib`); the standalone test points at `references_reframed,references_stateful`, where `soap`, `lin`, `naganuma` resolve. |
| 12 (nit) | BLAS RuntimeWarnings | `np.seterr(over/invalid/divide="ignore")` in `__main__`; run is now silent. |

Unchanged (verified by the reviewer): stateless, frozen and joint laws, ρ_K bound, basis theorem (i),(iv), all quoted numbers.
Remaining known gaps (unchanged): finite-K `C_K ≤ κ_{1,K}` is grid-scanned only; `E u_i²` in the noise regime has no closed form;
KL fixed-point uniqueness in the non-separable example is observed, not proved.
