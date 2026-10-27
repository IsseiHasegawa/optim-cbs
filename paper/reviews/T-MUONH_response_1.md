# T-MUONH response to review round 1

Date: 2026-10-02. Files changed: `overleaf/paper_parts/v2/muonh.tex` (rewritten), `overleaf/experiments/v2/check_muonh.py` (+ regenerated `results/check_muonh.json`, `.log`; runtime 39.7 s, exit 0). Standalone compile (`_test_muonh.tex`, lualatex + bibtex + 2×lualatex): exit 0, no errors, **no overfull boxes**; the only undefined references are the cross-part labels (`ass:muon`, `eq:muon-kappa`, `lem:found-align`, `lem:found-noise`, `lem:muon-filter`, `lem:muon-ns`, `rem:muon-rank`, `sec:muon`, `sec:soap`, `thm:muon-cbs`), which resolve in the integrated document.

| Defect | Change |
|---|---|
| D1 (random η_eff pulled out of E) | Theorem rewritten with a deterministic angular step η and û=u/ℓ, under ℓ∈[ℓ_min,ℓ_max] a.s. (full-rank NS5: ℓ_min=√r a, ℓ_max=√r b), ρ_ℓ=ℓ_max/ℓ_min. First order: ⟨C̄,u⟩≥a‖C̄‖_{S1}≥0 so ⟨C̄,û⟩≥a‖C̄‖_{S1}/ℓ_max; the two sign-indefinite terms use 1/ℓ_min with absolute values; then Jensen. Result: A₁(B)=(a/ℓ_max)‖G‖^T_{S1}−(b/ℓ_min)ν_B with ‖G‖^T_{S1}=‖G‖_{S1}−(b/a)ρ_ℓ|⟨ŵ,G⟩|‖ŵ‖_{S1}, and 𝔅_MuonH=(b/a)²ρ_ℓ²κ_w ν₁²/(‖G‖^T_{S1})₊², exactly the reviewer's formula. The proof states explicitly that every inequality is applied to a quantity of known sign. Statement: when ⟨W,G⟩=0, 𝔅_MuonH=ρ_ℓ²𝔅_Muon, equal to 𝔅_Muon iff ρ_ℓ=1 (exact polar), ≤(b/a)²𝔅_Muon under full-rank NS5. |
| D2 (O(η³) vs max over η) | Lemma now carries the Legendre bound ‖ρ₃‖_F≤2η³/(1−η)≤4η³ for η≤½, uniform in (ŵ,û). Theorem gives the explicit inequality 𝓛(W)−E𝓛(W⁺)≥ηR A₁−½(ηR)²Λ−C₃η³ for 0≤η≤½ with C₃=4R‖G‖_F+7λ_H R² (derived: ‖Δ‖_F≤Rη(1+7η/2), (1+7η/2)²≤1+14η for η≤½, |R⟨G,ρ₃⟩|≤4R‖G‖_Fη³), then Δ*(B)≥Δ̲_MuonH(B)−C₃η_q³ whenever the quadratic maximiser η_q=A₁₊/(RΛ)≤½, and the bound-based GNS/CBS is defined from the second-order bound Δ̲_MuonH, stated as such. |
| D3 (κ, ν_B) | κ = saturation level, κ_w = filter factor of eq:muon-kappa; ν_B=√κ_w ν₁/√B with ν₁=min{tr C_row^{1/2}, tr C_col^{1/2}} as in thm:muon-cbs. |
| D4 (ℓ/√r=.17 at B=1) | Rewritten: rank ≤ B at B<r, ℓ≤√B b_NS; at B=1 the cross-entropy gradient is rank one, ℓ/√r=f(1)/√r=.6964/4=.1741 exactly, .48 at B=4; attributed to rem:muon-rank; "ℓ≥√r a_NS requires full rank" stated; the wrong momentum/s_min explanation removed. |
| D5 (Prop. 3 outside hypotheses) | Prop. 3 generalised to any H⪰0 with Q=vᵀHv (ρ-bounds verbatim; covariance iff-form kept for hI only). Cross-entropy comparison now worded "consistent with", with the caveats (non-isotropic Hessian, A≥0 not guaranteed) stated. |
| D6 (Λ, Δ̲(∞)) | New Λ=λ_H+(2/R)[½|⟨ŵ,G⟩|+‖P_T G‖_F] (deterministic, no ℓ or gain dependence); Δ̲_MuonH(∞)=a²(‖G‖^T)₊²/(2ℓ_max²Λ) defined; ‖G‖^T≤0 ⇒ 𝔅=∞, bound trivial. |
| D7 (Λ collection) | Resolved by using Frobenius bounds ‖P_Tû‖_F≤1, |⟨G,S⟩|≤½|⟨ŵ,G⟩|+‖P_T G‖_F; no lower bound on ℓ needed in Λ. |
| D8 (radius) | Softened: R cancels from 𝔅_MuonH and in the scale-invariant case; on a general layer Δ*(B), R(B), B^loc depend on R through Λ and C₃. |
| D9 (Prop. 2 wording) | "ℓ almost surely constant (the constant may depend on B)"; coincidence claim restricted to the bound-based quantities of thm:muonh-cbs vs thm:muon-cbs; W̃≠0 condition stated (fails only if η=1 and û=ŵ). |
| D10 (remainder uniformity) | In the Lemma (Legendre bound, uniform over unit pairs). |
| D11 (numbers not in JSON) | Script now stores `c_R`=24.225, `c_sqrt_r_over_R`=0.1651, per-B `c_eta_ratio_muonh_over_muon_exact_polar` (asserted = √r/R, all five B pass) and `G_nuc_tangential_signal`; text quotes R=24.23, ratio 0.1651, ‖G‖_{S1}=4.50/4.51, ‖G‖^T_{S1}=1.31. |
| D12 | HW=−G removed. |
| D13 | Cross-references now via \ref (sec:muon, eq:muon-kappa, lem:muon-filter, lem:muon-ns, rem:muon-rank, ass:muon, thm:muon-cbs, lem:found-noise, lem:found-align, sec:soap). |
| D14 | eq:muonh-gns split with `gathered`; proof display split into text; no overfull boxes remain. |

Not changed: Lemma coefficients, Prop. 2 exactness, Prop. 3 covariance condition (all verified by the reviewer).
