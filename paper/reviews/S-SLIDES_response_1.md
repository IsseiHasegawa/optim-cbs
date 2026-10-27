# S-SLIDES response to review 1 — `slides/talk_ja.tex` (rebuilt: 23 pages, 0 overfull boxes)

| Defect | Change made |
|---|---|
| D1 (blocking) | Slide 12: removed 「右辺は spectral 降下のノイズ項と同じ量」; now states the proven prop:found-kron content: min over Q equals tr Σ^{1/2} at the noise eigenbasis; Kronecker noise C_R⊗C_L gives tr Σ^{1/2} = tr C_L^{1/2}·tr C_R^{1/2} ≥ max{tr C_row^{1/2}, tr C_col^{1/2}} (equality iff a factor is rank one); non-Kronecker: neither dominates (zI_2 counterexample). |
| D2 | All three `\item [NG26]` → `\item {[NG26]}` (merged NG26 slide ×2, summary slide); enumerate numbering on the summary slide is 1–4 again. |
| D3 | Slide 10 retitled 「（主張；T-MUONH 準備中）」; blocks renamed 「主張（準備中）」; 「O(η³) を除く」 → 「retraction は厳密に損失中立… ‖u‖_F の揺らぎを除き厳密」; radial-term GNS written as an inequality (≤) with ν_1 and κ^Nes_β; ‖p_NS‖_F² ≤ b²ρ ≤ b²r with the full-rank caveat for the lower bound ρa². Placeholder for check_muonh numbers kept (numbers to be sent by coordinator). |
| D4 | Slide 12 placeholder replaced by the check_soap.json table: SOAP ‖σ_Q‖₁ 4.393, ‖Qᵀg‖₁ 5.050, 𝔅 .757, B^bnd 287; KL-SOAP 3.752, 3.999, .880, 334; tr Σ^{1/2} = 2.608 (eigenbasis 𝔅 .302), universal bound .190; separable example both 27.50; plus the point that KL has smaller noise AND signal terms (instance-dependent). |
| D5 | Slide 16 (v2 probe) now says: AdamW 5-step early-training checkpoint (𝔅_ℓ2≈130; later checkpoints not probe-able), B∈{1,…,16384} log grid with replacement, history K=20, SOAP = minimal fixed-basis/learned-basis re-implementation (not pinned code), KL-SOAP not probed; figure name probe_R_curves_main.pdf; slide 6 notes 「v2 probe は KL-SOAP 未実施（理論のみ）」; 検証ポイント mentions KL-SOAP theory-only. |
| D6 | Slides 4–5 merged into one NG26 slide (Lemma A, Lemma B with min{row,col}, boxed GNS, B^bnd, 注意; Lemma B proof line dropped); v1 curvature/normalisation slide moved to the appendix with one pointer sentence on the v1 slide; numeric κ line removed from slide 8. New `% 時間配分`: 20+60+50+90+50+50+50+70+60+80+60+50+70+60+30+50 = 900 s = 15:00. Several footnotesize slides trimmed (Muon, MuonH, probe). |
| D7 | Slide 9: synthetic v2 Muon check added (32×16, 𝔅_S1 = 41.9, B^loc_{0.9} = 512/256/16 vs B^bnd = 1.59e4/4.94e4/560, momentum ratio 32 vs 1/κ_w = 28.4, no bound violation). Slide 13: 50-coordinate erf example (exact 7 vs bounds 866/1360; momentum κ_w=.109: 1 vs 94). All from check_muon.json / check_foundations.json. |
| D8 | ν_1 = min{tr C_row^{1/2}, tr C_col^{1/2}} shown in Lemma B and used in 𝔅_S1 and the MuonH bound. |
| D9 | Composite GNS now (Σ_l c_l ν_l)²/(Σ_l c_l‖G_l‖_S1)² with c_l = √max(1, m_l/n_l). |
| D10 | Slide 10 uses κ^Nes_β for the filter factor (κ reserved for the saturation level). |
| D11 | Slide 11: c_K written with H_Q, Σ_Q; s, A, r_i, a, q, μ defined on the slide (\diag macro added); ρ_max wording: finite for every finite K, stationary limit finite ⇔ β₁² < β₂. |
| D12 | Appendix curvature slide defines H± = [[2, ±.7], [±.7, 1]] (same eigenvalues). |
| D13 | Limitations: 「KL-SOAP コードはライセンス不明（pinned commit に LICENSE なし）のため再配布せず・v2 probe 未実施；v1 の数値は pinned commit を実行したもの」. |
| D14 | Q7: weight-decay reasoning removed; now 「weight decay と damping は本解析の範囲外（v1 実験・v2 probe とも WD=0）」. |
| D15 | 「spectral では L = min(m,n)」. |
| N1 | 臨界バッチサイズ（Critical Batch Size; CBS）introduced on slide 2; ユークリッド/非ユークリッド in prose (Euclidean only in labels/formulas); 「1 ステップの損失減少（進歩）」 at first use; y-axis 「整合度」. |
| N2 | Q&A (4): added Q11 on learned-basis/moment correlation (fixed-basis scope, transport, intervention experiments). |
| N3 | Q4: dropped 「§5」. |
| N4 | v1 slide keeps 「著者実装」; v2 probe slide states the re-implementation explicitly. |

## Remaining placeholders
1. Slide 1: 「（発表者名）」.
2. Slide 10 (MuonH): gray box for check_muonh.json numbers + the 「準備中」 marks (to be lifted when muonh.tex / numbers arrive).
3. Slide 16 (v2 probe): gray box for measured B^loc_{0.9} vs B^bnd table and figures/v2/probe_R_curves_main.pdf.
4. Slide 18 summary: 「v2 は準備中」 wording (update together with 2–3).

## Round 2 (placeholders filled; rebuilt: 25 pages, 0 overfull boxes)

| Item | Change made |
|---|---|
| Macros | `\diag` added (`\tr`, `\sign`, `\norm` already defined); build clean. |
| Slide 9 (Muon) | NS5 bound corrected to 4.40e4; 「30–170 倍過大」 added; rank-4 remark (NS5 behaves like full-rank polar at practical B, R≈.29≈ρ/r). Source: check_muon.json. |
| Slide 10 (MuonH) | 準備中 marks removed; retracted-step expansion W⁺/R = ŵ − ηP_Tû − η²[½(1−c²)ŵ + cP_Tû] + O(η³); scale-invariant proposition stated as exact (L(W⁺) = L(W − η_eff u), η_eff = ηR/ℓ); numerics max rel. diff 1.4e-15 (exact polar) / 4.5e-3 (NS5); NS5 ℓ/√r mean .841 SD .011 (Gaussian 64×32); magnitude bound \|D_norm − D_base\|/D_base ≤ ρ_ℓ² − 1; general-layer 𝔅_MuonH with (b/a)·\|⟨ŵ,G⟩\|·‖ŵ‖_S1 in the denominator; note that the sign of the MuonH–Muon gap is not determined by the radial term. Source: check_muonh.json / muonh.tex. Placeholder removed. |
| Slides 16–16b (v2 probe) | Old placeholder slide replaced by two slides: (1) design + results table (Δ*(∞), measured B^loc_{0.9} with 95% CI, κ-scaled bound, exact erf; momentum ratios 17×/19× vs predicted 15×/16×); (2) figure `figures/v2/probe_R_curves_main.pdf` + interpretation (bound never violated, 200–400× conservative; erf ≈4× high due to diagonal-H; 1.4% signal-dominated rotated coordinates at B=4096; batch-learned-basis SOAP never saturates, peak .83 at B=256). Source: probe_main_summary.md. |
| Summary slide | 「v2 は準備中」 removed; replaced by the three v2 findings. |
| Q&A | Q12 added (why the batch-learned basis never saturates: basis statistic ggᵀ + C_row/B depends on B); Q&A split into five frames to avoid overflow. |
| Time budget | `% 時間配分` re-balanced to exactly 15:00 (v1 slide 0:50, probe 1:00 + 0:40, summary 0:30). |

Remaining placeholder: only 「（発表者名）」 on the title slide.

## Round 3 (review 2 items; rebuilt: 25 pages, 0 overfull boxes)

| Item | Change made |
|---|---|
| R2-1 | p.15 bullet replaced: erf ≈4× high is a common factor (sign .24, Signum .21, SOAP .27); three assumptions fail and are not separated by the experiment (non-Gaussian heavy-tailed noise, non-quadratic loss over the selected η, non-diagonal curvature in sign coordinates, sᵀHs = 3.1e4); only the ordering and the momentum ratio are reproduced. |
| R2-2 | p.9: 1.4e-15 / 4.5e-3 relabelled as max relative difference of Δ*(B); R(B) differences 1.1e-16 / 1.5e-4 quoted alongside. |
| R2-3 | pp.15, 17: 「約 200–430 倍（2 桁以上）保守的」. |
| R2-4 | p.9: statement narrowed to the first-order alignment gap E⟨ŵ,G⟩⟨ŵ,u⟩ not being sign-fixed by sign⟨ŵ,G⟩ (both radial ±1 examples positive); the theorem bounds only its magnitude. |
| R2-5 | p.9: ρ_ℓ²−1 bound now carries 「（A ≥ 0、ℓ 有界のとき）」. |
| R2-6 | p.17 item 2: bare κ → κ^Nes_β. |
| R2-7 | p.14: dagger footnote — SGD 326 is the exact HVP law 9 tr(HΣ)/gᵀHg, not a bound; H = I would give 1172; measured lies between. |
| R2-8 | p.15: figure switched to `figures/v2/probe_B90_bars_main.pdf` (single readable panel) with a caption pointing to the R(B) curves file. |
| R2-9 | ユークリッド unified in prose (p.17 「ユークリッド厳密則」); "Euclidean" kept only inside the p.10 table label; 「合成問題での検証」; rank-4 sentence reworded. |
| R2-10 | Budget unchanged at 15:00 (no slide added). |

Remaining placeholder: only 「（発表者名）」 on the title slide.

## Round 4 (final sync; rebuilt: 26 pages)

| Item | Change made |
|---|---|
| (1) erf bullet | Replaced by the quantitative result from review_check_probe.json: constant curvature cost vs measured E[uᵀHu] rising from ≈1.1e3 (B=1) to sᵀHs=3.1e4; tr H = 43±3 (Hutchinson); corrected crossings sign 320 (measured 469), Signum 34 (measured 28); residual attributed to heavy tails (median excess kurtosis 31) and the non-quadratic loss. |
| (2) probe table | SOAP erf entry marked ‡ (rotated-Signum heuristic); batch-estimated-basis row now 「交差なし（非単調、plateau .76）」; momentum ratios 「17×（CI 11–24）/ 19×（CI 15–23）、予測 15×/16× と整合」. |
| (3) learned basis | Probe slide bullet + Q12: basis collapses toward the singular basis of G, ‖Qᵀg‖₁ 24.1→7.9→3.3; relative to its own noise-free limit (.134) the ratio exceeds 1, so B^loc is undefined (not infinite) for a B-dependent basis; a statement about the estimator, not SOAP's efficiency. |
| (4) MuonH | General-layer GNS now carries ρ_ℓ=ℓ_max/ℓ_min in numerator and radial term; equals 𝔅_Muon iff ρ_ℓ=1 when ⟨W,G⟩=0; bound-based CBS defined from the second-order bound with explicit cubic remainder (η ≤ ½). Probe slide: MLP has no normalization layer so the scale-invariance proposition does not apply; R differs ≤ .02 (SE .002), Δ*(∞) differs 8%, same B^loc. |
| (5) | Bullet added: fixed-basis SOAP reaches R=1.01 at B ≥ 8192, the predicted c_K<0 mean-shift effect. |
| (6) training CBS | Limitations bullet: momentum lowers the LOCAL saturation batch size (state already averages ≈1/κ_w batches) but enlarges the TRAINING-level CBS in the curvature-limited regime (Shallue et al. 2019; Zhang et al. 2019 NQM), not modelled by a one-step analysis; new Q&A (6) Q13 on the same point. |
| (7) κ→τ | Saturation level renamed τ everywhere (B^bnd(τ), (1−√τ)², B^loc_τ, τΔ*(∞), τ/(1−τ)); κ_w and κ^Nes_β kept. |
| Budget | `% 時間配分` unchanged at 15:00 (Q13 is appendix). |

Remaining placeholder: only 「（発表者名）」 on the title slide.
