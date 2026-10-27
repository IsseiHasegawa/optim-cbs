# v2 status — 2026-10-02 08:20 PDT

> 2026-10-02: `research/`, `reviews/`, `slides/` were moved into `overleaf/`. Paths below that start with `overleaf/` are relative to the parent directory `cbs_emerging_opt/`; inside the Overleaf project drop that prefix.


## Done (all on disk)
- `research/v2/THEORY_BLUEPRINT.md` — shared spec. KNOWN ERRORS in it (do not propagate): §4.6 "min_Q ||σ_Q||_1 equals the nuclear noise term" is FALSE (correct: = tr Σ^{1/2}; Kronecker ⇒ tr C_L^{1/2} tr C_R^{1/2} ≥ max{tr C_row^{1/2}, tr C_col^{1/2}}); §3 preconditioned GNS at H=I is tr(P⁻²Σ)/||P⁻¹g||² (foundations' 𝔅_{P,H} is right); §7.3 radial factor is b_NS/a_NS, not 1/a_NS; "sign of MuonH–Muon gap follows the radial term" is not true (polar not monotone).
- Manuscript `overleaf/paper_en.tex` (v2, 24 pages) compiles with lualatex+bibtex: 0 errors, 0 undefined refs/citations (3 overfull boxes). Parts: `paper_parts/v2/{intro_related_discussion_intro,foundations,muon,muonh,soap_klsoap,experiments,intro_related_discussion_back,appendix}.tex`; bib `references_v2.bib`. v1 archived in `overleaf/archive/`.
- Checks: `overleaf/experiments/v2/check_{foundations,muon,muonh,soap}.py` + `results/*.json` (all pass). Reviewer spot checks: `review_check_{foundations,muon}.py`.
- Probe experiment: `exp_checkpoint_probe.py`, `results/probe_main.json`, `probe_main_summary.md`, figures `overleaf/figures/v2/probe_*_main.pdf`, log `research/v2/EXPERIMENT_LOG.md`. Headline: momentum ratios 17×/19× vs predicted 15×/16×; MuonH ≡ Muon (121 vs 127); bound-based CBS 200–400× conservative; exact erf ~4× high (diagonal-H assumption); batch-learned SOAP basis never saturates (basis statistic gg^T + C_row/B depends on B). Results already written into `paper_parts/v2/experiments.tex` (Table tab:probe, Fig fig:probe).
- Slides: `slides/talk_ja.tex`, `build.sh`, `talk_ja.pdf` (24 pp, v1). Review `reviews/S-SLIDES_review_1.md` (major) — fix round was dispatched to the slides agent (may or may not have completed; check `reviews/S-SLIDES_response_1.md`).
- Reviews on disk: `reviews/T-FOUND_review_1.md` (minor), `reviews/T-MUON_review_1.md` (major; fix round dispatched to the Muon agent, check `reviews/T-MUON_response_1.md` and recompile), `reviews/S-SLIDES_review_1.md` (major). R-SOAP review was running (`reviews/T-SOAP_review_1.md` if present).

## Since the previous status (all on disk)
- All part reviews done and fixes applied: T-FOUND (minor → fixed), T-MUON (major → fixed), T-SOAP (minor → fixed), T-MUONH (major → fixed), E-EXP (minor → tex fixed by orchestrator; figure/log fixes dispatched to the experiment agent, check `reviews/E-EXP_response_1.md` and `overleaf/figures/v2/probe_R_curves_2x2.pdf`).
- Area-chair review `reviews/PAPER_review_1.md` (5/10, major revision): W1–W4, W8 applied in abstract/intro/discussion/experiments (training-CBS reconciliation, qualified magnitudes, learned-basis reframed as estimator artefact, erf attribution, 7 new refs). W5–W7 (proofs → appendix, κ→τ rename, 2×2 figure) dispatched to an INTEGRATOR agent writing `paper_parts/v2/appendix_proofs.tex` + `research/v2/INTEGRATION_LOG.md` — may be partially done; check that `paper_en.tex` still compiles (last clean build: 28 pages, 0 errors, 0 overfull).
- Slides: rounds 1–3 applied (25 pp, 15:00); round 4 (curvature-corrected erf 320/34, learned-basis wording, MuonH ρ_ℓ factor, training-CBS reconciliation, κ→τ) dispatched to the slides agent — check `reviews/S-SLIDES_response_1.md` round 4 and rebuild with `slides/build.sh`.

## Integration done (2026-10-02 08:15)
- `paper_en.tex`: 30 pages, main text 20 (appendix from p. 21), 0 errors / 0 undefined / 0 overfull. 21 proofs + secondary material in `paper_parts/v2/appendix_proofs.tex`; saturation level renamed κ → τ everywhere; Figure fig:probe = `figures/v2/probe_R_curves_2x2.pdf`. Details: `research/v2/INTEGRATION_LOG.md`.
- AUTHOR DECISION NEEDED to reach the ICLR main-text limit (9–10 pages): candidates to move to the appendix without changing content — thm:soap-basis (ii)–(iii), prop:soap-rho, prop:found-reconcile + cor:found-cross, the probe design paragraph (shorten), the retained fixed-basis appendix could be dropped to a pointer. See PAPER_review_1.md W5 for the reviewer's keep/move table.

## Final state of this loop (2026-10-02 08:25)
- Slides round 4 done: `slides/talk_ja.pdf` 26 pages, 0 errors, 時間配分 15:00, only 「（発表者名）」 placeholder left.
- Experiment reviewer fixes done: `reviews/E-EXP_response_1.md`, figures `figures/v2/probe_R_curves_2x2.pdf` + bar chart, `make_probe_figures.py`, log revision 1.
- Both artifacts rebuilt clean at 08:2x: paper 30 pp (main 20), slides 26 pp.

## Next (in order)
1. T-MUON fixes landed (reviews/T-MUON_response_1.md); recompile paper_en.tex to confirm.
2. Apply R-FOUND minor items to `foundations.tex`: off-diagonal-H remark after thm:found-erf (E[uᵀHu] ≤ λ_max d ⇒ Δ* ≥ α²/(2λ_max d)); hypothesis (g_i,σ_i)≠(0,0); remove placeholder text at line ~65 (use tightness .78–.92); define Δ*(∞) and B^loc_κ before use; "four inequalities"; prop:found-kron wording (rank ≤ 1, vec convention); lemma align equality condition.
3. Read `reviews/T-SOAP_review_1.md` and fix `soap_klsoap.tex`; launch reviewers for `muonh.tex` and for the experiment (`exp_checkpoint_probe.py` + log).
4. Slides: finish the fix round, then insert MuonH numbers (check_muonh.json: NS5 norm ℓ/√r mean .841 sd .011 Gaussian 64×32; Muon vs MuonH max rel diff 1.4e-15 exact polar, 4.5e-3 NS5) and the probe table/figure (`figures/v2/probe_R_curves_main.pdf`), rebuild, re-review.
5. Manuscript polish: abstract/intro numbers (momentum ratios, 200–400×, learned-basis finding), overfull boxes, limitation that the probe is one early checkpoint / one seed / SOAP re-implementation / no KL-SOAP probe. Then a second full review round. No git commits unless the user asks.
