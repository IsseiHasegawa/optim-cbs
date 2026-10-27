# Integration log — v2 manuscript restructure (2026-10-02)

No mathematical content and no numbers were changed. Backups of the pre-restructure parts are in the session scratchpad (`v2bak/`).

## 1. Proofs moved to `paper_parts/v2/appendix_proofs.tex` (`\section{Proofs}`, label `app:proofs`)
Each statement keeps one sentence "The proof is in Appendix~\ref{app:proofs}." in the main text. Moved verbatim (21 blocks):
- foundations: lem:found-noise, prop:found-gns, prop:found-euclid, thm:found-erf, prop:found-reconcile, prop:found-basis, prop:found-kron
- muon: lem:muon-filter, lem:muon-ns, thm:muon-cbs, cor:muon-blocks
- muonh: lem:muonh-expansion, prop:muonh-magnitude, thm:muonh-cbs
- soap_klsoap: prop:soap-stateless, prop:soap-frozen, thm:soap-joint, cor:soap-factors, prop:soap-rho, thm:soap-basis
- plus the proof of the variational lemma (moved together with its statement, see §2)

Left inline on purpose (≤ 3 lines): proof of lem:found-align (2 lines), proof of prop:muonh-scale-invariant (2 lines), proof of lem:soap-null (1 line).

## 2. Secondary material moved to `\section{Additional results}` (label `app:more`) in the same file
| Appendix subsection (label) | Origin | Main-text pointer left |
|---|---|---|
| Variational form of the nuclear norm (`app:more-var`), statement + proof of lem:found-var | foundations §2.2 | sentence after lem:found-noise |
| Three notions of critical batch size (`app:more-three`), the table | foundations §2.5 | 3-line prose version in §2.5 |
| Newton–Schulz gain constants (`app:more-nsgain`), Table tab:muon-gain | muon §3.2 | existing prose reference to the table |
| Numerical check for Muon (`app:more-muon`), the "Numerical check" paragraph | muon end | one sentence |
| Update-norm fluctuation of Newton–Schulz (`app:more-muonh`), numerical paragraph after prop:muonh-magnitude | muonh §4.3 | one sentence |
| Numerical checks for SOAP and KL-SOAP (`app:more-soap`): finite-K C_K ≤ κ_{1,K} grid paragraph + joint-moment MC paragraph; ρ_K numerical paragraph | soap §5.2 | one sentence each |
| Synthetic checks of the stateful laws (`app:more-synthetic`), whole subsection | experiments §6.1 | one summary paragraph (new §6.1 "Synthetic checks") |

prop:found-kron stays in the main text (referenced by thm:soap-basis (i)). All theorem/proposition/lemma/corollary statements, all remarks, Table tab:probe and Figure fig:probe remain in the main text.

## 3. Notation
- Saturation level renamed κ → τ in all v2 parts and in appendix_proofs.tex (regex on bare `\kappa` not followed by `_`, `^` or a letter). Filter factors κ_w, κ_{j,K}, κ_{12,K}, κ^{Nes}, κ_β untouched. The three bare κ's in experiments.tex that denoted filter factors were first rewritten as κ_w.
- In the proof of lem:found-noise(i) the Gaussian standard deviation that was written τ is now ς to avoid the clash.
- muonh.tex: added "(the radius, not to be confused with the saturation ratio R(B))" where R=‖W_0‖_F is introduced.

## 4. Figure
Figure fig:probe now uses `figures/v2/probe_R_curves_2x2.pdf` with a caption describing the four panels (sign/Signum; Muon with and without momentum; MuonH vs Muon; SOAP population vs batch-estimated basis), the lower-bound curves, and the exact and curvature-corrected erf curves for sign descent and Signum.

## 5. Build
`paper_en.tex` inputs `appendix_proofs` right after `\appendix`, before the retained fixed-basis appendix. lualatex + bibtex + lualatex ×2: 0 errors, 0 undefined references/citations, 0 overfull boxes. Total 30 pages; main text (before `\appendix`) ends on page 20 (Discussion starts on page 19, Appendix A on page 21).

## 6. Not done (author decision)
The main text is 20 pages, above the ~12-page target. Reaching it without changing content would require dropping or merging statements (e.g. folding prop:found-reconcile and cor:found-cross into remarks, moving thm:soap-basis (ii)–(iii) and prop:soap-rho to the appendix, shortening the probe design paragraph), which the integrator was not authorised to do.
