# R-SLIDES review 2 — `slides/talk_ja.tex` / `talk_ja.pdf` (25 pp., rebuilt 2026-10-02)

Reviewer: R-SLIDES. Checked against: `reviews/S-SLIDES_response_1.md` (rounds 1–2),
`overleaf/paper_parts/v2/{foundations,muon,muonh,soap_klsoap,experiments}.tex`,
`overleaf/experiments/v2/results/{check_foundations,check_muon,check_muonh,check_soap,probe_main}.json`,
`results/probe_main_summary.md`, `research/v2/EXPERIMENT_LOG.md`, `overleaf/figures/v2/probe_R_curves_main.pdf`,
`slides/talk_ja.log` (0 overfull/underfull boxes; HaranoAji + Latin Modern embedded).

## Verdict: **minor**

No blocking item remains. All round-1 defects D1–D15 and nits N1–N4 are fixed and verified in the PDF. Every number
inserted in round 2 traces to a JSON/summary file. One sentence on the probe-interpretation slide states a cause that
the experiment log does not support (R2-1, rated major because it is a factual claim on a results slide, but it is a
one-line edit); the rest are labelling/wording items. The deck can be presented after R2-1 and, ideally, R2-2/R2-3.

---

## Round-1 items: status (all verified in the rendered PDF)

| Item | Status | Where verified |
|---|---|---|
| D1 false "equals nuclear noise term" | fixed | p. 11: min over Q = tr Σ^{1/2}; Kronecker: tr C_L^{1/2}·tr C_R^{1/2} ≥ max{tr C_row^{1/2}, tr C_col^{1/2}}, equality iff a factor is rank 1; non-Kronecker undetermined (zI_2) — matches `prop:found-kron` |
| D2 `\item [NG26]` | fixed | pp. 4, 17: brackets visible, summary numbered 1–4 |
| D3 MuonH unsupported | fixed | `muonh.tex` + `check_muonh.json` now exist; slide content matches (see below) |
| D4 stale SOAP placeholder | fixed | p. 11 table = `check_soap.json` (4.393/5.050/.757/287; 3.752/3.999/.880/334; 2.608; .302; .190; 27.50) |
| D5 probe description | fixed | p. 14: AdamW 5-step early checkpoint, loss 2.917→2.248, grid to 16384 (with replacement), K=20, 48 histories, split-half, SOAP re-implementation, KL-SOAP not probed; figure `probe_R_curves_main.pdf`; p. 5 note |
| D6 time budget | fixed | `% 時間配分` = 20+60+50+90+50+50+50+70+60+80+60+50+50+60+40+30+30 = 900 s = 15:00; slides 4–5 merged; v1 curvature slide → appendix |
| D7 synthetic numbers | fixed | p. 8: 512/256/16 vs 1.59e4/4.40e4/560, ratio 32 vs 28.4, no violation = `check_muon.json` (`B_CBS_bound_0.9` = 15896 / 43998 / 560; `max_abs_bound_violation` = 0). p. 12: 7 vs 866/1360, momentum 1 vs 94 = `check_foundations.json` |
| D8 ν_1 = min{row,col} | fixed | p. 4 Lemma B and 𝔅_{S1}; p. 8 |
| D9 c_l factors | fixed | p. 8 |
| D10 κ vs κ^Nes | fixed on p. 9 | (leftover on summary p. 17, see R2-6) |
| D11 c_K symbols / H_Q, Σ_Q / ρ wording | fixed | p. 10 |
| D12 H± defined | fixed | p. 24 |
| D13 KL-SOAP license wording | fixed | p. 16 |
| D14 Q7 weight decay | fixed | p. 21 |
| D15 L = min(m,n) | fixed | p. 4 |
| N1 terminology | fixed | p. 2 臨界バッチサイズ（Critical Batch Size; CBS）, ユークリッド in prose, 損失減少（進歩）, 整合度 |
| N2 Q&A(4) space | fixed | Q11, Q12 added (p. 23); Q&A now 12 questions on 5 frames |
| N3 §5 | fixed | p. 20 |
| N4 著者実装 vs re-implementation | fixed | pp. 13–14 |

## MuonH slide (p. 9) vs `muonh.tex`

* Expansion $W^+/R=\hat w-\eta P_T\hat u-\eta^2[\tfrac12(1-c^2)\hat w+cP_T\hat u]+O(\eta^3)$ = Lemma `lem:muonh-expansion` (JSON: sympy residual 0, remainder ratio 8.0 per halving). ✓
* $\mathcal L(W^+)=\mathcal L(W-\eta_{\mathrm{eff}}u)$ exactly, $\eta_{\mathrm{eff}}=\eta R/\ell$; $\ell=\sqrt{\mathrm{rank}}$ constant ⇒ no-op = Prop. `prop:muonh-scale-invariant`. ✓
* Numbers $1.4\times10^{-15}$ (`c_max_rel_D_diff_exact_polar` = 1.44e-15) and $4.5\times10^{-3}$ (`c_max_rel_D_diff_ns5` = 4.47e-3). ✓ (label issue, R2-2)
* $\ell/\sqrt r$ mean .841, SD .011 on Gaussian 64×32 = `b_ns5_frobenius_norm_over_sqrt_r.gaussian_full_rank`. ✓
* $|D_{\mathrm{norm}}-D_{\mathrm{base}}|/D_{\mathrm{base}}\le\rho_\ell^2-1$ = eq. `eq:muonh-rho-bound`. ✓ (assumption omitted, R2-5)
* $\mathfrak B_{\mathrm{MuonH}}=(b/a)^2\kappa^{\mathrm{Nes}}_\beta\,\tr(C_{\mathrm{row}}^{1/2})^2/(\|G\|_{\mathcal S_1}-(b/a)|\langle\hat w,G\rangle|\|\hat w\|_{\mathcal S_1})_+^2$ = eq. `eq:muonh-gns` (the $b/a$ sits on the radial term, as in the theorem's tangential signal). ✓
* "符号は radial 項では決まらない（数値例で確認）" — stated as undetermined ✓; the paper's statement is narrower (R2-4).

## Probe slides (pp. 14–15) vs `probe_main_summary.md` / `probe_main.json`

All table entries verified: Δ*(∞) .1334/.1881/.1881/.3364/.3364/.3644/.4069/.4069; measured B90 507/469/28/2472/127/121/369/—; CIs 444–654, 367–606, 22–41, 2194–2769, 114–153, 108–148, 348–392; bounds 326 (SGD exact HVP law), 1.2e5, 8297, 4.9e5, 3.1e4, 5.2e4, 7.3e4, 7.3e4; erf 1969/132/1361/1361; learned-basis SOAP max R = .825 at B=256 ("最大 .83"). Design numbers 𝔅_{ℓ2}=130, 𝔅_{ℓ1}=325, 𝔅_{S1}=1291, 𝔅_{Q,1}=2870; loss 2.917→2.248; momentum ratios 469/28=16.7≈17, 2472/127=19.4≈19 vs 1/κ = 14.9≈15, 15.9≈16; regime split 1.4 % coords / 30 % ℓ1 mass at B=4096 (rotated); sᵀHs=3.09e4, pᵀHp=9.43. ✓

---

## Remaining defects

**R2-1 (major) — p. 15, bullet 4:** 「exact erf は約 4 倍過大：**対角 H 仮定のため**（sᵀHs=3.1×10⁴ 対 pᵀHp=9.4）」.
The experiment log (§Results, item 5) gives two candidate causes: (a) non-Gaussian (heavy-tailed) per-sample noise, and
(b) the true loss is not the quadratic model (the sign step with $\eta^*\approx3\times10^{-3}$ on $d=81920$ coordinates
and $s^\top Hs=3.1\times10^4$ makes the quadratic term non-negligible). Neither is "the diagonal-$H$ assumption", and the
comparison $s^\top Hs$ vs $p^\top Hp$ (sign vs polar energy) does not bear on diagonality. No source isolates the cause.
Fix: 「exact erf は約 4 倍過大（sign .24, Signum .21, SOAP .27 の共通因子）。候補：ノイズの非ガウス性（heavy tail）と二次モデルからのずれ（$s^\top Hs=3.1{\times}10^4$ で二次項が無視できない）；原因は未分離。」
Also fix the same phrase if it is spoken in the narration.

**R2-2 (minor) — p. 9, 「数値：$R(B)$ の最大相対差 $1.4{\times}10^{-15}$（exact polar）、$4.5{\times}10^{-3}$（NS5）」.**
These JSON keys are the maximum *relative difference of the optimised progress* $\Delta^*(B)$ (`c_max_rel_D_diff_*`);
the $R(B)$ differences are $1.1\times10^{-16}$ and $1.5\times10^{-4}$ (`c_max_abs_R_diff_*`). Fix: 「$\Delta^*(B)$ の最大相対差」
(or quote the $R$ values). `muonh.tex` uses the progress wording.

**R2-3 (minor) — pp. 15 and 17, 「200–400 倍保守的」.** From the summary table, bound/measured = 198 (muon0), 198 (SOAP), 243 (Muon),
263 (sign), 296 (Signum), **430 (MuonH)**. Write 「約 200–430 倍」 or 「2 桁（measured/bound = .002–.005）」, which is what the log says.

**R2-4 (minor) — p. 9, 「MuonH と Muon の進歩差の符号は radial 項では決まらない」.** `muonh.tex` says something narrower:
the first-order *alignment gap* $\E\langle\hat w,G\rangle\langle\hat w,u\rangle$ is not fixed in sign by $\operatorname{sign}\langle\hat w,G\rangle$
(JSON: radial gradient ±1 gives a positive gap in both cases, `d_radial_term_sign_follows_radial_gradient` = True/False),
"which is why the theorem bounds its magnitude only". In both numerical examples the *progress* of MuonH is below Muon's at every $B$,
so "progress-difference sign undetermined" is not what was checked. Fix: 「一次の整合差 $\E\langle\hat w,G\rangle\langle\hat w,u\rangle$ の符号は
$\langle\hat w,G\rangle$ の符号では決まらない（radial $\pm1$ の例でどちらも正）；定理はその大きさだけを bound する。」

**R2-5 (minor) — p. 9, magnitude bound.** $|D_{\mathrm{norm}}-D_{\mathrm{base}}|/D_{\mathrm{base}}\le\rho_\ell^2-1$ requires $A=\langle g,v\rangle\ge0$ a.s.
and $0<\ell_{\min}\le\ell\le\ell_{\max}$ (Prop. `prop:muonh-magnitude`). Add 「（$A\ge0$、$\ell$ 有界のとき）」.

**R2-6 (nit) — p. 17 item 2:** 「$(b_{\mathrm{NS}}/a_{\mathrm{NS}})^2\kappa\,\GNS_{\mathcal S_1}$」 still uses bare $\kappa$ (D10 applied only to p. 9). Write $\kappa^{\mathrm{Nes}}_\beta$.

**R2-7 (nit) — p. 14 table, SGD row.** 326 under the header 「$B^{\mathrm{bnd}}(0.9)$」 is the *exact* Euclidean law with the HVP Hessian
($9\,\tr(H\Sigma)/g^\top Hg$), not a bound; measured 507 > 326 is therefore not a bound issue, and the $H=I$ law gives 1172 (log item 6).
Add a footnote 「SGD は厳密則 $9\,\tr(H\Sigma)/g^\top Hg=326$（$H=I$ なら 1172）；実測はその間」.

**R2-8 (nit) — p. 15 figure.** Eight panels at half column width; axis labels and legends are unreadable on a projector. For a 40-s slide
either show the figure full width with the bullets on the next build, or crop to the four panels that carry the message
(sign / Signum / Muon stateless / Muon) — `probe_B90_bars_main.pdf` would also serve as a single readable panel.

**R2-9 (nit) — Japanese consistency.** 「前処理 Euclidean」 (p. 10 table) and 「厳密 Euclidean 則」 (p. 17 prose) vs 「ユークリッド厳密則」 (p. 14):
use ユークリッド in prose, keep "Euclidean" only inside the table label if desired. 「合成検証」 (p. 8) → 「合成問題での検証」. 「rank-4 信号では NS5 は実用的 $B$ で full-rank polar 的」 →
「rank-4 信号でも実用的な $B$ では NS5 は full-rank polar と同様に振る舞う」.

**R2-10 (nit) — pacing.** Budget sums to 15:00 and 16 content slides is feasible; p. 4 (1:30), p. 8 (1:10) and p. 14 (1:00) are the dense ones. On p. 14
read only the Signum / Muon / MuonH rows aloud and leave the rest for Q&A; realistic total 15–16 min.

## Placeholders still pending
* p. 1 「（発表者名）」 only.

## Verified as correct (round 2 additions)
* `check_muon.json` is regenerated (ns5 `B_CBS_bound_0.9` = 43998 with $b_{\mathrm{NS}}$ = 1.1344 on the realised $s_{\min}$ = .035): p. 8 「4.40×10⁴」 and
  「30–170 倍」 (31 / 172 / 35) agree with the revised `muon.tex`; 「下界違反なし」 (`max_abs_bound_violation` = 0, min ratio 1.08).
* p. 8 rank-4 remark (NS5 behaves like the full-rank polar factor at practical $B$, $R\approx.29$ vs $\rho/r=.25$) = revised Remark `rem:muon-rank` + numerical check.
* p. 11 Kronecker/non-Kronecker statement = `prop:found-kron`; Q4 = Thm `thm:soap-basis`; Q12 = EXPERIMENT_LOG item 7.
* p. 13 pointer to the appendix; appendix slide (p. 24) numbers unchanged and correct.
* Layout: all 25 pages render, no clipping, `[NG26]` and enumerate numbering correct, figure included from `../overleaf/figures/v2/probe_R_curves_main.pdf`.
