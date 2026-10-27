# R-SLIDES review 1 — `slides/talk_ja.tex` / `talk_ja.pdf` (24 pp., 2026-10-01)

Reviewer: R-SLIDES (independent). Sources checked against: `research/v2/THEORY_BLUEPRINT.md`,
`overleaf/paper_parts/v2/{foundations,muon,soap_klsoap,experiments}.tex`,
`overleaf/experiments/v2/results/{check_foundations,check_muon,check_soap}.json`,
`overleaf/archive/paper_en_v1_2026-09-15.tex` (+ `paper_parts_v1_2026-09-15/curvature_result_en.tex`),
`code/cbs_emerging_opt/third_party/pinned_optimizer_sources.json`, `research/v2/EXPERIMENT_LOG.md`, `slides/talk_ja.log`.

## Verdict: **major** (one blocking content error, five major items; the rest minor/nit)

The deck is comprehensive and almost all numbers trace to a source file. It cannot be presented as is because
(1) slide 12 states the false "equals the nuclear noise term" claim, (2) a LaTeX bug makes `[NG26]` disappear
and breaks the numbering on the summary slide, (3) the MuonH slide presents unproven blueprint items as 命題,
(4) a placeholder is marked 準備中 although its data exist, (5) the v2 probe slide misdescribes the checkpoint,
and (6) the time budget does not add up to 15:00.

---

## Numbered defects

### Blocking

**D1 (blocking) — slide 12, 基底命題 block.** Text: 「右辺は spectral 降下のノイズ項と同じ量。」
This is the §4.6 blueprint claim that was found false. `foundations.tex` Prop. `prop:found-kron` proves:
min over orthogonal Q of Σ_i σ_{Q,i} = tr Σ^{1/2}; for Kronecker noise C_R⊗C_L it factorises as
tr C_L^{1/2} · tr C_R^{1/2} ≥ max{tr C_row^{1/2}, tr C_col^{1/2}} (equality only when a factor has rank one);
without Kronecker structure neither term dominates (E_ξ = zI_2: tr Σ^{1/2} = √2 < 2 = tr C_row^{1/2}).
Fix: replace the sentence by 「右辺はノイズ固有基底で達成される最小値。Kronecker ノイズ $C_R\otimes C_L$ では
$\tr\Sigma^{1/2}=\tr C_L^{1/2}\,\tr C_R^{1/2}\ge\max\{\tr C_{\mathrm{row}}^{1/2},\tr C_{\mathrm{col}}^{1/2}\}$
（spectral のノイズ項以上；等号は一方の因子が rank 1）。非 Kronecker では大小不定（$zI_2$ の反例）。」
Summary slide 18 item 3 (「ノイズ項の下限は $\tr\Sigma^{1/2}$」) is correct and may stay.

### Major

**D2 (major) — slides 5 and 18, `\item [NG26] ...` (tex lines 168, 169, 491).** LaTeX reads `[NG26]` as the
optional item label: the brackets vanish, "NG26" hangs in the margin as the label, and on slide 18 the
enumerate numbering becomes "NG26, 1, 2, 3" instead of 1–4 (visible in the PDF, p. 5 right column and p. 18).
Fix: `\item {[NG26]} は ...` (or `\item\relax [NG26]`) in all three places.

**D3 (major) — slide 10 (MuonH), whole slide.** No `paper_parts/v2/muonh.tex` and no
`results/check_muonh.json` exist (only `check_muonh.py`). The slide presents blueprint §7 "facts to prove"
as 命題 (scale-invariant no-op; the general-layer radial GNS formula; `‖p_NS‖_F² ∈ [r a², r b²]`). Two
details are also off: (a) the radial-term GNS is written as an equality, whereas blueprint §7.3 says "state as
an inequality"; (b) 「$O(\eta^3)$ を除く」 is unsupported — for an exactly scale-invariant layer
$\mathcal L(W^+)=\mathcal L(\tilde W)=\mathcal L(W-\eta_{\mathrm{eff}}u)$ holds exactly, the only caveat being
that $\eta_{\mathrm{eff}}=\eta R/\|u\|_F$ is random when $\|u\|_F$ fluctuates (blueprint: "up to the
Frobenius-norm fluctuation of $u$"). Fix: mark the slide 「(T-MUONH 準備中；blueprint §7 の主張)」 until
`muonh.tex` lands, write the radial bound with ≥ / ≤, replace 「$O(\eta^3)$ を除く」 by
「$\|u\|_F$ の揺らぎを除き厳密」, and write `‖p_NS‖_F² ≤ b² ρ ≤ b² r` (lower bound $\rho a^2$ needs full rank).

**D4 (major) — slide 12 placeholder 「非分離例の SOAP / KL 基底の $\GNS_{Q,1}$（check_soap.json）」marked 準備中.**
`check_soap.json` (22:12 PDT) and `soap_klsoap.tex` already contain the numbers. Fix: replace the placeholder by
a 2-line table: SOAP $\|\sigma_Q\|_1=4.393$, $\|Q^\top g\|_1=5.050$, $\GNS_{Q,1}=.757$, $B^{\mathrm{bnd}}(0.9)=287$;
KL-SOAP $3.752$, $3.999$, $.880$, $334$; $\tr\Sigma^{1/2}=2.608$ (eigenbasis GNS $.302$), universal lower
bound $.190$; 300 random Kronecker bases span $[.474,1.220]$; separable example: both $27.50$ (mismatch $<10^{-15}$).
Point to make: KL has the smaller noise term *and* the smaller signal term — direction instance-dependent.

**D5 (major) — slide 16 (v2 probe design) vs `research/v2/EXPERIMENT_LOG.md`.**
(a) 「AdamW で mid-training checkpoint を作成」: the log says the checkpoint is **5 AdamW steps from init**
(loss 2.92→2.25) and explicitly "an early-training checkpoint, not a mid-training one", chosen because
$\GNS_{\ell_2}$ grows 40→2740 over 300 steps and only the early point has probe-able $B^{\mathrm{loc}}$.
(b) 「$B\in\{1,\dots,4096\}$」: the main run uses the log-grid 1…16384 (the 4096 is only the script default).
(c) The history length $K=20$ (which fixes the finite-history $\kappa$'s used in the predictions) is not stated.
(d) KL-SOAP is not probed (log: "KL-SOAP is therefore not probed"); slide 6 lists it as 対象 of question 2 and
slide 16's 検証ポイント should say so. (e) SOAP in the probe is a minimal re-implementation (fixed population
basis + learned-basis variant), not pinned author code — do not let the audience infer otherwise after slide 14.
Fix: 「AdamW 5 step の early-training checkpoint（$\GNS_{\ell_2}\approx130$；後期は probe 不能）」, 「$B\in\{1,2,\dots,16384\}$
（対数格子、復元抽出）」, 「履歴 $K=20$」, 「KL-SOAP は v2 probe 未実施」, 「SOAP は固定基底／学習基底の再実装」.
Figure name in the log is `probe_R_curves_main.pdf`, not `probe_R_curves.pdf`.

**D6 (major) — pacing.** The `% 時間配分` block sums to **15:30** (20+60+50+70+50+50+50+50+70+60+70+50+50+60+50+50+30+40 = 930 s),
not the stated 15:00. Independently of the arithmetic, slides 8, 9, 11, 14 are footnotesize/scriptsize formula-and-table
slides budgeted at 50–70 s each; slide 11 (4-row table + $c_K$ formula + 3 bullets) is not deliverable in 1:10.
Realistic estimate 17–18 min. Fix (≈ −2:00): merge slides 4–5 into one NG26 slide (keep Lemma A, the boxed GNS,
$B^{\mathrm{bnd}}$ and the 注意 block; drop the Lemma B proof line), move slide 15 (curvature/normalisation) to the
appendix and keep one sentence on slide 14, and drop the numeric line on slide 8 (it reappears on slide 9).
Then re-add the budget so it sums to 15:00.

### Minor

**D7 (minor) — slide 9 right column** 「実測 $B^{\mathrm{loc}}_{0.9}$ との比較はスライド 16」: the synthetic v2 comparison
already exists in `check_muon.json` / `muon.tex` and is the only *v2* numeric evidence available today for the
stated 検証ポイント (下界が実測を超えない, momentum 因子). Add one line: 32×16 問題, $\GNS_{\mathcal S_1}=41.9$:
$B^{\mathrm{loc}}_{0.9}$ = 512 (polar) / 256 (NS5) / 16 (Nesterov β=.95, K=50); $B^{\mathrm{bnd}}(0.9)$ = $1.59\times10^4$ /
$4.94\times10^4$ / 560; momentum ratio 512/16 = 32 vs predicted $1/\kappa_w=28.4$; bound never violated.
Likewise slide 13 could quote `check_foundations.json`: 50 座標例 $B^{\mathrm{loc}}_{0.9}=7$ vs $B^{\mathrm{bnd}}$ 866 (Gauss) / 1360;
momentum ($\kappa_w=.109$): 1 vs 94. Both make 「飽和はもっと早い」 quantitative.

**D8 (minor) — slide 4 Lemma B / slide 5 $\GNS_{\mathcal S_1}$.** Only the row version is shown; sources use
$\nu_1=\min\{\tr C_{\mathrm{row}}^{1/2},\tr C_{\mathrm{col}}^{1/2}\}$ (Thm `thm:muon-cbs`; in `check_muon.json` the column
bound is the smaller one: 43.1 vs 56.2). Add 「（列版も同様；小さい方を採る）」.

**D9 (minor) — slide 9** 「複数層は $(\sum_l\nu_l)^2/(\sum_l\|G_l\|_{\mathcal S_1})^2$ で合成」 omits the block scale factors
$c_l=\sqrt{\max(1,m_l/n_l)}$ of Cor. `cor:muon-blocks` (they do not cancel under a shared step). Write
$(\sum_lc_l\nu_l)^2/(\sum_lc_l\|G_l\|_{\mathcal S_1})^2$.

**D10 (minor) — slide 10 formula** uses bare $\kappa$ for the Nesterov filter factor while $\kappa$ is the saturation level
in $B^{\mathrm{bnd}}(\kappa)$ on the same slide. Write $\kappa^{\mathrm{Nes}}_\beta$.

**D11 (minor) — slide 11 $c_K$ formula.** $a$, $q$, $s$, $r$ are undefined on the slide, and the v2 statement is in rotated
coordinates ($H_Q$, $\Sigma_Q$). Add 「$s=\sign\mu$, $r_i=(\Sigma_Q)_{ii}/\mu_i^2$, $a=\|\mu\|_1$, $q=s^\top H_Qs$」 and use $H_Q,\Sigma_Q$.
Also 「$\rho_{\max}$（$\beta_1^2<\beta_2$）」: $\rho_K$ is finite for every finite $K$; the condition is for the stationary limit
(Prop. `prop:soap-rho`). Write 「定常極限が有限 ⇔ $\beta_1^2<\beta_2$」.

**D12 (minor) — slide 15** does not define $H_\pm$; add $H_\pm=\begin{pmatrix}2&\pm.7\\\pm.7&1\end{pmatrix}$ (同じ固有値).

**D13 (minor) — slide 17** 「KL-SOAP：ライセンス未確定のため内部比較のみ」 is ambiguous next to slide 14, which shows
pinned KL-SOAP author-implementation results. Clarify: 「KL-SOAP コードはライセンス不明（pinned commit に LICENSE なし）
のため再配布せず・v2 probe 未実施；v1 の数値は pinned commit を実行したもの」.

**D14 (minor) — Q7** 「weight decay は … $\eta$ 最適化の比較では相殺しないため今回は 0 に固定」 is not a reason given in any
part; v2 says only that damping and weight decay are outside the analysis. Reword to 「本解析の範囲外（v1 実験・v2 probe とも WD=0）」.

**D15 (minor) — slide 5** 「spectral では $L=\mathrm{rank}$」: sources say $r=\min(m,n)$ under $H=I$. Write $\min(m,n)$.

### Nit

**N1 — terminology.** 臨界バッチサイズ never appears; the deck uses "Critical Batch Size / CBS" only. Introduce once on slide 2:
「臨界バッチサイズ（Critical Batch Size; CBS）」. "Euclidean" and 「ユークリッド」 are mixed (slides 2, 5, 11 vs 4, 17): use
ユークリッド/非ユークリッド in prose, keep "Euclidean" only inside formulas/labels. 「進歩」 for *progress* is understandable but
unusual; consider 「1 ステップの損失減少（進歩）」 at first use. y-axis label 「整合」 on slide 13 → 「整合度（alignment）」.
**N2 — slide 23 (Q&A 4)** has ~40% empty space; move Q7/Q8 or add Q11 (e.g. 「学習基底 $Q$ とモーメントの相関は？」, answer from
Remark `rem:soap-scope`).
**N3 — Q4** cites 「Lin et al. 2026, §5」; section number not verifiable from the parts — drop the §.
**N4 — slide 14 title** uses 「著者実装」 while slide 16 probe uses a re-implementation; see D5(e).

---

## Placeholders still pending

| Slide | Placeholder | Status |
|---|---|---|
| 1 | 「（発表者名）」 | needs name |
| 10 | 「NS5 出力ノルムの変動と Muon / MuonH の $R(B)$ 一致（check_muonh.json）」 | truly pending: `check_muonh.json` and `muonh.tex` do not exist |
| 12 | 「非分離例の SOAP / KL 基底の $\GNS_{Q,1}$（check_soap.json）」 | **stale** — data exist (see D4) |
| 16 | 「実測 $B^{\mathrm{loc}}_{0.9}$ と予測 $B^{\mathrm{bnd}}$ の表、$R(B)$ 曲線（figures/v2/probe_R_curves.pdf）」 | pending: `figures/v2/` empty, `probe_main.log` empty, `probe_main.json` absent (run in progress; checkpoint `.pt` exists) |
| 18 | 「v2 は準備中」 | update when 10/16 are filled |

---

## Verified as correct (against the named sources)

* Layout/build: `lualatex` two-pass, 0 overfull/underfull boxes in `talk_ja.log`; HaranoAji Mincho/Gothic + Latin Modern
  embedded (pdffonts); only benign luatexja-preset scaling warning. All 24 pages render; no missing figures (the two
  figures are TikZ); 16:9; frame numbers present. Japanese bold in frame titles renders. Apart from D2 nothing is clipped.
* Slide 2: $\GNS_{\ell_2}=\tr\Sigma/\|g\|_2^2$, $\Delta^*(B)=\Delta^*(\infty)(1+\GNS/B)^{-1}$ (Prop. `prop:found-euclid`).
* Slide 3: three-CBS table matches `foundations.tex` §three / blueprint §6.
* Slide 4: Lemma A statement + proof sketch = Lemma `lem:found-align` ([NG26] Lemma 3.1); Lemma B(i),(ii) row version and the
  concavity justification = Lemma `lem:found-noise`.
* Slide 5: $\Delta(\eta,B)$ bound, $\underline\Delta(\infty)(1-\sqrt{\GNS/B})_+^2$, $\GNS=\nu_1^2/\|g\|_*^2$,
  $B^{\mathrm{bnd}}=\GNS/(1-\sqrt\kappa)^2$, Euclidean $\tfrac{\kappa}{1-\kappa}\GNS_{\ell_2}$, $L=d$ for $\ell_\infty$ — all Prop. `prop:found-gns`.
* Slide 7: $\Delta^*(B)=[\langle g,\E u_B\rangle]_+^2/(2\E[u^\top Hu])$, single deterministic $\eta$ — matches foundations §setting.
* Slide 8: $\kappa_w=\sum w_k^2\in[1/K,1]$; EMA $\kappa_{\beta,K}$; Nesterov weights $w_0=1-\beta^2$, $w_k=(1-\beta)\beta^{k+1}$;
  $\kappa^{\mathrm{Nes}}_\beta=(1-\beta^2)^2+(1-\beta)\beta^4/(1+\beta)$ (recomputed: .030391 ✓); numbers .0304 / 32.9 / .0256 / 39 / .0352 (K=50)
  = `check_muon.json` `.filter.beta=0.95.*` ✓.
* Slide 9: $\GNS_{\mathrm{Muon}}=(b/a)^2\kappa^{\mathrm{Nes}}\GNS_{\mathcal S_1}$ = Thm `thm:muon-cbs`; NS5 table (.4705/1.2024/6.53;
  .6818/1.1344/2.77; .6818/1.1344/2.77), $f(1)=.6964$ = `check_muon.json` `.ns5_gain` ✓; $s_{\min}$ caveat ✓; Sato et al. remark ✓.
* Slide 10: Hyperball update definition = blueprint §7 ✓; AdamH/KL-SOAP-H remark = blueprint §7.4 ✓ (content otherwise see D3).
* Slide 11: recurrence; three-regime table; $c_K$, $C_K=\sum(w_{1,k}-w_{2,k})^2$, $M_K=-1+3\kappa_{2,K}-2\kappa_{12,K}$ = Thm `thm:soap-joint`;
  $\GNS_{Q,1}$ ✓; $C_K=0\Leftrightarrow\beta_1=\beta_2$, $c_K<0$ possible (`check_soap.json` $c_K=-.00237$) ✓; symmetric-noise $\E u_i=0$ ✓.
* Slide 12: shared-state null, SOAP vs KL basis estimators, Schur–Horn inequality with equality iff $Q$ diagonalises $\Sigma$,
  $\|g\|_2\le\|Q^\top g\|_1\le\sqrt d\|g\|_2$, $\GNS_{Q,1}\ge\tr(\Sigma^{1/2})^2/(d\|g\|_2^2)$, separable ⇒ bases coincide — all Prop.
  `prop:found-basis` / Thm `thm:soap-basis` (except the sentence in D1).
* Slide 13: erf law $\Delta^*(B)=\alpha(B)^2/(2\sum h_i)$, small-$B$ $\sqrt{2B/\pi}\sum g_i^2/\sigma_i$, constant
  $2\,\mathrm{erf}^{-1}(0.9)^2\approx2.706$ (`crossing_constant` 2.7055 ✓), momentum $\sigma_i^2\to\kappa_w\sigma_i^2$ = Thm `thm:found-erf`, Cor. `cor:found-cross`.
* Slide 14: amplitude construction (.1 w.p. .99 / 90.1; mean 1, var 80.19), table (.5132/.8772/.9665/.9982 etc.), 3 seeds × 24 × 4,
  $K=96$, $(\beta_1,\beta_2)=(.9,.98)$, $c_K=80.19C_K$: 2.1280 / 2.3122 / 4.2205, measured 2.4880 / 2.1974 / 2.1463 (SD .0085) — all = v1 archive
  §experiments ✓. "SOAP: MIT" and KL-SOAP "no license file" = `pinned_optimizer_sources.json` ✓.
* Slide 15: $\mu=(1,.4)$, $x=\mu+\zeta(.3,.2)$, $K=3$; table (.00023365/−.01051311/−.01049375; .00022087/+.01070763/+.01074956);
  $R(1)=1.00838$ / $.98756$ = `curvature_result_en.tex` ✓. Normalisation: $R(1)=.7973$, $R(4)=.9428$; $R(8)=.9484$ vs $.8752$; crossings 4 and 11;
  condition $\Cov(\ell,A_g)\le\E A_g(\sqrt{\E\ell^2}-\E\ell)$ = v1 Prop. `prop:normalization` + finite-step test ✓.
* Slide 16: architecture 64→256→256→16 matrices only, teacher–student, streaming per-sample statistics, optimizer list,
  split-half $\eta$ selection = `exp_checkpoint_probe.py` / EXPERIMENT_LOG ✓ (except D5 items).
* Slide 17 limitations and slide 18 summary: consistent with Remarks `rem:found-lb`, `rem:muon-lower`, `rem:muon-rank`, `rem:soap-scope`.
* Q&A: 10 questions (≥ 8), each with a substantive answer; Q1–Q3, Q5, Q6, Q8–Q10 consistent with the parts; Q4 consistent with
  Thm `thm:soap-basis` (iii)/(iv).
* References: arXiv ids 2602.03001v2, 2507.01598, 2409.11321v2, 2509.03378v10, 2606.16899, 1812.06162, JMLR 20(112) match the parts' citations.
* Comprehensiveness: background / NG26 / problem / unified framework / per-optimizer (Muon, MuonH, SOAP, KL-SOAP) / exact crossover /
  v1 experiments / v2 probe design / limitations / summary / Q&A / references — all present.
