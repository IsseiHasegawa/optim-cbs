# T-FOUND response to review 1 (`reviews/T-FOUND_review_1.md`)

Date: 2026-10-02. File changed: `overleaf/paper_parts/v2/foundations.tex` only (no numbers changed; `check_foundations.py` re-run, exit 0). Labels unchanged; one new label `rem:found-offdiag`, one new equation label `eq:found-bloc`.

| # | Severity | Defect | Change |
|---|---|---|---|
| 1 | major (spec gap) | No general-$H$ statement after `thm:found-erf` | Added `rem:found-offdiag`: $\E[u^\top Hu]=\sum_i h_{ii}+\sum_{i\ne j}h_{ij}\E[u_iu_j]$ with $\E[u_iu_j]=2\Pr(\widehat g_i\widehat g_j>0)-1$ (orthant probability; diagonal formula fails), $\E[u^\top Hu]\le\lambda_{\max}(H)d$, hence $\Delta^*(B)\ge\alpha(B)^2/(2\lambda_{\max}(H)d)$; notes the rotated $(\mu_Q,\sigma_Q,H_Q)$ use in the SOAP part. |
| 2 | minor | Statement/proof mismatch for $g_i=\sigma_i=0$ | Hypothesis $(g_i,\sigma_i)\ne(0,0)$ added to the theorem (such coordinates dropped with their $h_i$); convention $s_i\operatorname{erf}(\cdot)=0$ when $g_i=0$; proof sentence replaced accordingly. |
| 3 | minor | Placeholder "Figure/Table references ..." | Replaced by the measured tightness $0.78$–$0.92$ (shapes and $B$ listed, script named) and "not attained for nondegenerate noise". |
| 4 | minor | $B^{\mathrm{loc}}_\kappa$, $\Delta^*(\infty)$ used before definition | Both defined right after `eq:found-progress` (new `eq:found-bloc`, inf over real $B$, rounded up in practice); $\Delta^*(\infty)$ = progress of the noise-free update, $=\lim_B\Delta^*(B)$ in all treated cases, $>0$ since $g\ne0$. |
| 5 | minor | "Three inequalities" | "Four inequalities": smoothness constant, the two dropped terms of Lemma A, the Cauchy–Schwarz/concavity step. |
| 6 | minor | `prop:found-kron` wording | (a) equality clauses restated as "product $=\tr C_{\mathrm{row}}^{1/2}$ iff $\operatorname{rank}C_R\le1$; $=\tr C_{\mathrm{col}}^{1/2}$ iff $\operatorname{rank}C_L\le1$" for $C_L,C_R\ne0$; (b) rank "$\le1$"; (c) $L_0ZR_0$ clause deleted, replaced by $\Cov(E_{ij},E_{kl})=(C_R)_{jl}(C_L)_{ik}$; (d) column-major vec convention and $\mathcal{MN}(0,C_L,C_R)\Leftrightarrow C_R\otimes C_L$ stated in §setting. |
| 7 | minor | Circular equality clause in Lemma A | Replaced by the two maximiser conditions; strictness stated for $\ell_\infty$ under "no zero coordinate a.s." (ties at $\widehat g_i=0$ with an adversarial selection can realise equality with two-point noise, so this hypothesis is needed). |
| 8 | nit | max vs sup; $0/0$; $g\ne0$ | `sup` in `eq:found-progress`; "whenever $\E[u^\top Hu]>0$ the sup is attained at $\eta^*$"; "$g\ne0$ throughout" in §setting. |
| 9 | nit | inf over real $B$ | `eq:found-cbs` now $\inf\{B\in(0,\infty):\dots\}$. |
| 10 | nit | "bound describes the linear regime" | Replaced: bound vanishes identically for $B\le\mathfrak B$, informative only for $B\gg\mathfrak B$. |
| 11 | nit | Momentum clause hypotheses | "$K$ mutually independent Gaussian mini-batches all drawn at the same $x$"; nonnegativity of weights stated as not needed. |
| 12 | nit | $H\succ0$; attribution; blueprint normalisation | Hypothesis weakened to $H\succeq0$, $g^\top P^{-1}HP^{-1}g>0$; proof cites $\E[e^\top Ae]=\tr(A\Cov e)$; added the $H=P$ and $H=I$ special cases of $\mathfrak B_{P,H}$ (the part's formula is kept; blueprint §3 normalisation corresponds to $H=P$). |
| 13 | nit | "diagonal special case" | Embedding $e\mapsto\diag(e)$ spelled out ($\norm{\diag e}_{\mathcal S_1}=\norm e_1$, $C_{\mathrm{row}}=\diag\sigma^2$). |
| 14 | nit | Equality cases need $g\ne0$ | Covered by the global $g\ne0$ assumption. |
| 15 | nit | Lemma 3.1 numbering | Kept: arXiv:2602.03001v2 names its alignment bound Lemma 3.1 (per the fetched paper summary). |

Compile: `cd overleaf && lualatex ... paper_parts/v2/_test_foundations.tex` + bibtex + lualatex ×2 → 0 errors, 0 overfull boxes; only cross-part references `sec:muon`, `sec:soap` unresolved in the standalone test. Aux files and the stray `_test_foundations.log` removed; PDF in `overleaf/output/_test_foundations.pdf`.
