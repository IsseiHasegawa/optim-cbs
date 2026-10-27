# R-FOUND review 1 — `paper_parts/v2/foundations.tex` (+ `experiments/v2/check_foundations.py`)

Reviewer: R-FOUND (independent). Date: 2026-10-01.
Files reviewed: `overleaf/paper_parts/v2/foundations.tex` (187 lines), `overleaf/experiments/v2/check_foundations.py`,
`overleaf/experiments/v2/results/check_foundations.json`, spec `research/v2/THEORY_BLUEPRINT.md`.
Reviewer script (written for this review, 41 hard checks, all pass): `overleaf/experiments/v2/review_check_foundations.py`.

## Verdict: **minor** (accept after minor revisions)

No blocking defect. Every proof step I checked is correct; every closed form was re-derived independently (sympy / mpmath /
Monte Carlo) and agrees. One item is rated *major* only as a spec-completeness gap (the blueprint §5 explicitly requires the
off-diagonal-Hessian caveat and bound, which the part omits); it is not a mathematical error. The remaining items are
statement/proof mismatches in degenerate cases, a placeholder sentence, a forward-referenced symbol, and wording.

Reproduction: `cd overleaf/experiments/v2 && python3 check_foundations.py` (exit 0, 2026-10-01) and
`python3 review_check_foundations.py` (41 checks, 0 failures). LaTeX: `cd overleaf && lualatex -interaction=nonstopmode
-halt-on-error paper_parts/v2/_test_foundations.tex` compiles with no undefined macros; the only unresolved references are
cross-part (`sec:soap`, `sec:muon`) and the natbib keys, which exist in `references_reframed.bib` (`naganuma`, `mccandlish`, `shallue`).

## Defects (numbered, with severity, location, problem, fix)

1. **major (spec gap, not an error)** — Theorem `thm:found-erf` (lines 107–118) and Remark `rem:found-regimes`.
   The theorem is stated and proved only for diagonal $H$. Blueprint §5 requires, in addition, the general-$H$ statement:
   "off-diagonal $H_Q$ needs $\mathbb E[s_is_j]$ = orthant probabilities — state the diagonal case exactly and bound the
   general case by $\lambda_{\max}(H_Q)\,d$". The part has no such sentence, and the SOAP part (rotated sign descent in a
   basis $Q$ where $H_Q=Q^\top HQ$ is generically *not* diagonal) will need it. My check 2d confirms the diagonal formula
   genuinely fails for a non-diagonal $H$ ($\mathbb E[u^\top Hu]=26.7$ vs $\operatorname{tr}H=34.1$ on a random instance),
   and 2e confirms the $\lambda_{\max}(H)d$ bound.
   *Fix:* add one remark after the theorem: for general $H\succeq0$, $\mathbb E[u_B^\top Hu_B]=\sum_i h_{ii}+\sum_{i\ne j}
   h_{ij}\,\mathbb E[u_{B,i}u_{B,j}]$ where $\mathbb E[u_{B,i}u_{B,j}]=2\Pr(\widehat g_{B,i}\widehat g_{B,j}>0)-1$ is an
   orthant probability depending on the joint law; since $\|u_B\|_2^2\le d$, $\mathbb E[u_B^\top Hu_B]\le\lambda_{\max}(H)d$
   and hence $\Delta^*(B)\ge\alpha(B)^2/(2\lambda_{\max}(H)d)$ with the same $\alpha(B)$; the saturation ratio is then only
   bounded, not exact. (Also mention that the rotated version for SOAP uses $(\mu_Q,\sigma_Q,H_Q)$.)

2. **minor** — Theorem `thm:found-erf`, equation `eq:found-erf` (line 111) vs proof (line 117).
   The statement writes $\Delta^*(B)=\alpha(B)^2/(2\sum_i h_i)$ with the sum over *all* coordinates, but the proof removes
   coordinates with $g_i=\sigma_i=0$ (for which $u_{B,i}\equiv0$, so $h_i$ must not be counted). Statement and proof
   disagree in that degenerate case; also $s_i\operatorname{erf}(\sqrt{B/2}\,|g_i|/\sigma_i)$ is $0\cdot\operatorname{erf}(0\cdot\infty)$
   there.
   *Fix:* add to the hypotheses "assume $(g_i,\sigma_i)\ne(0,0)$ for every $i$ (a coordinate with $g_i=\sigma_i=0$ never
   moves and is dropped)", or write $\sum_{i:(g_i,\sigma_i)\neq(0,0)}h_i$.

3. **minor** — line 65, after Lemma `lem:found-noise`: "Figure/Table references to their tightness are produced by
   `check_foundations.py`" is a placeholder; there is no figure or table in the part.
   *Fix:* either delete, or state the measured number: for Gaussian matrix noise $E=LZR$ the Jensen bound (ii) is tight to
   $0.78$–$0.92$ (ratio MC mean / bound over shapes $(4,6),(8,3),(16,16),(12,40)$ and $B\in\{1,4,16,64\}$, JSON key
   `a_nuclear_bound[*].tightness`), and that the bound is never attained for nondegenerate noise.

4. **minor** — Proposition `prop:found-euclid` (line 96) uses $B^{\mathrm{loc}}_\kappa$ before it is defined (its definition
   first appears in the table of §`sec:found-three`, line 150).
   *Fix:* define $B^{\mathrm{loc}}_\kappa:=\inf\{B:\Delta^*(B)\ge\kappa\Delta^*(\infty)\}$ right after
   `eq:found-progress` (and define $\Delta^*(\infty)$ there as the progress of the noise-free update $u_\infty=p(g)$, equal
   to $\lim_{B\to\infty}\Delta^*(B)$ in all cases treated).

5. **minor** — Remark `rem:found-lb` (line 87): "Three inequalities separate them" undercounts. Lemma `lem:found-align`
   itself says it drops *two* terms (Jensen gap $\mathbb E\|\widehat g_B\|_*-\|g\|_*$ and the correlation term
   $\mathbb E\langle e_B,p(\widehat g_B)\rangle\le\mathbb E\|e_B\|_*$); together with the smoothness constant and the
   Cauchy–Schwarz/concavity step that is four.
   *Fix:* "Four inequalities separate them: the smoothness constant ..., the two dropped terms of Lemma ..., and the ... step
   in Lemma ...".

6. **minor** — Proposition `prop:found-kron`, statement (line 181) and proof (line 184).
   (a) "with equality in the first inequality iff $C_R$ has rank one, and in the second iff $C_L$ has rank one": the display
   contains one inequality followed by an equality, so "first/second inequality" does not parse. What is true (and proved):
   $\operatorname{tr}C_L^{1/2}\operatorname{tr}C_R^{1/2}=\operatorname{tr}C_{\mathrm{row}}^{1/2}$ iff $\operatorname{rank}C_R\le1$,
   and $=\operatorname{tr}C_{\mathrm{col}}^{1/2}$ iff $\operatorname{rank}C_L\le1$ (assuming $C_L,C_R\ne0$; if either is $0$
   everything is $0$). (b) "rank one" should be "rank at most one" or exclude the zero matrix. (c) "With $E_\xi=L_0ZR_0$-type
   structure or directly from the Kronecker form" — $L_0,Z,R_0$ are undefined; delete the clause. (d) The identity
   $C_{\mathrm{row}}=\operatorname{tr}(C_R)C_L$ depends on the column-major $\operatorname{vec}$ convention
   ($\operatorname{Cov}(\operatorname{vec}E)=C_R\otimes C_L\iff E\sim\mathcal{MN}(0,C_L,C_R)$); state the convention once
   in §`sec:found-setting` (it is the blueprint's convention $Q^\top\operatorname{vec}G=\operatorname{vec}(Q_L^\top GQ_R)$).
   My checks 6a–6c verify $C_{\mathrm{row}},C_{\mathrm{col}}$ by Monte Carlo under that convention.
   *Fix:* rewrite the equality clause as in (a); replace "rank one" by "rank $\le1$"; delete the $L_0ZR_0$ clause; add the vec convention.

7. **minor** — Lemma `lem:found-align`, closing sentence (line 39): "with equality only when $\widehat g_B$ is almost surely
   a nonnegative multiple of $g$ in the sense that both dropped terms vanish" is circular ("in the sense that ...") and
   weaker than what holds. Equality requires both (a) $p(g)$ is a.s. a maximiser for $\widehat g_B$ (Jensen equality) and
   (b) $p(\widehat g_B)$ is a.s. a maximiser for $e_B$. For the $\ell_\infty$ geometry (a)+(b)+$\mathbb Ee_B=0$ force
   $e_B=0$ a.s. whenever $g\ne0$; my check 9 shows the bound is strict ($1.45$ vs $1.02$) for a nondegenerate noise.
   *Fix:* replace by "equality holds iff $p(g)$ is a.s. a maximiser for $\widehat g_B$ and $p(\widehat g_B)$ a.s. a
   maximiser for $e_B$; for nondegenerate noise the bound is strict" (or simply delete the equality claim).

8. **nit** — `eq:found-progress` (lines 19–25): $\Delta^*(B)=\max_{\eta\ge0}$ should be $\sup$ in the general smooth
   setting (attained under the quadratic model); the exact formula $[\langle g,\mathbb Eu_B\rangle]_+^2/(2\mathbb E[u_B^\top Hu_B])$
   needs $\mathbb E[u_B^\top Hu_B]>0$ (otherwise $0/0$); $R(B)$ needs $\Delta^*(\infty)>0$, i.e. $g\ne0$.
   *Fix:* write $\sup$, add "$g\ne0$ throughout" to §`sec:found-setting`, and "(when $\mathbb E[u_B^\top Hu_B]>0$)".

9. **nit** — Proposition `prop:found-gns`: $\mathfrak B=\nu_1^2/\|g\|_*^2$ needs $\|g\|_*>0$ (covered by item 8); the
   $\inf$ in `eq:found-cbs` is over real $B$ (the formula is not an integer); say "$B\in(0,\infty)$" or add $\lceil\cdot\rceil$.
   The statement is otherwise exactly what I re-derived (checks 1a–1c).

10. **nit** — Remark `rem:found-regimes` (line 138): "the progress is proportional to $B$, which is the behaviour the
    $(1-\sqrt{\mathfrak B/B})^2$ bound describes qualitatively" — the bound is identically $0$ for $B\le\mathfrak B$ and
    grows quadratically in $B-\mathfrak B$ just above it, so it does not describe a linear-in-$B$ regime.
    *Fix:* "...proportional to $B$; the bound is vacuous in this regime ($B\le\mathfrak B$) and only becomes informative
    once $B\gg\mathfrak B$" (the blueprint's phrasing has the same looseness; correct it here).

11. **nit** — Theorem `thm:found-erf`, momentum clause (line 114/117): the hidden assumptions are (i) the $K$ batches are
    mutually independent and (ii) all gradients are evaluated at the *same* $x$ (fixed-point idealisation of the buffer);
    nonnegativity of $w_k$ is not used ($\sum_kw_k=1$ and $\sum_kw_k^2$ suffice).
    *Fix:* "...a normalised filter ($\sum_kw_k=1$) of $K$ independent Gaussian mini-batches all drawn at the same $x$".
    Checked: $\kappa_w$ for the EMA with $K=10,\beta=0.9$ equals the blueprint closed form $0.10898$ (check 2h) and
    $\operatorname{Var}M_i=\kappa_w\sigma_i^2/B$ holds with correlated coordinates (check 2i).

12. **nit** — Proposition `prop:found-euclid`: $H\succ0$ can be weakened to $g^\top P^{-1}HP^{-1}g>0$; "by Lemma
    `lem:found-noise`(iv) applied to the quadratic form" is a slight misattribution (it is the identity
    $\mathbb E[e^\top Ae]=\operatorname{tr}(A\operatorname{Cov}e)$ with $A=P^{-1}HP^{-1}$, of which (iv) is the case $A=P^{-1}$).
    Blueprint conflict (part is right, blueprint §3 is wrong): the blueprint asks for a normalisation that "reduces to
    $\operatorname{tr}(P^{-1}\Sigma)/\|g\|_{P^{-1}}^2$ at $H=I$"; for $u_B=P^{-1}\widehat g_B$ the exact factor at $H=I$ is
    $\operatorname{tr}(P^{-2}\Sigma)/\|P^{-1}g\|_2^2$ (check 7x), and the blueprint's expression is $\mathfrak B_{P,H}$ at $H=P$.
    *Fix (for the integrator/T-SOAP, not the part):* use the part's $\mathfrak B_{P,H}$ and note the $H=P$ special case.

13. **nit** — line 65: "Part (i) is the diagonal special case of (ii)" is true only via the embedding $e\mapsto\operatorname{diag}(e)$
    ($\|\operatorname{diag}e\|_{\mathcal S_1}=\|e\|_1$, $C_{\mathrm{row}}=\operatorname{diag}(\sigma^2)$; check 4d); say so.

14. **nit** — Proposition `prop:found-basis` (line 165): the signal equality cases ("single nonzero entry", "same modulus")
    presuppose $g\ne0$ (covered by item 8).

15. **nit** — line 39 "This is Lemma 3.1 of \citet{naganuma}": verify the numbering against arXiv:2602.03001v2 (I could not).
    Blueprint says cite as `\citep{naganuma}`; the part uses `\citet` where grammatical, which is fine.

## Verified as correct (independent re-derivation unless noted)

- Setting: dual norms and steepest-descent maps for $\ell_\infty$, spectral, rotated $\ell_\infty$, preconditioned Euclidean
  ($p(y)=P^{-1}y/\|y\|_{P^{-1}}$ has $\|p\|_P=1$, $\langle y,p\rangle=\|y\|_{P^{-1}}$). Argmax over the compact unit ball is
  attained; $\|p(y)\|\le1$ (not $=1$) correctly allows $p(0)=0$.
- Descent inequality from $\|\cdot\|$-smoothness; $L_{\|\cdot\|}=\sup_{\|p\|\le1}p^\top Hp$ equals $d$ ($\ell_\infty$, $H=I$)
  and $\min(m,n)$ (spectral, $H=I$). Exact $\Delta^*(B)=[\langle g,\mathbb Eu_B\rangle]_+^2/(2\mathbb E[u_B^\top Hu_B])$ under
  the quadratic model (maximiser $\eta^*=\langle g,\mathbb Eu\rangle/\mathbb E[u^\top Hu]$).
- Lemma `lem:found-align`: identity $\langle g,p(\widehat g)\rangle=\|\widehat g\|_*-\langle e,p(\widehat g)\rangle$;
  $|\langle e,p\rangle|\le\|e\|_*\|p\|$; Jensen for the convex dual norm; integrability from $\|\widehat g\|_*\le\|g\|_*+\|e\|_*$.
- Lemma `lem:found-var`: Cauchy–Schwarz on $\operatorname{tr}M=\langle Y^{1/2},Y^{-1/2}M\rangle$, AM–GM, and the
  $Y_\delta=M+\delta I$ upper bound $2\operatorname{tr}M+m\delta$ (uses $s_i^2/(s_i+\delta)\le s_i$). Numerically (checks
  4a–4b) including a rank-deficient $M$.
- Lemma `lem:found-noise`: (i) Cauchy–Schwarz and $\mathbb E|Z|=\tau\sqrt{2/\pi}$; (ii) the variational route is a complete
  proof of $\mathbb E\operatorname{tr}((EE^\top)^{1/2})\le\operatorname{tr}((\mathbb E EE^\top)^{1/2})$ (affine-in-$EE^\top$
  majorant, expectation, infimum) with no boundary issue for singular $C_{\mathrm{row}}$ (check 4c); column version by
  transposition; (iii), (iv) immediate. The script's MC confirms the bound with tightness $0.78$–$0.92$.
- Proposition `prop:found-gns`: $\eta^*(B)=(\|g\|_*-\nu_1/\sqrt B)_+/L$, value $\|g\|_*^2(1-\sqrt{\mathfrak B/B})_+^2/(2L)$,
  CBS $\mathfrak B/(1-\sqrt\kappa)^2$ — all three re-derived with sympy (checks 1a–1c). The $(\cdot)_+$ correctly handles
  $\|g\|_*-\nu_1/\sqrt B\le0$. Specialisations $\mathfrak B_{\ell_1},\mathfrak B_{\mathcal S_1},\mathfrak B_{Q,1}$ consistent with [NG26]/blueprint.
- Proposition `prop:found-euclid`: $\mathbb E[u^\top Hu]=g^\top P^{-1}HP^{-1}g+\operatorname{tr}(P^{-1}HP^{-1}\Sigma)/B$,
  the $(1+\mathfrak B_{P,H}/B)^{-1}$ law and $B^{\mathrm{loc}}_\kappa=\kappa\mathfrak B/(1-\kappa)$; MC with generic
  $P\ne I$, $H\ne I$ agrees to $0.3\%$ (check 7); $P=H=I$ reduction correct.
- Theorem `thm:found-erf`: $2\Phi(\sqrt B g_i/\sigma_i)-1=\operatorname{sign}(g_i)\operatorname{erf}(\sqrt{B/2}|g_i|/\sigma_i)$
  (mpmath, 40 digits, check 2a); MC with *correlated* Gaussian coordinates matches (check 2b), confirming "joint dependence
  arbitrary" is legitimate for diagonal $H$; $u_i^2=1$ a.s. so $\mathbb E[u^\top Hu]=\sum h_i$ (check 2c); $\alpha(\infty)=\|g\|_1$;
  momentum variance scaling (checks 2h–2i).
- Corollary `cor:found-cross`: $2\operatorname{erf}^{-1}(0.9)^2=2.7055$ (check 2f).
- Proposition `prop:found-reconcile`: per-coordinate identity $|g_i|\operatorname{erf}(\cdot)=\mathbb E|\widehat g_i|-\mathbb E[\operatorname{sign}(\widehat g_i)e_i]$
  (mpmath quadrature, check 3b), the inequality on a grid (check 3a), $\mathfrak B^{\mathcal N}_{\ell_1}=\tfrac2\pi\mathfrak B_{\ell_1}$;
  squaring the positive part is valid since $\alpha\ge0$.
- Remark `rem:found-regimes`: $\operatorname{erf}$ expansion and $\alpha\approx\sqrt{2B/\pi}\sum g_i^2/\sigma_i$ (check 8d);
  tail bound $\operatorname{erfc}(z)\le e^{-z^2}/(z\sqrt\pi)$ (check 2g); every quoted number reproduced from the script's
  exact instance after replaying its RNG: $B^{\mathrm{loc}}_{0.9}=7$ ($R(6)=0.889<0.9\le R(7)=0.901$), momentum crossing $=1$
  ($R(1)=0.913$), $B^{\mathrm{bnd}}(0.9)=1359.9$ ($\|\sigma\|_1$) and $865.8$ (Gaussian), $\kappa_w=0.10898$ (checks 8a–8c).
- Table of three CBS notions matches blueprint §6.
- Proposition `prop:found-basis`: $D=(Q^\top V)^{\circ2}$ doubly stochastic, $(Q^\top\Sigma Q)_{ii}=\sum_jD_{ij}\lambda_j$,
  row-wise Jensen for strictly concave $\sqrt{\cdot}$, column sums $=1$ (checks 5c–5e). The "iff" is handled correctly with
  repeated eigenvalues: equality iff each column lies in one eigenspace iff $Q^\top\Sigma Q$ diagonal; verified by a $Q$
  rotating inside eigenspaces of $\Sigma$ with spectrum $(3,3,3,1,1,0)$ (equality, check 5a) and a column straddling two
  eigenspaces (strict, check 5b). Signal bounds (check 5f). The blueprint §4.6 false claim ("minimum equals the nuclear
  noise term") is correctly absent from the part.
- Proposition `prop:found-kron`: $C_{\mathrm{row}}=\operatorname{tr}(C_R)C_L$, $C_{\mathrm{col}}=\operatorname{tr}(C_L)C_R$
  (MC, checks 6b–6c), Kronecker spectrum product formula (6d), $(\sum\sqrt{c_j})^2\ge\operatorname{tr}C$ with the rank-$\le1$
  equality case (6e–6f), the $zI_2$ counterexample $\sqrt2<2$ and the fact that its covariance is not Kronecker (6g; verified
  by hand that $\operatorname{vec}(I_2)\operatorname{vec}(I_2)^\top$ cannot be $C_R\otimes C_L$ with PSD factors).
- `check_foundations.py`: assertions are hard, instance numbers in the part are traceable to the JSON (blueprint rule 1),
  MC vs exact comparisons use SE-based tolerances; one cosmetic point: the EMA weights are the finite-$K$ normalised ones,
  which is what the part says ("exponential filter of ten batches").
- LaTeX: no undefined macros (`\E,\Cov,\Var,\tr,\diag,\sign,\norm` are all provided by the harness/`paper_en.tex`);
  theorem environments and label prefixes follow the blueprint; all internal `\ref`s resolve; `booktabs` is loaded for the
  table; no notation conflicts with the blueprint other than item 12 (where the part is right).
