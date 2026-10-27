# Theory blueprint v2 — Critical batch sizes of stateful non-Euclidean optimizers

Date: 2026-10-01 (PDT). Owner: orchestrator. All v2 agents MUST use this notation and file layout.
Goal: rebuild the theory from scratch so that the critical batch size (CBS) of **Muon, MuonH, SOAP, KL-SOAP**
is derived in the framework of Naganuma et al. (2026, arXiv:2602.03001v2, "Adaptive Batch Sizes Using
Non-Euclidean Gradient Noise Scales for Stochastic Sign and Spectral Descent"), hereafter **[NG26]**, and then
extended rigorously to *stateful* updates (momentum, Nesterov, Adam-type ratio, Hyperball retraction).

Hard rules
1. No fabricated numbers. Every number in a `.tex` or slide must come from a script in `overleaf/experiments/v2/`
   whose JSON output exists on disk, or from a closed-form evaluation that is reproduced by such a script.
2. Every theorem/proposition must have: assumptions stated, a proof, and a numerical check script
   (`overleaf/experiments/v2/check_<topic>.py`) that evaluates both sides on a concrete instance.
3. Clearly separate three CBS notions (Section 6). Never call a one-step saturation threshold a "training CBS".
4. Write directly to the files listed in Section 8. Do not edit `paper_en.tex` itself (the integrator does).
5. Mac-mini scale only: CPU/MPS, minutes not hours, `python3` = 3.9.6 with torch 2.8 / numpy 2.0 / scipy / mpmath / sympy.

---------------------------------------------------------------------------------------------------
## 1. Setting and notation

* Parameters $x\in\mathbb R^d$ (a matrix block $W\in\mathbb R^{m\times n}$ is vectorised when convenient). Loss $\mathcal L$.
  Fixed point $x$ (one-step, local analysis). Population gradient $g=\nabla\mathcal L(x)$ (matrix case $G$).
* Mini-batch gradient of batch size $B$: $\hat g_B=g+e_B$, $\mathbb E e_B=0$, $\mathrm{Cov}(e_B)=\Sigma/B$
  (iid samples; $\Sigma$ = per-sample gradient covariance). Per-coordinate std $\sigma_i=\sqrt{\Sigma_{ii}}$.
  Matrix case: per-sample row covariance $C_{\mathrm{row}}=\mathbb E[(G_\xi-G)(G_\xi-G)^\top]\in\mathbb R^{m\times m}$,
  column covariance $C_{\mathrm{col}}=\mathbb E[(G_\xi-G)^\top(G_\xi-G)]$. Then $\mathbb E[E_BE_B^\top]=C_{\mathrm{row}}/B$.
* Norm $\|\cdot\|$ on parameter space with dual $\|\cdot\|_*$. Steepest-descent direction
  $p(g)\in\arg\max_{\|d\|\le1}\langle g,d\rangle$, so $\langle g,p(g)\rangle=\|g\|_*$ and $\|p(g)\|=1$.
  - $\ell_\infty$ (signSGD/Signum): $p(g)=\mathrm{sign}(g)$, $\|\cdot\|_*=\|\cdot\|_1$.
  - $\mathcal S_\infty$ = spectral norm (specSGD/Muon): $p(G)=UV^\top$ (polar factor), $\|\cdot\|_*=\|\cdot\|_{\mathcal S_1}$ (nuclear).
  - Rotated $\ell_\infty$ (stateless SOAP/KL-SOAP): $\|x\|_{Q,\infty}=\|Q^\top x\|_\infty$, $Q$ orthogonal
    ($Q=Q_R\otimes Q_L$ for a matrix block: $Q^\top\mathrm{vec}(G)=\mathrm{vec}(Q_L^\top GQ_R)$); dual $\|g\|_{Q,1}=\|Q^\top g\|_1$;
    $p(g)=Q\,\mathrm{sign}(Q^\top g)$.
  - Preconditioned Euclidean ($P\succ0$): $\|x\|_P=\sqrt{x^\top Px}$, dual $\|g\|_{P^{-1}}$, $p(g)=P^{-1}g/\|g\|_{P^{-1}}$.
* Smoothness: $\mathcal L$ is $L_{\|\cdot\|}$-smooth w.r.t. $\|\cdot\|$ if $\|\nabla\mathcal L(x)-\nabla\mathcal L(y)\|_*\le L_{\|\cdot\|}\|x-y\|$.
  Then $\mathcal L(x-\eta p)\le\mathcal L(x)-\eta\langle g,p\rangle+\tfrac{L_{\|\cdot\|}}2\eta^2\|p\|^2$.
  Quadratic model with Hessian $H$: exact $\mathcal L(x-\eta p)=\mathcal L(x)-\eta\langle g,p\rangle+\tfrac{\eta^2}2p^\top Hp$.
  [NG26] uses $H=I$; then $p^\top Hp=\|p\|_2^2=d$ for sign vectors and $=\mathrm{rank}$ for polar factors.
  We keep a general constant: $L_\infty$ for $\ell_\infty$ (equals $d$ under $H=I$; equals $\|\mathrm{diag}\,L\|_1$ under
  coordinate-wise smoothness) and $L_{\mathcal S_\infty}$ for spectral (equals $r=\min(m,n)$ under $H=I$).
* Expected one-step progress of a (possibly random, stateful) update $u_B$ with a deterministic step $\eta$:
  $\Delta(\eta,B)=\mathcal L(x)-\mathbb E\,\mathcal L(x-\eta u_B)$. Optimised progress $\Delta^*(B)=\max_{\eta\ge0}\Delta(\eta,B)$.
  Under the quadratic model: $\Delta^*(B)=\dfrac{[\langle g,\mathbb Eu_B\rangle]_+^2}{2\,\mathbb E[u_B^\top Hu_B]}$ (exact; this is the
  manuscript's $D(B)$). Saturation ratio $R(B)=\Delta^*(B)/\Delta^*(\infty)$.

## 2. The [NG26] framework, restated with proofs (Foundations agent owns the proofs)

**Lemma A (Jensen alignment bound; [NG26] Lemma 3.1).** For any norm, $\mathbb E\langle g,p(\hat g_B)\rangle\ge\|g\|_*-\mathbb E\|e_B\|_*$.
Proof: $\langle g,p(\hat g_B)\rangle=\langle\hat g_B,p(\hat g_B)\rangle-\langle e_B,p(\hat g_B)\rangle\ge\|\hat g_B\|_*-\|e_B\|_*$;
$\mathbb E\|\hat g_B\|_*\ge\|\mathbb E\hat g_B\|_*=\|g\|_*$ by Jensen (norms are convex). $\square$
Exact alignment: $\mathbb E\langle g,p(\hat g_B)\rangle=\mathbb E\|\hat g_B\|_*-\mathbb E\langle e_B,p(\hat g_B)\rangle$; the bound drops a nonneg. and a correlated term.

**Lemma B (dual-norm noise bounds).**
(i) $\ell_1$: $\mathbb E\|e_B\|_1\le\|\sigma\|_1/\sqrt B$ (Cauchy–Schwarz per coordinate). For Gaussian noise the exact value is
$\sqrt{2/\pi}\,\|\sigma\|_1/\sqrt B$.
(ii) Nuclear: $\mathbb E\|E_B\|_{\mathcal S_1}\le\mathrm{tr}\big((C_{\mathrm{row}}/B)^{1/2}\big)=\mathrm{tr}(C_{\mathrm{row}}^{1/2})/\sqrt B$,
and symmetrically with $C_{\mathrm{col}}$; so the bound is $\min\{\mathrm{tr}\,C_{\mathrm{row}}^{1/2},\mathrm{tr}\,C_{\mathrm{col}}^{1/2}\}/\sqrt B$.
Proof: $\|E\|_{\mathcal S_1}=\mathrm{tr}((EE^\top)^{1/2})$ and $X\mapsto\mathrm{tr}(X^{1/2})$ is concave on the PSD cone
(operator concavity of the square root + linearity/monotonicity of trace), so $\mathbb E\,\mathrm{tr}((EE^\top)^{1/2})\le\mathrm{tr}((\mathbb E EE^\top)^{1/2})$.
Note $\mathrm{tr}(C^{1/2})=\|C^{1/2}\|_{\mathcal S_1}$, which is [NG26]'s notation.
(iii) Rotated $\ell_1$: $\mathbb E\|Q^\top e_B\|_1\le\|\sigma_Q\|_1/\sqrt B$, $\sigma_{Q,i}=\sqrt{(Q^\top\Sigma Q)_{ii}}$.
(iv) Preconditioned Euclidean (exact, no Jensen): $\mathbb E\|e_B\|_{P^{-1}}^2=\mathrm{tr}(P^{-1}\Sigma)/B$.

**Proposition C (bound-based GNS and CBS; [NG26] Sec. 3).** Let $\nu_B:=\mathbb E\|e_B\|_*\le\nu_1/\sqrt B$ with
$\nu_1=\|\sigma\|_1$ ($\ell_\infty$), $\mathrm{tr}(C_{\mathrm{row}}^{1/2})$ ($\mathcal S_\infty$), $\|\sigma_Q\|_1$ (rotated). Then
$\Delta(\eta,B)\ge\eta(\|g\|_*-\nu_1/\sqrt B)-\tfrac{L_{\|\cdot\|}}2\eta^2$, hence
$$\Delta^*(B)\ \ge\ \frac{(\|g\|_*-\nu_1/\sqrt B)_+^2}{2L_{\|\cdot\|}}=\underline{\Delta}(\infty)\Big(1-\sqrt{\mathfrak B/B}\Big)_+^2,\qquad
\mathfrak B:=\frac{\nu_1^2}{\|g\|_*^2}\ \text{(non-Euclidean GNS)}.$$
Bound-based CBS: $B_{\mathrm{CBS}}(\kappa)=\mathfrak B/(1-\sqrt\kappa)^2$ (this is where $\underline\Delta(B)\ge\kappa\underline\Delta(\infty)$).
[NG26] instances: $\mathfrak B_{\ell_1}=\|\sigma\|_1^2/\|g\|_1^2$, $\mathfrak B_{\mathcal S_1}=\mathrm{tr}(C_{\mathrm{row}}^{1/2})^2/\|G\|_{\mathcal S_1}^2$.
Euclidean (exact, from the quadratic model with $H=I$): $\Delta^*(B)=\Delta^*(\infty)(1+\mathfrak B_{\ell_2}/B)^{-1}$,
$\mathfrak B_{\ell_2}=\mathrm{tr}\Sigma/\|g\|_2^2$, $B_{\mathrm{CBS}}(\kappa)=\tfrac{\kappa}{1-\kappa}\mathfrak B_{\ell_2}$.
IMPORTANT: for non-Euclidean geometries the CBS so defined is a property of a *lower bound*, so the true saturation
batch size can be smaller; we must say "bound-based CBS" and complement it with exact results (Sec. 4).

## 3. Stateful extension I — linear filters (momentum, Nesterov): Muon, Signum, SOAP-with-frozen-denominator

At fixed $x$ with iid batches across the last $K$ steps and nonnegative normalised weights $w_k$ ($\sum_k w_k=1$, $k=0..K-1$),
the filtered gradient $M=\sum_k w_k\hat g_{B,t-k}$ satisfies $\mathbb EM=g$ and $\mathrm{Cov}(M)=\kappa_w\Sigma/B$,
$\kappa_w=\sum_kw_k^2\in[1/K,1]$. Hence every bound in Sec. 2 holds for $p(M)$ with $\mathfrak B$ replaced by $\kappa_w\mathfrak B$:
**momentum divides the GNS by the effective window $1/\kappa_w$, and the CBS by the same factor.**
* EMA, $K$ updates from zero with bias correction: $w_k=(1-\beta)\beta^k/(1-\beta^K)$, $\kappa_{\beta,K}=\frac{1-\beta}{1+\beta}\frac{1-\beta^{2K}}{(1-\beta^K)^2}$; stationary $\kappa_\beta=\frac{1-\beta}{1+\beta}$.
* Muon as implemented (`code/cbs_emerging_opt/cbs_opt/optimizers/muon.py`, KellerJordan form): $M_t=\beta M_{t-1}+(1-\beta)\hat g_t$,
  Nesterov $C_t=(1-\beta)\hat g_t+\beta M_t$. Unrolled stationary weights: $w_0=(1-\beta)(1+\beta)=1-\beta^2$, $w_k=(1-\beta)\beta^{k+1}$ ($k\ge1$),
  sum $=1$; $\kappa^{\mathrm{Nes}}_\beta=(1-\beta^2)^2+\frac{(1-\beta)\beta^4}{1+\beta}$. (Check: $\beta=.95\Rightarrow\kappa^{\mathrm{Nes}}\approx.0304$ vs plain $\kappa_\beta=.0256$.)
  Polar is scale-invariant, so normalisation of the weights is immaterial for Muon.
* Newton–Schulz: `NS5` with $(a,b,c)=(3.4445,-4.7750,2.0315)$, 5 iterations, applied to $C/\|C\|_F$. Write $p_{\mathrm{NS}}(C)=Uf(S/\|C\|_F)V^\top$ with
  $f$ the 5-fold composed odd polynomial. On singular values $s\in[s_{\min},1]$ of the normalised input let $a_{\mathrm{NS}}=\min f$, $b_{\mathrm{NS}}=\max f$.
  Then $\langle C,p_{\mathrm{NS}}(C)\rangle\ge a_{\mathrm{NS}}\|C\|_{\mathcal S_1}$ and $\|p_{\mathrm{NS}}\|_{\mathcal S_\infty}\le b_{\mathrm{NS}}$, so Lemma A becomes
  $\mathbb E\langle G,p_{\mathrm{NS}}(\hat C)\rangle\ge a_{\mathrm{NS}}\|G\|_{\mathcal S_1}-b_{\mathrm{NS}}\mathbb E\|E\|_{\mathcal S_1}$ and the GNS acquires the factor $(b_{\mathrm{NS}}/a_{\mathrm{NS}})^2$
  (compute $a_{\mathrm{NS}},b_{\mathrm{NS}}$ numerically on $[s_{\min},1]$; note $f(s)\to0$ as $s\to0$, so state the $s_{\min}$ caveat honestly).
* Frozen-denominator SOAP ($v$ fixed at $\bar v$, $u=QD^{-1}Q^\top m$, $D=\mathrm{diag}\sqrt{\bar v}$): a *linear* preconditioned update, hence the
  exact Euclidean-type law with $P=QDQ^\top$: $R(B)=(1+\kappa_{\beta_1,K}\mathfrak B_{P}/B)^{-1}$ with
  $\mathfrak B_P=\mathrm{tr}(P^{-1}HP^{-1}\Sigma)/(g^\top P^{-1}HP^{-1}g)\cdot$(normalisation s.t. it reduces to $\mathrm{tr}(P^{-1}\Sigma)/\|g\|^2_{P^{-1}}$ at $H=I$).
  This is exactly the manuscript's "frozen denominator" model and the bridge to Sec. 4.

## 4. Stateful extension II — the Adam-type ratio (SOAP, KL-SOAP) and exact asymptotics

Existing Theorem 1 of the v1 manuscript (`overleaf/archive/paper_parts_v1_2026-09-15/proofs_en.tex`) stays valid and becomes the
*signal-regime* result: in a fixed basis $Q$, with per-sample rotated coordinates of fixed sign bounded away from zero,
$R(B)=1-c_K/B+o(1/B)$, $c_K=C_K\mathrm{tr}(HA\Sigma A)/q+M_K\{s^\top H(s\odot r)/q-\sum_i|\mu_i|r_i/a\}$, with
$C_K=\sum_k(w_{1,k}-w_{2,k})^2$, $M_K=-1+3\kappa_{2,K}-2\kappa_{12,K}$. Hierarchy to state and prove/cite:
1. Stateless SOAP ($\beta_1=\beta_2=0,\varepsilon=0$) **is exactly** rotated sign descent $Q\,\mathrm{sign}(Q^\top\hat g_B)$ → Sec. 2 bound with $\mathfrak B_{Q,1}=\|\sigma_Q\|_1^2/\|Q^\top g\|_1^2$.
2. Frozen denominator → Sec. 3 exact Euclidean-type law, variance factor $\kappa_{\beta_1,K}$.
3. Live joint moments → Theorem 1: variance factor $C_K\le\kappa_{\beta_1,K}$ (cancellation) plus mean-shift $M_K$ of either sign.
4. Noise-dominated coordinates ($|\mu_i|\lesssim\sigma_i/\sqrt B$): symmetric noise ⇒ $\mathbb Eu_i=0$ (no progress) but $\mathbb Eu_i^2\le\rho_{\max}^2$ with
   $\rho_{\max}^2=\sum_kw_{1,k}^2/w_{2,k}$ (finite iff $\beta_1^2<\beta_2$ in the stationary case) — they only add curvature cost. Prove the bound
   $|m_i|/\sqrt{v_i}\le\rho_{\max}$ (Cauchy–Schwarz) and the exact Gaussian crossover for the sign part (Sec. 5).
5. KL-SOAP = SOAP with a different basis estimator $Q$ (Lin et al. 2026): same recurrence, same $C_K,M_K$; all differences enter through $Q$ in
   $\mathfrak B_{Q,1}$, $\sigma_Q$, $\mu_Q=Q^\top g$, $H_Q$. Shared-state null: identical $(Q,m,v)$ ⇒ identical update.
6. **Basis propositions (new, rigorous):** for orthogonal $Q$, $\|\sigma_Q\|_1=\sum_i\sqrt{(Q^\top\Sigma Q)_{ii}}\ge\mathrm{tr}(\Sigma^{1/2})$ with equality iff
   $Q$ diagonalises $\Sigma$ (Schur-Horn majorisation + concavity of $\sqrt\cdot$). Thus the noise eigenbasis minimises the rotated-$\ell_1$ noise term,
   and the minimum equals the nuclear-norm noise term of spectral descent (for the vectorised block). Signal term: $\|g\|_2\le\|Q^\top g\|_1\le\sqrt d\|g\|_2$.
   Hence $\mathfrak B_{Q,1}\ge\mathrm{tr}(\Sigma^{1/2})^2/(d\|g\|_2^2)$ for every $Q$; characterise when SOAP's population basis (eigenvectors of
   $\mathbb E[\hat g\hat g^\top]=gg^\top+\Sigma$, Kronecker-factored) and the KL basis coincide (separable second moment) and when they do not.

## 5. Exact sign-descent crossover (reconciling $1/\sqrt B$ bounds with $1/B$ asymptotics)

For Gaussian noise and $\ell_\infty$ geometry with diagonal $H=\mathrm{diag}(h)$: $\mathbb E\,\mathrm{sign}(\hat g_i)=s_i\,\mathrm{erf}(\sqrt{B/2}\,|g_i|/\sigma_i)$ and
$\mathrm{sign}(\cdot)^2=1$, so **exactly** $\Delta^*(B)=\alpha(B)^2/(2\sum_ih_i)$ with $\alpha(B)=\sum_i|g_i|\,\mathrm{erf}(\sqrt{B/2}|g_i|/\sigma_i)$, and
$R(B)=(\alpha(B)/\|g\|_1)^2$. Small $B$: $\alpha\approx\sqrt{2B/\pi}\sum_ig_i^2/\sigma_i$ (progress $\propto B$, matches the $(1-\sqrt{\mathfrak B/B})^2$ shape
qualitatively); large $B$: exponentially fast saturation in signal coordinates (much faster than $1/B$). With momentum: replace $\sigma_i^2$ by $\kappa_w\sigma_i^2$.
Rotated version for stateless SOAP: same with $(\mu_Q,\sigma_Q)$ and $H_Q$ (off-diagonal $H_Q$ needs $\mathbb E[s_is_j]$ = orthant probabilities — state the diagonal case exactly and bound the general case by $\lambda_{\max}(H_Q)d$).
Per-coordinate 90% crossing: $\sqrt{B/2}|g_i|/\sigma_i\ge\mathrm{erf}^{-1}(0.9)\approx1.1631\Rightarrow B\ge2.706\,\sigma_i^2/g_i^2$ — same $\sigma^2/g^2$ scaling as the bound-based CBS.

## 6. Three CBS notions (must be kept apart everywhere)

| Symbol | Definition | Who provides it |
|---|---|---|
| $B_{\mathrm{CBS}}^{\mathrm{bnd}}(\kappa)$ | $\mathfrak B/(1-\sqrt\kappa)^2$ from the lower bound (Prop. C), [NG26] | theory, per optimizer |
| $B_\kappa^{\mathrm{loc}}$ | $\inf\{B:\Delta^*(B)\ge\kappa\Delta^*(\infty)\}$ with the *exact* one-step progress at a fixed checkpoint | theory (closed forms where exact) + experiments (measured) |
| $B_{\mathrm{CBS}}^{\mathrm{train}}$ | steps-to-target knee along training (McCandlish; Shallue) | out of scope except a small sanity run |

## 7. MuonH (Hyperball-wrapped Muon; Wen et al. 2026, arXiv:2606.16899)

Update: $\hat u=u/\|u\|_F$, $\tilde W=W-\eta R\hat u$, $W^+=R\,\tilde W/\|\tilde W\|_F$, $R=\|W_0\|_F$, $u=p_{\mathrm{NS}}(C_t)$ from Muon. Facts to prove:
1. Exact second-order expansion of the retracted step: with $\hat w=W/R$ and $P_T=I-\hat w\hat w^\top$ (vectorised), $W^+=R[\hat w-\eta P_T\hat u+\eta^2(\ldots)]+O(\eta^3)$; write the $(\ldots)$ term explicitly.
2. For an exactly scale-invariant layer ($\mathcal L(cW)=\mathcal L(W)$, so $\langle W,\nabla\mathcal L\rangle=0$): the retraction is loss-neutral and MuonH's one-step progress equals Muon's at the mapped step size $\eta_{\mathrm{eff}}=\eta R/\|u\|_F$, up to the Frobenius-norm fluctuation of $u$. Since $\|UV^\top\|_F=\sqrt{\mathrm{rank}}$ is constant for full-rank exact polar, **the Hyperball normalisation is a no-op for exact Muon** and $B^{\mathrm{loc}}_\kappa(\mathrm{MuonH})=B^{\mathrm{loc}}_\kappa(\mathrm{Muon})$, $\mathfrak B_{\mathrm{MuonH}}=\mathfrak B_{\mathrm{Muon}}$. With NS5 the norm fluctuates: quantify $\mathrm{Var}\|p_{\mathrm{NS}}(\hat C)\|_F$ and bound its effect via the v1 magnitude–alignment proposition ($\mathrm{Cov}(\ell,A_g)\le\mathbb EA_g(\sqrt{\mathbb E\ell^2}-\mathbb E\ell)$).
3. General (non-scale-invariant) layer: progress bound $\Delta_{\mathrm{MuonH}}\ge\eta_{\mathrm{eff}}\big(a_{\mathrm{NS}}\|G\|_{\mathcal S_1}-b_{\mathrm{NS}}\mathbb E\|E\|_{\mathcal S_1}-|\langle\hat w,G\rangle|\,\|\hat w\|_{\mathcal S_1}\big)-\tfrac{\eta_{\mathrm{eff}}^2}2(L_{\mathcal S_\infty}+\text{sphere curvature term})$; derive and state the sphere term from item 1. The radial term is the only new ingredient, so the MuonH GNS equals Muon's with $\|G\|_{\mathcal S_1}$ replaced by $\|G\|_{\mathcal S_1}-|\langle\hat w,G\rangle|\|\hat w\|_{\mathcal S_1}/a_{\mathrm{NS}}$ (state as an inequality, keep the sign conventions explicit).
4. AdamH / KL-SOAP-H: there the base update norm is random, so the Hyperball normalisation does change the batch response; this is exactly the v1 Proposition (magnitude–alignment). Keep as a remark, not a theorem, unless proved.

## 8. File layout and ownership (write here, nowhere else)

| Agent | Writes | Must also produce |
|---|---|---|
| T-FOUND | `overleaf/paper_parts/v2/foundations.tex` (Secs. 1,2,5,6 as theorem/proof text, ICLR style, `\section`-level), `overleaf/experiments/v2/check_foundations.py` + `results/check_foundations.json` | sympy/mpmath verification of Lemma B(ii) on random PSD matrices, exact erf crossover vs Monte Carlo, basis proposition in Sec. 4.6 (Schur–Horn) |
| T-MUON | `overleaf/paper_parts/v2/muon.tex`, `overleaf/experiments/v2/check_muon.py` + JSON | Nesterov $\kappa$, NS5 gain constants $a_{\mathrm{NS}},b_{\mathrm{NS}}$ on $[s_{\min},1]$, numerical tightness of the nuclear Jensen bound vs exact $\mathbb E\|E\|_{\mathcal S_1}$ for Gaussian $E$, momentum-scaled GNS vs exact $\Delta^*(B)$ on a synthetic matrix problem |
| T-MUONH | `overleaf/paper_parts/v2/muonh.tex`, `overleaf/experiments/v2/check_muonh.py` + JSON | items of Sec. 7, including a numerical check that NS5 output Frobenius norm is (nearly) constant and that MuonH and Muon one-step progress coincide on a scale-invariant layer |
| T-SOAP | `overleaf/paper_parts/v2/soap_klsoap.tex`, `overleaf/experiments/v2/check_soap.py` + JSON | hierarchy of Sec. 4 (stateless = rotated sign, frozen = preconditioned Euclidean, joint = Theorem 1), $\rho_{\max}$ bound, basis propositions, KL vs SOAP basis null/non-null example, exact small-dimension checks (reuse `code/cbs_emerging_opt/cbs_opt/theory.py` for $\kappa$'s) |
| E-EXP | `overleaf/experiments/v2/exp_*.py`, `overleaf/experiments/v2/results/*.json`, `overleaf/figures/v2/*.pdf`, `research/v2/EXPERIMENT_LOG.md` | Mac-mini checkpoint probes of $R(B)$ for SGD, Signum, Muon, MuonH, SOAP (pinned author code from `code/cbs_emerging_opt/third_party/pinned_optimizer_sources.json` via `cbs_opt/optimizers/pinned.py`), KL-SOAP if loadable, and comparison with every GNS/CBS prediction |
| S-SLIDES | `slides/talk_ja.tex` (+ `slides/build.sh`, PDF) | Japanese Beamer, LuaLaTeX + luatexja, 15-minute talk, Q&A appendix |
| Reviewers | `reviews/<agent>_review_<n>.md` | numbered defects with severity, each with a reproduction (formula or command) |
| Integrator | `overleaf/paper_en.tex` (rewritten around v2 parts), `overleaf/references_v2.bib` | compiles with `lualatex` + `bibtex` from `overleaf/` |

TeX conventions: use the v1 macros (`\E,\Cov,\Var,\tr,\diag,\sign,\norm`), theorem environments `theorem, proposition, lemma, corollary, remark, assumption`
(the integrator defines `lemma`, `remark`, `assumption`), label prefixes `thm:,prop:,lem:,eq:` with a part-specific infix (`eq:muon-...`). No `\section` numbering tricks;
parts start with `\section{...}`. Cite [NG26] as `\citep{naganuma}`, Muon CBS as `\citep{sato}`, Hyperball `\citep{hyperball}`, SOAP `\citep{soap}`, KL-SOAP `\citep{lin}`.
Each part must be loadable standalone with the test harness `overleaf/paper_parts/v2/_standalone_test.tex` (the integrator creates it; agents may create their own minimal wrapper to test compilation with `lualatex -interaction=nonstopmode`).
