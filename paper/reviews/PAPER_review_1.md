# R-PAPER review 1 — `overleaf/paper_en.pdf` (26 pp., build of 2026-10-02 03:16)

Reviewer role: ICLR/ICML area chair, venue-level assessment. Scope: the whole manuscript as a submission
(claims vs. evidence, positioning, structure, presentation). Line-by-line mathematical correctness of the four
parts was already covered by `T-FOUND`, `T-MUON`, `T-SOAP` (responses applied) and is not repeated here; I spot-checked
the statements I rely on below (Prop 1-3, Thm 1-2, Prop 6, Thm 4 statement, Cor 3, Table 2 arithmetic) and found
nothing that contradicts those reviews. The MuonH part may still change; nothing below depends on its proofs.

Sources read: `paper_en.pdf` pp. 1-26; `paper_en.tex`; `paper_parts/v2/{intro_related_discussion_intro,
experiments, intro_related_discussion_back}.tex` (for exact quotes); `figures/v2/probe_R_curves_main.png`;
`reviews/*_review_1.md`, `*_response_1.md`; `paper_en.log` (2 overfull boxes, no undefined references).

---

## 1. Summary of the contribution (as a reviewer would state it)

The paper takes the non-Euclidean gradient-noise-scale (GNS) framework of Naganuma et al. (2026) — a Jensen
alignment bound plus a dual-norm bound on the batch noise, giving a bound-based critical batch size
$B^{\mathrm{bnd}}_{\mathrm{CBS}}(\kappa)=\mathfrak B/(1-\sqrt\kappa)^2$ for sign and spectral descent — and asks how
optimizer *state* enters when the parameters are frozen and only the mini-batch history is random. It gives:

1. **Foundations (Sec. 2).** A re-derivation of the stateless bound; an exact preconditioned-Euclidean law
   (Prop. 2); an exact Gaussian closed form for sign descent, $\mathbb E u_i=\operatorname{sign}(g_i)\operatorname{erf}(\sqrt{B/2}\,|g_i|/\sigma_i)$
   (Thm. 1), from which the stateless bound follows (Prop. 3) and which shows the bound-based CBS can exceed the
   exact local saturation batch size by 1-2 orders of magnitude (Rem. 3); extremal-basis results for the rotated
   $\ell_1$ noise term (Prop. 4-5); a three-way distinction between bound-based CBS, local exact saturation
   batch size $B^{\mathrm{loc}}_\kappa$, and training-level CBS (Sec. 2.5).
2. **Muon (Sec. 3).** The Nesterov buffer is a linear filter with variance factor $\kappa_w=\sum_k w_k^2$
   (closed form, Lemma 4); Newton-Schulz has bounded gains $a_{\rm NS}\le f\le b_{\rm NS}$ (Lemma 5); hence
   $\mathfrak B_{\rm Muon}=(b/a)^2\kappa_w\mathfrak B_{\mathcal S_1}$ (Thm. 2) and a multi-block composite (Cor. 2).
3. **MuonH (Sec. 4).** Second-order expansion of the Hyperball retraction (Lemma 6); on an exactly scale-invariant
   layer MuonH has identical batch response to Muon (Prop. 6); on a general layer a bound in which the only new
   quantity is the radial gradient component (Thm. 3).
4. **SOAP / KL-SOAP (Sec. 5).** Three regimes of the Adam-type ratio in a fixed Kronecker basis: stateless =
   rotated sign descent (Prop. 8); frozen denominator = exact preconditioned-Euclidean law with factor
   $\kappa_{1,K}$ (Prop. 9); live joint moments = $R(B)=1-c_K/B+o(1/B)$ in the signal regime with
   $c_K$ = variance factor + mean shift of either sign (Thm. 4, Cor. 3); a bound in the pure-noise regime
   (Prop. 10); and a theorem that SOAP and KL-SOAP differ only through the basis, with the noise eigenbasis
   extremal and the two population bases coinciding under separability (Thm. 5).
5. **Experiments (Sec. 6).** Script-level numerical checks of every closed form, and a fixed-checkpoint probe on
   a 3-block bias-free MLP (one checkpoint after 5 AdamW steps, one seed): momentum reduces $B^{\mathrm{loc}}_{.9}$
   by 17x/19x vs. predicted 15x/16x; Muon and MuonH coincide; the bound-based CBS is 200-430x above the
   measured $B^{\mathrm{loc}}_{.9}$ for all six non-Euclidean rules while the exact Euclidean law is within 1.6x and
   the exact erf crossover within 3.7-4.7x; SOAP with a basis learned from the 20-batch history never reaches
   $R=.9$ relative to a population-basis reference.

The claimed novelty is "the stateful extension at fixed parameters" that Naganuma et al. list as open.

---

## 2. Strengths

- **Clear object.** The paper is unusually disciplined about *what* it computes: one-step expected progress at
  fixed parameters, with the step size optimized per batch-size distribution. The three-notion table (Sec. 2.5)
  is the right device and should be promoted (see W5).
- **The bound-vs-exact gap is a real and useful message.** Theorem 1 + Prop. 3 + Remark 3 make precise that the
  Naganuma et al. bound is tight only in the noise-dominated regime and that the loose step is the alignment
  inequality, not the dual-norm noise bound. The numbers (866/1360 vs. 7 in the synthetic example; 200-430x in
  the probe) are striking and, if they hold beyond one checkpoint, are the most practically relevant finding.
- **Theorem 4 / Corollary 3 are genuinely new.** The finite-history joint-moment coefficient $c_K$ with a mean
  shift of either sign, the demonstration that a frozen or population denominator predicts the *wrong sign*
  (synthetic check), and the $\beta_1\le\beta_2$ condition for $C_K\le\kappa_{1,K}$ are results a reader cannot get
  from the stateless theory or from a "variance factor" argument.
- **Theorem 5 / Prop. 5 settle a natural question** (does KL-SOAP's basis change the GNS?) with a clean answer:
  only through the basis; identical under separability; instance-dependent otherwise, with explicit examples.
- **Honesty and reproducibility.** Every closed form has a script; the Discussion lists the limitations
  accurately; the probe reports held-out step sizes and bootstrap intervals; failures of the theory
  (learned basis, signal-regime law applying to 1.4% of coordinates) are reported rather than hidden.
- **Writing at the sentence level is precise** and the proofs are short.

---

## 3. Weaknesses, ordered by importance (each with a fix feasible inside this manuscript)

### W1 (most important). The central quantity's relevance is not argued, and the headline momentum result points in the opposite direction to the known training-level effect.

The paper's first bullet says linear filters divide the noise scale, and hence "the CBS derived from it", by the
effective window: Muon's local saturation batch size drops by $1/\kappa_w\approx30$ (and 17-19x in the probe). Every
reviewer who knows the batch-size literature will immediately set this against Shallue et al. (2019) and the
noisy-quadratic model of Zhang et al. (2019), where momentum/Nesterov *enlarges* the training-level critical batch
size (it extends the perfect-scaling regime). The paper never mentions this, and nowhere states what
$B^{\mathrm{loc}}_\kappa$ is *for*. The mechanism is transparent — $K$ independent batches drawn at the same $x$
and averaged are just a batch of size $\approx B/\kappa_w$, so of course the one-step saturation moves down — but
that makes the local quantity look like an artifact of the fixed-parameter model rather than a prediction about
optimizers. The reader is left with "the theory concerns the first two [notions]" (p. 2) and no bridge.

*Fix (text only, 1/2 page).* (a) In Sec. 2.5 (promoted; see W5) and in the Discussion, state explicitly: "At fixed
parameters a momentum buffer averages $K$ independent batches, so its local saturation batch size is smaller by
$\approx\kappa_w$; this is the opposite direction to the training-level effect reported by Shallue et al. (2019)
and modelled by Zhang et al. (2019), where the buffer contains stale gradients and the effective step size changes.
The two statements are about different objects." (b) State a use for $B^{\mathrm{loc}}$: e.g. it is the per-step
quantity an adaptive batch-size rule in the sense of Naganuma et al. (2026) would read off, and the paper's
prediction is that such a rule, applied to Muon, should use the momentum-corrected $\kappa_w\mathfrak B_{\mathcal S_1}$,
not $\mathfrak B_{\mathcal S_1}$ — a falsifiable statement. (c) Rename the intro bullet so it is a statement about
the local saturation batch size, not "the CBS" (see Sec. 4 below). (d) Add Zhang et al. (2019) and the Shallue
momentum finding to Related Work.

### W2. The empirical magnitudes in the abstract and introduction are stated as general facts but come from one checkpoint of one small model with one seed, chosen because it is probe-able.

Abstract: "confirms the predicted momentum reduction ... to within 22%", "finds MuonH and Muon indistinguishable",
"conservative by two to three orders of magnitude for every non-Euclidean rule", "exact Gaussian crossover is within
a factor of four", "reveals that a basis learned from the batch history ... never saturates". All of these come
from Table 2: a bias-free 64-256-256-16 GELU MLP, $N=16{,}384$, after **five** AdamW steps (essentially
initialization), one seed. The paper itself says the checkpoint was chosen because later checkpoints have
saturation batch sizes outside the probe-able grid (p. 20) — i.e. the regime closest to practice is exactly the
one not probed. Two further problems:

- (ii) "MuonH and Muon coincide ... as the scale-invariance proposition predicts for a layer whose radial gradient
  component is small" — the network has **no normalization layer**, so no block is scale invariant and Prop. 6 does
  not apply; the coincidence is an empirical observation here, not a prediction of Prop. 6. (Also
  $\Delta^*(\infty)$ differs, .3644 vs .3364, so "indistinguishable" is wrong as stated; only $B^{\mathrm{loc}}$ coincides.)
- The signal-regime law (Thm. 4), the paper's main new SOAP result, is not tested by the probe at all
  (1.4% of rotated coordinates are signal dominated at $B=4096$, p. 21). The only evidence for Thm. 4 is the $d=4$
  synthetic check.

*Fix.* Minimum (text): qualify every magnitude in the abstract/intro with "at the probed checkpoint", replace "for
every non-Euclidean rule" by "for the six non-Euclidean rules probed", remove "indistinguishable", drop the
Prop. 6 attribution in (ii) or add a LayerNorm variant. Better (cheap experiment, see Sec. 6 E1): 3-4 checkpoints x
3 seeds, one architecture with RMSNorm so Prop. 6 is actually testable, and a reduced $N$ or a per-block probe so
later checkpoints fit the grid.

### W3. The "learned basis never saturates" finding is partly a reference-choice artifact and contradicts the paper's own definition of $\Delta^*(\infty)$.

Sec. 2.1 defines $\Delta^*(\infty)$ for a stateful update as "the optimized progress of the noise-free update (for a
stateful update, of its noise-free history)". For the learned-basis SOAP, the noise-free history gives the
eigenbasis of $gg^\top$ — rank one with a degenerate complement — so the paper's own reference is *ill-defined*,
which is the actual finding. Instead, Table 2 silently uses the population-basis update as reference, and the
abstract turns the resulting $R(B)\to.75$ into a "reveal". The Discussion then concedes "the learned-basis
observation is a consequence of the estimator, not a verdict on SOAP" — the abstract and Sec. 6 should say the same.
It is also never stated what the "population SOAP basis" is in the probe: eigenvectors of $\mathbb E[\widehat G\widehat G^\top]$
at which batch size (per-sample, i.e. $gg^\top+C_{\rm row}$, or $gg^\top$)?

*Fix (text + a rerun of existing code).* (a) Define the population basis used. (b) Report the learned-basis curve
with two references: the population basis, and the $B\to\infty$ limit of the learned-basis rule itself with the
degenerate complement fixed by a stated convention (e.g. the per-sample covariance eigenbasis within the null space
of $gg^\top$). (c) Rewrite the abstract sentence as "does not converge to the population-basis response, because the
basis statistic $gg^\top+C_{\rm row}/B$ depends on $B$" and present it as a caveat on fixed-basis theory, not a
discovery about SOAP.

### W4. Novelty is distributed unevenly and the paper does not say which parts are corollaries.

- Theorem 1 ("Exact batch response of sign descent") is the classical signSGD computation:
  $\mathbb E\operatorname{sign}(\widehat g_i)=\operatorname{erf}(\sqrt{B/2}\,|g_i|/\sigma_i)$ is in Bernstein et al. (2018,
  success probability) and is exactly Balles & Hennig (2018)'s variance-adapted sign-descent expectation. The
  paper presents it as a new theorem with no attribution. What is new is Prop. 3 + Remark 3 (bound implied by the
  exact form; regime analysis; aggregation difference). Attribute and reframe.
- Theorem 2 is Naganuma et al.'s spectral bound multiplied by $\kappa_w$ and $(b/a)^2$; Lemma 4 is a textbook
  geometric-sum computation; Prop. 6 is a two-line identity. The paper's own words — "momentum divides the spectral
  gradient noise scale of Naganuma et al. (2026) ... by the effective window" — make clear that for linear filters
  the "stateful GNS" **is** a change of variance factor. That is fine, but it should be said in the introduction,
  and the contribution list should put the weight where the content is: the bound-vs-exact gap, Thm. 4/Cor. 3
  (mean-shift sign reversal), Thm. 5/Prop. 5, Thm. 3 (radial term), and the probe.
- Prop. 2 with $P=I$ is McCandlish et al. (2018)'s $B_{\rm noise}=\operatorname{tr}(H\Sigma)/(g^\top Hg)$; say so
  ("the exact Euclidean law of Prop. 2 recovers $B_{\rm noise}$ of McCandlish et al.; $\mathfrak B_{\ell_2}$ is their $B_{\rm simple}$").
- Prop. 4 (Schur-Horn + Jensen) is standard; keep as a lemma in the appendix.

*Fix.* Rewrite the four intro bullets (see Sec. 4); add one sentence after Thm. 1 and one after Prop. 2 with the
attributions; move Prop. 4 to the appendix.

### W5. Length and organization: 22 pages of main text against a 9-page limit; proofs inline; duplicated numerics; v1 leakage.

Sections 1-8 end on p. 22 (ICLR: 9 pages main text + unlimited appendix; check the ICLR 2027 CFP, it may be 10).
Roughly 60% must move. Concretely:

| Keep in main text (target) | Move to appendix |
|---|---|
| Sec. 1 compressed to 1 page, with the three-notion table (now Sec. 2.5) placed at the end of the intro | All proofs (Lemmas 1-7, Props 1-10, Thms 1-5, Cors 1-3) |
| Sec. 2: Assumptions, Prop. 1 (statement), Prop. 2 (statement), Thm. 1 + Remark 3 (2 pp.) | Lemma 2, Lemma 3 proof, Remark 2, Cor. 1, **Sec. 2.6 (Props 4-5)** — it is only used in Sec. 5; place it there or in the appendix |
| Sec. 3: update (6), Lemma 4 statement, Lemma 5 statement, Thm. 2 statement, one paragraph of numbers (1.25 pp.) | Table 1, Cor. 2 + its two paragraphs, Remarks 4-5, Sec. 3.4 "Numerical check" (duplicates Sec. 6.1 "Muon" almost verbatim) |
| Sec. 4: (12), Prop. 6, Thm. 3 statement (0.75 p.) | Lemma 6 proof, **Sec. 4.3 (Prop. 7)**, Remarks 7-8, the "Two features deserve emphasis" paragraph |
| Sec. 5: (17)-(18), Prop. 8-9 statements, Thm. 4 statement + (20), Cor. 3 statement, Thm. 5 statement (2 pp.) | Lemma 7, Prop. 10 and its paragraph, all numeric paragraphs (duplicated in Sec. 6.1 "SOAP and KL-SOAP") |
| Sec. 6.2 probe with a 2x2 figure (1.5 pp.) | Sec. 6.1 entirely (it is a summary of numbers already in Secs 3-5 — keep exactly one copy, in the appendix) |
| Related work + Discussion (0.5-0.75 p.) | Appendix A-C as is, but see below |

Also: (a) "The finite-history, joint-moment expansion of the v1 manuscript is retained here" (Sec. 7) and
"carried out for the v1 manuscript" (App. A), labels `app:v1-*`, "Implementation notes for the v1 probes" — a
reviewer does not know what v1 is and this reads as a prior-submission leak; delete every "v1". (b) The appendix
uses $D(B)=(\mathbb Ez)^2/\mathbb Ez^2$ and "relative progress to the matched noiseless-history anchor"; harmonize
with $R(B)$ or state the relation once. (c) "Draft for author verification" header and the AI-use statement
("Human authors must verify ...") are internal notes; the latter must be rewritten in the form ICLR asks for.
(d) Abstract is 361 words; cut to <=200 (see Sec. 4).

### W6. Notation collisions, several of them in the same section.

- $\kappa$: saturation level (Sec. 2.3, 2.5, every $B^{\mathrm{loc}}_\kappa$) vs. $\kappa_w$, $\kappa^{\rm Nes}_{\beta,K}$,
  $\kappa_{1,K}$, $\kappa_{12,K}$, $\kappa'$ (Thm. 3), **and bare $\kappa$ as the filter factor in Sec. 6.2**
  ("$\kappa=.0672$ for the EMA", "predicted factors $1/\kappa$ of 15 and 16", Table 2 caption in the tex: "with the
  $\kappa$ factor"). Sec. 3 promises "$\kappa\in(0,1)$ denotes the saturation level ... filter factors carry a
  subscript" and Sec. 6 breaks the promise. Fix: rename the saturation level to $\tau$ (or $\theta$) everywhere
  ($B^{\mathrm{loc}}_\tau$, $B^{\mathrm{bnd}}_{\mathrm{CBS}}(\tau)$, $\tau=.9$) and reserve $\kappa$ for filter factors.
- $R$: Hyperball radius $R=\|W_0\|_F$ and saturation ratio $R(B)$ in the same Section 4 ("the saturation ratio
  $R(B)$ ... are unaffected by the choice of radius", p. 14). Rename the radius $\varrho$ or $r_W$.
- $\rho$: rank (Remark 5, Lemma 5), $\ell_{\max}/\ell_{\min}$ (Prop. 7), $\rho_K$ (Prop. 10).
- $a,b$: $a_{\rm NS},b_{\rm NS}$ (Secs 3-4) vs. $a=\|\mu\|_1$, $b=\tfrac{M_K}{2}s\odot r$ (Thm. 4).
- $c$: $\langle\hat w,\hat u\rangle$ (Sec. 4) vs. $c_K$, $c_l$, $c_{m,n}$.
- $\Lambda$: Thm. 2 ($\lambda_H r$), Thm. 3 (different constant), Prop. 4 ($\Sigma=V\Lambda V^\top$).
- $D$: Sec. 2.1 "the quantity $D(B)$ analysed in the stateful sections" (they use $\Delta^*(B)$, not $D$), Prop. 7
  ($D_{\rm base},D_{\rm norm}$), Prop. 4 proof (doubly stochastic $D$), App. A ($D(B)$ with another normalization).
- $B_{\mathrm{CBS}}(.9)$ (Table 2) vs. $B^{\mathrm{bnd}}_{\mathrm{CBS}}(\kappa)$ (text) vs. "$B_{.9}$, exact erf"; $B$ vs.
  $\mathsf B$ (acknowledged, but still unfortunate in a paper about batch size — use $\mathsf K$ or $\Omega$).
- Used before definition / undefined: $s_{\min}$ (Table 1 precedes Lemma 5); $\mathfrak B_{Q,1}$ (Remark 1, defined
  in Sec. 2.6); $\nu_B$ (p. 13, defined mid-sentence); "$\ell_1$ mass" (p. 21); "HVP $H$", "muon0", "soap_fixedQ" in
  Figure 1; $\sigma_i$ in Table 2's "measured $(\mu_i,\sigma_i)$" for non-rotated rules.

### W7. Figure 1 is unreadable at print size; Table 1 is filler; Table 2 lacks the ratios the text quotes.

Figure 1: eight panels across one text width (~1.4 in each), legends in ~4 pt, panel titles are code identifiers,
figure title says "v2 predictions". Fix: main text gets a 2x2 (sign, Muon, SOAP-fixed, SOAP-learned) with one shared
legend and human-readable titles; remaining panels to the appendix; drop "v2". Table 1 (six nearly identical
columns) goes to the appendix. Table 2: add two columns, bound/measured and erf/measured, and a column for the
predicted $1/\kappa_w$ ratio, so the reader does not have to redo the arithmetic the text relies on.

### W8. Related work is thin for an ICLR batch-size paper, and the Sato et al. positioning is passive.

Missing and directly relevant: Zhang et al. 2019 (NQM: momentum and preconditioning vs. CBS — essential given W1);
Smith & Le 2018 / Smith et al. 2018 (noise scale); Malladi et al. 2022 (SDE scaling rules — how $B$ enters the
Adam ratio); Marek et al. 2025 (small-batch Adam, $\beta_2$ must scale with $B$ — the closest work on moment ratios
vs. batch size); Zhang, Morwani et al. 2024/ICLR 2025 ("How does critical batch size scale in pre-training?");
Filatov et al. 2024; Bergsma et al. 2025 (Power Lines); Shah et al. 2025 ("Practical efficiency of Muon for
pretraining" — explicitly claims Muon's advantage at large batch, i.e. a Muon-CBS claim this paper should
discuss); Kunstner et al. 2023 (sign descent vs. Adam and batch size); Morwani et al. 2024 (Shampoo preconditioner
as Kronecker approximation — relevant to what the SOAP basis estimates); Kovalev 2025 / Chen et al. 2025 (Muon as
spectral-norm trust region); Riabinin et al. 2025 (Gluon). Remark 6 on Sato et al. is correct but says only that
the objects differ; a reviewer wants to know whether the two predictions *agree in direction* (dependence on
$\beta$, on the noise level). One paragraph comparing "what each predicts when $\beta$ increases" would do.

### W9. Several sentences claim more than the stated results support.

Collected here; replacements in Sec. 4. (a) "Every statement is verified numerically" — Cor. 2, the constant
$\Lambda$ of Thm. 3, and Prop. 10's lower bound are not. (b) "within a factor of four" — Signum is 132/28 = 4.7.
(c) "to within 22%" (abstract) vs. 17/15 and 19/16 in the text (13%, 19%); the 22% presumably uses unrounded values
— use one convention. (d) "the only new term is the radial gradient component" — Thm. 3 also changes the
smoothness constant $\Lambda$ (which contains $\hat w$ and $R$), carries the gain prefactor $(b/a)^2$ and an
$O(\eta^3)$ remainder. (e) "Every statement is local" vs. Cor. 3's statement being asymptotic in $\kappa\to1$ and
Thm. 4 in $B\to\infty$. (f) "SOAP and KL-SOAP differ only through their bases" is true by Lemma 7 for the update
map, but the probe never runs KL-SOAP; say "by construction".

### W10. The history model (K independent batches at the same parameters) is not discussed as a modelling choice.

In training, a momentum buffer holds gradients at $K$ different parameter vectors; the fixed-$x$ model is the
limit of slow drift relative to the window. The probe draws independent batches at fixed parameters, so it tests
the model, not that the model describes training. State this in the Discussion with the condition under which it is
a good approximation (step size x window small relative to curvature scale), and note that it is the same reason
W1 arises.

### W11. Smaller soundness remarks (not line-by-line; for the authors' attention).

- Table 2, SGD: the "exact Euclidean law" gives 326 vs. measured 507 (CI 444-654). Since Prop. 2 is exact under
  the quadratic model with the true Hessian, the 1.6x gap measures non-quadraticity at the optimized step; say so,
  and quote the CI-based range (1.4-2.0x) rather than a point.
- Table 2 column "$B_{.9}$, exact erf" for SOAP uses the rotated diagonal-$H_Q$ formula; the text says $H_Q$ is
  generically non-diagonal (Remark 2); the caption should say "diagonal-curvature approximation".
- Sec. 6.2 (iii): "$s^\top Hs=3.1\times10^4$ far exceeds the trace-weighted curvature" — give the trace-weighted
  value so the comparison is checkable.
- p. 20: the filter factors $.0672$ (EMA, $\beta=.9$, $K=20$, normalized weights) and $.0630$ (Nesterov, $\beta=.95$, $K=20$) were
  re-derived from Lemma 4 and (8) and are correct; state the weight convention (normalized, from zero) in the Design paragraph.

---

## 4. Specific sentences to rewrite (quote → replacement)

1. **Abstract, whole.** 361 words, a list of theorems. Replace with <=200 words, e.g.:
   > "The gradient noise scale predicts the local saturation batch size of a steepest-descent step from one-step
   > statistics, and Naganuma et al. (2026) extend it to sign and spectral descent through dual norms. Those results
   > are stateless. We extend them, at fixed parameters, to Muon, MuonH, SOAP and KL-SOAP, and we separate three
   > objects that the literature conflates: the bound-based critical batch size, the exact local saturation batch
   > size at a checkpoint, and the training-level critical batch size. Linear filters (momentum, Nesterov) enter only
   > through a variance factor $\kappa_w$; Newton-Schulz and the Hyperball retraction through bounded gains; the
   > Adam-type ratio of SOAP has three regimes, two with exact laws and one with a $1-c_K/B$ law whose coefficient
   > combines a variance term with a mean shift of either sign. SOAP and KL-SOAP differ only through their bases, and
   > we characterize when the bases coincide. A Gaussian closed form for sign descent shows that the bound-based
   > critical batch size can exceed the exact local saturation batch size by orders of magnitude, the loose step being
   > the alignment inequality. A fixed-checkpoint probe on a small MLP agrees with the momentum factor to within 20%,
   > finds the bound-based values 200-400x above the measured local saturation at that checkpoint, and shows that a
   > basis learned from the batch history does not converge to the population-basis response. No training-level claim
   > is made."

2. **p. 2, bullet 1:** "Linear filters divide the noise scale by an effective window. Momentum and Nesterov averaging
   at a fixed point multiply the noise covariance by $\kappa_w=\sum_k w_k^2$, so every bound-based GNS, and the CBS
   derived from it, is multiplied by $\kappa_w$."
   → "At fixed parameters, linear filters enter only through a variance factor. Momentum and Nesterov averaging of
   $K$ independent batches multiply the noise covariance by $\kappa_w=\sum_k w_k^2$, so every bound-based GNS and the
   *local* saturation batch size derived from it are multiplied by $\kappa_w$. This is the direction one expects from
   averaging at a fixed point and is the opposite of the training-level effect of momentum (Shallue et al., 2019;
   Zhang et al., 2019), which involves stale gradients and is outside this analysis."

3. **p. 2, bullet 2:** "on a general layer the only new term is the radial gradient component."
   → "on a general layer the signal is reduced by the radial gradient component and the smoothness constant acquires
   sphere-curvature terms; no other state enters."

4. **p. 2:** "Every statement is checked numerically with scripts that evaluate both sides on explicit instances."
   → "Every closed form and every inequality with an explicit instance is checked numerically by a script that
   evaluates both sides; the composite bound of Corollary 2 and the constant of Theorem 3 are not tested."

5. **p. 2 and abstract:** "the bound-based critical batch size is conservative by two to three orders of magnitude for
   every non-Euclidean rule, whereas the exact Euclidean law and the exact Gaussian crossover are within factors of
   1.6 and 4"
   → "at the probed checkpoint the bound-based critical batch size is 200-430x above the measured local saturation
   batch size for the six non-Euclidean rules, whereas the exact Euclidean law is within 1.4-2.0x of the SGD
   measurement and the exact Gaussian crossover within 3.7-4.7x for the sign-type rules."

6. **Abstract:** "finds MuonH and Muon indistinguishable" → "finds the same local saturation batch size for MuonH and
   Muon (121 vs. 127, overlapping intervals)".

7. **Abstract:** "reveals that a basis learned from the batch history, whose statistic $gg^\top+C_{\rm row}/B$ itself
   depends on $B$, never saturates relative to the population basis"
   → "shows that a basis learned from the batch history does not converge to the population-basis response, because
   the basis statistic $gg^\top+C_{\rm row}/B$ itself depends on $B$; fixed-basis theory does not cover this case."

8. **p. 5, Theorem 1 title/lead:** "Theorem 1 (Exact batch response of sign descent)."
   → "Theorem 1 (Exact batch response of sign descent; the per-coordinate formula is classical). ... The
   expectation $\mathbb E\operatorname{sign}(\widehat g_i)=\operatorname{erf}(\cdot)$ appears in Bernstein et al. (2018) and
   Balles & Hennig (2018); the content here is the optimized-step progress, its momentum extension, and Proposition 3."

9. **p. 5, after Prop. 2:** add "For $P=I$ the noise scale $\operatorname{tr}(H\Sigma)/(g^\top Hg)$ is $B_{\rm noise}$ of
   McCandlish et al. (2018), and $\mathfrak B_{\ell_2}$ is their $B_{\rm simple}$."

10. **p. 21, (ii):** "as the scale-invariance proposition predicts for a layer whose radial gradient component is small
    relative to its nuclear norm"
    → "consistent with Theorem 3, since no block of this network is scale invariant (there is no normalization layer)
    and the measured radial component $|\langle\hat w,G\rangle|\,\|\hat w\|_{\mathcal S_1}/\|G\|_{\mathcal S_1}$ is [value]; Proposition 6
    is not tested here."

11. **p. 21, (iv):** "This is the learned-basis dependence that the fixed-basis theory excludes, observed in the
    simplest setting." → "The reference used here is the population-basis update; by the definition of Section 2.1
    the noise-free history of the learned-basis rule yields the degenerate eigenbasis of $gg^\top$, so no
    self-consistent reference exists for this rule. The observation is therefore a limit of fixed-basis theory, not a
    property of SOAP in training."

12. **p. 22, Related work:** "The finite-history, joint-moment expansion of the v1 manuscript is retained here as the
    signal-regime law." → delete (or: "The signal-regime law of Section 5.2 is a finite-history joint-moment
    expansion; we are not aware of a prior closed form for $c_K$.").

13. **p. 20, Design:** "$\kappa=.0672$ for the EMA with $\beta=.9$ and $\kappa=.0630$ for Nesterov with $\beta=.95$"
    → "$\kappa_w=.0672$ ... and $\kappa^{\rm Nes}_{\beta,K}=.0630$ ..." (and the same in Results (i) and the Table 2
    caption), after renaming the saturation level (W6).

14. **p. 11, Remark 6:** "Neither implies the other, and we make no claim that the constants, or the norms in which the
    variance enters, agree." → keep, and add: "Qualitatively, [their bound predicts ... as $\beta$ grows / depends on
    the noise through ...], whereas here $\beta$ enters only through $\kappa_w$."

15. **AI use statement:** rewrite for submission (drop "Human authors must verify ... before submission").

---

## 5. Score and recommendation (ICLR criteria)

| Criterion | Score (1-4) | Reason |
|---|---|---|
| Soundness | 3 (good) | Proofs are short and were checked part-by-part; closed forms have scripts; limitations stated. Deductions for W2 (one checkpoint, one seed; Prop. 6 misapplied in (ii)), W3 (reference inconsistency), W11. |
| Presentation | 1-2 (poor to fair) | 22 pp. main text vs. 9; proofs inline; numerics duplicated across Secs 3-5 and 6.1; $\kappa$ and $R$ collisions inside the sections that define them; Figure 1 unreadable; 361-word abstract; "v1" leakage. |
| Contribution | 2 (fair) | The Muon/MuonH extension is a variance factor and bounded gains, as the paper itself says; Theorem 1 is classical; the genuinely new pieces (bound-vs-exact gap, Thm. 4/Cor. 3, Thm. 5, radial term) are real but their practical significance is undercut by W1 (no bridge to training-level CBS) and W2 (no evidence beyond one checkpoint). |

**Overall: 5 (marginally below the acceptance threshold). Recommendation: major revision; reject in the current
form at ICLR, with a clear path to 6.** Main reason: as submitted, the paper's headline quantity has no argued
relevance to the critical batch size practitioners measure, its one empirical section cannot support the generality
of the abstract, and it is more than twice the page limit. The theory is sound and parts of it (Thm. 4, Thm. 5,
Remark 3) are publishable; a 9-page version that reframes the contribution as "exact vs. bound-based local
saturation, with stateful corrections" and reconciles the momentum sign with the training-level literature,
plus E1 below, would reach a weak accept from me.

---

## 6. Three experiments / analyses that would most increase acceptance probability (ranked)

**E1. Multi-checkpoint, multi-seed probe with a normalized network (highest value, low cost).**
Re-run the existing probe at 4 checkpoints (steps 0, 5, 50, 300) x 3 seeds, on (a) the current MLP and (b) the same
MLP with RMSNorm after each hidden block so that Prop. 6 is actually tested. To keep later checkpoints inside the
grid, probe per block (the composite is Cor. 2) or reduce $N$. Report, per checkpoint: measured $B^{\mathrm{loc}}_{.9}$,
bound/measured and erf/measured ratios, momentum ratio vs. $1/\kappa_w$, and the fraction of signal-dominated
rotated coordinates (so the reader sees when Thm. 4's regime is reached). This converts every magnitude in the
abstract from an anecdote into a trend. Cost: the probe runs "in minutes" on CPU; 24 runs is a few CPU-hours to a
CPU-day; no new code beyond the RMSNorm variant.

**E2. A training-level comparison that reconciles W1 (highest scientific value, moderate cost).**
On the same MLP (and ideally one 2-4 layer transformer on a small corpus), measure steps-to-target vs. $B$ for SGD,
Signum, Muon with and without momentum, and SOAP (fixed and learned basis), Shallue-style (dyadic $B$, tuned step
size per $B$, 3 seeds). Alongside, record $B^{\mathrm{loc}}_{.9}$ (or just $\kappa_w\mathfrak B$) along each trajectory.
Two outcomes are both publishable: either the local quantity tracks the knee up to a constant (then the paper has a
predictor), or momentum moves $B^{\mathrm{train}}$ up while $B^{\mathrm{loc}}$ moves down (then the paper has a clean
statement of why the local theory must not be read as a training-level claim, with data). Cost: MLP sweep ~8 batch
sizes x ~6 step sizes x 3 seeds x 5 rules on one GPU, well under a GPU-day; the transformer version 2-5 GPU-days.

**E3. Learned-basis study with a self-consistent reference, plus one run in Thm. 4's regime (low cost).**
(a) Repeat the learned-basis SOAP probe with the reference defined by the paper's own Sec. 2.1 (noise-free history,
degenerate complement fixed by a stated convention) and with the pinned SOAP and KL-SOAP code rather than the
re-implementation; vary the basis history length and EMA rate. (b) Choose one checkpoint/block where >50% of the
rotated $\ell_1$ mass is signal dominated and check the sign of $B(1-R)$ against $c_K$ from Thm. 4 — the first test
of the paper's main new SOAP law on a non-synthetic instance. Cost: CPU-hours; the pinned sources are already
recorded (App. C).

---

## Minor / nits (not affecting the score)

- p. 1: "Those results are stateless" — "That analysis is stateless" (results are not stateless; methods are).
- p. 3, Sec. 2.1: "which is the quantity $D(B)$ analysed in the stateful sections" — no $D(B)$ exists there.
- p. 6, Cor. 1: "$2\operatorname{erf}^{-1}(0.9)^2\approx2.706$" — write $2[\operatorname{erf}^{-1}(0.9)]^2$.
- p. 8, Lemma 4: $\widetilde E_K$ vs. $\bar C_K$ vs. $C_K$ — three objects for one buffer; keep two.
- p. 9, Table 1 caption: "matching $f$ to $10^{-14}$" is unclear (matching what to what?).
- p. 12, Prop. 6 item 1: "the map $\eta\mapsto\eta_{\rm eff}$ is a bijection of $[0,\infty)$" needs $\ell>0$ a.s., which is stated — fine, but "deterministic given the batch-size distribution" is odd phrasing; "deterministic" suffices.
- p. 14, Remark 7 mentions "our earlier finite-step tests" — refer to Appendix A.4 explicitly.
- p. 15, (18): $\mathsf A,\mathsf B$ — see W6.
- p. 19, Sec. 6 lead: "Everything in this section runs on a single desktop CPU in minutes" — good; state wall-clock for the probe.
- p. 20: "SOAP is a minimal re-implementation of the fixed-basis recurrence" — give the eps, bias-correction and basis-EMA rate used.
- Bibliography: Jordan et al. 2024 is a blog post (fine) — add access date; several arXiv entries carry "v1/v2/v10" in the identifier inconsistently.
- Two overfull boxes in the log (41.8 pt, 19.5 pt) — check pp. with wide displays.
- `references_v2.bib` vs. `references_reframed.bib` key duplication noted in T-SOAP #11 is still open for the integrator.

## What I verified for this review (beyond reading)

- Table 2 arithmetic: bound/measured = 256, 296, 198, 244, 430, 198 for the six non-Euclidean rows; erf/measured = 4.2, 4.7, 3.7; momentum ratios 469/28 = 16.8, 2472/127 = 19.5 vs. 1/.0672 = 14.9, 1/.0630 = 15.9.
- $\kappa$ usage census across parts (bare $\kappa$ as filter factor in `experiments.tex` lines 62-63, 102; Table 2 caption).
- Figure 1 at print size (p. 21) and at source resolution.
- Main-text length (Secs 1-8 end on p. 22), abstract word count (361), "v1" occurrences (Sec. 7 and App. A/C).
- The responses to T-FOUND/T-MUON/T-SOAP were applied (e.g. Cor. 3 restated as $\kappa\to1$; Cor. 2 under the joint quadratic model; Prop. 10 scope), so nothing above re-raises those items.
