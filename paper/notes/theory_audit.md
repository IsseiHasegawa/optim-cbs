# Independent theory review — 15 September 2026

This is a research and implementation note, not manuscript prose. The results below were derived or checked during the independent theory review. “Proposition” means a statement with a proof under its stated assumptions; it does not establish priority over the literature. Existing drafts were not edited by this reviewer.

## Independent decision votes

| Decision | Vote and rationale |
| --- | --- |
| D1: central question | **Approve conditional CBS ordering and ordering reversals.** Ask which signal–noise–curvature configurations make a particular update saturate earlier or later. Reject “one universal displacement law” as the main contribution: maximizing a scalar quadratic is useful bookkeeping, not a sufficient research contribution. |
| D2: optimizer scope | **Approve Muon, SOAP, and KL-SOAP as practical subjects**, with signSGD and exact spectral descent as theory anchors and AdamW as a practical reference. Hyperball should be a paired control, initially on Muon and one SOAP method; it should not generate an exhaustive optimizer-by-wrapper benchmark. Verify whether “MION” means Muon before introducing another method. |
| D3: theoretical core | **Approve the loss-sensitive polar coefficient and a same-GNS ordering-reversal proposition**, supported by the exact fixed-preconditioner control and explicit state assumptions. The identity for arbitrary updates, total covariance, and the EMA calculation are supporting lemmas. A theorem for frozen preconditioners is not a theorem for SOAP. |
| D4: experimental criterion | **Approve full improvement curves and uncertainty on CBS, then actual steps/tokens to a common validation target.** Always accompany relative CBS with absolute improvement and deterministic performance. Hold momentum conventions constant in geometry ablations. No accuracy comparison on different retained subsets; no “10c” claim without an in-regime check. |
| D5: paper organization | **Approve a new concise draft and retention of the previous drafts as research history.** Main text: question; precise local/training estimands; two mathematical predictions; mechanism experiments; practical training evidence; limitations. Implementation stages, agent votes, failure investigations, version counters, and metric bookkeeping belong in notes. |

The recommendation is conditional: this can become a TMLR paper if the local predictions explain practical behavior in real training. The present synthetic and 0.44M-parameter evidence alone does not establish that result.

### Second vote after receiving the other reviews

All five decisions are approved with the following concrete scope: D1 conditional increase/decrease and ordering reversals; D2 main training methods AdamW, Signum, Muon, SOAP, KL-SOAP, and MuonH, with KL-SOAP-H confined to paired mechanism experiments; D3 Proposition A and Proposition B, the fixed-preconditioner result as an established control, explicit unresolved `P(B)` adaptation for SOAP, and a pathwise Hyperball null control; D4 an upper budget of 1500 GPU hours, calibrated after measuring actual hardware throughput, with training CBS evaluated independently; D5 preserve the old draft and put only proved/currently measured results into the new manuscript. Claims of originality and practical training prediction remain conditional on literature audit and new evidence respectively.

## 1. A loss-sensitive spectral coefficient

### Proposition A: exact leading coefficient for ideal spectral descent

Let a single matrix parameter have a quadratic loss model with gradient `G` and Hessian `h I` in vectorized coordinates, where `h > 0`. Let `G` be an invertible `d × d` matrix with SVD

\[
G=U\operatorname{diag}(s_1,\ldots,s_d)V^\top,\qquad s_i>0.
\]

Let `Z_1, Z_2, …` be iid centered sub-Gaussian matrix noise, and

\[
\widehat G_B=G+B^{-1}\sum_{b=1}^B Z_b,
\qquad P_B=\operatorname{polar}(\widehat G_B).
\]

Assume `widehat G_B` is invertible almost surely for each positive integer `B`; alternatively a bounded measurable orthogonal completion at singular matrices can be fixed. The learning rate is one deterministic nonnegative scalar per batch condition. Put

\[
D(B)=\max_{\eta\geq 0}
 \left\{\eta\,\mathbb E\langle G,P_B\rangle
       -\tfrac12 h\eta^2\mathbb E\|P_B\|_F^2\right\},
\quad R(B)=D(B)/D(\infty).
\]

For sufficiently large `B`, the expected alignment is positive and

\[
R(B)=1-\frac{c_{\rm spec}}{B}+o(B^{-1}),
\]

where, for one per-sample noise matrix `Z` and `K=U^\top ZV`,

\[
\boxed{
c_{\rm spec}
=\frac{\mathbb E\langle Z,D\operatorname{polar}_G[Z]\rangle}
       {\|G\|_*}
=\frac{1}{\sum_i s_i}
  \sum_{i<j}\frac{\mathbb E(K_{ij}-K_{ji})^2}{s_i+s_j}.
}
\]

This is a coefficient of **relative expected loss improvement**, not merely update variance. It includes the second-order shift in the mean polar update.

### Proof

Write `f(X)=||X||_*` on the open set of invertible matrices. This function is smooth there, including at repeated positive singular values, because `f(X)=tr((X^T X)^(1/2))` and the matrix square root is analytic on positive definite matrices. Its gradient is `P(X)=polar(X)`.

The degree-one homogeneity of `f` gives

\[
D^2 f(G)[G,E]=0.
\]

Differentiating in direction `E`, and using symmetry of the higher derivatives, gives

\[
D^3 f(G)[G,E,E]=-D^2 f(G)[E,E]
                       =-\langle E,DP_G[E]\rangle.
\]

The second-order delta method yields

\[
\mathbb E P_B=P(G)+b/B+o(B^{-1}),
\qquad b=\tfrac12\mathbb E D^2P_G[Z,Z].
\]

This expansion can be localized to an operator-norm ball strictly inside the invertible set. The complement has exponentially small probability under the sub-Gaussian assumption; the polar factor is globally bounded in Frobenius norm, so the complement contributes `o(1/B)`. Consequently,

\[
\langle G,b\rangle
=\tfrac12\mathbb E D^3f(G)[G,Z,Z]
=-\tfrac12\mathbb E\langle Z,DP_G[Z]\rangle.
\]

The polar factor satisfies `||P_B||_F^2=d` almost surely. Thus

\[
D(B)=\frac{(\mathbb E\langle G,P_B\rangle)^2}{2hd},
\quad D(\infty)=\frac{\|G\|_*^2}{2hd},
\quad R(B)=\left(\frac{\mathbb E\langle G,P_B\rangle}{\|G\|_*}\right)^2.
\]

Substituting the mean expansion proves the first formula. The classical polar derivative is

\[
DP_G[Z]=U\Omega V^\top,
\qquad \Omega_{ij}=(K_{ij}-K_{ji})/(s_i+s_j).
\]

Pairing `(i,j)` with `(j,i)` in `⟨K,Ω⟩` gives the second formula. All terms are nonnegative. This completes the proof.

### Why variance alone gives a different prediction

The variance-only coefficient for the same problem is

\[
c_{\rm var}
=\frac{\mathbb E\|DP_G[Z]\|_F^2}{d}
=\frac{2}{d}\sum_{i<j}
  \frac{\mathbb E(K_{ij}-K_{ji})^2}{(s_i+s_j)^2}.
\]

The mean correction changes the spectral denominator from a squared pair sum to a single pair sum, and adds normalization by the nuclear signal. If all singular values equal `s`, the coefficients coincide. If the noise acts only on a pair `i,j`,

\[
\frac{c_{\rm var}}{c_{\rm spec}}
=\frac{2\sum_k s_k}{d(s_i+s_j)}.
\]

Therefore variance-only prediction is too large for sufficiently weak pairs and too small for sufficiently strong pairs. At least three singular values are needed to demonstrate a difference using only one skew pair: for `d=2`, the only pair sum equals the whole nuclear norm, so the coefficients necessarily coincide. A suitable synthetic example is `s=(4,1,0.5)` and noise on the `(2,3)` skew pair.

For `s=(4,1,0.5)`, with noise normalized so that `E||Z||_F^2=1104`, a single skew pair has `E(K_ij-K_ji)^2=2208`. On the weak `(1,0.5)` pair, `c_spec=267.63636…` and `c_var=654.22222…`. On the strong `(4,1)` pair, `c_spec=80.290909…` and `c_var=58.88`. Thus the variance-only approximation can err in **either** direction; “mean bias always cancels variance pessimism” would be an incorrect general conclusion. Equivalently, on one pair,

\[
c_{\rm spec}/c_{\rm var}=d(s_i+s_j)/(2\sum_k s_k).
\]

If two weak singular values are of order `epsilon` while another stays order one, `c_var` can scale as `epsilon^{-2}` and `c_spec` as `epsilon^{-1}`. **This statement is about the coefficient at a fixed nonsingular signal.** It is not a uniform finite-batch claim as `epsilon → 0`: the batch size needed for the Taylor expansion also diverges. The singularity-crossing regime must be evaluated directly.

### Predictions and falsification

1. At a fixed nonsingular `G`, `B(1-R(B))` should converge to `c_spec`.
2. Matched Frobenius noise placed in symmetric singular-frame directions gives zero coefficient; skew directions produce a positive coefficient.
3. Concentrating skew noise in weak versus strong pairs changes the discrepancy between `c_spec` and `c_var` with the sign specified above.
4. Flat spectra eliminate this discrepancy; this is an exact control.
5. Practical Muon, with Nesterov, finite Newton–Schulz iterations, shape scaling, and finite precision, must be tested separately. It is not literally the map in Proposition A.

For anisotropic loss curvature, retain the general coefficient

\[
c=\frac{\operatorname{tr}(HV)+2u_0^\top H b}{u_0^\top H u_0}
  -\frac{2g^\top b}{g^\top u_0},
\]

where `V=JΣJ^T`; the boxed spectral simplification is not valid for arbitrary `H`.

## 2. Opposite sign-versus-spectral CBS rankings with all three scalar GNS values matched

### Proposition B: a bounded continuous-noise counterexample

Use a quadratic local loss with matrix Hessian `I`. Let

\[
Q_\theta=\begin{pmatrix}\cos\theta&-\sin\theta\\
                               \sin\theta&\cos\theta\end{pmatrix},
\quad S=\begin{pmatrix}0&1\\1&0\end{pmatrix},
\quad J=\begin{pmatrix}0&-1\\1&0\end{pmatrix},
\quad \xi\sim\operatorname{Unif}[-a,a],\quad a=0.8.
\]

Each sample gradient is `G+Z`, batch gradients are genuine iid sample means, and the sign and polar methods each optimize their own scalar learning rate. All entries of the mean gradients below are nonzero.

**Case A: spectral saturates first.** Set `theta=0.1`, `G=Q_theta`, `Z=xi Q_theta S`. Since

\[
G+\overline Z_B=Q_\theta(I+\overline\xi_B S),
\]

and `|bar xi_B| ≤ a < 1`, the second factor is positive definite. The polar update is exactly `Q_theta` for every sample and every batch size. Thus `R_spec(B)=1` for all `B≥1`.

Let `c=cos(theta)`, `s=sin(theta)`. The two diagonal signs are fixed. Both off-diagonal signs agree with the noiseless signs precisely when `|bar xi_B| < tan(theta)`. Outside that interval their contributions to alignment cancel. Consequently

\[
R_{\rm sign}(B)
=\left[\frac{c+s\Pr(|\overline\xi_B|<\tan\theta)}{c+s}\right]^2.
\]

At `B=1`, `Pr(|xi|<tan(theta))=tan(theta)/a`, giving `R_sign(1) ≈ 0.847`, below `0.9`. It approaches one as the batch grows. Hence the first-threshold sign CBS exceeds one, whereas the spectral CBS is one.

**Case B: sign saturates first.** Set `theta=pi/4`, `G=Q_theta`, `Z=xi Q_theta J`. Because `|bar xi_B|<1`, the signs of all four entries are fixed for every batch size. Thus `R_sign(B)=1` for every `B≥1`.

The polar factor is

\[
P_B=Q_{\pi/4}\frac{I+\overline\xi_BJ}{\sqrt{1+\overline\xi_B^2}},
\quad
R_{\rm spec}(B)=
 \left[\mathbb E(1+\overline\xi_B^2)^{-1/2}\right]^2.
\]

At `B=1`,

\[
R_{\rm spec}(1)=\left[\frac{\operatorname{asinh}(a)}a\right]^2
\approx0.839<0.9.
\]

Thus the sign CBS is one and the spectral CBS exceeds one, reversing Case A.

### Exact finite-batch oracle for the chosen parameters

The example need not rely on Monte Carlo. Let `F_n` be the Irwin–Hall CDF,

\[
F_n(x)=\frac1{n!}\sum_{k=0}^{\lfloor x\rfloor}
 (-1)^k {n\choose k}(x-k)^n,\qquad 0\le x\le n.
\]

For Case A, symmetry gives

\[
p_n=\Pr(|\overline\xi_n|<\tan\theta)
=1-2F_n\!\left[\tfrac n2(1-\tan\theta/a)\right].
\]

Direct evaluation of this finite expression gives `R_sign(1)=0.8468614442`, `R_sign(7)=0.8982233744`, and `R_sign(8)=0.9029504743`; all integers 1 through 7 are below 0.9. Thus the first-crossing integer `B90` is exactly 8 for sign and 1 for spectral. For Case B, the two-sample mean has density `(a-|x|)/a^2` on `[-a,a]`, so

\[
R_{\rm spec}(2)
=\left[\frac{2}{a^2}
  \{a\operatorname{asinh}(a)-\sqrt{1+a^2}+1\}\right]^2
=0.9114864437\ldots,
\]

while `R_spec(1)=0.8387543335`. Hence its first-crossing integer `B90` is exactly 2, versus 1 for sign. These formulas provide deterministic oracles for checking the simulation. They establish the first-crossing thresholds used here; a different persistent-threshold definition requires its own check.

**Matched scalars.** In both cases `||G||_F^2=2`, `||G||_*=2`, and

\[
\mathbb E ZZ^\top=\mathbb E Z^\top Z=(a^2/3)I_2.
\]

The raw Euclidean GNS and Naganuma nuclear GNS both equal `a^2/3`. The entrywise standard deviations have the absolute entries of `Q_theta S` or `Q_theta J`; their sum is `(a/sqrt(3))` times the entrywise `l1` norm of `Q_theta`, because these matrices only permute/sign-change its columns. Hence the Naganuma `l1` GNS also equals `a^2/3` in each case.

Therefore

\[
N_{\rm raw}=N_{\ell_1}=N_{\rm nuc}=a^2/3
\]

in both examples, while the actual sign-versus-spectral ordering reverses. The gradient orientation changes between the two examples, which is permitted and is part of the geometry. This is not a same-`G`, same-full-covariance impossibility claim.

For the chosen quadratic normalization, `D_spec(infinity)=1` in both examples. `D_sign(infinity)=(cos(theta)+sin(theta))^2/2`, which is approximately `0.5993` in Case A and exactly one in Case B. Report these alongside the relative curves: an earlier saturation threshold alone does not certify faster optimization.

This does not contradict the distribution-free lower bounds in Naganuma et al. It shows that the scalar bounds alone are insufficient to rank **actual** local CBS. Their numerical certified threshold must not be compared to a measured threshold as if both estimated the same population quantity.

Avoid replacing the uniform noise by a Rademacher variable merely for convenience. A lattice distribution can produce a sawtooth sign-saturation curve as parity changes with `B`; the first threshold crossing then gives a misleading notion of lasting saturation. Report full curves, and consider the persistent criterion `inf{B: R(b)≥0.9 for all b≥B}` when monotonicity is not established.

## 3. Fixed-preconditioner ordering: a useful exact control, not a novelty claim

For the update `u=P(g+epsilon_B)` with fixed `P`, positive quadratic curvature `H`, and `Cov(epsilon_B)=Σ/B`,

\[
N_P=\frac{\operatorname{tr}(HP\Sigma P^\top)}{g^\top P^\top HPg},
\quad R_P(B)=\frac{1}{1+N_P/B}.
\]

Assume `g^T Pg>0`; then the exact continuous-batch 90% threshold is `9N_P`. For integer batches use `max(1,ceil(9N_P))`. Absolute noiseless progress is

\[
D_P(\infty)=\frac{(g^\top Pg)^2}{2g^\top P^\top HPg}.
\]

The two quantities must be reported together: increasing `N_P` is not intrinsically an optimization improvement.

If `P`, `H`, and `Σ` are diagonal in the same coordinates, with entries `p_i`, `h_i>0`, and `sigma_i^2`, and all `g_i` are nonzero, define

\[
n_i=\sigma_i^2/g_i^2,\qquad
w_i=\frac{h_i g_i^2}{\sum_j h_jg_j^2}.
\]

Then the exact ordering identity is

\[
\boxed{N_P-N_I
=\frac{\operatorname{Cov}_w(p_i^2,n_i)}{\mathbb E_w p_i^2}.}
\]

It follows by writing `N_P=E_w[p_i^2 n_i]/E_w[p_i^2]` and `N_I=E_w[n_i]`. Amplifying directions with high noise relative to their signal increases local CBS; amplifying low-noise directions decreases it. Neither whitening nor better curvature conditioning fixes the sign of this covariance universally.

Minimal example: `H=I`, `g=(1,1)`, `P=diag(3,1)`. For `Σ=diag(9,1)`, `N_P=8.2>N_I=5`; swapping the two variances gives `N_P=1.8<N_I=5`. The raw GNS stays equal to five. This is a controlled signal/noise-alignment reversal.

### The SOAP gap that must remain explicit

For real SOAP/KL-SOAP the state and effective preconditioner change with batch size and with the history. Already for a population second-moment idealization,

\[
\mathbb E[\widehat g_B\widehat g_B^\top]
=gg^\top+\Sigma/B.
\]

Thus a preconditioner constructed from this moment is generally `P_B`, not a fixed `P`. The scalar `N_P` controls a frozen-preconditioner intervention; it does not by itself predict a separately trained SOAP method at another batch size. A practical experiment needs distinct frozen-state, replayed-state, and true-trajectory results, with the state ensemble specified. Any further theorem should quantify a stability or two-timescale approximation rather than silently substitute `P_B` into a constant-`P` law.

## 4. Hyperball: exact null controls and meaningful failure cases

1. For a **single exact polar block**, `||polar(Ghat)||_F=sqrt(d)` almost surely. Update normalization is therefore only a deterministic scalar rescaling and leaves an optimally tuned local improvement curve unchanged. With multiple blocks the factor may be layer dependent, so a single global learning-rate rescaling need not suffice.
2. For a scale-invariant true loss, retracting a fixed candidate `Y` to `RY/||Y||` leaves its loss unchanged sample by sample. This is exact, and it is independent of the loss being quadratic. It does not say every neural-network parameter block is scale invariant.
3. Combining 1 and 2 gives a useful paired null case: at a fixed state, exact spectral descent and its Hyperball wrapper have the same optimized one-step true-loss curve after the corresponding deterministic step reparameterization. This alone says nothing about their later states or complete training trajectories.
4. A simple adverse case is `L(w)=||w||^2/2` at a point on the radius-`R` sphere. Ordinary descent can reduce the loss to zero, while any Hyperball iterate on that sphere has the same loss `R^2/2`. Its noiseless progress is zero, so a relative local CBS is **undefined**, not a favorable small number.
5. As a projection-only diagnostic, at `w=e_1`, `g=(s_r,s_t)`, diagonal noise variances `(v_r,v_t)`, and `H=I`, removing the radial component changes the linear-update scale from `(v_r+v_t)/(s_r^2+s_t^2)` to `v_t/s_t^2`. It increases or decreases according to the relative radial/tangent noise-to-signal ratios. This is a theorem about the projected linear control, **not a theorem about the full finite-step Hyperball wrapper**.

These controls suffice initially. A universal Hyperball benefit claim would be neither correct nor necessary for the intended paper.

## 5. Material mathematical and interpretive issues in the existing draft

- `archive/displacement_law/submission.tex`, the Hyperball instantiation paragraph around line 198, says that scale invariance makes the quadratic master identity apply verbatim. The retraction identity is correct, but it does not turn a nonquadratic true loss into a quadratic one. For a differentiable scale-invariant loss, `w^T g=0` and `Hw=-g`. If the true Hessian were positive semidefinite at a nonstationary point, `w^T Hw=0` would imply `Hw=0`, contradicting `g≠0`. Use tangent curvature, a stated surrogate, or actual loss evaluations.
- `archive/displacement_law/sections/theory_general.tex` says that marginalizing the master identity agrees with applying it state by state and averaging. This is only true for the **unoptimized objective/coefficient calculation**. In general `max_eta E_S D_S(eta)` differs from `E_S max_eta D_S(eta)`. For scalar `g=H=1`, random `P` equally likely 1 or 2, and no current noise, the two improvements are `0.45` and `0.5` respectively. The draft's separate deterministic-learning-rate caveat is correct, but this “consistency” sentence should be rewritten.
- Fixed history noise need not vanish as the **current** batch grows. Batch-coupled histories do vanish. The submission draft distinguishes these regimes; the older general section still says the history channel does not vanish “at all,” which is not universally correct.
- The 80% versus 39% between-history shares should not be sold as a novel distinction between matrix geometries. The draft's own ablations attribute the difference primarily to momentum and Nesterov convention. At stationarity, plain EMA history share is exactly `beta^2`. For `n_t=(1-beta) ghat_t+beta m_t`, `m_t=beta m_{t-1}+(1-beta)ghat_t`, the current-noise weight is `1-beta^2`, and the history variance is `beta^4(1-beta)/(1+beta)` times the raw covariance. At `beta=0.9`, the resulting history fraction is approximately `0.419`, while plain EMA gives `0.81`, already close to the reported contrast. Nonlinear map effects are additional, not established by these shares alone.
- “Whitening noise makes update GNS smaller” is not universal: whitening modifies both numerator and signal denominator. Proposition C above is the appropriate conditional statement.
- `rho^2/chi`, the covariance decomposition, the nested-sample bias correction, and the classical polar derivative are correct useful tools, but naming many such facts “theorems” does not create a compelling central result.
- Using different retained cells for competing estimators is not a primary fair comparison. Put common-cell accuracy and coverage together, and report errors on the complement; abstention is a separate tradeoff.
- The asymptotic equation `R(B)=1-c/B+o(1/B)` does not justify a uniform 90% threshold estimate `B90≈10c`. It certainly does not justify using it outside the smooth regime. The new coefficient experiment should first test the asymptotic slope, then assess finite-threshold predictions separately.

## 6. Verified primary-source boundaries

- [Naganuma et al., Adaptive Batch Sizes Using Non-Euclidean Gradient Noise Scales for Stochastic Sign and Spectral Descent, v2](https://arxiv.org/html/2602.03001v2): dual-norm GNS and optimized lower bounds for sign and spectral updates. The local rank reversal above refines what their scalar bounds can predict; it does not refute those guarantees. The paper also discusses practical momentum methods empirically, so describing it as wholly irrelevant to stateful methods would be unfair.
- [Beneventano, Abdelmoneum, and Poggio, The Spectral Dynamics and Noise Geometry of Muon](https://arxiv.org/html/2606.08388v1): Section 5.5 uses a polar-Jacobian variance crossover. Its squared spectral denominators are the important close baseline for Proposition A. A variance crossover and an optimized loss-saturation coefficient are different estimands. Do not claim that the existing result is mathematically wrong merely because the estimands differ.
- [Sato, Naganuma, and Iiduka, Convergence Bound and Critical Batch Size of Muon Optimizer](https://arxiv.org/abs/2507.01598): derives a Muon CBS from a convergence/computational-cost bound. It must be cited before claiming no CBS analysis exists for Muon; it answers a different question from the one-step coefficient.
- [Lin et al., Understanding and Improving Shampoo and SOAP via Kullback–Leibler Minimization, v10](https://arxiv.org/html/2509.03378v10): the short-sided idealized KL-Shampoo equivalence to scaled Muon is a special case with momentum disabled and the specified one-sided construction. It is not a general equivalence of KL-SOAP and Muon.
- [Wen et al., Hyperball Optimization](https://arxiv.org/abs/2606.16899) and [Yuan et al., HyperTransfer](https://arxiv.org/abs/2609.07017): parameter/update norm control and effective-learning-rate/state equivalences are already active subjects. The wrapper controls above should not be offered as independent discoveries.
- [Gawlik and Leok, Computing the Fréchet Derivative of the Polar Decomposition](https://arxiv.org/abs/1608.04491): classical derivative source. The loss-sensitive contraction of that derivative, its mean-bias derivation, and its finite-batch usefulness are the questions to distinguish in a novelty review.

Priority of Proposition A's compact coefficient and Proposition B's jointly matched scalar construction remains to be audited against the broader literature before a submission makes a novelty claim.
