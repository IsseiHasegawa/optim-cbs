# SOAP / KL-SOAP theory: optimizer state is part of the batch-size intervention

15 September 2026. Independent theory work in response to the revised request. This note supersedes the earlier recommendation to make the sign/spectral counterexample the paper's main result. It records proved controlled statements and their limits; it is not a claim of priority over the literature.

## Independent votes

- **D1 — Main question:** approve SOAP/KL-SOAP/Hyperball CBS as the center. Sign and spectral methods are explanatory baselines. A fixed-preconditioner formula alone does not answer the request.
- **D2 — Theory targets:** use the actual current-gradient second-moment update, a justified long-second-moment-memory limit, and a full-history noise-normalization example. Distinguish SOAP and KL-SOAP through their basis estimation, not through an invented difference in their augmented diagonal update.
- **D3 — Experiments:** run the authors' actual update code and finite-memory controls. Separate incoming-state freezing, denominator freezing, batch-coupled histories, and full training. Test both larger and smaller relative CBS, and always retain absolute progress.
- **D4 — Horizon:** at least two training horizons in the GPU study; tune/check momentum and second-moment memory, and express memory in both updates and tokens. A 1500 GPU-hour study cannot reproduce an exhaustive overtraining-axis study. Prefer a focused horizon comparison over adding more model sizes.
- **D5 — Manuscript:** center the proved SOAP/KL state mechanisms and measured real-update behavior. Move the earlier sign/spectral construction to a control/appendix. Keep implementation stages and this decision record out of the manuscript.

## 1. The actual updates and the SOAP/KL-SOAP distinction

For a matrix block and incoming orthogonal factors `Q_L,Q_R`, let `Q` denote the corresponding orthogonal map on vectorized parameters and `x=Q^T ghat`. With usual Adam decay notation, the rotated update is

\[
m^+=\beta_1m+(1-\beta_1)x,
\quad v^+=\beta_2v+(1-\beta_2)x^{\odot2},
\quad u=Q\{m^+/(\sqrt{v^+}+\varepsilon)\}.
\]

The momentum can equivalently be maintained in ambient coordinates and rotated for the step. This equivalence requires correct transport when `Q` changes. Bias correction, damping placement, update normalization, and weight decay must be aligned with the implementation being tested.

[SOAP Algorithm 3](https://arxiv.org/html/2409.11321v2) updates `v` using the **current** rotated gradient, then applies the update, then refreshes its matrix-factor statistics and potentially its basis. Freezing the incoming state therefore does not make the current update a fixed linear preconditioner.

[Lin et al., §5 and Figure 3](https://arxiv.org/html/2509.03378v10) use the same augmented diagonal moment update in SOAP and KL-SOAP. SOAP gets its basis from marginal matrix moments. KL-SOAP obtains its basis from the coupled KL-Shampoo factor estimator. In usual row/column notation the idealized KL stationarity equations are

\[
A=\frac1n\E[\widehat G B^{-1}\widehat G^T],
\qquad B=\frac1m\E[\widehat G^T A^{-1}\widehat G].
\]

Here the symbol `B` in the second factor is a matrix, not batch size; use a different symbol in manuscript notation. Lin et al. use an EMA *insertion weight* where this note uses the usual Adam *decay*: their beta parameter is the complement of Adam's beta.

**Shared-state null result.** If SOAP and KL-SOAP have identical incoming `Q,m,v`, the same current gradient, and matching scalar conventions, they produce identical updates at a step before basis refresh. Any measured difference then comes from basis/factor-state construction or implementation differences, not the name of the optimizer.

**Separable-second-moment null result.** Suppose the population matrix second moment is exactly represented by a positive definite Kronecker product `C_R⊗C_L`. Its row and column marginals are scalar multiples of `C_L,C_R`, whereas the KL projection is the same product. Thus the population SOAP and KL eigenbases can be chosen identically; with common augmented diagonal state their updates agree. This uses a statement about the full second moment, not merely a separable centered covariance with an arbitrary added mean. Nonseparability, the mean contribution, finite estimation, or stale statistics are necessary to reveal a distinction outside this null case.

## 2. Proposition: current-second-moment adaptation changes the local noise coefficient

Work at fixed incoming basis and noiseless incoming moments `m_i=μ_i`, `v_i=μ_i^2`, with every active `μ_i≠0`. Take `epsilon=0`, `0<beta2<1`, and usual `0≤beta1<1`. Noiseless incoming moments are a deliberate intervention, not a claim about a random stationary training state. Let the current rotated batch gradient be `x=μ+epsilon_B`, with centered iid sample noise, coordinate variances `sigma_i^2/B`, and sufficient sub-Gaussian moments.

The exact coordinate update is

\[
F_i(x_i)=
\frac{\beta_1\mu_i+(1-\beta_1)x_i}
     {\sqrt{\beta_2\mu_i^2+(1-\beta_2)x_i^2}}.
\]

Direct differentiation gives

\[
F_i(\mu_i)=\operatorname{sign}(\mu_i),\quad
F_i'(\mu_i)=\frac{\beta_2-\beta_1}{|\mu_i|},
\]
\[
F_i''(\mu_i)
=(1-\beta_2)(2\beta_1-3\beta_2)
 \frac{\operatorname{sign}(\mu_i)}{\mu_i^2}.
\]

In contrast, freezing the denominator at its incoming value gives derivative `(1-beta1)/|μ_i|`. The two experiments are different even though both freeze the incoming state.

Assume the quadratic curvature in the rotated coordinates is diagonal `diag(h_i)`, with `h_i>0`. Put

\[
r_i=\sigma_i^2/\mu_i^2,\quad
w_i^s=|\mu_i|/\sum_j|\mu_j|,\quad
w_i^H=h_i/\sum_jh_j,
\quad T=(1-\beta_2)(2\beta_1-3\beta_2).
\]

For one scalar learning rate optimized over the expected quadratic improvement,

\[
R(B)=1-\frac{c_{\rm current}}B+o(B^{-1}),
\]
\[
\boxed{
c_{\rm current}
=(\beta_2-\beta_1)^2\E_{w^H}r
 +T\{\E_{w^H}r-\E_{w^s}r\}.
}
\]

The first term is current-update variance. The second is the finite-batch mean shift and depends on how coordinate noise-to-signal ratios align with curvature versus signal.

### Proof

For `F(x)=(c+alpha x)/(d+gamma x^2)^(1/2)`,

\[
F'(x)=(\alpha d-\gamma cx)/(d+\gamma x^2)^{3/2},
\]
\[
F''(x)=\gamma(2\gamma cx^2-cd-3\alpha dx)
            /(d+\gamma x^2)^{5/2}.
\]

Substitute `c=beta1 μ`, `alpha=1-beta1`, `d=beta2 μ^2`, `gamma=1-beta2` to obtain the displayed derivatives. The denominator is bounded away from zero for fixed nonzero `μ`; the coordinate map is bounded, so the second-order delta method is justified under the stated noise condition. Its mean coefficient is

\[
b_i=\tfrac12T\operatorname{sign}(\mu_i)r_i,
\quad V_{ii}=(\beta_2-\beta_1)^2r_i.
\]

With `u0=sign(μ)`, `a=Σ|μ_i|`, and `q=Σh_i`, insert these in

\[
c=\frac{\tr(HV)+2u_0^THb}{q}-\frac{2\mu^Tb}{a}.
\]

Only coordinate variances appear because the curvature and coordinate map are diagonal; independence between coordinates is not needed. This proves the result.

### Consequences worth testing

- At `beta1=beta2`, the leading current-update variance is zero. A frozen-denominator model predicts nonzero variance and misses this cancellation.
- If all `|μ_i|` and `h_i` are equal, the mean-bias term cancels, and `c_current=(beta2-beta1)^2 mean(r_i)`.
- `c_current` can be negative: finite-batch adaptation can improve the otherwise poor noiseless normalized direction. This is not a negative variance.
- Example: active `μ=(1,0.1)`, `sigma^2=(0.01,1)`, `beta1=.9`, `beta2=.98`. Then `E_signal r=9.1`. With `h=(1,10)`, `E_H r≈90.91`, giving a negative coefficient (about `-1.283`). With `h=(100,1)`, `E_H r=1`, giving `c_current=0.19108`, much larger than its variance-only term `0.0064`.
- These can be embedded as the active diagonal entries of a `2×2` matrix problem with diagonal sample gradients. The basis is then invariant under both SOAP and KL factor updates. Inactive identically zero entries should use the implementation's damping/zero convention; do not evaluate `0/0`.

This result is conditional on incoming moments and excludes basis movement during the current parameter update. It is not the full-history CBS of a trained model. It nevertheless analyzes SOAP's actual nonlinear moment update, rather than renaming an arbitrary fixed preconditioner.

An independent one-dimensional Gaussian quadrature check for the two-coordinate example gives the following scaled deficits. Each coordinate mean and squared update was integrated directly, without using the coefficient formula to generate the ratios.

| Curvature | Predicted `c_current` | `B(1-R)` at B=1000 | at B=10000 | at B=100000 |
| --- | ---: | ---: | ---: | ---: |
| `(1,10)` | -1.283444 | -1.274720 | -1.282563 | -1.283356 |
| `(100,1)` | 0.191080 | 0.190232 | 0.190995 | 0.191071 |

## 3. Population-second-moment closure and its controlled connection to the real recurrence

### 3.0 The stronger finite-memory result: both histories fluctuate

The population closure below is not the strongest analyzable case. At fixed basis and fixed mean, the actual stationary finite-memory Adam/SOAP moments admit a joint small-noise expansion. This is the preferred moment-state theorem for the proposed research.

Let `x_t=mu+epsilon_t,B`, with iid centered batch noise and coordinate variances `sigma_i^2/B`. Use the actual stationary recurrences

\[
m_t=(1-\beta_1)\sum_{k\ge0}\beta_1^k x_{t-k},
\quad v_t=(1-\beta_2)\sum_{k\ge0}\beta_2^k x_{t-k}^{\odot2},
\quad u_t=m_t/\sqrt{v_t}.
\]

Assume all active `mu_i` are nonzero, zero epsilon, and `beta1^2<beta2<1`. Let

\[
\kappa_j=\frac{1-\beta_j}{1+\beta_j},\quad
\kappa_{12}=\frac{(1-\beta_1)(1-\beta_2)}{1-\beta_1\beta_2},
\]
\[
C=\kappa_1+\kappa_2-2\kappa_{12},
\qquad T_{\rm joint}=-1+3\kappa_2-2\kappa_{12}.
\]

Under diagonal curvature in this basis, the asymptotic optimized-loss coefficient is

\[
\boxed{
c_{\rm joint}=C\E_{w^H}r
 +T_{\rm joint}\{\E_{w^H}r-\E_{w^s}r\}.
}
\]

This includes correlated fluctuations in both the first and second moments. It is not obtained by inserting the variance of `m_t` into a frozen-denominator formula.

**Derivation.** For one coordinate, write

\[
M_j=(1-\beta_j)\sum_{k\ge0}\beta_j^k\epsilon_{t-k,B},
\quad W_2=(1-\beta_2)\sum_{k\ge0}\beta_2^k\epsilon_{t-k,B}^2.
\]

Then `m=mu+M1` and `v=mu^2+2mu M2+W2`. Expanding the actual ratio gives

\[
\frac{m}{\sqrt v}
=\operatorname{sign}(\mu)
 \left[1+\frac{M_1-M_2}{\mu}
 -\frac{W_2}{2\mu^2}
 +\frac{3M_2^2}{2\mu^2}
 -\frac{M_1M_2}{\mu^2}\right]+o_{L^1}(B^{-1}).
\]

The geometric sums give

\[
\E W_2=\sigma^2/B,\quad
\E M_j^2=\kappa_j\sigma^2/B,\quad
\E M_1M_2=\kappa_{12}\sigma^2/B.
\]

Consequently the coordinate mean shift is

\[
b_i=\tfrac12T_{\rm joint}\operatorname{sign}(\mu_i)r_i,
\quad V_{ii}=C r_i.
\]

The cross-coordinate covariance is `V_ij=C Sigma_ij/(|mu_i||mu_j|)` when beta values are shared. Substitution in the optimized quadratic-improvement expansion proves the boxed formula. In particular, if all coordinate amplitude noise is shared and `mu_i` have the same magnitude, or more generally if the update is a scalar multiple of one fixed direction, the mean-shift contribution cancels and the coefficient is the relative amplitude variance times `C`.

For a fully explicit remainder argument, iid Gaussian per-sample noise suffices: the linear `M_j` are Gaussian at scale `B^(-1/2)`, and `W2` is a nonnegative weighted quadratic Gaussian series with exponentially decaying weights, of scale `B^(-1)`. Their exit probability from a fixed neighborhood of `(m,v)=(mu,mu^2)` is exponentially small in B. Weighted Cauchy–Schwarz provides the global bound

\[
m^2/v\leq
\frac{(1-\beta_1)^2}{(1-\beta_2)(1-\beta_1^2/\beta_2)},
\]

so the complement cannot spoil the localized expansion. Bounded iid per-sample noise can also be handled by weighted sub-Gaussian and squared-noise concentration. This proof is at fixed beta values and fixed nonzero mean; it is not uniform as a coordinate mean approaches zero or as beta values approach one.

For `beta1=.9,beta2=.98`, `C=0.028834284...`, compared with the first-moment-only coefficient `kappa1=0.052631579...`. In the positive-amplitude example with `Var(A)=80.19`, this predicts a full-history large-B coefficient approximately `2.31222`, whereas freezing the denominator at its population value gives `4.22053`. The finite threshold is not necessarily nine or ten times either coefficient.

As `beta2→1`, `kappa2,kappa12→0`, so `C→kappa1` and `T_joint→-1`. The theorem then reduces exactly to the population closure's coefficient below. At `beta1=beta2`, `C=0`: the linear fluctuations of the two moment histories cancel, although heterogeneous coordinate mean shifts can still alter loss at order `1/B`.

**Boundary:** the incoming-state theorem in §2 and the stationary-history theorem here are different interventions and have different coefficients. Basis estimation/refresh is still held fixed in this theorem; its residual contribution must be tested with actual learned-basis runs.

**Finite history with bias correction.** Starting both buffers at zero and applying `H` updates, define normalized weights

\[
w_{j,k}=\frac{(1-\beta_j)\beta_j^k}{1-\beta_j^H},
\qquad 0\leq k<H.
\]

The same derivation is exact at the coefficient level after replacing the stationary filter constants with

\[
\kappa_{j,H}=\sum_k w_{j,k}^2
=\kappa_j\frac{1-\beta_j^{2H}}{(1-\beta_j^H)^2},
\]
\[
\kappa_{12,H}=\sum_k w_{1,k}w_{2,k}
=\kappa_{12}\frac{1-(\beta_1\beta_2)^H}
 {(1-\beta_1^H)(1-\beta_2^H)}.
\]

Thus `C_H=kappa1,H+kappa2,H-2kappa12,H` and `T_H=-1+3kappa2,H-2kappa12,H`. This directly predicts finite-history experiments such as `H=96`. An implementation that folds bias correction into a deterministic learning-rate factor has the same optimized local improvement. A different state initialization, an omitted bias correction, or history from changing weights defines a different intervention and must use its corresponding weights/means.

For bounded fixed-sign coordinate samples, the finite-history proof is particularly simple: the bias-corrected second moment is a convex combination of squared samples and is bounded below uniformly. This avoids any inverse-moment concern and covers the positive-amplitude construction below.

**Independent finite-history validation.** The empirical agent's artifact [`soap_joint_memory.json`](../experiments/results/soap_joint_memory.json) uses the positive-amplitude law below, `H=96`, `beta1=.9`, `beta2=.98`, and 32,768 independent histories for each of three seeds. The finite-history prediction is `Var(A) C_H=2.1280186168`; the stationary joint-history prediction is `2.3122212310`, and the stationary population-denominator-only prediction is `4.2205263158`. The observed `B(1-R)` means at `B=(64,256,1024,4096,16384)` are `(2.488014,2.323924,2.197360,2.144686,2.146296)`. At the largest batch the across-seed standard deviation is `0.008498`; this is a finite-B convergence check, not an assertion of exact agreement or a confidence interval from only three seeds. Sixteen histories at each of `B=64,4096` were additionally checked against both authors' actual SOAP/KL-SOAP step implementations with their basis fixed, giving maximum absolute update discrepancy after their common scalar convention of `3.33e-7`. This validates the reduction in its fixed-basis setting; it does not validate a learned-basis theory.

At fixed basis and fixed mean, consider stationary first-moment EMA

\[
m_t=\beta_1m_{t-1}+(1-\beta_1)x_t,
\quad \E m_t=\mu,
\quad \Cov(m_t)=\kappa\Sigma/B,
\quad \kappa=\frac{1-\beta_1}{1+\beta_1}.
\]

Replace the second-moment EMA by its population target

\[
d_i(B)=\mu_i^2+\sigma_i^2/B,
\qquad u_i=m_{t,i}/\sqrt{d_i(B)}.
\]

This is an explicit population closure. Its preconditioner **changes with batch size**, so it is not a single fixed `P`. On diagonal curvature, the exact closure-level expected progress is

\[
a_B=\sum_i\frac{\mu_i^2}{\sqrt{\mu_i^2+\sigma_i^2/B}},
\quad q_B=\sum_i h_i
 \frac{\mu_i^2+\kappa\sigma_i^2/B}{\mu_i^2+\sigma_i^2/B},
\quad D(B)=a_B^2/(2q_B).
\]

If all `μ_i≠0`, the noiseless limit is rotated sign descent and

\[
\boxed{c_{\rm population}
=\E_{w^s}r-(1-\kappa)\E_{w^H}r.}
\]

The formula follows by expanding `a_B` to first order in `1/B` and `q_B=Σh_i-(1-kappa)Σh_i r_i/B+o(1/B)`. Its two parts distinguish coordinate shrinkage due to batch-dependent second moments from the first-moment noise remaining after averaging.

**Prior-work boundary:** population Adam denominators and the interaction of basis choice with minibatch noise are already analyzed in [Liu et al., Adam or Gauss-Newton? A Comparative Study In Terms of Basis Alignment and SGD Noise](https://arxiv.org/html/2510.13680v1). The existence of the `mu_i^2+sigma_i^2/B` term is not a new result. This closure is a reference model for the finite-memory/current-denominator experiments, not a standalone novelty claim.

### When this closure is a limit of SOAP

For a stationary second-moment EMA,

\[
v_t=(1-\beta_2)\sum_{k\ge0}\beta_2^k x_{t-k}^{\odot2},
\quad \E v_{t,i}=d_i(B),
\quad \Var(v_{t,i})=
 \frac{1-\beta_2}{1+\beta_2}\Var(x_{t,i}^2).
\]

Thus `v_t→d(B)` in mean square as `beta2→1`, after taking the stationary-history limit. This does not assert that `E[m/sqrt(v)]=E[m]/sqrt(Ev)` at finite `beta2`.

A simple fully controlled setting is coordinate samples bounded away from zero in magnitude, with bounded support and fixed sign. Then every `v_i` is bounded below by a positive constant. Both `1/sqrt(v_i)` and `1/v_i` are Lipschitz on that range, and `m_i` is bounded. Cauchy–Schwarz and the variance formula show that the first and second moments of `m_i/sqrt(v_i)` converge to the closure, with error `O(sqrt(1-beta2))` at fixed `B`. Therefore `D(B)` converges as well whenever its limiting energy is positive.

For general Gaussian coordinates with zero damping, a separate uniform-integrability argument is needed; the above bounded-positive proof must not be silently generalized. Positive damping gives an easier controlled regularized limit, but changes the zero-damping formulas.

Finite burn-in must be long relative to `1/(1-beta2)` if the experiment invokes the stationary limit. Thirty-two history steps do not approximate stationary `beta2=.999` unless initialized from an appropriate stationary state.

## 4. Exact construction with SOAP CBS larger than sign/spectral CBS

Let each matrix gradient be `A I_2`, with iid positive scalar amplitude

\[
A=0.1\quad\text{with probability }0.99,
\qquad A=90.1\quad\text{with probability }0.01.
\]

Then `E A=1` and `Var(A)=80.19`. Every sample and every batch gradient is a positive multiple of `I_2`. Exact sign and spectral updates are therefore deterministic `I_2` and have local CBS one.

SOAP's diagonal update is `z_t I_2`, where `z_t=m_t/sqrt(v_t)>0`, and its learned factors remain scalar identities. The same statement holds for KL-SOAP started from scalar factors and a common identity basis. For curvature `I`,

\[
D_{\rm SOAP}(B)=\frac{(\E z_t)^2}{\E z_t^2}.
\]

It is strictly below one whenever `z_t` is nonconstant. In the controlled stationary `beta2→1` limit,

\[
R_{\rm SOAP}(B)=\frac{1}{1+\kappa\,80.19/B}.
\]

For `beta1=.9`, `kappa=1/19`, so the limiting continuous threshold is `37.9847368…` and the integer threshold is 38, compared with one for both ideal sign and spectral descent. The actual finite-beta2 curve must be measured; 38 is not automatically its threshold.

The denominator at each `B` is a changing population second moment, but the common deterministic scale cancels in this scalar-direction limit. The finite-beta2 experiment probes the additional random-denominator effect absent from that limit. This example isolates normalization of random magnitudes in SOAP's recurrence; it does not claim that a learned rotation is needed for every SOAP batch-size mechanism.

For exact iid batch sampling, draw `K~Binomial(B,.01)` and set `Abar=.1+90K/B`. A Gaussian approximation is inappropriate because it would introduce negative amplitudes and destroy the deterministic sign/spectral control.

The same construction works with `G0=diag(1,2)` and sample gradient `A G0`, giving distinct population marginal eigenvalues. The coordinate first moments scale with `G0` and second moments with its square, so the SOAP update is still `z I2`; relative progress is unchanged and noiseless absolute progress is now `9/4`.

An independent scalar-recurrence Monte Carlo check used 20,000 histories, `m0=1`, `v0=1+80.19/B`, and genuine binomial sample means. At `beta1=.9,beta2=.98`, after 512 history steps, the measured ratios for `B=(1,4,16,64,256)` were `(0.301539,0.568191,0.845227,0.958507,0.990293)`. At `beta2=.999`, after 3000 steps, they were `(0.194394,0.488945,0.794256,0.939047,0.984287)`, close to the population-denominator values `(0.191552,0.486587,0.791275,0.938134,0.983781)`. These are finite Monte Carlo checks of the scalar recurrence, independent of the separately audited authors' matrix implementations; they do not report an exact finite-beta threshold.

## 5. Exact finite-memory noise-normalization sector: small CBS need not mean good progress

Let `G=s I_2`, and let each batch gradient be

\[
\widehat G_{t,B}=sI_2+\frac{\sigma}{\sqrt B}z_tJ,
\quad J=\begin{pmatrix}0&-1\\1&0\end{pmatrix},
\quad z_t\stackrel{iid}{\sim}N(0,1).
\]

This is exactly the distribution of iid Gaussian sample means. Since

\[
\widehat G_{t,B}\widehat G_{t,B}^T
=\widehat G_{t,B}^T\widehat G_{t,B}
=(s^2+\sigma^2z_t^2/B)I_2,
\]

SOAP factors initialized as scalar identities remain scalar identities. KL factor updates do too. Fix their basis tie-breaking to the identity; arbitrary basis changes in a degenerate eigenspace are a different implementation intervention.

With zero epsilon and stationary moments, diagonal updates equal one. Off-diagonal first moments have scale `sigma/sqrt(B)` and second moments have scale `sigma^2/B`. Their ratio therefore has a **batch-invariant law**, for any finite beta values for which its second moment exists. Write the signed off-diagonal ratio as `zeta_t`. Symmetry gives `E zeta_t=0`, and put `k_eff=E zeta_t^2`. Then

\[
u_t=I_2+\zeta_tJ,
\quad D_{\rm SOAP}(B)=\frac{s^2}{1+k_{\rm eff}}
\quad\text{for every finite }B.
\]

A sufficient condition for a finite ratio second moment is `beta1^2<beta2`: weighted Cauchy–Schwarz bounds

\[
\frac{m_t^2}{v_t}
\leq\frac{(1-\beta_1)^2}
 {(1-\beta_2)(1-\beta_1^2/\beta_2)}.
\]

In the population second-moment closure `k_eff=kappa`, giving `s^2/(1+kappa)`. The exact finite-memory `k_eff` need not equal `kappa` because numerator and denominator are correlated.

Ideal spectral descent has `D_spec(infinity)=s^2` and approaches it as batch noise vanishes. Thus SOAP's relative curve normalized to its **finite-batch large-B limit** is identically one, but its absolute progress is smaller than the noiseless spectral progress. Relative to the deterministic all-noiseless-state reference, SOAP instead has a noise floor. These two references must not be conflated.

For fixed positive epsilon, the strict `B→infinity` floor disappears because the noise-sector denominator becomes epsilon dominated. The relevant crossover is of order `sigma^2/epsilon^2` in batch units. Accordingly, the zero-epsilon theorem and practical tiny-epsilon finite-B experiment describe a regime, not a universal asymptotic statement about damped SOAP. The limits `epsilon→0` and `B→infinity` do not commute.

Here the adaptive numerator and denominator shrink together, cancelling the apparent batch-size noise reduction. It would be invisible in a model that holds the preconditioner fixed across batch sizes. **It is not unique to SOAP:** signSGD also normalizes zero-mean off-diagonal coordinates into nonvanishing signs. In this example signSGD has `D_sign(B)=s^2/2` for every finite B, while its all-noiseless update gives `s^2` if `sign(0)=0`. SOAP has the finite-memory standardized-noise energy `k_eff` instead of signSGD's unit noise energy. The valid comparison is between those quantities and spectral descent, not a claim that only SOAP has a floor.

### Nonzero-signal perturbation

Replace the mean by `G=sI_2+delta J`, with `delta>0`, retaining noise `sigma z J/sqrt(B)`. Every sample still has scalar row/column moments, and all four mean entries are nonzero. In the population closure, put `d=delta^2+sigma^2/B`. Then

\[
D_{\rm SOAP}(B)=
\frac{(s+\delta^2/\sqrt d)^2}
     {1+(\delta^2+\kappa\sigma^2/B)/d},
\quad D_{\rm SOAP}(\infty)=(s+\delta)^2/2.
\]

The noise/signal transition occurs near `B=sigma^2/delta^2`. When `delta` is small and `kappa<1`, the noisy-regime progress approaches `s^2/(1+kappa)`, which can exceed the deterministic limit `(s+delta)^2/2`. Increasing batch size can therefore worsen progress in part of this controlled adaptive-state model. A first-crossing CBS can be one even though the curve is not a monotone saturation from below. Suggested finite-B check: `s=1, delta=.1, sigma=8, beta1=.9`.

Finite-precision eigenspace/QR updates in the exactly degenerate scalar-factor examples can generate tiny off-diagonal artifacts that are amplified by very small denominators. The actual-code experiment must expose an epsilon or fixed-basis control, and report whether such artifacts alter the conclusion. This is a numerical sensitivity to check, not justification for replacing the observed update with an idealized answer.

## 6. Memory in tokens and the overtraining axis

[Everett and Qiu, Optimizer Memory Schedules for Outscaling the Overtraining Axis](https://arxiv.org/html/2609.04577v1) explicitly studies how optimizer comparisons and memory choices depend on training horizon. It motivates controlling the units of memory here; it does not establish the CBS formulas in this note.

Holding beta fixed when changing batch size holds the memory in **updates** fixed and changes its length in tokens. If instead the EMA has fixed token-memory scale `tau`, then

\[
\beta(B)=\exp(-B/\tau),
\qquad\frac{\kappa(B)}B
=\frac{\tanh(B/(2\tau))}{B}.
\]

For stationary iid gradients, the first-moment covariance is therefore

\[
\Cov(m_B)=\Sigma\frac{\tanh(B/(2\tau))}{B}
\simeq\frac{\Sigma}{2\tau}\quad(B\ll\tau).
\]

So the apparent `1/B` benefit of averaging is absent in that regime when token memory is held constant. This exact linear-memory calculation should be a control on practical SOAP/KL-SOAP batching conclusions. Apply memory rescaling deliberately, not as an unreported change to the optimizer.

## 7. What remains unproved

No theorem here orders full SOAP versus full KL-SOAP on arbitrary neural-network trajectories. Such a comparison must include basis estimation, basis transport, current denominator updates, finite history, and loss curvature. No statement here equates one-step local CBS with a training knee. In particular, a successful synthetic state intervention is evidence for a mechanism, not yet evidence that this mechanism dominates a language-model run.

The empirical work should first verify the exact shared-basis controls, then perturb to a nonseparable matrix-gradient distribution where the two learned bases differ, and measure the residual ordering with component ablations. If a basis difference fails to predict the CBS difference, it is a failed hypothesis to report rather than a reason to add another post hoc scalar.
