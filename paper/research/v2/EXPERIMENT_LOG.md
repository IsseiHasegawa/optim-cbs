# v2 experiment log — Mac-mini checkpoint probe (agent E-EXP)

Date: 2026-10-01 (PDT). Machine: Apple M4 Mac mini, 32 GB, torch 2.8.0 (CPU for statistics, MPS for the probe loop), python 3.9.6.
Script: `overleaf/experiments/v2/exp_checkpoint_probe.py`. Results: `overleaf/experiments/v2/results/probe_main.json` (+ `.log`, checkpoint `.pt`).
Figures: `overleaf/figures/v2/probe_R_curves_main.{pdf,png}`, `overleaf/figures/v2/probe_B90_bars_main.{pdf,png}`.

Command (main run):
```
cd overleaf/experiments/v2 && python3 exp_checkpoint_probe.py --n_train 16384 --train_steps 5 --n_batches 48 --K 20 \
  --n_eta 14 --B_grid 1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384 --tag main --device mps
```
Seeds: data seed 1, student init seed 2, AdamW training seed 3, probe batch seed 100, bootstrap seed 7 (all derived from `--seed 0`).

## What ran

1. **Task and checkpoint.** Teacher–student classification: inputs $x\sim\mathcal N(0,I_{64})$, teacher = random 2-hidden-layer GELU net of width 512 with 16 output classes, labels = argmax of the teacher logits with 10% uniform label noise, $N=16384$ fixed training samples (the "population" for all statistics and all loss evaluations). Student = three bias-free matrices $W_1\in\mathbb R^{256\times64}$, $W_2\in\mathbb R^{256\times256}$, $W_3\in\mathbb R^{16\times256}$ with GELU, cross-entropy. The checkpoint is obtained by 5 AdamW steps ($B=128$, lr $10^{-3}$) from the random init.
   *Why 5 steps and not 300:* a scan of the Euclidean GNS $\mathrm{tr}\Sigma/\|g\|_2^2$ along AdamW training gave 40 (init), 130 (step 5), 256 (step 15), 1196 (step 40), 1277 (step 100), 2740 (step 300); the exact erf-crossover prediction of $B_{90}$ for sign descent grows from 543 to 45 000 over the same range. Only the early checkpoint has local saturation batch sizes inside a batch grid that a Mac mini can probe ($B\le16384$ with 48 batches × 20 history steps per $B$). So the checkpoint is an *early-training* checkpoint (loss 2.92 → 2.25), not a mid-training one; the probe is a test of the one-step theory at that point, nothing more. The 300-step scan numbers are from an ad-hoc scan (not saved as JSON) and are only used to justify the choice.
2. **Per-sample statistics (CPU, float64 accumulation, all 16384 samples via `torch.func.vmap(grad)`):** population gradient $g$ per block, per-coordinate variance $\sigma_i^2$, uncentred $\mathbb E[GG^\top]$, $\mathbb E[G^\top G]$ (SOAP population basis = their eigenvectors), centred row/column covariances $C_{\mathrm{row}}, C_{\mathrm{col}}$, rotated per-coordinate variance in the population SOAP basis, and Hessian quantities by exact HVPs on the full data: $g^\top Hg$, $s^\top Hs$ (sign vector), $p^\top Hp$ (polar factor), $\mathrm{tr}(H\Sigma)$ estimated from 64 per-sample centred gradients.
3. **Predictions (blueprint §2–§5):** GNS of each geometry summed over blocks — $\mathfrak B_{\ell_2}=\mathrm{tr}\Sigma/\|g\|_2^2$ (and the HVP version $\mathrm{tr}(H\Sigma)/g^\top Hg$), $\mathfrak B_{\ell_1}=\|\sigma\|_1^2/\|g\|_1^2$, $\mathfrak B_{\mathcal S_1}=(\sum_l\min\{\mathrm{tr}C^{1/2}_{\mathrm{row},l},\mathrm{tr}C^{1/2}_{\mathrm{col},l}\})^2/(\sum_l\|G_l\|_{\mathcal S_1})^2$, $\mathfrak B_{Q,1}=\|\sigma_Q\|_1^2/\|Q^\top g\|_1^2$; momentum factors from the *finite-history* filters actually applied in the probe ($K=20$ updates from zero): $\kappa_{\mathrm{EMA}}(\beta{=}.9,K{=}20)$, Nesterov-Muon $\kappa^{\mathrm{Nes}}(\beta{=}.95,K{=}20)$ (the stationary value $0.0304$ is also stored), $\kappa_{\beta_1}$ for SOAP; bound-based $B^{\mathrm{bnd}}_{90}=\mathfrak B/(1-\sqrt{.9})^2$ (non-Euclidean, with and without the Gaussian factor $2/\pi$ in $\nu_1^2$), exact Euclidean law $B_{90}=9\,\mathfrak B_{\ell_2}$, and the exact Gaussian erf crossover $B^{\mathrm{erf}}_{90}$ for sign/Signum/SOAP (per coordinate $|\mu_i|,\sigma_i$ measured; momentum by $\sigma^2\to\kappa\sigma^2$; SOAP in the rotated coordinates with $\kappa_{\beta_1}$, which treats SOAP as rotated Signum — the second-moment denominator is ignored in that prediction). MuonH also gets the radial-contamination GNS $\mathfrak B_{\mathcal S_1}$ with $\|G\|_{\mathcal S_1}$ replaced by $\|G\|_{\mathcal S_1}-|\langle\hat w,G\rangle|\|\hat w\|_{\mathcal S_1}$.
4. **Measured local saturation.** For each $B$ in the grid, 48 independent "histories" of $K=20$ iid batches (sampling with replacement from the 16384 samples) at the fixed checkpoint; update directions: `sgd` ($\hat g$), `sign`, `signum` (EMA $\beta=.9$ of the 20 batches, then sign), `muon0` (NS5 of $\hat g$), `muon` (Nesterov $\beta=.95$ momentum over the 20 batches, NS5 in float32, the repository's `zeropower_via_newtonschulz5`), `muonh` (same direction, Hyperball step: $\hat u=u/\|u\|_F$ per block, $W-\eta R\hat u$, retraction to $\|W\|_F=R$; the true loss after retraction is evaluated), `soap_fixedQ` (Adam moments $(\beta_1,\beta_2)=(.9,.98)$, bias-corrected, $\varepsilon=10^{-8}$, in the fixed population SOAP basis), `soap_learnedQ` (same moments, but the basis is the eigenbasis of the EMA ($\beta=.95$) of $GG^\top,G^\top G$ over the same 20 batches, i.e. the basis is learned from the batch-$B$ history). True loss decrease on all 16384 samples for 14 log-spaced shared step sizes (window $[\eta^*_\infty/3000,\,3\eta^*_\infty]$) plus one parabolic refinement; $\eta$ selected on histories 1–24, evaluated on histories 25–48 (`R_eval`; the in-sample value `R_sel` is also stored). Reference $\Delta^*(\infty)$: the same direction rule applied to the population gradient (for stateful rules the state built from a constant history equals the stateless direction, so the reference is the stateless rule on $g$), step size from a 49-point search plus refinement. $B_{90}^{\mathrm{loc}}$: first crossing of $R_{\mathrm{eval}}\ge0.9$ by linear interpolation in $\log B$; 95% CI by bootstrapping the held-out histories (300 resamples). Runtime: see `runtime_s` in the JSON.

## Implementation notes

* **SOAP implementation:** a minimal re-implementation of the fixed-basis SOAP recurrence (rotate → Adam moments → unrotate), not the pinned author code. The pinned SOAP (nikhilvyas/SOAP a1e55353) and KL-SOAP (yorkerlin/KL-Methods a02e6221) sources were loaded through `cbs_opt/optimizers/pinned.py` and both execute optimizer steps on CPU in this environment (checked on a 32×16 parameter), but the rebuild-from-history protocol with weight restoration between author steps (as in v1 `soap_state_probe.py`) was not wired into this probe for time reasons. **KL-SOAP is therefore not probed.** The learned-basis SOAP variant uses the Shampoo-style marginal statistics, which is SOAP's basis rule, not KL-SOAP's.
* Muon uses the repository NS5 (5 steps, float32 here, not bfloat16) with the $\sqrt{\max(1,m/n)}$ scale; the scale cancels in the optimised step.
* All loss evaluations are on the full 16384-sample training set, so "$\Delta^*(\infty)$" is the full-batch one-step optimum on that set; there is no held-out generalisation claim.
* `B_grid` sampling is with replacement, so $B>N$ is meaningful for the noise model $\Sigma/B$ (the batch mean of $B$ iid draws from the empirical distribution).

## Results

Generated by `python3 summarize_probe.py main` (file `results/probe_main_summary.md`); every number below is copied from `results/probe_main.json`. Runtime of the main run: 390 s on the Mac mini (probe loop on Apple MPS, statistics on CPU), **one seed**, 48 histories per $B$ (24 for $\eta$ selection, 24 held out).

Checkpoint: loss init 2.917 → ckpt 2.248, train acc 0.325; runtime 390s; config n_batches=48, K=20, n_eta=14, device=mps

| GNS | value |
|---|---|
| l2 | 130.3 |
| l2_H | 36.2 |
| l1 | 325.1 |
| S1 | 1291.4 |
| Q1 | 2870.1 |
| S1_muonh | 2176.3 |

κ (finite-history, K=20): EMA β=.9 0.0672; Nesterov β=.95 0.0630 (stationary 0.0304); EMA β1=.9 0.0672

Regime split (|μ_i| / (σ_i/√B) > 3): raw_B64: 0.0% coords, 0.0% of ℓ1 mass; raw_B4096: 44.8% coords, 79.5% of ℓ1 mass; rotated_B64: 0.0% coords, 0.0% of ℓ1 mass; rotated_B4096: 1.4% coords, 30.3% of ℓ1 mass

Hessian: gᵀHg=1.161, sᵀHs=3.093e+04, pᵀHp=9.425, qᵀHq=587.3, tr(HΣ)≈42.02±2.2

| optimizer | Δ*(∞) | B90 measured (held-out η) | 95% CI | bound-based B90 (matching GNS, κ-scaled) | bound, Gaussian factor | exact erf B90 | measured/erf | measured/bound |
|---|---|---|---|---|---|---|---|---|
| sgd | 0.1334 | 507.3 (interp) | 444.0–653.8 | 325.6 | — | — | — | 1.558 |
| sign | 0.1881 | 468.7 (interp) | 367.0–605.8 | 123461.1 | 78597.8 | 1968.9 | 0.24 | 0.004 |
| signum | 0.1881 | 28.1 (interp) | 22.3–40.8 | 8296.6 | 5281.8 | 132.3 | 0.21 | 0.003 |
| muon0 | 0.3364 | 2472.0 (interp) | 2193.6–2768.5 | 490394.8 | — | — | — | 0.005 |
| muon | 0.3364 | 127.2 (interp) | 114.0–152.5 | 30918.6 | — | — | — | 0.004 |
| muonh | 0.3644 | 121.2 (interp) | 108.3–147.6 | 52105.0 | — | — | — | 0.002 |
| soap_fixedQ | 0.4069 | 368.9 (interp) | 348.4–391.9 | 73240.3 | 46626.2 | 1360.7 | 0.27 | 0.005 |
| soap_learnedQ | 0.4069 | nan (>Bmax) | — | 73240.3 | 46626.2 | 1360.7 | — | — |

R_eval(B) per optimizer:
| optimizer | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sgd | 0.044 | 0.067 | 0.170 | 0.166 | 0.339 | 0.414 | 0.683 | 0.696 | 0.822 | 0.901 | 0.951 | 0.963 | 0.953 | 0.967 | 0.972 |
| sign | 0.025 | 0.097 | 0.187 | 0.204 | 0.326 | 0.457 | 0.649 | 0.711 | 0.851 | 0.907 | 0.954 | 0.957 | 0.968 | 0.966 | 0.974 |
| signum | 0.309 | 0.443 | 0.626 | 0.756 | 0.849 | 0.912 | 0.958 | 0.971 | 0.970 | 0.964 | 0.976 | 0.971 | 0.972 | 0.970 | 0.972 |
| muon0 | 0.023 | 0.044 | 0.107 | 0.110 | 0.187 | 0.259 | 0.375 | 0.452 | 0.599 | 0.717 | 0.815 | 0.882 | 0.947 | 0.959 | 0.976 |
| muon | 0.177 | 0.271 | 0.390 | 0.491 | 0.597 | 0.726 | 0.823 | 0.901 | 0.940 | 0.956 | 0.976 | 0.979 | 0.984 | 0.983 | 0.986 |
| muonh | 0.165 | 0.250 | 0.373 | 0.486 | 0.583 | 0.712 | 0.822 | 0.907 | 0.941 | 0.961 | 0.981 | 0.986 | 0.992 | 0.991 | 0.994 |
| soap_fixedQ | 0.101 | 0.167 | 0.299 | 0.410 | 0.541 | 0.649 | 0.726 | 0.841 | 0.870 | 0.927 | 0.982 | 0.997 | 0.999 | 1.009 | 1.015 |
| soap_learnedQ | 0.115 | 0.192 | 0.298 | 0.398 | 0.513 | 0.626 | 0.732 | 0.804 | 0.825 | 0.793 | 0.775 | 0.731 | 0.750 | 0.749 | 0.760 |


### Reading the table

* "B90 measured" is $B^{\mathrm{loc}}_{90}$: the first $B$ (log-interpolated) at which the held-out $R(B)\ge0.9$. "bound-based" is $\mathfrak B/(1-\sqrt{.9})^2$ with the geometry's GNS and the finite-history momentum factor ($\kappa$); for `sgd` it is the exact Euclidean law with the HVP Hessian, $9\,\mathrm{tr}(H\Sigma)/g^\top Hg=325.6$ (the $H=I$ version is $9\,\mathfrak B_{\ell_2}=1172$). "exact erf" is the Gaussian sign-descent crossover with measured per-coordinate $(\mu_i,\sigma_i)$ (raw coordinates for sign/Signum; rotated population-SOAP coordinates with $\kappa_{\beta_1}$ for SOAP, ignoring the denominator).
* Bootstrap CIs over held-out histories; no bootstrap sample of any optimizer except `soap_learnedQ` fell beyond the grid. In-sample vs held-out $R$ differ by at most 0.08 (max over the grid), so step-size selection noise is not driving the crossings.

### Main empirical conclusions (one checkpoint, one seed, one task)

1. **Ordering of local saturation:** Signum (28) < MuonH (121) ≈ Muon (127) < SOAP in the population basis (369) < sign (469) ≈ SGD (507) < stateless Muon (2472). Stateless spectral descent needs the largest batch; momentum changes the ordering completely.
2. **Momentum factor is consistent with the data.** Measured $B_{90}$ ratios stateless/momentum: sign/Signum $=16.7$ (bootstrap 95% interval of the ratio $[10.7,23.8]$; theory $1/\kappa_{\mathrm{EMA}}(.9,K{=}20)=14.9$); Muon-stateless/Muon $=19.4$ ($[15.3,22.6]$; theory $1/\kappa^{\mathrm{Nes}}(.95,K{=}20)=15.9$, at the lower edge of the interval). The linear-filter prediction "momentum divides the GNS, hence the local CBS, by the effective window $1/\kappa$" is consistent with the measurements for both the $\ell_\infty$ and the $\mathcal S_\infty$ geometry; the point ratios are 12% and 22% above the prediction, but the intervals do not pin the factor to that precision.
3. **MuonH and Muon coincide at the level of $B_{90}$.** 121 (CI 108–148) vs 127 (CI 114–153); the $R(B)$ curves differ by at most 0.022 over the grid (at $B=2$); the paired differences are small but systematic (Muon above MuonH by 0.012–0.022 for $B\le32$, below by 0.005–0.008 for $B\ge128$, standard errors about 0.002). This is consistent with the blueprint §7 prediction that Hyperball normalisation is a no-op for a (near-)constant-norm NS5 update and that retraction only rescales the step. The layers here are *not* scale-invariant; the radial-contamination GNS (2176 vs 1291) predicts a larger MuonH batch requirement, which is not observed — that bound is loose at this checkpoint (the measured $|\langle\hat w,G\rangle|\,\|\hat w\|_{\mathcal S_1}$ term is not small, but it does not translate into lost progress). Note the MuonH reference progress $\Delta^*(\infty)=0.364$ vs Muon $0.336$: an 8% difference that a loss-neutral retraction could not produce, confirming the layers are not scale-invariant; the relevant theory statements are the general-layer theorem (radial term) and the invariance of $R(B)$ under a deterministic step map, not the scale-invariant proposition. Near this checkpoint $\|u_l\|_F/\|W_l\|_F\approx0.84$ for all three blocks, so the Hyperball step is Muon's step with one common rescale up to the retraction, and the probe has limited power to separate the two.
4. **Bound-based CBS is two orders of magnitude conservative.** Measured/bound ratios are 0.002–0.005 for every non-Euclidean optimizer. The factor $(1-\sqrt{.9})^{-2}=380$ alone accounts for most of it; the bound curve $(1-\sqrt{\mathfrak B/B})_+^2$ is zero up to $B=\mathfrak B$ while the measured $R$ is already 0.3–0.9 there. As a *ranking* device the bound is also unreliable here: it ranks sign (123k) below SOAP (73k) and Muon (31k), whereas the measured order is SOAP < sign and Muon < SOAP (consistent), but it puts Muon-stateless (490k) far above sign (123k) by 4× while the measurement gives 5.3× — that one is right. The GNS values themselves (not the bound) order Signum < Muon < SOAP < sign correctly only after the κ factors are applied.
5. **The exact Gaussian erf crossover is the better predictor but still 4× high for the sign-type rules.** measured/erf $=0.24$ (sign), $0.21$ (Signum). For SOAP the 'erf' column is a *rotated-Signum heuristic* (denominator ignored, $\kappa_{\beta_1}$ applied) with measured/heuristic $=0.27$; the stateless rotated-sign crossover is $20248$ and neither the frozen-denominator law nor the joint-moment law was evaluated in the probe. The reviewer's curvature correction closes most of the sign/Signum gap: with the measured $\mathbb E[u_B^\top Hu_B]$ (rising from $1.1\times10^3$ at $B=1$ to $2.9\times10^4$ at $B=4096$ for sign; $s^\top Hs=3.1\times10^4$, Hutchinson $\mathrm{tr}H=43\pm3$) the corrected law $R(B)=(\alpha(B)/\|g\|_1)^2\,s^\top Hs/\mathbb E[u_B^\top Hu_B]$ crosses 0.9 at $320$ (sign; measured 469, CI 367–606) and $34$ (Signum; measured 28, CI 22–41) — see `results/review_check_probe.json`. The common factor suggests two shared causes: (a) per-sample gradient noise is not Gaussian (heavy tails make the sign of a batch mean more reliable than a Gaussian with the same variance), and (b) the true loss is not the quadratic model (the sign step is applied with $\eta^*\approx3\times10^{-3}$ on $d=86016$ coordinates and $s^\top Hs=3.1\times10^4$, so the quadratic term is not negligible). The erf prediction with momentum reproduces the momentum ratio exactly by construction; the data confirm that ratio (point 2).
6. **Euclidean SGD:** measured 507 lies between the $H=I$ law (1172) and the HVP-Hessian law (326); the exact law holds only under the quadratic model, whose predicted $\Delta^*(\infty)=\|g\|_2^4/(2g^\top Hg)=0.165$ is 24% above the measured 0.133, so a 1.6× gap in $B_{90}$ is expected. The regime split shows that at $B=64$ no coordinate is signal-dominated ($|\mu_i|>3\sigma_i/\sqrt B$), and even at $B=4096$ only 45% of raw coordinates (80% of $\ell_1$ mass) and 1.4% of rotated coordinates (30% of rotated $\ell_1$ mass) are: the v1 fixed-sign theorem's regime is essentially empty at this checkpoint for the rotated SOAP coordinates — the two-regime picture of the blueprint (§4.4) is the relevant one.
7. **SOAP with the population basis vs with a basis learned from the batch-$B$ history.** The fixed-basis SOAP saturates (369); the learned-basis variant plateaus at $R\approx0.75$ and never reaches 0.9 **relative to the population-basis reference**. Cause: at fixed parameters and large $B$ the EMA of $GG^\top$ (and $G^\top G$) over 20 near-identical batch gradients collapses toward the singular basis of the block gradient $G$ (rank $\min(m,n)$ at most; numerical ranks 160/256, 253/256, 16/16 in the reviewer's check), which is degenerate on its complement where the noise lives and differs from the population basis. The reviewer's re-analysis (`results/review_check_probe.json`/`.log`) quantifies the mechanism: $\|Q^\top g\|_1=24.1$ in the population basis, $7.9$ in the basis estimated from an actual $B=16384$ history, $3.3\approx\|G\|_{\mathcal S_1}$ for a constant history; the rule's own $B\to\infty$ limit (constant history) achieves only $0.134=0.33\times$ the population-basis reference, so the plateau level is a property of the reference while the non-monotone shape (peak $0.825$ at $B=256$, minimum $0.731$ at $2048$, $0.760$ at $16384$) is not; this is a basis-mismatch effect of the fixed-parameter protocol (no gradient drift), not evidence about SOAP's training-time basis. $B_{90}$ is undefined for this variant.

### What is NOT shown / caveats

* One task (teacher–student MLP), one checkpoint (5 AdamW steps from init; early training), one seed; probe loop on Apple MPS (GPU), 390 s. No language model, no training trajectories, no training-level CBS (the stretch run was skipped for time).
* The step-size window $[\eta^*_\infty/3000,3\eta^*_\infty]$ was too narrow for the SOAP rules: the selected $\eta$ sat on the upper grid edge for the batch-estimated-basis SOAP at every $B$ and for the population-basis SOAP at $B=2$–$64$ (no parabolic refinement possible there). The reviewer replayed three held-out histories with a 100× wider window: $R$ changes by at most $0.015$ and $B_{90}$ of the population-basis SOAP is unaffected (interior $\eta$ at the crossing). A rerun should widen the window and assert an interior argmax.
* KL-SOAP was not probed; SOAP is a minimal fixed-basis re-implementation, not the pinned author code (see implementation notes). Damping $\varepsilon=10^{-8}$, no weight decay, no bias-correction subtleties of the author code.
* The 300-step checkpoint scan (GNS vs training step) is reported in prose from an ad-hoc run and is not saved as JSON; treat those numbers as qualitative.
* The composite nuclear GNS in the JSON uses block scales $c_l=1$; with the $c_l=\sqrt{\max(1,m/n)}$ scales that the update applies ($c=2$ for $W_1$) it is 1380 instead of 1291 (+7%, bound 33.0k instead of 30.9k); no conclusion changes. `summarize_probe.py` now prints both.
* All $R$ values are relative to the full-batch one-step optimum on the training set; absolute $\Delta^*(\infty)$ differ by 3× across optimizers (SGD 0.133, SOAP 0.407), so a smaller $B_{90}$ is not a speed ranking.
* NS5 in float32 (not bfloat16); MPS arithmetic for the probe loop (statistics in float64 on CPU).
* The erf predictions assume Gaussian noise and diagonal curvature in the respective coordinates; the "bound, Gaussian factor" column multiplies $\nu_1^2$ by $2/\pi$.

## Revision 1 (2026-10-02, after reviewer R-EXP round 1)

Changes: main-text figure `overleaf/figures/v2/probe_R_curves_2x2.pdf` (2×2 panels incl. the curvature-corrected crossover for sign/Signum from the reviewer's $\mathbb E[u^\top Hu]$ values), bar chart fixed (no NaN bar; 'no crossing' marker; distinct colours), summary labels corrected (SOAP erf = rotated-Signum heuristic; stateless value shown; composite nuclear GNS with $c_l$), log corrections listed in `reviews/E-EXP_response_1.md`. The 390 s probe was not re-run.
