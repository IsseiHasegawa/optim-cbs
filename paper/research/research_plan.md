# Research plan — iteration 1

Status as of 2026-09-24: the current paper has only fixed-basis, 2×2 synthetic evidence.  The work below is a plan; no proposed result is evidence until its W&B run and artifacts have been collected.

## Decision rule

The central empirical question is deliberately narrower than “does SOAP have a critical batch size?”: at a fixed real-model checkpoint, does the finite-history, joint-moment prediction explain the *local one-step* batch response better than a population-denominator or raw-GNS baseline, in the coordinate regime where its assumptions hold?  Every report must show both the signal-dominated and noise-dominated coordinate mass.  An aggregate win with negligible signal mass is not confirmation of the theorem.

## Priority-ordered experiments

| ID | Priority | Question and design | Success / falsification criterion |
|---|---|---|---|
| P0a | P0 | Run the existing `pilot` suite: SOAP, KL-SOAP, Muon, AdamW × B={32,128,512}, one seed, 2 tokens/parameter. | Determine stable LR/micro-batch settings and checkpoint availability; it makes no scientific claim. |
| P0b | P0 | On the common P0 checkpoint, run `probe.py` for SOAP and KL-SOAP: clone, rebuild-native, rebuild-basis-fixed; B={16,64,256}; K=48; 8 histories × 4 currents; fixed dev set and disjoint windows. | Report R(B)=D(B)/D0 with uncertainty, all three denominator predictions, history share, and regime split. A poor prediction is a result, not a reason to tune the estimator post hoc. |
| P1 | P1 | Repeat P0b over three training seeds and two checkpoints (early and mid training). | Check whether direction/sign and model ranking replicate; pool only pre-specified matched conditions. |
| P2 | P1 | Rebuild-basis intervention: native learned-at-B basis versus checkpoint-fixed basis, plus SOAP versus KL-SOAP. | Quantify whether basis adaptation is required for the response; do not describe a fixed-basis theorem as explaining a basis effect. |
| P3 | P1 | β2 sweep at fixed β1, including β2=β1 null, using saved rotated-gradient histories when available. | Test whether history variance follows the pre-specified C_K filter; separately show frozen-denominator κ1 control. |
| P4 | P2 | From a common checkpoint, branch B-small/B-large runs with equal token budget and independently tuned LR. | Test whether local probe differences predict training efficiency; a mismatch confines claims to local geometry. |
| P5 | P2 | Paired normalize-only update measurement at checkpoints. | Compare the Proposition-1 covariance condition against actual paired progress, not merely a surrogate. |

## Run order and controls

1. User runs `bash exp-submit.sh pilot` after inspecting `--dry-run`; no agent submits Slurm jobs.
2. Select LR centres from P0a using a pre-written stability rule (finite loss, no persistent clipping/divergence, best held-out loss at equal tokens), then record the choice before P0b.
3. Produce P0b/P1/P2 checkpoint probes before long pretraining.  The probe must use common checkpoint weights, one fixed evaluation set, a common scalar η selected/evaluated split-half, and disjoint history/current windows.
4. Only after the local result is stable, spend the branch-training budget on P4.

## Pre-specified analysis

- Primary local endpoint: split-half evaluated D and R, not the η-selection curve.
- Competing curves: joint-history theorem, population denominator, frozen denominator, and raw-GNS descriptive baseline.
- Stratify/annotate by `frac_signal_coords`, `frac_signal_mass`, and `frac_energy_signal`; H=I panel coefficients are explicitly proxies, not measured Hessian predictions.
- Error bars: seed-level uncertainty for training; independent-history/current resampling or hierarchical bootstrap for probes.  Preserve right-censoring for time-to-target fits.
- Log all runs to W&B entity `hasegawa01-allegheny-college`; DRAC jobs remain offline and are synced from a login node with `slurm/sync_wandb.sh`.

## Resource guardrails

The GPU protocol’s 1500 GPU-hour cap remains binding.  Begin with the 12-run pilot and checkpoint probes; stop escalation if P0 reveals no signal-dominated mass or no reproducible local response.  KL-SOAP’s source has no license: use it for internal comparison only, and do not redistribute its source or claim public reproducibility without resolution.
