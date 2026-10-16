# spec 0-4: train.py — optimizer defaults with sources, gradient clipping, weight-decay totals, per-step diagnostics

- Status: 【決定】 2026-10-12 (written by Claude, approved by the user; Q1 a', Q2 e).
- Scope: the third of five train.py specs (notebook 2026-10-12, "train.py work split").
- Decisions implemented: handoff D5-1 as revised on 2026-10-12 (one reference recipe per method; notebook
  "Decision: optimizer defaults…"), D5-3 (clipping as a safety device, firing rate recorded), the diagnostic log
  option D (notebook "Decision: train.py work split and the diagnostic log design").
- Protocol: sec. 5 (routing table; weight decay target and order; clip position, threshold and actual firing rate;
  decoupled-decay displacement kept separately), sec. 14 (minimal log: gradient norm, clipping rate, applied-update
  norm, moment norm).
- Branch: `feat/0-4-clip-decay-diagnostics`, from `main` (`318747f`).
- Implementer: Claude Code. Reviewer before any job: Claude (chat).

## 1. Purpose

Make every run record how much it was clipped, how much weight decay it received, and how large its updates and
moments were, without changing what the run computes (except the decided SOAP weight-decay default). The clipping
threshold, which values to use and the thresholds for the diagnostics overhead are fixed later (pilot); this spec
only adds the arguments and the records.

## 2. What must NOT change

- Everything specs 0-2 and 0-3 protect (data order, schedule, ledger, naming, checkpoint format, stdout record).
- With the default `--clip-norm inf` and the diagnostics on or off, AdamW and Muon runs compute exactly what they
  compute at `318747f` (bit-identical losses and weights; tests T1, T2). The diagnostics only read tensors.
- `third_party/soap.py` and the installed Muon package are not modified.

## 3. Changes to `scripts/train.py`

### 3.1 Optimizer defaults and their sources (D5-1 revised)
1. Defaults (used when the argument is not given):

   | Method | betas | weight decay | other | Source recorded |
   |---|---|---|---|---|
   | AdamW | (0.9, 0.95) | 0.1 (dim >= 2 only, as now) | eps 1e-8 | Wortsman et al. 2024, arXiv 2309.14322, sec. 2.1 and 3.2.2 |
   | SOAP | (0.95, 0.95) | **0.1** (was 0.01) | eps 1e-8, precondition frequency 10, max dim 10000 | SOAP paper arXiv 2409.11321v2 App. A (beta1, decay "following Wortsman et al.") |
   | Muon | momentum 0.95 (package) | 0.01 | aux AdamW lr 3e-4, betas (0.9, 0.95), wd 0.01 | KellerJordan/Muon README at f98f1ca (usage example) |

2. `optimizer_config` gains `defaults_source` (the text in the last column) and the list of arguments that were
   left at their defaults. These enter `optimizer_config_hash` (so a SOAP run hashes differently from before).
3. The source comment next to the defaults states the rule ("one reference recipe per method", notebook 2026-10-12)
   and replaces "Upstream defaults per optimizer".

### 3.2 Gradient clipping (D5-3; protocol sec. 5)
1. `--clip-norm` (float, default `inf`). Applied exactly where the norm is measured now: after the gradients of the
   global batch are accumulated, before `opt.step()`, with `clip_grad_norm_(model.parameters(), clip_norm)`.
   With `inf` nothing changes.
2. Per step, on the GPU without a host sync: the pre-clip global gradient norm and `fired = norm > clip_norm`.
3. At every log point (W&B): `clip/rate` (fired steps / steps in the interval), `grad_norm/mean`, `grad_norm/max`
   over the interval, next to the existing `grad_norm` (last step).
4. Per run: the pre-clip gradient norm of every step is saved as float32 to `<ckpt-dir>/<run_id>/grad_norms.npy`
   (written at the end and at each checkpoint save), and at the end the same file is attached to the W&B run
   (`run.save` with `base_path` = the run directory, policy "now"; Q1 a'). Ledger: `clip_norm`, `clip_count`,
   `clip_rate`, `grad_norms_path`. This file is what the pilot uses to choose the threshold (D5-3).
5. With `--clip-norm inf` the ledger writes `clip_norm: null` and `clipping: false` (strict JSON, no `Infinity`);
   with a finite threshold, the number and `clipping: true`. [added 2026-10-12 after review, decision 3]
6. Every ledger write (start, failure, end) replaces any non-finite number (NaN, +inf, -inf) anywhere in the record
   with null and lists the dotted field names in `nonfinite_fields` (empty list when none), so the file is always
   strict JSON; `status: "diverged"` still tells why. [added 2026-10-12 after review, decision 4]
   `nonfinite_fields` is also in the in-memory record, so the JSON printed to stdout has it too; the stdout values
   themselves are not replaced (spec 0-2 sec. 2). There it reads as "the fields replaced in the ledger file".
   [added 2026-10-12, implementation question]

### 3.3 Weight-decay totals (D5-1; protocol sec. 5)
1. Parameter categories used by every diagnostic: `blocks_2d` (2-D weights under `blocks.`), `embedding`
   (`embed.weight`, tied with the head), `norm` (1-D gains). Each parameter's weight decay comes from the routing table.
2. Per category, accumulated on the host from the scheduled LR (exact, no GPU work): `decay/sum_lr_wd` = sum over
   updates of lr x wd, and `decay/shrink` = product over updates of (1 - lr x wd). Logged at log points; final values
   in the ledger (`decay_totals`).
3. `decay_order` per method in the ledger and W&B config: AdamW and Muon (both groups) "before the update",
   SOAP "after the update" (`soap.py` applies `p += -lr*wd*p` to the updated p).
4. An update in which the optimizer does not update a parameter counts lr x wd = 0 for it (general rule; the cases
   are listed per method). Today only SOAP u = 1: `soap.py` lines 126-153 initialize the state and the
   preconditioner, then `continue` (no gradient step, no decay). The ledger records `skipped_updates`.
   [added 2026-10-12, implementation question 1]
5. Scope after a resume: quantities computed exactly from the schedule (the decay totals) count from u = 1;
   quantities measured in this run (gradient norms, clip count and rate, per-step diagnostics) cover this run only.
   The ledger records `grad_norms_first_step`. [added 2026-10-12, implementation question 4]

### 3.4 Per-step diagnostics (option D; protocol sec. 14)
1. Every step, for each category: ||Δθ|| = ||θ(t+1) - θ(t)||, ||θ(t)||, the decay displacement ||lr·wd·θ(t)||, and
   the gradient-driven part ||Δθ + lr·wd·θ(t)|| (exact for decay before the update; for SOAP an approximation with
   error of order lr·wd·||update||). θ(t) is copied into a preallocated buffer before `opt.step()`.
2. Computed on the GPU and accumulated into interval sum and max tensors; no `.item()` per step. At each log point,
   one transfer writes `diag/<category>/<quantity>/mean` and `/max` for the interval, then the accumulators reset.
3. `--diag-every K` (int, default 1; Q2 e): the quantities of 3.4.1 are computed every K-th step (1 = every step,
   0 = off). The interval mean and max are then over the computed steps only. K = 0 is allowed only for roles
   `pilot` and `test` (the overhead run in P1, approved 2026-10-12); K > 1 is the fallback decided for a 3-10%
   overhead. The ledger and W&B config record K. [Revised by spec 0-8, 2026-10-15: the default is 5 (P1 1-D: 5.3% /
   6.6% at K = 1).]

### 3.5 Moment norms at token points (option D)
1. Points: every `horizon_tokens / 200` tokens when OT > 0 (the same points as the evaluation of D6-1; the helper
   that finds the step at which the cumulative tokens first pass a point is shared with spec 0-5); at every log
   point when OT = 0; and at every checkpoint save.
2. At such a step: the per-category gradient norm ||g|| is taken before `opt.step()` (Muon overwrites `p.grad`),
   and after the step the moment norms are read from the optimizer state:
   AdamW `exp_avg` -> m, `exp_avg_sq` -> v; SOAP `exp_avg`, `exp_avg_sq` (stored in the rotated basis; ||m|| equals
   its original-space norm because the rotation is orthogonal, ||v|| does not); Muon `momentum_buffer` -> m (v null);
   Muon aux AdamW `exp_avg`, `exp_avg_sq`. Parameters without that state yet (SOAP's first step) are skipped and
   counted.
3. Logged: `moment/<category>/m_norm`, `v_norm` (= sqrt of the sum of v), `g_norm`, `m_over_g`, with `tokens` and
   `step`. Compared only within one method (notebook 2026-10-12).
4. Point rule: a point k (k = 1..200) at T_k = k x H / 200 with H = S x B x L (spec 0-3 `horizon_tokens`) is taken
   at the first update with cumulative tokens >= T_k, i.e. u = ceil(k S / 200); k = 200 falls on u = S. Several k on
   one update are measured once and all k are recorded. Spec 0-5 uses the same helper. [added 2026-10-12, question 3]
5. A checkpoint save that is not known before the step (the GPU-hour cap) records m and v, with `g_norm` and
   `m_over_g` null and `g_missing: "unplanned save"`. SOAP at u = 1 has zero-initialized moments, recorded as 0.
   [added 2026-10-12, questions 2 and 1]
6. `g` is the gradient after clipping, the one the optimizer receives (m averages clipped gradients). The global
   pre-clip norm stays in `grad_norms.npy`. The record states `g_kind: "post_clip"`. [added after review, decision 1]
7. Precision: per-tensor norms in float32; the combination across tensors and the interval sums in float64
   (scalars only). The diagnostics serve monitoring and context, for which a relative error of 1e-5 is enough.
   [added after review, decision 2]

### 3.6 Test file fix
`tests/test_lr_schedule.py` line 313: the comment says Muon is not installed in the Mac `.venv`; it now is
(muon-optimizer 0.1.0 at f98f1ca, installed 2026-10-12). Update the comment only.

## 4. Tests (CPU, Mac, no network, no W&B) — `tests/test_diagnostics.py`

| ID | Test | Pass condition |
|---|---|---|
| T1 | unchanged computation | AdamW and Muon, 5 steps, `--clip-norm inf`: losses and weights bit-identical to `train.py` at `318747f`; SOAP with an explicit `--weight-decay 0.01` likewise (only the default changed) |
| T2 | diagnostics are read-only | the same run with `--diag-every 1`, `2` and `0`: bit-identical losses, weights and optimizer state |
| T3 | SOAP default | a SOAP run without `--weight-decay` uses 0.1, and `optimizer_config` records the source |
| T4 | clipping | `--clip-norm` below every step's norm: `clip_rate` 1 and the applied gradient norm equals the threshold; `inf`: rate 0 |
| T5 | grad norms file | `grad_norms.npy` has one value per step, equal to the pre-clip norms computed directly in the test |
| T6 | per-step diagnostics | interval mean and max of each quantity equal a brute-force per-step computation (`.item()` each step) within 1e-5 relative, with an LR large enough that weights change by at least 1e-3 relative per step (so a theta(t) / theta(t+1) mix-up exceeds the tolerance); with `--diag-every 2`, only every second step enters the mean and max |
| T7 | decay split (AdamW) | for AdamW, the gradient-driven part equals ||lr x (Adam update)|| computed from the optimizer formula, within 1e-5 relative |
| T14 | post-clip g | with a finite `--clip-norm` that fires, `m_over_g` uses the clipped gradient norm (differs from the pre-clip one) [decision 1] |
| T15 | float32 suffices | on the test model, each per-tensor norm in float32 is within 1e-5 relative of the float64 norm [decision 2] |
| T16 | strict JSON ledger | with `--clip-norm inf` the ledger file parses with a strict parser (no Infinity/NaN) and has `clip_norm: null`, `clipping: false` [decision 3] |
| T17 | diverged run | a run made to diverge (e.g. a huge LR) has `status: "diverged"`, parses with a strict parser, and lists the replaced fields (e.g. `throughput.final_train_loss`) in `nonfinite_fields` [decision 4] |
| T8 | decay totals | `sum_lr_wd` and `shrink` per category equal the closed form from the schedule; AdamW `norm` category has 0 / 1 |
| T9 | moment norms | at each point, `m_norm` / `v_norm` equal norms read directly from the state; Muon gives null v; Muon's `g_norm` equals the norm before `opt.step()` |
| T10 | token points | with OT > 0, moment norms are written at the first step whose cumulative tokens pass k x horizon/200, for every k reached |
| T11 | flag rule | `--diag-every 0` with role `tune` or `confirm` is rejected before the first step; with role `pilot` it is accepted |
| T13 | W&B attachment | with a fake `wandb` module, the run calls `save` for `grad_norms.npy` at the end |
| T12 | earlier specs | all spec 0-1, 0-2, 0-3 tests pass |

## 5. Acceptance
1. T1-T17 pass on the Mac (`.venv`, with Muon installed).
2. `git diff` touches only `scripts/train.py`, `tests/test_diagnostics.py`, and the one comment in `tests/test_lr_schedule.py`.
3. No GPU job. The overhead of 3.4 is measured in pilot P1 (B = 16, with and without; thresholds 3% and 10%,
   decided 2026-10-12).

## 6. Questions (settled by the user, 2026-10-12)
- Q1 **Decided: a'.** Per-step gradient norms in a file (`grad_norms.npy`, 4 bytes per step: 1.3 MB for the longest
  run, 326,768 steps), also attached to the W&B run (project rule: experiment logs go to W&B). Alternatives considered:
  W&B histograms (binned, approximate quantiles), every step as a W&B scalar (volume and a host sync per step),
  online estimates of fixed quantiles (the quantile rule is not chosen yet), the ledger JSON (several MB per record). Reason: the pilot chooses the clip threshold from the distribution of the norms (D5-3); interval
  mean and max in W&B are not enough to read a quantile, and every step in W&B is the volume problem of option A.
- Q2 **Decided: e.** `--diag-every K`, 0 only for `pilot`/`test`. Reason: one argument covers the P1 overhead run and
  the decided every-k fallback; runs whose cost the pilot measured with diagnostics also run with them.
  Alternatives considered: on/off only (no every-k fallback), no switch (no overhead run), off for any role,
  off for `test` only (mislabels the P1 run).

## 7. Out of scope
Choosing the clip threshold and the bias criteria (P4 pre-registration), evaluation (0-5), KL-SOAP (0-6),
weight-decay-off slices (D5-1, need the user's approval).
