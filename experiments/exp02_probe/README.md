# exp02 probe: one-step probes from a fixed checkpoint state (protocol sec. 9A)

Status: the cost and variance job (2026-10-23, jobs 49668578-49668581), the deterministic-probe check (spec 9-1 sec. 19,
jobs 49692885-49692889) and the ĉ scan (sec. 18.1, jobs 49697033-49697038) ran and are recorded below; rules 1-3 are
revised to be evaluated at ĉ (sec. 18). Next: the sec. 9 pre-registration (not on this page).

- Spec: `specs/exp02/9-1_probe_core_9a.md` (track B T1; decided 2026-10-22; reviews in sec. 10-16).
- Code: this folder (`probe_core.py`, `probe_9a.py`, `probe_9a_runs.py`, `probe_9a.sbatch`, `probe_9a_submit.sh`,
  `probe_9a_analysis.py`), tests `tests/test_probe_core.py`, `tests/test_probe_9a_jobs.py`, `tests/test_probe_9a_analysis.py`.
- Names (spec sec. 8 Q6): ledger `experiment = exp02`, `role = probe`; W&B entity `hasegawa01-allegheny-college`,
  project `soap-cbs`, group `exp02-probe-9A`, `job_type = probe`, run
  `exp02-probe-9A_<method>_B<run B>_ot<OT>_s<seed>_u<u>_j<job id>`; Slurm job `exp02-probe-9A-<method>`; outputs
  `$PROJECT/exp02/probe9A/<job id>/`.
- The scored sec. 9 / 10 experiments are pre-registered separately (after P6 E8-E10 and the H2 wording). This page
  holds the cost and variance job, the ĉ scan and the deterministic-probe check.

## Cost and variance job (spec 9-1 sec. 6): setup

Written and committed before the submission (CLAUDE.md sec. 4.1; protocol sec. 6, 7.2, 12.2). First version
2026-10-23 00:47 EDT (`e788674`); revised 2026-10-23 01:09-01:17 EDT before any submission (spec 9-1 sec. 16): the
deterministic-mode measurement for E9, the derivation rules and the reading rule below, the 90% limitation.

### Purpose
- Protocol sec. 9 (first paragraph) asks for a cost estimate on 1-2 pre-specified matrices and a whole-model
  actual-loss probe before every layer and condition is measured. This job is that estimate: the time and memory of
  each part, and the variance components from which the rules below set the probe counts, |E|, C, n_ref, the V3
  tolerance, the evaluation precision and the curvature method of the pre-registration 【pilotで確定】.
- It also measures the deterministic mode (process 2) against the default mode (process 1) for P6 E9 ("sec. 9 / 10
  in deterministic mode?"), as defined under "Deterministic against default mode".

### Hypothesis
- None about H1-H3. Expectations, not criteria 【推測】:
  - process 1 takes ~45 min per full checkpoint (spec sec. 6);
  - one step changes the loss by ~1e-5 nats at these checkpoints (spec sec. 6, from P5's delta 0.00181 over ~102
    updates), so bf16 evaluation may not resolve A(c) at small c;
  - deterministic mode is slower: 1.55-1.80x slower than production in training at B = 64, bf16, compile
    【参考値】 (P3-C7 job 0, 49578301; notebook 2026-10-22).

### What changes and what is fixed
- Changed within a checkpoint: the current-gradient batch B in {16, 256, 4096} and the reference sizes 16,384 and
  8,192; the multiplier c in {1/4, 1, 4, 16}; the target (whole model, block 3 `qkv`, block 3 `w1`); the evaluation
  precision (bf16 and fp32 on every evaluation).
- Fixed: the checkpoints below; the probe data (each run's never-used permutation tail, spec sec. 3); 8 selection + 8
  held-out probes per B; |E_sel| = |E_eval| = 1,024 (plus 8,192 in fp32 at B = 256, c = 4, whole model); |G| = 2 x
  4,096; |H_batch| = 16 with HVP chunks of 4; n_ref = 8 per size; `wd_off` at B = 256; the code at the merge commit,
  `scripts/` and `third_party/` equal to `f54abb7`, `experiments/exp01_pilot/p3c7_runs.py` equal to `5aa8058`; one
  H100 (`--gpus=h100-80:1`).
- Process 2 runs the P3-C7 R1 checkpoints (OT 0.04, run B = 64) and process 1 the P5 checkpoints (8x, run B = 256);
  the model, the micro-batch (32), bf16 training precision and compile are the same.

### Checkpoints (all present, the user's Bridges-2 listing of 2026-10-22 20:10 EDT)
| Process | Checkpoint | Updates u |
|---|---|---|
| 2 (deterministic, train.bin by memmap) | P3-C7 job 1 (49578771) R1, four methods | 350 (refresh), 375 (no refresh) |
| 1 (the run's mode, train.bin in memory), timing only, first | P3 round 2, 1x B = 256: 49499450-49499453 | 128 (no refresh) |
| 1, full | P5 8x B = 256: AdamW 49564985, SOAP 49564989, Muon 49564998, KL-SOAP 49565006 | 5,110 and 10,220 (refresh) |

(Refresh: SOAP and KL-SOAP refresh the preconditioner at the probe step iff u % 10 == 0, spec F9.)

### Metrics
- Times per part (load, gradient and step by refresh, evaluation per sequence and precision, the baseline
  evaluations L_E(w), curvature, warm-up and compile, reset), peak memory per checkpoint and of the HVP; the job's SU
  from sacct (elapsed x 2).
- Between-probe variance per B and the standard error at 64 and 128 probes; the paired standard error over E; bf16 −
  fp32 on the same probes; native − `wd_off`; the noise floor (V4); the relative standard error of the reference
  progress at B_ref and B_ref / 2; u^T H u with its kind; the HVP trials of process 2.
- D_act, D-infinity, R(B), local B90, the outcome classes, D_q and R_q are computed by the analysis but read only
  under the reading rule below.
- The validity checks V1-V8 and GPU T2.

### Deterministic against default mode (for P6 E9)
- Two meanings of "sec. 9 / 10 in deterministic mode", kept apart in the E9 hand-off:
  (i) the parent training runs and the probes both deterministic: the training slowdown is P3-C7 job 0 (1.55-1.80x,
  【参考値】); probes and branches from those checkpoints can be checked bitwise;
  (ii) the probes only: probing a checkpoint made without `--deterministic` in deterministic mode is refused by the
  current code (`probe_9a.py` requires deterministic checkpoints in process 2) and would need a code change; this job
  measures the probe-side slowdown, which informs (ii) and the probe part of (i).
- Ratios formed, process 2 / process 1, each from rows of this job (medians; warm-up rows excluded):
  1. gradient + step: `gradient_s + step_s` at B = 16 and at B = 256, refresh against refresh (R1 u = 350 against
     P5) and no refresh against no refresh (R1 u = 375 against the P3 u = 128 timing probe, B = 256 only).
     `load_s` is not used (it includes the V2 comparison).
  2. evaluation: seconds per evaluated sequence of the baseline evaluations L_E(w) (spec sec. 16 J1), per precision;
     for process 2 the second baseline only (index 2: the first one also reads the 256 sequences from Ocean through
     memmap), for process 1 both baselines (data in memory).
  3. curvature: the second process-2 HVP trial (16 sequences, chunk 4; sec. 16 J2) against the median process-1 HVP
     time per 16 sequences.
- The two processes run different checkpoints of the same model (above), so the ratios are per probe or per
  sequence, not per checkpoint 【推測: comparable within the stated matching】.
- A V3 or V4 failure in process 2 (deterministic mode does not repeat bit for bit) is itself an E9 result and is
  reported as such, although process 1 then does not start.

### Validity criteria (fixed now; spec sec. 5, 6, 13 E, 14 S1 and S3 A, 16)
1. Process 2: both GPU T2 `train.py` runs exit 0 and the probe's weights equal their `final.pt` bit for bit at
   u = 350 and 375; V1 and V2 pass; every repeat is bitwise equal (V3); the two L_E(w) are equal (V4 = 0) in bf16 and
   fp32. A failure stops process 2 (exit 3) and process 1 does not start; the process-2 rows are then read only for
   E9 (what failed, and the times before it), no other number of this job is used for the pre-registration, and the
   cause is isolated before anything else runs.
2. Process 1, per checkpoint: V1 and V2 at every load, no non-finite state, V7 (no sample in two roles, the pool
   disjoint from the run's consumption), V8 (no `torch._dynamo hit config` line). A checkpoint that fails any of them
   is not read by the analysis (`not_read`) and its numbers are not used.
3. Flags, not stops: a non-finite probe value (V5, its B flagged), clipping (V6), `below_noise_floor` (V4).
4. The cap: a checkpoint stopped by the cap (`stopped_cap`) and the checkpoints that never started are reported, not
   read, and not rerun without a new decision.
5. Recorded, not criteria: the two HVP trials of process 2 (success or the exception, seconds, peak memory) and HVP
   failures in process 1 (`hvp_error`, then the finite difference `hessian_fd` with `--fd-eps 1.0`, spec sec. 15).
- Immediate stops (CLAUDE.md sec. 8): NaN/Inf in the state, a state-restore mismatch (V1, V2), data duplication (V7),
  an implementation inconsistency (GPU T2). A result that disagrees with an expectation above is not a reason to stop.

### Reading rule (fixed now)
- Until the H2 wording is committed, the analysis of this job is run only with `--costs-only` (spec sec. 16 J4): it
  writes the times, the checks, the variance components scaled by D-infinity, the paired standard errors, the
  standard error over E of the probe-averaged A, bf16 − fp32 per B, native − `wd_off`, the noise floors, the relative
  standard errors of the reference progress, the counts of ĉ at an end of C, the V3 differences and the curvature
  costs, and leaves out D_act, R(B), local B90, the outcome
  classes, the reference difference D(B_ref) − D(B_ref / 2), D_q, R_q and the agreement ranges.
- The full analysis is run after the H2 wording is committed, and its curves are reported as pilot descriptions,
  never as evidence for H1-H3. If the full output is read earlier for any reason, that is recorded in the notebook
  with the reason.

### Derivation rules for the 【pilotで確定】 values (fixed now, before the job)
Inputs are the `--costs-only` output of this job over every read checkpoint (process 1, full). Each rule names the kind
of its basis: [calc] a calculation, [protocol] or [spec] the text of the protocol or the spec, [judgement] a
convention or a margin chosen without a derivation. All values are order-of-magnitude settings: with 8 held-out
probes (7 df) a variance is known to about 0.4-4x, with 4 held-out reference batches (3 df) to about 0.3-14x.
- Target σ_R* = 0.05, the standard error of R(B) [calc + judgement]. Under the model D(B) = D-infinity / (1 + B_n / B)
  of spec sec. 2 (its fit to these runs is 【推測】), R = B / (B + B_n) crosses 0.9 at B = 9 B_n, and the grid point
  one factor of 2 below has R = 0.818; reading that point as ≥ 0.9 with a one-sided probability of at most 5% (the
  judgement) needs σ ≤ (0.9 − 0.818) / 1.645 = 0.050. At the same σ the point one factor of 2 above the crossing
  (R = 0.947) is read below 0.9 with a probability of about 17%, so the bracket can be one grid step high; with a
  factor of 4 between grid points the point below has R = 0.69. The scored pre-registration may change σ_R* only for a
  reason independent of this job's numbers.
- Error budget [judgement]: three independent sources (the probes, the reference batches, the evaluation set E) share
  σ_R*² equally, σ_part = σ_R* / sqrt(3) = 0.029, since nothing favours one of them.
1. Evaluation precision [calc]: bf16 if, at every B and reference size and c in {1, 4} (whole model), both hold:
   (a) bias: (|mean over the held-out probes of A_bf16 − A_fp32| + 2 SE) / D-infinity ≤ σ_R* / 4 = 0.0125, so that
   the bf16 bias is at most a quarter of the target; (b) spread: the standard deviation over the probes of A_bf16 −
   A_fp32 is at most 0.25 x the between-probe standard deviation of A_fp32, so that the variance grows by at most
   6.25%. Otherwise fp32. D-infinity is the whole-model fp32 value of the same checkpoint.
2. |E| [calc]: one E serves every probe, so its error does not shrink with the number of probes; it enters D(B)
   through the probe average. |E| is the smallest of 1,024, 2,048, 4,096, 8,192, 16,384 at which the standard error
   over E of the probe-averaged A (from the micro-batch means of E_eval), divided by D-infinity and projected as
   1 / sqrt(|E|) from 1,024 (checked against the 8,192 point), is at most σ_part at every B and reference size and c in
   {1, 4} (whole model, the chosen precision). E_sel and E_eval the same size. Conservative: D(B) and D-infinity are
   measured on the same E, so part of this error cancels in R.
3. Probes per B [protocol + calc]: 64 held-out (protocol sec. 9A) if the between-probe standard deviation of A, divided
   by D-infinity and by sqrt(64), is at most σ_part at every B and c in {1, 4} (whole model, the chosen precision);
   otherwise 128 (protocol sec. 9A); if 128 does not reach it, 128 and the shortfall is recorded. Selection probes as
   many as held-out.
4. n_ref [spec + calc]: 8 per size (the capacity of the reference block, spec sec. 3; 4 select ĉ, 4 are evaluated) if
   the relative standard error of the reference progress, as measured here at the same n_ref, is at most σ_part at
   B_ref and B_ref / 2; otherwise the shortfall is recorded and the data rule of spec sec. 3 is revised before the
   scored runs.
5. s_max and δ [calc]: s_max = σ_part = 0.029; δ = 2 sqrt(2) σ_part = 0.082, a test of |D(B_ref) − D(B_ref / 2)| /
   D(B_ref) at 2 standard errors. Limitation: under the model above a residual bias of R up to about 0.07 can pass
   this test; the extrapolated D-infinity of spec sec. 2 (diagnostic) is reported with every curve.
6. C [calc]: ĉ at an end of C makes D_act a lower bound and biases R; C = {1/4, 1, 4, 16} is extended by one factor of
   4 on a side if ĉ falls at that end in any whole-model cell (the chosen precision) of any read checkpoint, B or
   reference size. Cost: one more c adds about 25% to the evaluations, about 17% to a checkpoint 【推測】.
7. V3 tolerance in the default mode [judgement]: 10 x the largest relative difference of a repeat over the process-1
   repeats of all methods, an order of magnitude above the observed numerical spread; it is not derived. The repeats
   measure Δ, not A(c), so the spread is not converted into loss units; the observed values go to P6 E9 as they are.
8. Curvature method [judgement]: HVP if every process-1 HVP succeeded, the projected HVP time of a scored checkpoint is
   at most 20% of its projected total, and the peak memory is at most 60 GB (25% of the 80 GB of an H100 left free);
   otherwise the finite difference (`--fd-eps 1.0`) under the same two bounds; otherwise the quadratic model is left
   out of the scored runs (it is secondary). The 20% and the 60 GB are margins chosen without a derivation.
- The numbers that these rules give are written into the scored pre-registration with their inputs (file, job id,
  commit) and recomputed independently before that commit.
- Revision 2026-10-23 08:41-09:31 EDT (spec 9-1 sec. 18; the text above is kept as registered):
  - Rules 1-3 are evaluated at the ĉ of each cell (B or reference size, target, precision) instead of at c in {1, 4}.
    Basis: D_act(B) is A at ĉ_B (spec sec. 2) and the error budget above is that of R(B) [doc]; the registered rule 6
    output put ĉ at 1/4 in every whole-model cell [data]; rule 2 as written gave no value [doc]. Claude saw the values at
    c = 1/4 before the decision (spec sec. 18). Rule 1 stays fp32 from the cost job and is not re-evaluated.
  - Rule 2's sizes are 1,024, 2,048, 4,096 and 8,192 (E_sel holds 8,192 sequences, spec sec. 3 [doc]); if none
    reaches σ_part, |E| = 8,192 and the shortfall is recorded.
  - Rule 6 is replaced, for the scored runs, by the ĉ scan's R-C1 (the range of C) and by the sec. 9 pre-registration
    (the spacing of C, from the worst-case losses checked by R-C4''; spec sec. 18.1).
  - Rules 4, 5, 7 and 8 are unchanged.

### Cost
- Per job: estimate 2.00 GPU-h (1.9916 rounded up), cap 3.00 GPU-h (1.5 x), `--time 03:15:00`; four jobs: estimate
  8.00 GPU-h = 16.00 SU, caps 24.00 SU (`probe_9a_runs.py plan`; Claude Code's DRY_RUN with stand-ins, 2026-10-22,
  commit `cee5fac`; its constants are 【推測】, spec sec. 6 and 13; recomputed after sec. 16 by the code).
- Charged to protocol sec. 13.1 "Checkpoint と state 介入" (180 GPU-h = 360 SU); `probe_9a_submit.sh` refuses a row
  total above 360 SU. Budget layer 1 (spent + running caps + planned caps + reserve 295 SU <= remaining, from
  `projects`) is checked in the chat before the submission.

### What this job cannot show
- Nothing about H1-H3: pilot checkpoints (P5 with untuned 1x-centre LRs), 8 + 8 probes per B, three B.
- Probes are not training runs (protocol sec. 12.1); the probes of one checkpoint share its state.
- The 90% checkpoint of protocol sec. 9 is not measured (only 25% and 50% of the 8x horizon, and two early R1
  checkpoints): |E|, the precision and the probe counts at 90%, where the one-step signal may be smaller, are
  extrapolated from these checkpoints 【推測】.
- The deterministic-mode cost of a probe on a checkpoint made without `--deterministic` (meaning (ii) above) is
  inferred from the R1 checkpoints, not measured on such a checkpoint.

### Prerequisites before the submission
- [ ] merged and pushed; pulled on Bridges-2 with no job running from this tree; `git fsck` clean
- [ ] `probe_9a_submit.sh` with `DRY_RUN=1` on a login node: the check-only mode passes for the four methods
- [ ] no null in the required ledger fields (checked by `probe_9a.py` before the first probe)
- [ ] budget layer 1 in the chat

## Cost and variance job: results (commit `f1f4884`; analysis at `8d6e93c`)

Sources: sacct and the copy `logs/exp02_probe9A/j49668578`-`j49668581` (Mac; MANIFEST SHA-256 `ff701fe2…`,
`da448c90…`, `163f2845…`, `14bf4402…`, equal to Bridges-2); `logs/exp02_probe9A/costs_only.json` (SHA-256
`8a3f699c…98b3`, `--costs-only`). The rows were read only through the analysis (reading rule). Numbers checked by an
independent reviewer (agentId `aa226099c485c8f5c`) against the JSON.

### Runs and checks
| Job | Method | State | Elapsed | Node |
|---|---|---|---|---|
| 49668578 | AdamW | COMPLETED 0:0 | 01:25:14 | w005 |
| 49668579 | SOAP | COMPLETED 0:0 | 01:25:14 | w010 |
| 49668580 | Muon | COMPLETED 0:0 | 01:24:16 | w010 |
| 49668581 | KL-SOAP | COMPLETED 0:0 | 01:24:21 | w010 |

- 5.651 GPU-h = 11.30 SU (sacct, elapsed x 2), 0.71 of the estimate 16.00 SU; no cap reached.
- Every step exited 0 (GPU T2 at 350 and 375, process 2, process 1); V8 0 lines; 20 of 20 checkpoints read; no
  non-finite value; 224 HVPs, none failed.
- Validity criterion 1 (process 2): GPU T2, V3 and V4 bitwise for all four methods. Criteria 2-4: met.
- V4 in the default mode (process 1): exactly 0 at all 40 values (8 checkpoints; E_sel, E_eval in bf16 and fp32, E_big
  in fp32); so no B is flagged `below_noise_floor` (the flag needs |mean A| < 2 x the floor, impossible at 0).

### Deterministic against default mode (for P6 E9; medians, process 2 / process 1; different checkpoints of one model)
- Gradient, refresh-matched (R1 u = 350 against P5): B = 16 1.55-1.75x, B = 256 1.81-1.83x; without a refresh (R1
  u = 375 against P3 u = 128, B = 256): 1.74-1.85x.
- Optimizer step at a refresh (SOAP, KL-SOAP): 1.07x (0.247 vs 0.230 s, 0.243 vs 0.227 s); without a refresh: SOAP
  1.27x, KL-SOAP 1.17x, AdamW and Muon 1.0x.
- Gradient + step: B = 16 1.12-1.71x and B = 256 1.45-1.81x refresh-matched; B = 256 without a refresh 1.73-1.83x.
- Baseline evaluation per sequence (E_sel; process 2 index 2, process 1 both indices): bf16 2.20-2.23x
  (0.00068-0.00069 vs 0.00031 s), fp32 0.98-0.99x (0.00182-0.00183 vs 0.00184-0.00186 s).
- HVP on 16 sequences: 1.01-1.02x (0.480-0.483 vs 0.474-0.476 s; the first call 2.59-2.64 s).
- V3 in the default mode (largest relative difference of Δ per method): AdamW 4.3e-4, SOAP 9.7e-4, KL-SOAP 4.4e-3,
  Muon 2.4e-2, varying by checkpoint (Muon B = 16: 0.024 at u = 10,220, 1.5e-5 at u = 5,110); 0 in deterministic mode.

### Times and memory (process 1, per full checkpoint)
- Wall 2,226-2,276 s (estimate 45 min); evaluation per sequence bf16 0.00031 s, fp32 0.00184-0.00186 s; gradient at
  B = 16,384 15.3-15.5 s; HVP 0.474-0.476 s per probe; peak GPU memory 11.8-12.6 GB.

### README rules as registered (c in {1, 4})
| Rule | Result |
|---|---|
| 1 precision | bf16 fails (a) (up to 0.715 > 0.0125) and (b) (up to 0.668 > 0.25): fp32 |
| 2 \|E\| | standard error over E / D-infinity up to 0.702 at 1,024; no listed size reaches 0.0289: no value |
| 3 probes | se_at_128 / D-infinity up to 2.15: 128 with a shortfall |
| 4 n_ref | relative standard error up to 0.0043 (whole model, fp32): 8 |
| 5 s_max, δ | 0.029, 0.082 |
| 6 C | whole model: ĉ = 1/4 (lower end) in 40 of 40 cells per precision: add 1/16. w1: ĉ = 16 (upper end) in 22 of 40; qkv: at neither end |
| 7 V3 tolerance | 10 x 0.0242 (Muon) = 0.242 |
| 8 curvature | 0 HVP failures, 0.6-0.8% of a checkpoint, peak 12.1 GB: HVP |

- At c = 1/4 (= ĉ), shown before the decision of 08:41 EDT: bf16 fails rule 1 there too; standard error over E up to
  0.0417 at 1,024 (2,048 projects to 0.0295 > 0.0289, so 4,096); se_at_64 / D-infinity up to 0.0269 (SOAP u = 5,110,
  B = 16).

### What the results show and do not show
- Show: the code ran on the GPU as checked on the CPU (bitwise in deterministic mode, all checks passed); the cost of
  each part; that deterministic mode slows gradients ~1.8x and bf16 evaluation ~2.2x but not fp32 evaluation or the
  HVP; that the default mode repeats L_E(w) exactly within a process and Δ to within 4e-4 (AdamW) to 2.4e-2 (Muon);
  that for the whole model, in every cell, the mean A of the selection probes on E_sel is largest at c = 1/4, the
  lowest value of C.
- Do not show: anything about H1-H3 (R(B), D_act and D-infinity were not read); where ĉ lies below 1/4 (under a
  concave quadratic, A(1/4) > A(1) only implies c* < 0.625); the noise at the true ĉ; the costs at 1x or at 90% of
  the horizon; the deterministic cost of probing a checkpoint made without `--deterministic` (sec. 19 measures it).

## ĉ scan (spec 9-1 sec. 18.1): setup

Committed before the submission (CLAUDE.md sec. 4.1). Every setting with its basis: spec 9-1 sec. 18.1.

- Purpose: measure the two inferences of the decision of 08:41 EDT: (6) where ĉ (whole model, fp32) lies and whether
  the noise-to-D-infinity ratios at the true ĉ are no larger than at c = 1/4; (7) the between-probe spread at ĉ with
  15 df instead of 7 (a re-estimate, not a test).
- Expectations, not criteria 【推測】: ĉ between 1/16 and 1/4; the ratios at ĉ at most those at 1/4.
- Changed: C = {1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1}; B in {8, 16, 256, 4096}; 16 + 16 probes per B. Fixed: P5 8x
  B = 256 checkpoints at updates 5,110 and 10,220 of each method; B_ref 16,384 and 8,192 with n_ref = 8; fp32; whole
  model only; |E_sel| = |E_eval| = 1,024 and the held-out probes of B = 256 at c = 1/16 also on 8,192 sequences; no
  G, no HVP, no `wd_off`; process 1 only (the run's mode); `scripts/` and `third_party/` equal to `f54abb7`,
  `probe_core.py` equal to `f1f4884`; one H100 per job.
- Metrics: the pooled outputs (i)-(v) of spec sec. 18.1 (no value per B, per c or per checkpoint), times, checks.
- Reading rules, fixed now (σ_part = 0.0289):
  - R-C1 (the range of the scored C, whole model): powers of 2 from min ĉ / 4 to max ĉ x 4 over all read cells; the
    spacing within it is set in the sec. 9 pre-registration. If a cell has ĉ at 1/64, the range extends two factors of
    4 further down and "ĉ not located" is recorded; at 1, the same upwards. [judgement: one factor of 4 of margin;
    ĉ also moves with the learning-rate multiplier of the scored checkpoint 【推測】]
  - R-C2 (|E| and probes): README rules 2 and 3 as revised, evaluated with the scan at the ĉ of each cell; the
    1/√|E| projection is multiplied by max(1, the largest measured / projected ratio at 8,192). Rule 3: 64 if
    se_at_64 / D-infinity ≤ σ_part at every cell, otherwise 128 if se_at_128 / D-infinity ≤ σ_part at every cell,
    otherwise 128 with the shortfall. The cost job's c = 1/4
    values are kept for comparison only. [doc, calc]
  - R-C3 (inference 6): "supported" if, in every cell with ĉ ≠ 1/4, the value at ĉ is at most the value at c = 1/4 (the
    same probes, E and D-infinity) for se_at_64 and for the standard error over E; otherwise "not supported", with the
    counts; "not applicable" if no cell has ĉ ≠ 1/4. No setting follows from R-C3. [doc]
  - R-C4'' (decided 09:31 EDT; it replaces an R-C4 of 09:07 that would almost surely have given one answer before any
    measurement, and an R-C4' of 09:22 without a criterion; spec sec. 18.1): per cell, a quadratic A(c) = α c − β c² / 2
    is fitted to the grid maximum and its two neighbours, and the one remaining degree of freedom gives
    z = (residual contrast) / (its bootstrap standard error over probes and E together; grid-B cells only). The
    quadratic model is "supported" if at least 80% of the cells have a fit and at most 10% of the fitted grid-B cells
    have |z| > 2 [judgement].
    Supported: the sec. 9 pre-registration chooses the spacing of C from the worst-case losses (36% at factor 4, 11.1%
    at factor 2, 2.9% at factor √2; a relative loss δ in D changes R by about R (δ_ref − δ_B)) and the cost. Not
    supported: factor √2. Also reported: the largest loss of the grid value selected on E_sel against the fitted
    maximum. A fit-based choice of c is recorded as a candidate for the sec. 9 pre-registration. [calc 【推測】]
- Validity: V1, V2, V5 (flags its B), V7, V8; V3 within 0.242 (rule 7). A failed V1, V2, V7, V8 or V3: that checkpoint
  is not read.
- Cost: from `probe_9a_runs.py` (cap = 1.5 x the estimate); with the code's constants ~1.67 GPU-h per job, ~13.4 SU in
  all, caps ~20.1 SU 【推測】 (independent reviewer's run of the estimator); charged to protocol sec. 13.1 "Checkpoint と state 介入" (11.30 SU used). Budget layer 1 in the chat.
- Cannot show: anything about H1-H3; ĉ for the matrix targets (w1 had ĉ at the upper end in 22 of 40 cells of the cost
  job: if the scored runs measure matrices, their C is extended upwards from that, unmeasured); ĉ at 1x or at 90% of the
  horizon.

## Deterministic-probe check (spec 9-1 sec. 19, for P6 E9-(ii)): setup

Committed before the submission. Every setting with its basis: spec 9-1 sec. 19.

- Purpose: (a) whether probes on default-mode checkpoints, computed in deterministic mode, repeat bit for bit with V4 =
  0; (b) whether the Δ of the same probe differs between the two modes by more than the default mode's own spread;
  (c) the time of each part in both modes on the same checkpoint.
- Expectations, not criteria 【推測】: (a) yes; (b) larger than the spread for SOAP, KL-SOAP and Muon (TF32 off changes
  fp32 matrix products in their steps); (c) gradients ~1.8x, fp32 evaluation ~1.0x.
- Fixed: P5 8x B = 256 checkpoints at updates 5,110 and 10,220 of each method; B in {16, 256, 4096}, probes 0-3 of each
  B, each computed twice per mode; L_E(w) twice on 256 sequences of E_sel in bf16 and fp32; process D (deterministic)
  then process N (the run's mode); no GPU T2.
- Metrics: per method and checkpoint: D's V3 (bitwise or not) and V4; N's repeat differences; the D-against-N relative
  difference of Δ (whole model, block 3 `qkv`, `w1`); the time of the gradient, the step and the evaluation per
  sequence in each mode.
- Readings, fixed now: R-D1 (every D repeat bitwise and V4 = 0) and R-D2' of spec sec. 19, per B (ρ = median of the
  8 D-against-N differences / median of the 4 N repeat differences of that B, with b / s = sqrt(2 ρ² − 1); ρ ≤ 1.2
  "within the default spread", 1.2 < ρ < 2 "undetermined", ρ ≥ 2 "systematic difference"; a zero N spread gives
  "identical" or "systematic difference"; the summary is the most severe label over B and targets). No setting
  follows; P6 E9 decides.
- Validity: V1, V2, V7, V8 as in spec sec. 5 (V5 flags its probe); a V3 or V4 failure in D is an outcome, not a stop.
- Storage: 96 Δ files of 133.8 MB (12.85 GB) on Ocean under the job's output folder; kept until the record is
  committed; deleting them would need the user's decision (CLAUDE.md sec. 3), otherwise they are archived.
- Cost: from the code; Claude's estimate ~0.6 GPU-h per job, ~5 SU in all, caps ~7 SU 【推測】; the same row.
- Cannot show: anything about H1-H3; whether a deterministic probe changes D_act or R(B) (only Δ is compared).

## ĉ scan: results

Jobs 49697033 (adamw, w005), 49697035 (soap, w002), 49697036 (muon, w002), 49697038 (klsoap, w005), commit `d4adbfa`,
2026-10-23 16:42-18:34 EDT; all COMPLETED 0:0; `checks passed`, process 1 exit 0, `complete`, `not_run` empty in
every job; V8 0. Elapsed 5,537 + 5,620 + 5,380 + 5,266 = 21,803 s = 6.056 GPU-h = 12.11 SU (sacct, elapsed x 2;
estimate 4 x 1.6664 GPU-h = 13.33 SU, 0.91 of it; caps 20.08 SU, none reached). Row "Checkpoint と state 介入":
12.78 + 12.11 = 24.89 SU. Copy `logs/exp02_probe9A_scan/j<jobid>/` (8 files each: sacct, Slurm log, process 1 json
and log, 2 ledgers, 2 rows; MANIFEST SHA-256 daee5e96…6f57, b279fc17…f32b, ac61694a…53cc, d2b766f8…20c9, equal on
Bridges-2, in the Mac's temporary folder and in `logs/`). `--costs-only --scan` at main `3ea722c` (analysis code equal
to `d4adbfa`): 8 of 8 checkpoints read, exit 0; `logs/exp02_probe9A_scan/scan.json` SHA-256 `df76ffde…1fa8`. The rows
were read only through the analysis (reading rule); without them the numbers were checked for internal consistency,
not recomputed. The readings were recomputed from `scan.json` by an independent reviewer (agentId
`adbf5b234d40ec2c4`): no difference.

- Checks: `not_read`, `missing_processes`, `job_failures`, `nonfinite_fields` empty; 32 grid-B cells (8 checkpoints x
  B in {8, 16, 256, 4096}) and 16 reference cells (8 x 2 sizes), `cells_excluded` 0 (no V5 exclusion); V3 largest
  0.0304 (Muon u5110, B = 8 and the checkpoint repeat; the cost job's largest was 0.0242), within 0.242; V4 0 on E_sel,
  E_eval and E_big at all 8 checkpoints; no clip fired, no non-finite value.

| Output or reading (σ_part = 0.0289) | Value | Result |
|---|---|---|
| (i) ĉ over all 48 cells | smallest 1/16, largest 1/2; 0 cells at 1/64, 0 at 1 | ĉ located inside C |
| R-C1 range of C | 1/16 / 4 to 1/2 x 4 | **1/64 to 2** (8 powers of 2); "ĉ not located" not recorded |
| (ii) at ĉ: se_over_E (1,024) / D-infinity, max over grid B and reference | 0.0601 | |
| (iii) measured / projected at 8,192 (B = 256, c = 1/16), max over 8 checkpoints | 1.184 | |
| R-C2 rule 2, \|E\| | projected with the factor 1.184: 0.0504 (2,048), 0.0356 (4,096), 0.0252 (8,192) | **8,192**, no shortfall (0.0252 / 0.0289 = 0.87; without the factor 4,096 still fails, 0.0301) |
| R-C2 rule 3, probes | at ĉ: se_at_64 / D-infinity max 0.0120 (se_at_128 0.0085) | **64** held-out (and 64 selection), no shortfall |
| R-C3 (inference 6) | 1 cell with ĉ = 1/4, 47 without; value at ĉ ≤ value at 1/4: se_at_64 in 11 of 31 grid-B cells, standard error over E in 11 of 47 cells | **not supported** (no setting follows) |
| R-C4'' (quadratic model) | fit in 48 of 48 cells (32 grid B + 16 reference; no end, β ≤ 0 or c* outside); \|z\| > 2 in 24 of 32 fitted grid-B cells (75%); largest loss_sel 0.209; 2,000 resamples, seed 20261023 | **not supported** (≥ 80% fitted holds, ≤ 10% with \|z\| > 2 fails) |

- What follows for the sec. 9 pre-registration, as registered (README rules as revised, R-C1, R-C2, R-C4''): C from
  1/64 to 2 with factor √2 between values (15 values [calc]); |E_sel| = |E_eval| = 8,192; 64 selection and 64 held-out
  probes per B; fp32 (rule 1, cost job); the worst-case loss table (36%, 11.1%, 2.9%) does not apply. The cost of these
  settings is not yet estimated; against this scan, each evaluation has 8 x the sequences and C has 15 values instead
  of 7 【推測: larger, not computed】.
- Times (ledger, per checkpoint, process 1; the u = 5,110 checkpoint ran first in every job): wall 2,536-2,875 s
  against the code's 2,677.5 s (0.95-1.07); evaluation (`eval_s` + `big_eval_s`) 2,189-2,237 s against 2,175 s
  (1.01-1.03; 77-87% of the wall); gradient 323-328 s at the second checkpoint against 349 s, 354-426 s at the first
  (the excess equals the extra warm-up gradient time of the first checkpoint 【推測: the compile】); load + step 11-14 s
  (AdamW, Muon) and 63-66 s (SOAP, KL-SOAP) against 120 s; outside the checkpoints plus the untimed rest 46-342 s per
  job against the code's 710 s (first compile 644 + 2 x 33). The first job on each node (adamw w005, soap w002) was
  slow in the untimed rest (185-188 s at the first checkpoint) and the later ones fast (16-73 s), as in the
  deterministic-probe check 【推測: node-local caches, not measured】. Peak GPU memory 11.6-12.4 GB.

What the results show and do not show:
- Shown: on the P5 8x B = 256 checkpoints (updates 5,110 and 10,220), whole model, fp32, the selected ĉ lies between
  1/16 and 1/2 in every grid-B and reference cell, not at an end of C; at ĉ, |E| = 8,192 and 64 probes per B reach
  σ_part; the quadratic A(c) = α c − β c² / 2 fitted to the grid maximum and its two neighbours departs significantly
  from the data in 75% of the grid-B cells; the evaluation term of the cost estimate matches the measured time.
- Not shown: anything about H1-H3 (R(B), D_act and D-infinity were not read); ĉ per B, per c or per checkpoint (not
  written, blinding); whether inference (6) fails for cells with ĉ below 1/4 in particular (R-C3 pools cells above and
  below 1/4, and the split is not written); how large the departure from the quadratic is in loss (R-C4'' tests its
  significance; the largest loss_sel 0.209 mixes the departure with the selection noise on E_sel, which this output
  does not separate); ĉ for the matrix targets, at 1x or at 90% of the horizon; the cost of the sec. 9 settings.
  Not checked by Claude (the rows were not opened): that every micro-batch of E has the same size and that the E_big
  probes are the held-out probes of B = 256 (the code assumes both, `probe_9a_analysis.py` 663 and 739-742; noted by
  the independent reviewer).

## Deterministic-probe check: results

Jobs 49692885 (adamw), 49692887 (soap), 49692888 (muon), 49692889 (klsoap), commit `d4adbfa`, 2026-10-23 13:37-14:03
EDT; all COMPLETED 0:0; processes D and N exit 0, `complete`, `not_run` empty; 16 of 16 checkpoints with probe 12,
repeat 12, baseline 2 rows; V8 0; no "no D", no non-finite value, no clip fired; refresh as expected (SOAP and KL-SOAP
at both updates, a multiple of 10). Elapsed 2,659 s in all = 0.739 GPU-h = 1.48 SU (estimate 6.96 SU). Copy
`logs/exp02_probe9A_det/j<jobid>/` (38 files each, MANIFEST SHA-256 aed0aecb…d4d2, 139ae738…7b00, 4b882782…4c1d,
e966322e…54d1); `--det` at `b922bd7` (analysis code equal to `d4adbfa`): 16 of 16 read, exit 0,
`logs/exp02_probe9A_det/det.json` SHA-256 `0dea0b32…de01`. Only Δ differences, V3, V4 and times were read (reading
rule of spec sec. 19).

- R-D1: **holds** ("repeats"): every D repeat bitwise (12 of 12 per checkpoint, maximal relative difference 0) and D's
  V4 = 0 (bf16 and fp32) at all 8 checkpoints. Expectation (a) met. N's V4 is also 0 at all 8 (as in the cost job).
- R-D2' (per method, checkpoint, B and target): **"systematic difference" in all 72 cells**; per method and checkpoint
  the summary label is "systematic difference" for all 8. Smallest ρ 2.12 (KL-SOAP u5110 B 4,096 `qkv`); Muon's ρ
  2.24-3.56 except B = 16 at u10220 (28.9; `qkv`, `w1` ∞).

| Method | median ‖Δ_N − Δ_D‖ / ‖Δ_N‖, whole model, B = 16 / 256 / 4,096 (u5110; u10220) | median N spread, same | ρ range (whole) |
|---|---|---|---|
| AdamW | 1.0e-2 / 5.2e-3 / 2.1e-3; 1.1e-2 / 5.7e-3 / 2.4e-3 | 5.0e-8 / 2.9e-4 / 1.1e-4; 7.8e-6 / 3.1e-4 / 1.1e-4 | 18.2-2.0e5 |
| SOAP | 1.2e-2 / 5.1e-3 / 1.8e-3; 1.2e-2 / 5.2e-3 / 1.8e-3 | 1.3e-3 / 7.7e-4 / 4.6e-4; 2.5e-4 / 8.6e-4 / 4.4e-4 | 3.83-48.3 |
| Muon | 6.3e-2 / 5.4e-2 / 4.0e-2; 6.5e-2 / 5.6e-2 / 4.2e-2 | 2.3e-2 / 2.1e-2 / 1.6e-2; 2.3e-3 / 2.1e-2 / 1.6e-2 | 2.57-28.9 |
| KL-SOAP | 1.5e-2 / 7.2e-3 / 2.3e-3; 1.5e-2 / 7.5e-3 / 2.5e-3 | 1.1e-3 / 1.2e-3 / 6.5e-4; 2.4e-3 / 1.3e-3 / 6.4e-4 | 3.59-13.1 |

- Robustness, not a registered reading: the median D-against-N difference is at least 2.04 times the **largest** N
  spread of its cell in all 72 cells; at B = 16 every probe's smallest D-against-N difference exceeds every N spread of
  its checkpoint. Expectation (b) (larger than the spread for SOAP, KL-SOAP, Muon) met; AdamW, for which no expectation
  was stated, also differs systematically.
- Consistency with the cost job (same checkpoints, its one default-mode V3 repeat per B; which probe it used is not checked here): at B = 256 and 4,096 the N spreads
  agree within a factor of 1.4 for every method; at B = 16 the N spread varies between probes by up to six orders of magnitude
  (1.1e-8 to 2.6e-2; e.g. Muon u10220: 2.5e-2, 2.8e-3, 1.1e-8, 1.7e-3), so the cost job's single B = 16 value is one
  draw of it.
- Times (D / N, medians of probe and repeat rows; warm-up excluded): gradient 1.79-1.85 at B = 256 and 4,096 for every
  method, 1.19-1.74 at B = 16; gradient + step at a refresh (SOAP, KL-SOAP) 1.08-1.13 (B 16), 1.45-1.47 (B 256), 1.76
  (B 4,096), Muon 1.40 / 1.78 / 1.80, AdamW 1.71-1.72 / 1.81 / 1.79; evaluation per sequence bf16 2.18-2.22, fp32
  0.96-0.98. Expectation (c) met; the same ranges as the cost job.
- Wall time against the estimate (ledger): the gradient term matched (u10220: D 60.2-60.8 s against 66.2 s, N
  34.1-34.4 s against 35.8 s); the non-gradient constants were too large (first compile 25-92 s against 644 s; load
  1.4-4.3 s against 120 s; D's first-checkpoint untimed rest 255-279 s on the first job of a node, 8 s on the later
  ones and ≤ 8.5 s at every second checkpoint, against 370 s per checkpoint). The first job on each node (adamw w005,
  soap w004) was slow and the later one fast (klsoap w005, muon w004); node-local caches (inductor at
  `/var/tmp/torchinductor_ihasegaw`, the page cache of the same seed-101 sequences) are the likely cause 【推測】, not
  measured.

What the results show and do not show:
- Shown: on these pilot checkpoints, deterministic probing of default-mode checkpoints repeats bit for bit, and its Δ
  differs from the default-mode Δ of the same probe by 0.18-6.5% (medians; relative, whole model), at least about 2 times the
  default mode's own spread, for every method, checkpoint, B and target.
- Not shown: the effect on A(c), D(B), R(B) or B90 (not read, spec sec. 19 reading rule); which mode's Δ is closer to
  the run's own step beyond "N is the run's mode"; the cause of the difference (TF32, kernel choice or summation order
  are not separated by this design); P5 pilot checkpoints only, 4 probes per B. No setting follows from R-D1 or R-D2'
  (spec sec. 19); P6 E9 decides.
