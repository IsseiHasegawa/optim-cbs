# exp02 probe: one-step probes from a fixed checkpoint state (protocol sec. 9A)

Status: the cost and variance job is set up (2026-10-23; revised before any submission by spec 9-1 sec. 16); not
submitted yet.

- Spec: `specs/exp02/9-1_probe_core_9a.md` (track B T1; decided 2026-10-22; reviews in sec. 10-16).
- Code: this folder (`probe_core.py`, `probe_9a.py`, `probe_9a_runs.py`, `probe_9a.sbatch`, `probe_9a_submit.sh`,
  `probe_9a_analysis.py`), tests `tests/test_probe_core.py`, `tests/test_probe_9a_jobs.py`, `tests/test_probe_9a_analysis.py`.
- Names (spec sec. 8 Q6): ledger `experiment = exp02`, `role = probe`; W&B entity `hasegawa01-allegheny-college`,
  project `soap-cbs`, group `exp02-probe-9A`, `job_type = probe`, run
  `exp02-probe-9A_<method>_B<run B>_ot<OT>_s<seed>_u<u>_j<job id>`; Slurm job `exp02-probe-9A-<method>`; outputs
  `$PROJECT/exp02/probe9A/<job id>/`.
- The scored sec. 9 / 10 experiments are pre-registered separately (after P6 E8-E10 and the H2 wording). This page
  holds the cost and variance job only.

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

## Cost and variance job: results
(after the job)
