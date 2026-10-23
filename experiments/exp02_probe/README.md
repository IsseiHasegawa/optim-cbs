# exp02 probe: one-step probes from a fixed checkpoint state (protocol sec. 9A)

Status: the cost and variance job is set up (2026-10-23); not submitted yet.

- Spec: `specs/exp02/9-1_probe_core_9a.md` (track B T1; decided 2026-10-22; reviews in sec. 10-15).
- Code: this folder (`probe_core.py`, `probe_9a.py`, `probe_9a_runs.py`, `probe_9a.sbatch`, `probe_9a_submit.sh`,
  `probe_9a_analysis.py`), tests `tests/test_probe_core.py`, `tests/test_probe_9a_jobs.py`, `tests/test_probe_9a_analysis.py`.
- Names (spec sec. 8 Q6): ledger `experiment = exp02`, `role = probe`; W&B entity `hasegawa01-allegheny-college`,
  project `soap-cbs`, group `exp02-probe-9A`, `job_type = probe`, run
  `exp02-probe-9A_<method>_B<run B>_ot<OT>_s<seed>_u<u>_j<job id>`; Slurm job `exp02-probe-9A-<method>`; outputs
  `$PROJECT/exp02/probe9A/<job id>/`.
- The scored sec. 9 / 10 experiments are pre-registered separately (after P6 E8-E10 and the H2 wording). This page
  holds the cost and variance job only.

## Cost and variance job (spec 9-1 sec. 6): setup

Written and committed before the submission (CLAUDE.md sec. 4.1; protocol sec. 6, 7.2, 12.2).

### Purpose
- Protocol sec. 9 (first paragraph) asks for a cost estimate on 1-2 pre-specified matrices and a whole-model
  actual-loss probe before every layer and condition is measured. This job is that estimate: the time and memory of
  each part, and the variance components that set the probe counts, |E|, C, B_ref, n_ref, delta, s_max, the V3
  tolerance, the evaluation precision and the curvature method of the pre-registration 【pilotで確定】.
- It also measures the deterministic mode (process 2) for P6 E9 ("sec. 9 / 10 in deterministic mode?").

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
- The two processes run different checkpoints (process 2: R1, 1x, B = 64; process 1: P5, 8x, B = 256; the same
  model), so their time ratio is approximate, per probe at the same B (16 and 256) 【推測】.

### Checkpoints (all present, the user's Bridges-2 listing of 2026-10-22 20:10 EDT)
| Process | Checkpoint | Updates u |
|---|---|---|
| 2 (deterministic, train.bin by memmap) | P3-C7 job 1 (49578771) R1, four methods | 350, 375 |
| 1 (the run's mode, train.bin in memory), full | P5 8x B = 256: AdamW 49564985, SOAP 49564989, Muon 49564998, KL-SOAP 49565006 | 5,110 and 10,220 |
| 1, timing only (non-refresh step) | P3 round 2, 1x B = 256: 49499450-49499453 | 128 |

### Metrics
- Times per part (load, gradient and step by refresh, evaluation per sequence and precision, curvature, warm-up and
  compile, reset), peak memory per checkpoint and of the HVP; the job's SU from sacct (elapsed x 2).
- Between-probe variance per B and the standard error at 64 and 128 probes; the paired standard error over E; bf16 −
  fp32 on the same probes; native − `wd_off`; the noise floor (V4); D_act, D-infinity, R(B) and the outcome class at
  the three B (descriptive only); u^T H u with its kind; the HVP trial of process 2.
- The validity checks V1-V8 and GPU T2.

### Validity criteria (fixed now; spec sec. 5, 6, 13 E, 14 S1 and S3 A)
1. Process 2: both GPU T2 `train.py` runs exit 0 and the probe's weights equal their `final.pt` bit for bit at
   u = 350 and 375; V1 and V2 pass; every repeat is bitwise equal (V3); the two L_E(w) are equal (V4 = 0) in bf16 and
   fp32. A failure stops process 2 (exit 3) and process 1 does not start; no number of this job is then used for the
   pre-registration, and the cause is isolated before anything else runs.
2. Process 1, per checkpoint: V1 and V2 at every load, no non-finite state, V7 (no sample in two roles, the pool
   disjoint from the run's consumption), V8 (no `torch._dynamo hit config` line). A checkpoint that fails any of them
   is not read by the analysis (`not_read`) and its numbers are not used.
3. Flags, not stops: a non-finite probe value (V5, its B flagged), clipping (V6), `below_noise_floor` (V4).
4. The cap: a checkpoint stopped by the cap (`stopped_cap`) and the checkpoints that never started are reported, not
   read, and not rerun without a new decision.
5. Recorded, not criteria: the HVP trial of process 2 (success or the exception, seconds, peak memory) and HVP
   failures in process 1 (`hvp_error`, then the finite difference `hessian_fd` with `--fd-eps 1.0`, spec sec. 15).
- Immediate stops (CLAUDE.md sec. 8): NaN/Inf in the state, a state-restore mismatch (V1, V2), data duplication (V7),
  an implementation inconsistency (GPU T2). A result that disagrees with an expectation above is not a reason to stop.

### Cost
- Per job: estimate 2.00 GPU-h (1.9916 rounded up), cap 3.00 GPU-h (1.5 x), `--time 03:15:00`; four jobs: estimate
  8.00 GPU-h = 16.00 SU, caps 24.00 SU (`probe_9a_runs.py plan`; Claude Code's DRY_RUN with stand-ins, 2026-10-22,
  commit `cee5fac`; its constants are 【推測】, spec sec. 6 and 13).
- Charged to protocol sec. 13.1 "Checkpoint と state 介入" (180 GPU-h = 360 SU); `probe_9a_submit.sh` refuses a row
  total above 360 SU. Budget layer 1 (spent + running caps + planned caps + reserve 295 SU <= remaining, from
  `projects`) is checked in the chat before the submission.

### What this job cannot show
- Nothing about H1-H3: pilot checkpoints (P5 with untuned 1x-centre LRs), 8 + 8 probes per B, three B.
- Probes are not training runs (protocol sec. 12.1); the probes of one checkpoint share its state.

### Prerequisites before the submission
- [ ] merged and pushed; pulled on Bridges-2 with no job running from this tree; `git fsck` clean
- [ ] `probe_9a_submit.sh` with `DRY_RUN=1` on a login node: the check-only mode passes for the four methods
- [ ] no null in the required ledger fields (checked by `probe_9a.py` before the first probe)
- [ ] budget layer 1 in the chat

## Cost and variance job: results
(after the job)
