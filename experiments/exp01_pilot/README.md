# exp01 pilot — P1: correctness and GPU paths

Status: P1 pre-registration, committed by the user in `cad85c0` (branch `feat/1-2-p1-jobs`, 2026-10-13) before any
P1 job (CLAUDE.md sec. 4.1); drafted by Claude in the chat, every setting and criterion decided by the user in the chat
the same day. This Status line was corrected in a later commit: in `cad85c0` it still read "DRAFT ... Not committed
yet." because Claude copied the file into the repository before editing the line. No setting or criterion has changed
since `cad85c0`.
This page covers the whole pilot (P1-P6, protocol sec. 6); only P1 is pre-registered so far.

Labels: 【決定】 decided by the user, 【提案】 proposal not yet approved, 【未確認】 not verified, 【参考値】 older code/settings.

## P1: setup

### Purpose
Check, on the H100, that the code the pilot and the main runs use is correct (protocol sec. 6.1) and that the
GPU-only paths work: compile, bf16, TF32, CUDA RNG, KL-SOAP on the GPU, git on a compute node, a non-test run
from a clean tree, run-to-run reproducibility on the GPU (handoff 2026-10-13 sec. 4 "not checked yet").
P1 tests none of H1-H3. It is a precondition for every experiment that tests them: sec. 9 restores and branches
from checkpoints, and sec. 13.3 makes a state-restore mismatch or an implementation inconsistency a stop condition.

### Variable changed / conditions held fixed
- Changed between runs: the optimizer (AdamW, SOAP, Muon, KL-SOAP); in 1-D the per-step diagnostics (on / off);
  in 1-C nothing (a repeat of the same configuration).
- Fixed: commit (main at submission; code as `447a0d0`), data `test_small` (1,965 sequences x 1,024 tokens),
  model (train.py defaults, P = 33,460,992), global batch B = 16, micro-batch 16, seed 101 (seed role development),
  H100 (`--gpus=h100-80:1`, GPU-shared), Python env `$PROJECT/envs/soap`.

### Jobs and runs 【決定 2026-10-13】
| Job | Check | Runs | Settings |
|---|---|---|---|
| J1 | 1-A | `scripts/check_correctness.py`: per optimizer cont_a, cont_b, part, resumed, accum (5 runs) + gradient comparison, 4 optimizers | `--optimizers adamw soap muon klsoap --lrs 1e-3 3e-3 0.02 3e-3`, `--k 15` (30 steps), `--global-batch 16 --micro-batch 16` (accum run: 4), `--child-cap-gpu-hours 0.05` (spec 1-1), `--wandb-group exp01-pilot-P1-r1`, FP32, deterministic, no compile (fixed by the script), role test |
| J2 | 1-B, 1-C, 1-D | 10 runs in one job (one node), in this order: adamw r1, adamw nodiag, adamw r2, soap r1, soap r2, muon r1, muon r2, klsoap r1, klsoap nodiag, klsoap r2 【決定 2026-10-13: order】 | `--role pilot --seed 101 --seed-role development --global-batch 16 --micro-batch 16 --max-steps 100 --horizon-ot 1 --eval-divisions 2000 --warmup-steps 20 --save-final`, bf16, compile on, TF32 on (train.py defaults), `--diag-every 1` (nodiag: `--diag-every 0`), `--run-tag r1/r2/nodiag`, `--cap-gpu-hours 0.25`, LR as in J1 (Muon aux LR = 0.02 x 0.015) |

- J1 and J2 are submitted at the same time (handoff 2026-10-11 sec. 5: parallel within a stage). If J1 fails,
  J2 is kept, tagged and repeated after the fix (CLAUDE.md sec. 3).
- W&B: entity `hasegawa01-allegheny-college`, project `soap-cbs`, group `exp01-pilot-P1-r1`;
  run name `exp01-pilot-P1-r1_<method>_B16_ot1_s101_j<jobid>_<tag>`. Ledger: `experiment=exp01`, `role=pilot`
  (J2) / `role=test` (J1 child runs).
- KL-SOAP LR 3e-3: same as SOAP (handoff 2026-10-11 D9-5 expects the same scale 【推測】). P1 needs a decreasing
  loss, not a tuned LR.
- Warmup W = 20: the starting proposal of D4-1. With `--measure-skip 20` (default) the timing uses steps 21-100.

### Evaluation setting and why it differs from production 【決定 2026-10-13】
- `--eval-divisions 2000` instead of 200. With 1x at B = 16, S = 40,846 updates (669,219,840 / 16,384 rounded;
  horizon tokens 669,220,864 = S x B x L, train.py line 451); 200 divisions give one point per ~204 steps, i.e. no
  intermediate evaluation in a 100-step run. 2000 divisions give points at steps 21, 41, 62, 82 (ceil(k x 20.42),
  Claude's calculation) and the final evaluation.
- What changes: only which steps evaluate, and the point index k (1-2000, not 1-200).
- What does not change (train.py): the evaluation code (`run_eval("point", ...)`, line 1343), the training
  computation, the step time (measured t0-t3 before the evaluation, lines 1309-1311), the moment-record points
  (fixed at 200 divisions, line 1157; in P1 the moment record happens once, at the final step via `--save-final`).
- P1 point indices k must not be mixed with production records.

### Pass criteria (fixed before the run)
**1-A correctness (protocol sec. 6.1)** — per optimizer, as computed by `check_correctness.py`:
1. resume: per-tensor relative difference(resumed, cont_a) <= max(10 x difference(cont_b, cont_a), 1e-6),
   over weights and the full optimizer state.
2. accumulation: per-tensor relative gradient difference (micro-batch 16 vs 4) <= 1e-5, and the optimizer step
   counters of the accum run equal those of cont_a.
3. learning: first and final training loss finite, final < first.
4. `all_passed` is true for all 4 optimizers.
The numbers 10x, 1e-6, 1e-5 are the script defaults; the protocol gives no values 【決定: keep the defaults】.

**1-B production-path runs** — for each of the 10 J2 runs:
1. exit code 0 and ledger `status == "complete"`, `steps_done == 100` (a `stopped_cap` run fails).
2. training loss finite at every step; `final_train_loss < first_train_loss` (V9, extended to 4 methods).
3. no null in the ledger fields `REQUIRED_AT_START` (train.py lines 73-77; protocol sec. 13.2).
4. a W&B run named with the run_id exists in group `exp01-pilot-P1-r1`.
5. the recorded commit equals main at submission and has no `-dirty`.
6. evaluations recorded at steps 21, 41, 62, 82 and the final one; `final_val_loss_full_fp32` not null;
   `final.pt` saved.

**1-C reproducibility on the GPU (option a′)** — pairs r1 / r2 of each method:
1. Stop condition (protocol sec. 13.3): NaN/Inf in either run fails.
2. Equal exactly (pass/fail; values that floating-point nondeterminism cannot change): `steps_done`,
   `tokens_seen`, `train_seqs_consumed`, `data_manifest_hash`, `optimizer_config_hash`, `lr_schedule_hash`,
   and the steps and tokens of the evaluation points.
3. Recorded only (no pass/fail; the protocol gives no tolerance and the size on bf16 + compile + TF32 is
   【未確認】). Measured quantities, fixed now:
   - |final training loss difference|
   - max over steps of |training loss difference| — clarified 2026-10-13 11:22, while J1 and J2 were queued and before
     any result was seen: over the logged steps only (1, 10, 20, ..., 100: 11 points; `--log-every 10`), read as
     W&B `train/loss`. train.py does not save the loss of every step to a file (train.py lines 1325-1330), and
     changing the code after P1 started would repeat P1 (handoff sec. 4). Decided by the user (option a).
   - max over evaluation points of |validation loss difference|
   - |difference of `final_val_loss_full_fp32`|
   - max per-tensor relative difference of the final weights (definition of `check_correctness.py`), computed on
     the Mac from `final.pt`.
   If these values are used later for a decision (e.g. D6-2), that use is pre-registered with that decision.
- Limit: both runs are on one node, so this is the same-node run-to-run difference.

**1-D diagnostic overhead (notebook 2026-10-12)** — AdamW and KL-SOAP:
- overhead = mean(step_time_median_s of r1, r2) / step_time_median_s(nodiag) - 1 【決定 2026-10-13: definition】.
- The decision uses the larger of the two methods' overheads 【決定 2026-10-13】: <= 3% keep per-step diagnostics (option D);
  3-10% compute every k steps; > 10% redesign. 【決定: thresholds】
- The difference between r1 and r2 step-time medians is reported with it (timing noise on the node).

### Cost 【決定 2026-10-13; J1 and P1 cap revised the same day with spec 1-1 (option X)】
| Job | Expected 【推測】 | `--time` | Cap |
|---|---|---|---|
| J1 | 10-15 min | 1:15 (20 child runs x 0.05 h + 15 min) | 2.5 SU |
| J2 | ~30-35 min (mostly startup and compile) | 2:45 (10 runs x 0.25 h + 15 min) | 5.5 SU |
| **P1** | ~1.5 SU | — | **8.0 SU** |
- Basis 【参考値】 (notebook 2026-09-25): B = 16 step time AdamW 0.017 s, SOAP 0.048 s, Muon 0.030 s
  (job 47066180); first run on a node 5.7-6.6 min (import 68-79 s), later 13-24 s; 3-optimizer correctness
  check 6 min 01 s (job 47052690). Cold compile 262-425 s (check 1-B, 2026-09-29). KL-SOAP 【未確認】.
- Per-run cap 0.25 h because a cold first run can take ~0.14 h before training (import + compile; the cap counts
  from before the imports, train.py line 119).
- A rerun is made only after the cause is reported and the user approves; its cost comes from the remaining
  pilot budget (120 - 8.0 SU) and is recorded as a revision in the notebook.
- Budget layer 1 (handoff 2026-10-11 sec. 3.2): 0 + 0 + 8.0 + 295 = 303.0 <= 2,456 SU (`projects`, 2026-10-12 17:56).

### Open before submission (step 6)
- spec 1-1 (`specs/exp01/1-1_check_correctness_group_cap.md`, option X decided 2026-10-13) merged: the summary
  W&B run goes to group `exp01-pilot-P1-r1`; the child-run cap is `--child-cap-gpu-hours` (J1: 0.05 h, so the
  20 caps sum to 1.0 h, below `--time` 1:15). Child cap 0.05 h: a child run does not compile; a cold start is the
  import, 68-79 s 【参考値】, and 30 fp32 steps are expected within about a minute 【推測; KL-SOAP 未確認】.
- Settled 2026-10-13 (`ls -l $PROJECT/data/test_small/` on login014, pasted by the user): `dev.bin` 201,438 bytes
  = 100,719 tokens = 98 sequences of 1,024 (`(tokens - 1) // 1024`, train.py line 202). The subset size is
  `min(--eval-seqs 256, 98) = 98` (train.py line 1132): on `test_small` the point evaluations (bf16) and the final
  full-dev evaluation (fp32) use the same 98 sequences; the ledger records `eval_seqs` 98. The code path is the
  production one (in production `min` returns 256). Final full-dev fp32 evaluation ~0.13 s at 1.34 ms per sequence
  【参考値, uncompiled model, notebook 2026-09-25】; negligible for the J2 time.

## P1: results
Verdict: **P1: PASS** (`experiments/exp01_pilot/p1_check.py`, spec 1-3, run 2026-10-13 12:16 on the Mac on copies of the
outputs; `results/p1_verdict.json`, sha256 `4200a034…0188`). Jobs: J1 49111397 (w005, COMPLETED 0:0, 00:10:34),
J2 49111398 (w006, COMPLETED 0:0, 00:11:52), commit `9f882e7`; 0.75 SU in total (sacct, elapsed x 2), cap 8.0 SU.

| Check | Verdict | Values (from `p1_verdict.json`) |
|---|---|---|
| 1-A correctness | PASS, 4 of 4 optimizers | resume difference 0 and noise floor 0 for every optimizer; accumulated-gradient difference 5.56e-6 (`grad.embed.weight`; criterion <= 1e-5; same value for all four, since it is computed before any optimizer step); loss 10.890 -> 7.74-7.87 |
| 1-B production-path runs | PASS, 10 of 10 runs, criteria 1-6 | all `complete`, 100 steps, loss 10.889 -> 6.54-7.17; W&B runs present; commit equal and clean; evaluations at steps 21, 41, 62, 82 and final; `final.pt` present |
| 1-C reproducibility 1-2 | PASS, 4 of 4 methods | no NaN/Inf; steps, tokens, sequences, the three hashes and the evaluation points equal in r1 and r2 |
| 1-D diagnostic overhead | decision: **compute every k steps** | AdamW +5.3%, KL-SOAP +6.6% (the larger decides; 3% < 6.6% <= 10%); r1-r2 step-time spread 0.09% and 0.18% |

1-C ③ (recorded only; r1 vs r2, same node, 100 steps):

| Method | abs diff final training loss | max abs diff training loss (logged steps) | max abs diff val loss (points) | abs diff full-dev fp32 loss | max per-tensor rel. diff final weights |
|---|---|---|---|---|---|
| AdamW | 0.0122 | 0.0262 | 0.0021 | 0.0029 | 0.756 (`blocks.5.proj.weight`) |
| SOAP | 0.0207 | 0.0580 | 0.0497 | 0.0195 | 1.267 (`embed.weight`) |
| Muon | 0.0020 | 0.0049 | 0.0019 | 0.0002 | 0.432 (`blocks.0.proj.weight`) |
| KL-SOAP | 0.1782 | 0.2246 | 0.2113 | 0.1751 | 1.295 (`blocks.2.w2.weight`) |

Figures (spec 1-4, `p1_figures.py`; values checked against the verdict, 19 of 19 equal): `figures/p1_fig1_train_loss.png`,
`p1_fig1d_train_loss_diff.png`, `p1_fig2_val_loss.png`, `p1_fig3_step_time.png`, `p1_fig4_weight_diff.png` (with CSVs).

## P1: what the results show and do not show
(The pre-run version of this section is in `cad85c0`; this is the version after the results.)
- Show: on the H100, with the production settings (bf16, compile, TF32, role pilot, clean tree, git on a compute
  node), all four methods train for 100 steps, evaluate at the token points, save checkpoints and write complete
  ledger and W&B records. In FP32 deterministic mode, save/resume is bit-exact and gradient accumulation agrees
  within 1e-5, for all four methods including KL-SOAP on the GPU. Per-step diagnostics cost 5-7% of the step time at
  B = 16, well above the timing spread.
- Show: two runs with the same seed and settings on one node differ; the difference is ~10-100x larger for KL-SOAP
  (training loss up to 0.22, full-dev loss 0.18) than for AdamW, SOAP and Muon.
- Do not show: why KL-SOAP differs more (not tested); whether the differences grow or shrink in longer runs, or differ
  across nodes; throughput and cost (P2); batch range, target, LR (P3-P5); any ranking of the methods (100 steps,
  untuned LRs); behaviour after hundreds of evaluations (proposed for P3, B = 4096).

## P1b: setup (added diagnostic, stages 1 and 2)
Status: pre-registration, 2026-10-13 (drafted by Claude in the chat; the conditions, run counts, quantities,
definitions and thresholds decided by the user in the chat the same day; the job split, the per-run caps and the
P1b cost cap of the "Cost" subsection were proposed with this text and approved by the user before the commit).
Committed before any P1b job. Not in the protocol: approved by the user
as an added diagnostic before P2 (CLAUDE.md sec. 9). Stage 0 (existing checkpoints) is recorded in the notebook
2026-10-13 and in `results/p1b_stage0_state.json` (spec 1-6).

### Purpose
Find where the KL-SOAP same-seed run-to-run difference of P1 comes from (full-dev fp32 loss difference 0.175 against
0.0002-0.020 for the other methods, one pair each), and in particular whether a bug on the production-only path
(compile, bf16, TF32) is involved, before P2. Stage 0 found, at step 100, near-zero eigenvalues (<= 1e-12 x max) of the
KL factors GG on 15 of 80 KL-SOAP block basis sides and none in SOAP. Working hypothesis (stage 2): near-zero
eigenvalues of the KL factors take part in amplifying small differences through the basis computation.
These are diagnostics; none changes a P1 verdict.

### Stage 1: source of the differences
- Conditions (one change each from the P1 J2 setting: `test_small`, B = 16, micro-batch 16, 100 steps, seed 101,
  `--horizon-ot 1 --eval-divisions 2000 --warmup-steps 20 --save-final`, bf16, compile, TF32, role pilot):
  B0 none; B1 `--no-compile` (model eager, kl_opt.py still compiled); B2 environment `TORCH_COMPILE_DISABLE=1`
  (everything eager); B3 `--precision fp32`; B4 `--deterministic` (TF32 off, deterministic algorithms);
  B5 `--lr 1e-3` (both methods; otherwise SOAP and KL-SOAP 3e-3).
- Runs: KL-SOAP 3 pairs per condition (6 runs), SOAP 1 pair per condition (2 runs); 48 runs. A pair = two runs of one
  configuration in one job (`--run-tag`).
- Primary quantity (fixed): d = abs difference of `final_val_loss_full_fp32` between the two runs of a pair (ledger).
  Recorded only: max abs difference of the training loss over the logged steps, per-tensor weight difference.
- Criterion (B4 only): both methods' B4 pairs are bit-identical (d = 0 and per-tensor weight difference 0). If a
  KL-SOAP B4 pair is not identical, or B4 fails with a determinism error, stop and investigate as an implementation
  inconsistency (protocol sec. 13.3); the failing operation is recorded.
- Classification (other conditions, no pass/fail): ratio R(c) = median d of the three KL-SOAP pairs under c divided by
  the median d of the three KL-SOAP pairs under B0. R(c) <= 0.1: "condition c strongly involved". If no condition reaches
  it, "intrinsic amplification by KL-SOAP" remains as the explanation (to be tested by stage 2). The SOAP pair of each
  condition is reported next to it.

### Stage 2: amplification of a controlled tiny difference
- Setting: FP32, `--deterministic`, `--no-compile` (the P1 1-A setting: same micro-batch -> bit-identical), otherwise
  as stage 1 B0 (SOAP and KL-SOAP, lr 3e-3), with `--save-every 5` (steps 5, 10, ..., 100) and `--log-every 1`.
  Run A: micro-batch 16; run B: micro-batch 8 (the only difference: summation order of the accumulated gradient,
  ~5.6e-6 relative per tensor at step 1, P1 1-A). One pair per method: 4 runs.
- At every saved step, with the stage-0 definitions (spec 1-6): per-tensor relative weight difference A vs B of every
  block matrix; fraction of eigenvalues of GG <= 1e-12 x max per basis side (run A and run B); basis overlap; and the
  training-loss difference at every step (W&B).
- Definitions (fixed): s_sep = first saved step at which the median, over the block matrices, of the per-tensor
  relative weight difference is >= 0.01. s_zero = first saved step at which any block basis side of run A has a
  non-zero fraction of eigenvalues <= 1e-12 x max. Growth rate = slope of log(median weight difference) against step,
  least squares over the saved steps up to and including s_sep (all saved steps if s_sep is not reached).
- Classification (no pass/fail):
  - supports the hypothesis: (1) KL-SOAP growth rate >= 2 x SOAP growth rate, and (2) for KL-SOAP s_zero <= s_sep, and
    (3) within KL-SOAP, the median growth rate of the block matrices that have a side with near-zero eigenvalues at
    s_sep is larger than that of the block matrices that have none;
  - contradicts it: (1) fails, or for KL-SOAP s_sep < s_zero;
  - undecided: neither;
  - other finding: no near-zero eigenvalue appears in this FP32 deterministic setting (then they may be tied to the
    low-precision path; read with stage 1 B3 and B4).

### Stage 2 classification: clarifications before any P1b job (2026-10-13 21:08, decided by the user)
Raised by Claude Code while implementing spec 1-7 (cases the text above does not decide); no P1b job had been
submitted.
- Q1: if no near-zero eigenvalue appears (Q4), the classification is always "other finding"; condition (1) is still
  computed and reported next to it.
- Q2: if s_sep is not reached by step 100, (2) and (3) cannot be checked and the result is never "supports": it is
  "contradicts" if (1) fails, otherwise "undecided" (no extrapolation beyond step 100).
- Q3: (i) the block matrices "with a side with near-zero eigenvalues at s_sep" are determined from run A only (as
  s_zero); (ii) the growth rate of one matrix is the least-squares slope of ln(its per-tensor difference) against
  step over the same saved steps as the method's growth rate (up to and including s_sep); (iii) if either group of
  matrices is empty, (3) cannot be checked and the result is "undecided" when (1) and (2) hold.
- Q4: "no near-zero eigenvalue appears" means: no KL-SOAP run-A block basis side has one at any saved step
  (s_zero not reached).

### Cost (caps; actual use expected ~4 SU 【推測】)
- Stage 1: 4 jobs of 12 runs (H100); per-run `--cap-gpu-hours` 0.25 for the first run of a job (cold compile) and 0.1
  for the others; `--time` 1:36 each -> at most 3.2 SU each, 12.8 SU.
- Stage 2: 1 job of 4 runs (H100), per-run cap 0.25, `--time` 1:15 -> 2.5 SU; analysis of the checkpoints on Bridges-2 in
  a V100 job (the ~60 GB of checkpoints are not copied to the Mac). Its `--time` was first set to 1:00 (1.0 SU) and
  then, before any P1b job, to 0:45 (0.75 SU): twice the estimate measured by Claude Code on the Mac (21.8 min for
  95.5 GB read at 134 MB/s plus the CPU time of the stage-0 analysis on the P1 checkpoints; spec 1-7 sec. 6a-5).
- P1b cap: 16.3 SU approved; planned job caps 12.8 + 2.5 + 0.75 = 16.05 SU, from the pilot budget (120 - 8.0 for P1).
  A rerun needs the user's approval, as in P1.

### What P1b can and cannot show
- Can show: whether the KL-SOAP spread is reproducible over three pairs; which single change reduces it; whether the
  deterministic path is bit-reproducible for both methods; how fast a controlled tiny difference grows in each method
  and whether near-zero KL-factor eigenvalues precede the separation.
- Cannot show by itself: a mechanism proven by intervention (stage 3, only if needed); behaviour at other batch sizes,
  longer runs or tuned LRs.

## P1b: results
Run 2026-10-15 at main `4a3159a` (Bridges-2, from login012). Analysis: `p1b_check.py` (spec 1-7) in job 49242792
(V100, COMPLETED 0:0, 00:25:18, exit 0 "p1b_check: OK"), on the outputs read in place; `results/p1b_check.json`
(sha256 starts `5bb63d9c0969`). The first analysis job 49235064 failed before reading any input (matplotlib missing in
`$PROJECT/envs/soap`; notebook 2026-10-15); it was rerun with the user's approval after matplotlib 3.11.2 was added.

| Job | Content | sacct | SU (elapsed x rate) |
|---|---|---|---|
| 49235051 | stage 1 J1: KL-SOAP B0, B1 | COMPLETED 0:0, 00:17:12, w006 | 0.57 |
| 49235052 | stage 1 J2: KL-SOAP B2, B3 | COMPLETED 0:0, 00:10:15, w005 | 0.34 |
| 49235053 | stage 1 J3: KL-SOAP B4, B5 | COMPLETED 0:0, 00:11:15, w010 | 0.38 |
| 49235054 | stage 1 J4: SOAP B0-B5 | COMPLETED 0:0, 00:06:53, w005 | 0.23 |
| 49235055 | stage 2: SOAP, KL-SOAP, A and B | COMPLETED 0:0, 00:09:28, w009 | 0.32 |
| 49235064 | analysis (failed, see above) | FAILED 1:0, 00:01:59, v015 | 0.03 |
| 49242792 | analysis | COMPLETED 0:0, 00:25:18, v006 | 0.42 |

- All 52 training runs ended with exit 0 (job logs: 52 lines `run ... exit 0`). P1b total 2.29 SU (Claude's computation
  from sacct, H100 x 2, V100 x 1).
- Cap revision (user's approval, 2026-10-15): the analysis rerun added 0.75 SU of planned caps, 16.05 -> 16.8 SU,
  above the approved P1b cap 16.3 SU; paid from the pilot budget.

**Stage 1** (d = abs difference of `final_val_loss_full_fp32` within a pair, nats/token; ledger):

| Condition | KL-SOAP pair 1 / 2 / 3 | KL-SOAP median | R(c) | Classification | SOAP pair |
|---|---|---|---|---|---|
| B0 none | 0.0364 / 0.0460 / 0.3637 | 0.0460 | — | — | 0.00032 |
| B1 `--no-compile` | 0.1782 / 0.1849 / 0.1455 | 0.1782 | 3.88 | not strongly involved | 0.0117 |
| B2 `TORCH_COMPILE_DISABLE=1` | 0.0488 / 0.3046 / 0.0801 | 0.0801 | 1.74 | not strongly involved | 0.0155 |
| B3 fp32 | 0.0978 / 0.2743 / 0.1929 | 0.1929 | 4.20 | not strongly involved | 0.0125 |
| B4 `--deterministic` | 0 / 0 / 0 | 0 | 0.0 | **strongly involved** | 0 |
| B5 lr 1e-3 | 0.0039 / 0.0103 / 0.0058 | 0.0058 | 0.126 | not strongly involved | 0.0036 |

- B4 criterion: **PASS**. All four B4 pairs (KL-SOAP 1-3, SOAP) are bit-identical: d = 0, max per-tensor weight
  difference 0, training-loss difference 0. No determinism error.
- Recorded only (per pair, in the JSON): max abs training-loss difference over the logged steps, max per-tensor weight
  difference and its tensor. Outside B4, the max per-tensor weight difference is 0.49-3.19 for KL-SOAP and 0.84-1.18
  for SOAP.

**Stage 2** (A: micro-batch 16, B: micro-batch 8; FP32, deterministic, no compile; saved every 5 steps):

| Quantity | SOAP | KL-SOAP |
|---|---|---|
| s_sep (median weight difference >= 0.01) | 5 (first saved step) | 5 (first saved step) |
| s_zero (near-zero eigenvalue on a block side of run A) | 5 (reported, not used) | 5 |
| median weight difference at step 5 / 100 | 0.052 / 0.491 | 0.054 / 0.873 |
| growth rate | null: 1 saved step in the window, a slope needs 2 | null (same) |
| classification | — | **null** ("a growth rate or s_sep is null") |

- The classification is null, as `classify()` of spec 1-7 gives when a growth rate cannot be computed (two positive
  points needed, spec 1-7 sec. 6a); null counts neither as supporting nor as contradicting the working hypothesis.
  With saves every 5 steps the separation had already happened at the first saved step, so the pre-registered
  comparison of s_zero and s_sep could not be made.
- Training-loss difference A vs B (W&B, every step): 0 at steps 1-2 for both methods.

Figures (`p1b_check.py`, layout check OK for all four): `figures/p1b_s1_d_by_condition.png`,
`p1b_s2_weight_diff.png`, `p1b_s2_near_zero.png`, `p1b_s2_train_loss_diff.png` (with CSVs).

## P1b: what the results show and do not show
(The pre-run version of this section is "What P1b can and cannot show" above; this is the version after the results.)
- Show: with `--deterministic` (TF32 off and deterministic algorithms), same-seed runs of SOAP and KL-SOAP are
  bit-identical on the H100 (4 of 4 pairs). Removing compile (B1, B2) or bf16 (B3) does not reduce the KL-SOAP spread
  (R 1.7-4.2). The P1 spread is therefore not evidence of a bug on the production-only path (compile, bf16).
- Show: under every non-deterministic condition the KL-SOAP spread of the final full-dev loss exceeds SOAP's
  (B0-B3: 0.046-0.19 against 0.0003-0.016; one SOAP pair per condition). With lr 1e-3 (B5) it is ~8x smaller than at
  3e-3 (R 0.126, just above the 0.1 threshold).
- Show: from the same controlled tiny difference, both methods' weights separate within 5 steps; at step 100 the
  median weight difference is larger for KL-SOAP (0.87 vs 0.49).
- Do not show: which part of `--deterministic` removes the spread (TF32 off and deterministic algorithms changed
  together); whether near-zero KL-factor eigenvalues precede or cause the separation (stage 2 null); whether the
  spread persists at the main settings (longer horizon, larger batch, tuned LR, `fineweb_edu` data) or across nodes;
  any ranking of the methods.
- Consequence for later phases (proposal, not a decision): no change is needed for P2. For P3-P5 and the main runs
  the same-configuration spread is a noise floor to measure at realistic settings before the P4 criteria are fixed
  (handoff 2026-10-13 sec. 7, open item).

## P2: setup (time and memory)
Status: pre-registration, 2026-10-15 (drafted by Claude in the chat; every setting, criterion and cap decided by the
user in the chat the same day, 19:26 and 19:32 PDT). Committed before any P2 job (CLAUDE.md sec. 4.1).

### Purpose
Measure, on the H100 and with the production settings, the step time, throughput, GPU memory, refresh, evaluation and
checkpoint times of the four methods over the candidate batch sizes (protocol sec. 6 step 2), as the basis of the cost
ledger (protocol sec. 13; budget layer 2 right after P2) and of the GPU-time figures reported with steps-to-target
(protocol sec. 2.2). Also: check that K = 5 (decided 2026-10-15) keeps the diagnostic overhead <= 3%, and measure the
speed and memory of the evaluation options (spec 0-5 sec. 3.6; D6-2, D6-3, D6-4). P2 tests none of H1-H3 and compares no
losses.
Why the 2026-09-25 measurement (job 47066180) is not reused: `train.py` changed since (specs 0-2 to 0-8: evaluation,
diagnostics, LR schedule, ledger), KL-SOAP was not measured, and the evaluation was not measured in the production
design; its values are 【参考値】 (handoff 2026-10-15 sec. 0), used only for the estimates below.

### Variable changed / conditions held fixed
- Changed: the method (AdamW, SOAP, Muon, KL-SOAP) and the global batch B in {16, 64, 256, 1024, 4096} (protocol sec. 6
  step 3 starting range); in the K check, `--diag-every` 5 against 0.
- Fixed: commit (main at submission; code as `bbaf258`), data `$PROJECT/data/fineweb_edu_gpt2_7B` (exp00, read into
  memory, the default), model (train.py defaults, P = 33,460,992, L = 1,024), seed 101 (development), role pilot,
  bf16, compile, TF32 (defaults), K = 5 (default), `--horizon-ot 8 --eval-divisions 200` (production evaluation at the
  token points), `--decay-frac 0`, `--warmup-steps 20`, `--max-steps 220`, `--measure-skip 20` (default; steps 21-220
  measured), `--save-final`, micro-batch min(B, 32), H100 (`--gpus=h100-80:1`, GPU-shared), `$PROJECT/envs/soap`.
- LR (not tuned; P2 needs completed runs, not good losses): AdamW 1e-3, SOAP 3e-3, Muon 0.02 (aux LR x 0.015),
  KL-SOAP 3e-3, as in P1.
- Why OT 8: `--max-steps` may not exceed the horizon S (train.py line 460); with OT 1, B = 4096 has S = 160 < 220.
  With OT 8, S = 326,768 / 81,692 / 20,423 / 5,106 / 1,276 for B = 16 ... 4096 (Claude's calculation), and the 220
  steps hold 0 / 0 / 2 / 8 / 34 evaluations of `--eval-seqs` 256 (default; D6-2 not fixed yet). The time of one
  evaluation does not depend on B.

### Jobs and runs 【決定 2026-10-15】
One job per method, the four submitted together; runs in this order, one after another on one node:

| Job | Runs (order) | Per-run `--cap-gpu-hours` | `--time` | Cap (SU) |
|---|---|---|---|---|
| J1 AdamW | B16 r1, B16 nodiag (`--diag-every 0`), B16 r2, B64, B256, B1024, B4096; then the evaluation measurement | 0.3, 0.1, 0.1, 0.1, 0.15, 0.25, 0.6; evaluation 0.3 h allotted (the script has no cap argument; the job's `--time` bounds it) | 2:09 | 4.3 |
| J2 SOAP | B16, B64, B256, B1024, B4096 | 0.3, 0.1, 0.15, 0.25, 0.6 | 1:39 | 3.3 |
| J3 Muon | as J2 | as J2 | 1:39 | 3.3 |
| J4 KL-SOAP | as J1 without the evaluation measurement | as J1 | 1:51 | 3.7 |
| **P2** | 24 training runs + 1 evaluation measurement | | | **14.6** |

- `--time` = sum of the caps + 15 min. The first run of a job takes the cold compile; the B16 nodiag run sits between
  r1 and r2 (as in P1). micro-batch 16 for B = 16, 32 otherwise.
- W&B group `exp01-pilot-P2-r1`; run name `exp01-pilot-P2-r1_<method>_B<B>_ot8_s101_j<jobid>[_<tag>]`, tags r1 / r2 /
  nodiag for the K check only. Ledger `experiment=exp01`, `role=pilot`.
- A failed run does not stop the job; each run prints its exit code; the job exits 1 if any run failed.
- Evaluation measurement (decision D2): after the B4096 run of J1, `scripts/eval_checkpoint.py` on the B1024 AdamW
  `final.pt`: `--sizes 256 256 1024 2048 all --precisions bf16 fp32 --compile both`, micro-batch of the checkpoint (32),
  W&B group `exp01-pilot-P2-r1` (job_type eval), output `$PROJECT/exp01/P2/eval_checkpoint_<jobid>.jsonl`. One
  checkpoint suffices: the evaluation computes the model only, not the optimizer. Speed and memory only; the loss
  differences between sizes and precisions on a 220-step checkpoint do not stand for the main runs and are not used
  (accuracy is measured on trained checkpoints in P3 or P4).
- Clarification before any P2 job (2026-10-15 19:49 PDT, decided by the user with spec 2-1 Q1): the size 256 is
  given twice. With `--compile both` the first evaluation of each setting includes the compilation (or the CUDA
  warm-up), so the first 256 line is a warm-up and the second gives the clean time (pre-registration commit `f248f57`
  had `--sizes 256 1024 2048 all`). Recorded-only measurement; no criterion changes.

### Pass criteria (fixed before the run)
1. Every one of the 24 runs: exit code 0, ledger `status == "complete"`, `steps_done == 220`, `measured_steps == 200`;
   NaN/Inf is a stop condition (protocol sec. 13.3).
2. No null in the required ledger fields (`REQUIRED_AT_START`) or in `throughput.tokens_per_s`,
   `step_time_median_s`, `step_time_p90_s`, `peak_vram_reserved_gb`, `eval_time_total_s`, `checkpoint_time_total_s`;
   `final_eval_seconds` not null; SOAP and KL-SOAP runs: `soap_refresh_count == 20`.
3. Peak reserved memory <= 70 GB in every run (the 2026-09-25 micro-batch rule; micro-batch 32 is enough).
4. K check: overhead = mean(`step_time_median_s` of B16 r1, r2) / `step_time_median_s`(B16 nodiag) - 1, for AdamW and
   KL-SOAP; the larger decides (P1 1-D definition). <= 3%: K = 5 stays. > 3%: K = 10, and the B16 r1, nodiag, r2 runs
   of AdamW and KL-SOAP are repeated with `--diag-every 10` (r1, r2) in one job, after a report and the user's approval;
   P2 is complete when that check is <= 3% (if it is not, report and decide; > 10% would mean a redesign, rule of
   notebook 2026-10-12).
**The clarifications C1-C10 at the end of this section (2026-10-15 20:20 PDT) take precedence over the text above.**
**P2: PASS** when 1-4 hold (4 possibly after the K = 10 repeat). A run that fails 1-3 is reported with its cause and
repeated only after the user's approval (cost from the pilot budget, recorded as a revision).

Recorded only (no pass/fail): per method and B, tokens/s, step time median and p90, optimizer-step medians (plain and
refresh), refresh count, time of one point evaluation, `final_eval_seconds` (whole dev split, fp32), checkpoint save
time and file size, startup and import time, peak allocated and reserved memory; the evaluation measurement (time and
memory per size, precision and compile); the comparison with the 2026-09-25 【参考値】.
- How p90 is read: with K = 5, diagnostic steps are 20% and refresh steps 10% of the steps, so p90 is likely set by
  them 【推測】; p90 is reported, not used for cost. **The cost basis is tokens/s** (mean over the 200 measured steps,
  refresh and diagnostic steps included): SU per 1e9 tokens = 2 x 1e9 / (3,600 x tokens/s).
- If K becomes 10 after criterion 4, the B >= 64 runs keep their K = 5 values: their overhead is below that of B = 16
  【推測: one diagnostic costs the same at every B, the step grows with B】, so the cost basis errs on the high side.

### Analysis 【決定 2026-10-15: D1】
`experiments/exp01_pilot/p2_check.py` (spec 2-1, written before the results), run on the Mac on copies: the 24 ledger
files, each run's `eval_curve.jsonl`, a listing of the checkpoint sizes, the evaluation-measurement JSON lines, the job
logs; W&B through the API. Outputs: `results/p2_verdict.json` (criteria 1-4), a cost table (SU per 1e9 tokens per method
and B), figures by code (tokens/s against B per method; step time; peak memory; evaluation times) with the figure rules
of spec 1-4.

### Cost 【決定 2026-10-15: D3】
- Expected 【推測】: ~4-5 SU (2026-09-25: three methods 2.52 SU 【参考値】; B = 4096 ~14 min per run at ~1.08e6 tokens/s;
  KL-SOAP at B >= 64 never measured).
- Caps ~2x the expected run times, so that P2 completes without a cap stop (user's requirement): **14.6 SU** (approved
  as ~14.7). Pilot budget (120 SU): P1 8.0 + P1b 16.8 + P2 14.6 = 39.4 SU of caps; 3.04 SU used so far (sacct).
- Budget layer 1 at submission: spent not yet shown + running caps + 14.6 + reserve 295 <= remaining (`projects`).

### What P2 can and cannot show
- Can show: speed, memory and the time of evaluation and checkpointing of the four methods at B = 16-4096 on the H100,
  with the production code and data; whether K = 5 costs <= 3%; the speed and memory of the evaluation options.
- Cannot show: anything about losses or the ranking of methods (220 steps, untuned LR); behaviour after hours of
  training (memory over hundreds of evaluations: proposed for P3); speeds on other nodes or GPU types; the accuracy of
  the evaluation options (P3 or P4); the batch range, target and LR (P3-P5).

### Clarifications before any P2 job (2026-10-15 20:20 PDT; decided by the user after an independent review)
An independent reviewer (a separate agent that had not seen the design) checked this section, spec 2-1 and the
implementation plan against the protocol and the code; Claude checked each finding in the code. Decided by the user;
no P2 job had been submitted. They take precedence over the text above.
- C1 (K check, corrects an error): with K = 5 the diagnostics run on 1 step in 5 (40 of the 200 measured steps;
  `train.py` 573-606), so the median step time is a step without diagnostics and the P1 1-D median definition (made for
  K = 1, every step) shows ~0 whatever the cost. The overhead is defined on the mean instead:
  overhead = `tokens_per_s`(B16 nodiag) / mean(`tokens_per_s` of B16 r1, r2) - 1, for AdamW and KL-SOAP; the larger
  decides (<= 3%: K = 5 stays; > 3%: K = 10 repeat). Spread rule: if |`tokens_per_s` r1 - r2| / their mean > 1% for
  either method, the check is inconclusive: reported, and the user decides. The medians are recorded only.
- C2 (cost basis): `tokens_per_s` is the training-step term only (the step time excludes evaluation, checkpointing,
  logging and startup; protocol sec. 13 asks for these to be added). Recorded per run in addition: `actual_gpu_hours`,
  `wall_time_s`, `loop_time_s`, `startup_s` and `import_s` (with a flag for the first run of a job, the cold start),
  `final_eval_seconds`, the time of the `final_subset` evaluation, the median point-evaluation time,
  `checkpoint_time_total_s`, and the residual `loop_time_s` - 200 x tokens per step / `tokens_per_s` -
  `eval_time_total_s` - `checkpoint_time_total_s`; per job: sacct elapsed - sum of the runs' `actual_gpu_hours`.
  Budget layer 2 adds these terms to the training-step term.
- C3 (criterion 1, stricter): every one of the 24 ledgers has `protocol_revision` equal to the commit at submission.
- C4 (evaluation measurement): `--sizes 256 256 1024 2048 all all`. dev.bin holds 11,791 sequences (exp00 README:
  12,073,995 tokens; (tokens - 1) // 1,024, train.py `n_seq_from_size`), 15 more than a multiple of 32, so with compile on the first `all` evaluation recompiles for the
  last micro-batch; the second `all` gives the clean time. The first occurrence of a repeated size in each
  (precision, compile) pair is a warm-up.
- C5: if the evaluation measurement fails or is missing, the P2 verdict is unchanged and the overall line says
  "evaluation measurement incomplete"; only the measurement step is repeated, after the user's approval.
- C6 (criterion 3): `peak_vram_reserved_gb` is in GiB (2^30 bytes, as the ledger writes it) and includes the final
  full-dev fp32 evaluation; criterion 3 reads <= 70 GiB of that value (the 2026-09-25 rule used the same measure).
  `peak_vram_before_final_eval_gb` and `peak_vram_after_final_eval_gb` are recorded.
- C7 (cannot show): the four methods run on different nodes, so differences in speed between methods include an
  unmeasured node-to-node variation; comparisons across B within one method share a node. The host and
  `env.node_jobs_at_start` / `node_jobs_at_end` of every run are recorded.
- C8 (divergence): a run that diverges fails criterion 1 (its exit code is 0; the ledger status shows it); its speed
  over the completed steps is recorded only; that method and B alone are repeated at LR 1e-3 (stable in P1b B5),
  after the user's approval.
- C9 (analysis): `p2_check.py` does not read W&B (no criterion needs it); "W&B through the API" in "Analysis" above
  is withdrawn. The runs still log to W&B.
- C10 (K = 10 repeat): it repeats all three B16 runs of AdamW and KL-SOAP: r1 and r2 with `--diag-every 10`, and
  nodiag.


## P2: results
Run 2026-10-16 at main `9dbffa1` (Bridges-2, submitted 2026-10-15 21:04 PDT from login014; notebook 2026-10-15 "P2:
submission"). Analysis: `p2_check.py` (spec 2-1), run 2026-10-17 on the Mac at main `9dbffa1` (clean tree) on copies of
the outputs in `logs/exp01_P2/` (55 files; SHA-256 manifest `df52fb1828fc…` equal on Bridges-2 and the Mac, 55 of 55
files OK); exit 0; `results/p2_verdict.json` (sha256 starts `49b552b158b5`). No W&B access (C9).

| Job | Content | sacct | SU (elapsed x 2) |
|---|---|---|---|
| 49270090 | J1 AdamW: 7 runs, then the evaluation measurement | COMPLETED 0:0, 00:36:12, w002 | 1.207 |
| 49270093 | J2 SOAP: 5 runs | COMPLETED 0:0, 00:32:04, w006 | 1.069 |
| 49270096 | J3 Muon: 5 runs | COMPLETED 0:0, 00:31:35, w007 | 1.053 |
| 49270097 | J4 KL-SOAP: 7 runs | COMPLETED 0:0, 00:33:41, w007 | 1.123 |

- All four started 2026-10-16 00:06:16 (Bridges-2 time). P2 total **4.451 SU** against the 14.6 SU cap (sacct;
  Claude's computation and `p2_check.py` agree). J3 and J4 ran at the same time on the same node (w007, separate GPUs).

**Verdict: P2: PASS** (criteria 1-4 as fixed before the run, with C1-C10).

| Criterion | Result |
|---|---|
| 1. exit 0, complete, 220 steps, 200 measured, finite losses; C3 `protocol_revision` = `9dbffa1` | PASS, 24 of 24 runs (0 commit mismatches) |
| 2. no null in the required fields; SOAP and KL-SOAP 20 refreshes | PASS, 24 of 24 |
| 3. `peak_vram_reserved_gb` <= 70 GiB, final evaluation included (C6) | PASS, 24 of 24; largest 26.10 GiB (SOAP B >= 256) |
| 4. K check (C1): overhead = `tokens_per_s`(nodiag) / mean(r1, r2) - 1 <= 3%; spread <= 1% | AdamW +1.489% (spread 0.239%), KL-SOAP +0.734% (spread 0.551%): **K = 5 stays** |

- K check, recorded only: the median-based overhead (the P1 definition, withdrawn by C1) is +0.379% (AdamW) and
  -0.019% (KL-SOAP); B16 tokens/s r1 / r2 / nodiag: AdamW 966,675 / 964,367 / 979,895, KL-SOAP 314,936 / 313,207 /
  316,378. Claude recomputed the overheads and spreads from these values; they agree with `p2_check.py`.
- Evaluation measurement (C5): complete, 24 lines of `eval_checkpoint.jsonl`.

**Cost basis** (training-step term, C2): tokens/s in millions (mean over steps 21-220) / SU per 1e9 tokens
(2 x 1e9 / (3,600 x tokens/s)); B = 16 is the r1 run for AdamW and KL-SOAP. Ledger `throughput.tokens_per_s`.

| Method | B = 16 | B = 64 | B = 256 | B = 1024 | B = 4096 |
|---|---|---|---|---|---|
| AdamW | 0.967 / 0.575 | 1.075 / 0.517 | 1.084 / 0.513 | 1.087 / 0.511 | 1.084 / 0.513 |
| SOAP | 0.343 / 1.619 | 0.709 / 0.783 | 0.965 / 0.576 | 1.055 / 0.527 | 1.079 / 0.515 |
| Muon | 0.539 / 1.030 | 0.891 / 0.623 | 1.035 / 0.537 | 1.074 / 0.517 | 1.085 / 0.512 |
| KL-SOAP | 0.315 / 1.764 | 0.685 / 0.811 | 0.961 / 0.578 | 1.066 / 0.521 | 1.090 / 0.510 |

Recorded only, per method (ranges over the five B; ledger `throughput.*`, `final.pt` sizes from `stat`):

| Method | step median ms (B16 / B4096) | p90 ms (B16 / B4096) | opt step median ms | refresh opt step median ms | reserved GiB (B16 / B >= 64) | allocated GiB (B16 / B >= 64) | final.pt MB | ratio to 2026-09-25 【参考値】 |
|---|---|---|---|---|---|---|---|---|
| AdamW | 16.8 / 3868 | 17.8 / 3880 | 0.51-0.59 | — | 12.7 / 25.1-26.0 | 8.3 / 16.0 | 401.6 | 0.992-1.001 |
| SOAP | 25.7 / 3865 | 48.7 / 3895 | 9.42-9.89 | 228-233 | 12.8 / 25.1-26.1 | 8.7 / 16.3-16.4 | 745.7 | 0.992-1.008 |
| Muon | 30.1 / 3866 | 31.0 / 3872 | 13.62-13.87 | — | 12.7 / 25.1-26.0 | 8.3 / 16.0 | 345.0 | 0.992-1.002 |
| KL-SOAP | 30.5 / 3827 | 53.8 / 3855 | 14.15-14.62 | 225-229 | 12.8 / 25.1-26.1 | 8.7 / 16.3-16.4 | 745.9 | — (not measured then) |

- `peak_vram_before_final_eval_gb` equals `peak_vram_after_final_eval_gb` in every run: the final fp32 evaluation did
  not set the peak.
- Time outside the training steps (C2; ledger, all runs):
  - Startup (process start to the end of the first step): 506.1-511.1 s in the first run of each job (cold start;
    `import_s` 117.5 s in all four), 12.5-28.1 s in the other runs (`import_s` 1.0-1.4 s).
  - Final full-dev fp32 evaluation (`final_eval_seconds`, 11,791 sequences, compile off: `--eval-compile` default
    False, `train.py` line 964): 25.0-27.1 s per run. `final_subset` evaluation 0.29-1.20 s. Point evaluation
    (256 sequences, bf16): median 0.29-0.32 s, 0 / 0 / 2 / 8 / 34 per run as expected for B = 16 ... 4096.
  - Checkpoint save (`final.pt` only): 0.32-0.82 s per run.
  - Residual (C2 formula): 125.0-132.8 s in the four cold-start runs; in the other runs 2.6-4.8 s (B16), 13.2-15.3 s
    (B64), 7.0-8.6 s (B256), 21.2-22.7 s (B1024), 79.0-80.5 s (B4096). 20 x the step median (the 20 unmeasured
    steps) is 0.3-0.6, 1.2-1.5, 4.8-5.1, 19.3-19.5 and 76.5-77.4 s (Claude's computation from the ledger).
  - Per job, sacct elapsed minus the runs' `actual_gpu_hours`: J1 0.064 h (includes the evaluation measurement),
    J2 0.009 h, J3 0.011 h, J4 0.010 h.

**Evaluation measurement** (`eval_checkpoint.py` on the AdamW B1024 `final.pt`, micro-batch 32; seconds per sequence of
the clean lines, i.e. without the first 256 and the first `all` of each setting; peak allocated memory):

| Precision, compile | s per sequence (256 / 1024 / 2048 / all) | whole dev (11,791 seq.) | first 256 (warm-up) | first `all` | peak GiB |
|---|---|---|---|---|---|
| bf16, off | 1.14 / 1.14 / 1.14 / 1.14 ms | 13.41 s | 0.47 s | 13.44 s | 15.61 |
| fp32, off | 2.14 / 2.14 / 2.15 / 2.15 ms | 25.31 s | 0.61 s | 25.31 s | 12.48 |
| bf16, on | 0.308 / 0.309 / 0.309 / 0.319 ms | 3.76 s | 6.05 s | 10.70 s | 3.29 |
| fp32, on | 1.87 / 1.87 / 1.87 / 1.87 ms | 22.07 s | 6.37 s | 22.03 s | 6.34 (first 256: 6.53) |

- The loss values of these lines are not used (README "Jobs and runs": speed and memory only).

Figures (`p2_check.py`, layout check OK for all five; each with its CSV): `figures/p2_fig1_tokens_per_s.png`,
`p2_fig2_step_time.png`, `p2_fig3_peak_memory.png`, `p2_fig4_eval_time.png`, `p2_fig5_k_check.png`.

## P2: what the results show and do not show
(The pre-run version of this section is "What P2 can and cannot show" above; this is the version after the results.)
- Show: with the production code and data, all four methods complete 220 steps at B = 16-4096 on the H100 with
  micro-batch min(B, 32), within 26.1 GiB of reserved memory; memory does not limit B up to 4096 at this model size.
- Show: the training-step cost per token depends strongly on B for SOAP, KL-SOAP and Muon and hardly for AdamW. At
  B = 16, SOAP and KL-SOAP reach 0.36x and 0.33x of AdamW's tokens/s (1.62 and 1.76 SU per 1e9 tokens against 0.57);
  at B = 4096 the four differ by at most 1.1% (0.510-0.515 SU per 1e9 tokens). This is the cost basis for budget
  layer 2 and for the GPU-time figures (protocol sec. 2.2, 13).
- Show: K = 5 costs <= 1.5% of the training-step throughput at B = 16 (AdamW +1.49%, KL-SOAP +0.73%), with a
  same-configuration spread below 0.6%; K = 5 stays.
- Show: the time outside the training steps is not negligible for short runs: a cold start adds 481-493 s to the
  first run of a job (startup 506-511 s against 14.8-28.1 s in the second run of the same job), and each run's final full-dev fp32 evaluation takes
  25-27 s. For B >= 1024 the warm residual is close to the 20 unmeasured steps 【推測: the residual is mostly those
  steps】.
- Show: whole-dev evaluation takes 3.8 s in bf16 with compile and 25.3 s in fp32 without; a compiled evaluation
  pays ~6 s once per setting.
- Do not show: anything about losses or the ranking of methods (220 steps, untuned LR); speed differences between
  methods free of node effects (each method ran on one node; C7); speeds on other nodes, at other times or with other
  jobs on the node; behaviour after hours of training (memory over hundreds of evaluations); the accuracy of the
  evaluation options (P3 or P4); why the cold start takes ~500 s 【未確認】.

## P3: setup (centre LR and batch range)
Status: pre-registration, 2026-10-19 (drafted by Claude in the chat; every setting, rule and cap decided by the user in
the chat on 2026-10-19: 00:29 and 00:31 PDT, 17:18 and 17:30 EDT; two independent reviews before commit). Committed,
with the notebook setup section (notebook 2026-10-19 "P3: setup"), before any P3 job (CLAUDE.md sec. 4.1).

### Purpose
- Protocol sec. 6 step 3: check the batch start range B = 16 ... 4096 ("lower the top if a large batch gives too few
  updates"); the decision rule is fixed here and applied in P4 (below).
- Protocol sec. 7.1 ("pilot で安定した中心 LR") and D9-5: find each method's centre LR at B = 16, 256 and 4096 (1x), the
  centre of the tuning candidates {1/4, 1/2, 1, 2} x centre.
- Inputs for later decisions (recorded only in P3): development learning curves for P4 (sec. 6.4); pre-clip gradient
  norms for the clipping threshold (D5-3); checkpoints along the horizon for the evaluation subset and precision
  comparison (D6-2, D6-3); the same-configuration run-to-run spread at the P2 LR and at the centre LR (for the P4
  criteria, item (v)); peak memory over 160-200 evaluations per run.
- P3 tests none of H1-H3 and compares no methods.

### Revisions recorded with this pre-registration (user, 2026-10-19)
- D9-5 ("one batch size, short runs"): three batch sizes, because the LR depends on B, and the full 1x horizon,
  because protocol sec. 7.2 warns that short screens can rank differently.
- Spec 0-3 sec. 1 ("W, f and the final multiplier are fixed by the pilot"): f and m are fixed now (below), because they
  follow from the sec. 9 checkpoint positions, not from data (D4-3). W stays a starting value, judged in P4.
- Pilot budget accounting: the 120 SU pilot cap (handoff 2026-10-11 sec. 3.2: stop when it is about to be exceeded) is
  counted on use (sacct), no longer on caps as in "P2: setup" (Cost). Before each pilot submission: used + expected use
  of the planned pilot work <= 120 SU, otherwise stop and record the protocol sec. 13.3 choice. Caps are checked against
  the whole allocation (budget layer 1).

### Decisions fixed before P3 (user, 2026-10-19)
- Schedule 【決定】: `--warmup-steps 20 --decay-frac 0.10 --final-lr-frac 0`. With f = 0.10 the 90% checkpoint sits at
  the decay start and the sec. 9C branches are taken from the 50% checkpoint. Decay length K = 4,085 / 255 / 16 updates
  for B = 16 / 256 / 4096 (S - K = 36,761 / 2,298 / 144). With m = 0 the last update has LR 0 and changes nothing
  (train.py lines 438-444). At B = 4096 the warmup is 20 of 160 updates (12.5%), at B = 16 20 of 40,846.
- If P4 changes W 【決定】: the P3 centres stay the centres of the tuning grid (the centre needs only ~2x accuracy, and
  sec. 7.1 extends the grid once); the difference is recorded as a limitation.
- Selection criterion of the main tuning (protocol sec. 7.2, line 136) 【決定】: **steps-to-target** on the primary
  target (fixed in P4), because the paper's quantity is the training CBS (sec. 2.2, 12.2). Fixed now because the P3 runs
  are close to the configuration of tuning candidates (clipping and W may still change). This is not the P3 criterion:
  P3 chooses the centre of the grid by the final 1x development loss (below), because no target exists before P4.
- Divergence in an LR sweep 【決定】: a diverged candidate is an outcome to record (protocol line 128: "発散した候補も
  試行として記録する"), not a cell stop; the immediate stop of protocol sec. 13.3 (line 292) is read as applying to
  production cells (the user's reading of the two lines). NaN/Inf in a run at the P2 LR (the repeat pair) is reported as
  a possible implementation problem before round 2.
- Evaluation compile (D6-4) 【決定】: off (train.py default). One point evaluation costs ~0.29 s (256 sequences,
  P2), ~58 s per run against 10-35 min of training steps; keeping the P1/P2 evaluation path avoids a change of the
  final-evaluation path (train.py line 1255). To be decided again if the subset becomes 2,048 sequences or more.
- Checkpoints: P3 keeps the final checkpoint of every run and 19 checkpoints along the horizon of the round-2 centre
  runs (below). Which production runs keep the 25 / 50 / 90 % checkpoints is decided at the execution decision (P6),
  with the sec. 9 pre-registration.
- Long-memory candidate L (D9-2): defined at the execution decision (P6), before the tuning; the tuning uses the P3
  centres for both memory candidates.

### Variable changed / conditions held fixed
- Changed: LR (grid below), B (16, 256, 4096) and method; the repeats change nothing (same configuration).
- Fixed: commit (main at submission; code as `f54abb7`), data `$PROJECT/data/fineweb_edu_gpt2_7B`, model (train.py
  defaults, P = 33,460,992), seed 101 (development), role pilot, `--horizon-ot 1` (S = 40,846 / 2,553 / 160 updates),
  `--eval-divisions 200` (B = 4096: every update, 160 evaluations), `--eval-seqs 256` in bf16, evaluation compile off,
  final whole-dev fp32, the schedule above, `--diag-every 5` (default), `--clip-norm inf` (measured only),
  `--save-final`, micro-batch min(B, 32), bf16, compile, TF32 (defaults), H100 (`--gpus=h100-80:1`, GPU-shared),
  upstream betas and weight decay (train.py recipes), Muon aux LR ratio 0.015 (D7-3).

### Runs (round 1) 【決定 2026-10-19】
- 4 methods x B = 16, 256, 4096 x 5 LRs, plus one repeat per method and B at the P2 LR = **72 runs**:
  - AdamW, SOAP, KL-SOAP: LR 1e-4, 3e-4, 1e-3, 3e-3, 1e-2 (D9-5 range; half-decade points).
  - Muon: 0.002, 0.006, 0.02, 0.06, 0.2 (around the default 0.02, which D9-5's range does not contain); aux AdamW LR =
    LR x 0.015, i.e. 3e-5 ... 3e-3, so the low end changes both groups.
  - Repeat at the P2 LR: AdamW 1e-3, SOAP 3e-3, Muon 0.02, KL-SOAP 3e-3.
- Jobs: one per method x B (12 jobs, 6 runs each: the five LRs in ascending order, then the repeat), so that the cold
  start (~510 s, P2) is paid once per job. Run tag `lr<value>` as written above (e.g. `lr3e-3`, `lr0.002`), repeat
  `<tag>_r2`; the run_id is unique through the job id and the tag (train.py lines 1047-1062). The analysis reads the LR
  from the ledger (`optimizer_config.lr`), not from the tag.
- Per-run `--cap-gpu-hours` = 1.5 x the estimate (P2 speeds, startup included; the first run of a job with the cold
  start); `--time` = sum of the run caps + 15 min.
- W&B group `exp01-pilot-P3-r1`; ledger `experiment=exp01`, `role=pilot`.

### Selection rule for the centre LR (fixed before the results) 【決定 2026-10-19】
Per method and B, on the ledger value `final_val_loss_full_fp32` (nats/token, whole dev, fp32), by a script:
1. Run classes. Valid: `status == "complete"` and the final loss not null. Unstable: `status == "diverged"` (non-finite
   loss, train.py line 1319). Incomplete: any other status or a complete run without the final loss (cap stop, failed,
   killed, failed final evaluation). An incomplete run puts the cell on hold: its cause is reported, and a rerun (new
   run_id, tag suffix `_rerun`, linked to the failed run) replaces it after the user's approval. A `failed` run with a
   linear-algebra error at a high LR is reported and classed by the user before the rule continues.
2. Score of an LR: the mean final loss of its valid runs; an LR with any unstable run, or without a valid run, has no
   score.
3. Best = the scored LR with the lowest score; an exact tie goes to the smaller LR.
4. Edge (round-1 scores): if the best is the lowest or highest round-1 grid point, round 2 adds one run at the next
   half-decade point outward (AdamW / SOAP / KL-SOAP 3e-5 or 3e-2; Muon 0.0006 or 0.6).
5. Noise (round-1 scores): s = |loss(P2 LR) - loss(P2 LR, `_r2`)| if both runs are valid, otherwise null. If s is null,
   or the gap between the best and the second-best score is smaller than s, round 2 adds one run at the second-best LR
   (the best LR always gets one, below).
6. After round 2, steps 2-3 are applied once to all valid runs of rounds 1 and 2; nothing further is repeated. The best
   is the centre. Flags recorded: "edge" if the centre is the outward point of step 4, "bounded by instability" if the
   outward point of step 4 is unstable, "noisy" if step 5 triggered. A cell without any scored LR is reported and
   decided by the user.
7. Centre at B = 64 and 1024 (not run): the geometric mean of the neighbouring measured centres (64 and 1024 are the
   log-midpoints of 16-256 and 256-4096) 【未確認: interpolation】.

### Round 2 【決定 2026-10-19】
- Always: one run per cell at the round-1 best LR (tag `<tag>_c`), with `--save-every N`, N = ceil(S / 20) = 2,043 /
  128 / 8 for B = 16 / 256 / 4096: 19 checkpoints along the horizon (train.py lines 1160-1161, 1349: multiples of N
  below S; the final checkpoint is saved once by `--save-final`). 12 runs, 127.6 GB (P2 `final.pt` sizes; Claude's
  computation; Ocean 757 GB free on 2026-10-18). They give (a) checkpoints near the later target for D6-2 / D6-3 and
  (b) a same-configuration pair at the round-1 best LR, s_c = |round-1 run - round-2 run|, for the P4 criteria
  (item (v)). The saves add moment-diagnostic points, which only read tensors.
- When triggered: the runs of steps 4 and 5. Worst case 3 runs per cell (best, second-best, outward point).
- One submission after the round-1 analysis, with the settings of round 1; one job per method (4 jobs; runs in the
  order B = 16, 256, 4096 and, within a B, best, outward point, second-best), so that the cold start is paid 4 times.
  Expected ~8 SU (12 runs + 4 cold starts), worst case ~22 SU (36 runs); limit **25 SU** of use (the pilot is counted
  on use, revision above). Per-run caps 1.5 x the estimate as in round 1 (sum <= 33.4 SU in the worst case, checked
  in budget layer 1).
- Its job scripts are committed after round 1, so `protocol_revision` differs from round 1: `scripts/` and
  `third_party/` must be unchanged between the two commits (checked with `git diff --stat`). W&B group
  `exp01-pilot-P3-r1` (the job id keeps the run_ids apart).

### Upper end of the batch range (fixed now, applied in P4) 【決定 2026-10-19】
- The P4 primary target is chosen without reference to the B = 4096 curves.
- The target and this test use curves measured with the evaluation setting chosen by D6-2 / D6-3. If that setting is
  the P3 one (256 sequences, bf16), the P3 curves are used; otherwise the centre-LR curves are measured again in P4 with
  the chosen setting (cost counted in P4).
- B = 4096 stays in the grid if, for every method, every valid run at its P3 centre LR at B = 4096 has an evaluation
  point at or before update S - K = 144 (the decay start) whose loss is at or below the target. This test does not
  decide item (i) (cells reaching the target in the decay part), which is recorded before P4.
- Otherwise the upper end is lowered to B = 2048; P4 runs every method at B = 2048 at the LR log-linear between the
  measured centres of 256 and 4096 (lr_256^(1/4) x lr_4096^(3/4)) and applies the same test (S - K = 288); if that
  fails too, the upper end is 1024.
- Reason: sec. 6.3 "too few updates" is read as "the target and knee cannot be identified" (sec. 6.4); choosing the
  target without the B = 4096 curves keeps the target choice from deciding the range (CLAUDE.md sec. 8.1).

### Clipping threshold (procedure fixed now, value before P4) 【決定 2026-10-19】
One threshold for every method and B (D5-3), from the pre-clip gradient norms (`grad_norms.npy`) after the warmup of
the P3 runs at the centre LR; the quantile and the bias criteria are recorded before that analysis is run (before P4).
The fraction of P3 steps that would have been clipped is reported.

### Completion criteria (fixed before the run)
1. Every run of rounds 1 and 2 has a ledger record (any status) with `protocol_revision` equal to the commit at its
   submission, and its job log line `run <n> <tag> <method> exit <code>`.
2. No null in `REQUIRED_AT_START` of any run; valid runs: `throughput.steps_done` = S, finite first and final train
   loss, `throughput.peak_vram_reserved_gb` <= 70 GiB (P2 C6); each round-2 centre run has its 19 checkpoints.
3. For each of the 12 method x B cells, the selection rule gives a centre LR (possibly with a flag).
**P3: COMPLETE** when 1-3 hold. A failure of 1-2 is reported with its cause; a rerun needs the user's approval.

Recorded only: per run the final loss and the eval curve; per cell the scores, s, s_c, the gap, the centre and its
flags; peak reserved memory of each run against P2 at the same method and B (largest 26.1 GiB; a growth over 160-200
evaluations would show here); the gradient-norm quantiles; tokens/s and SU against P2; KL-SOAP clamp fraction.

### Analysis 【決定 2026-10-19】
`experiments/exp01_pilot/p3_check.py` (spec 3-1, written and tested on synthetic inputs before the results), run on the
Mac on copies of the ledgers, `eval_curve.jsonl`, `grad_norms.npy`, the checkpoint listing (`stat`), the job logs and
sacct (no W&B). Outputs: `results/p3_round1.json` (scores, flags, the list of round-2 runs), `results/p3_verdict.json`
after round 2 (centres, s_c, completion criteria), figures by code (final loss against LR per method and B; eval curves
at the centre; gradient-norm quantiles) with the rules of spec 1-4 sec. 3.1.

### Cost 【決定 2026-10-19】
- Expected round 1: 46 SU (P2 speeds, warm starts + 12 cold starts; Claude's computation; a reviewer's 44.6).
  Run caps 69.6 SU; with `--time` = run caps + 15 min the jobs can hold up to 75.6 SU.
- Round 2: expected ~8 SU, worst case ~22 SU, limit 25 SU of use; caps up to 33.4 SU.
- Evaluation comparison (D6-2, D6-3) with `eval_checkpoint.py`: < 1 SU 【推測】, designed with its criteria before it
  is run.
- Pilot budget on use (revision above): 7.49 (sacct) + 46 + round 2 (8-22) + P4 (2-9) + P5 (~12-24) = 76-109 SU of
  120 【推測】. P5 is planned as one LR per method at one representative condition (~12 SU); whether the 1x LR ranking
  holds at 8x is checked in the 8x tuning. The P5 ranking criterion is fixed in the P5 pre-registration.
- Budget layer 1 at submission: spent not yet shown in `projects` + running caps + 75.6 + 33.4 + reserve 295 <=
  remaining (`projects`).

### What P3 can and cannot show
- Can show: per method and B (16, 256, 4096) the LR with the lowest final 1x development loss under the fixed schedule;
  whether it is at the edge of the grid or bounded by instability; learning curves for P4; the same-configuration
  spread at the P2 LR and at the round-1 best LR (one pair each per cell).
- Cannot show: centre LRs at 8x (P5, tuning) or at B = 64 and 1024 (interpolated); the effect of W (judged in P4; at
  B = 4096 the warmup is 12.5% of the run); seed-to-seed variation (one seed; the repeats measure GPU non-determinism
  only, P1b B4); a precise noise floor (one pair per LR and cell; in P1b the KL-SOAP pairs varied tenfold and the spread
  depended on LR); any ranking of methods; the effect of clipping (runs unclipped). Means over two runs and single runs
  are compared in step 6 as they are.

### Clarifications before any P3 job (2026-10-19; decided by the user after independent reviews of spec 3-1)
They take precedence over the text above; no setting, LR, run or criterion of the pre-registration in `9ea08ac`
changes in substance.
- P3-C1 (B = 2048 numbers): train.py rounds S = round(OT x 20P / (B x L)) half-to-even (`horizon_steps`, lines
  429-436), so for B = 2048 S = 319, K = 32 and S - K = **287** (not 288, Claude's error: ceil was used). The 1x values
  for B = 16, 256, 4096 above are right.
- P3-C2 (caps and the round-2 limit): per-run caps are 1.5 x the unrounded estimate, rounded up to 0.01 GPU-hours
  (spec 3-1 sec. 3.2). The 12 round-1 `--time` values, rounded up to the minute, sum to 75.7 SU (75.6 before
  rounding). The worst-case round-2 caps (36 runs) sum to 16.90 GPU-hours = **33.8 SU** (not 33.4); the "limit 25 SU of
  use" is checked before the round-2 submission on 2 x the sum of the estimates (worst case 22.7 SU). Budget layer 1:
  spent not yet shown + running caps + 75.7 + 33.8 + reserve 295 <= remaining.
- P3-C3 (log lines): a run's log line is matched by (job, n, tag, method), n being its position in the job.
- P3-C4 (failed runs and reruns): the user's class of a `failed` run (`unstable` or `incomplete`, step 1) is written
  in a committed file `experiments/exp01_pilot/p3_user_classes.tsv` (run_id, class, decided_at, note) before the
  analysis uses it. A rerun (tag `<tag>_rerun`) replaces its run in the selection rule and in the completion criteria;
  the replaced run stays in the record. "The commit at its submission" (criterion 1) is the commit printed in the run's
  own job log.
- P3-C5 (rule details): with a single scored LR no noise run is added (flag `single_scored_lr`); a round-1 cell
  without any scored LR is on hold; after round 2, unstable runs remove their LR's score as in step 2; if the centre
  moves away from the round-1 best, the round-2 centre run keeps its 19 checkpoints and the quantiles and curves are
  taken at the final centre (flag `centre_moved`). Rounds are told apart by the Slurm job name
  (`exp01-P3-r1-*`, `exp01-P3-r2-*`, `exp01-P3-rerun-*`).
- P3-C6 (code between rounds): nothing is merged into `scripts/` or `third_party/` from the round-1 submission to the
  round-2 submission (the probe code of track B stays on its branch until then); `p3_r2.sbatch` checks it.
- P3-C7 (s, s_c and what they can be used for; decided 2026-10-19 18:09 EDT after a cross-phase review): s (round-1
  pair at the P2 LR, one job, one node) and s_c (round-1 run against the round-2 centre run: different jobs, nodes and
  commits, and only the centre run has the 19 saves and their extra gradient-norm reads) are recorded as separate
  quantities and never pooled; P4 decides how each enters its criteria (item (v)). Whether saves and diagnostics
  change the GPU trajectory is not verified (P2 AdamW B16 observation, notebook 2026-10-17; the CPU read-only test
  covers AdamW, Muon and SOAP only); spec 3-1 adds a CPU test, `--save-every` against none, for all four methods. A
  GPU check under `--deterministic` (~1 SU, not in the protocol) is decided by the user if s_c is clearly larger than
  s. Recorded only, per cell: the flag "best-to-second gap < s_c" (the selection rule is unchanged); s is measured at
  the P2 LR only and does not give the spread at the best LRs (P1b: the spread depends on LR); the "GPU
  non-determinism only" reading of the repeats rests on P1b B4 (test_small, B = 16, no gradient accumulation) and is
  not verified for B >= 64 with accumulation.
- P3-C8 (paths new on the GPU and like-for-like limits): the decay with f > 0 and m = 0 (an update with LR 0) runs on
  the GPU for the first time (P1, P1b, P2 used f = 0); in `kl_opt.py` (lines 298-302) and `soap.py` (178-204) the LR
  only scales the step and the weight decay. Spec 3-1 adds a CPU test of a full run with f = 0.10, m = 0 for all four
  methods. After submission, the first completed runs (~25 min) are checked (`status`, `horizon_fraction_reached` = 1,
  `throughput.steps_done` = S, finite final loss); a failure linked to the decay or LR 0 cancels the remaining jobs and
  is reported. Comparisons with P2 are checks, not like-for-like measurements: at B = 4096 every update of P3 is a
  moment point with a gradient-norm read (in P2 about one update in six), so its tokens/s may be lower; memory growth
  over evaluations is judged at B = 256 and 4096 only (P2 had no point evaluation at B = 16) and only through the run
  maximum; the ledger `env` fields are compared with P2's; P3 use totals are not added to the cap totals of P1-P2.

## P3: results
Round 1 ran 2026-10-19/20 at main `8289e92` (12 jobs, submitted 2026-10-19 19:47 EDT from login011; notebook
2026-10-19 "P3 round 1: submission"). Round 2 ran 2026-10-20 at main `18525ef` (4 jobs, submitted 00:35 EDT from
login014; run list `p3_round2_runs.tsv`, written by the round-1 analysis and committed before the submission; notebook
2026-10-20). Analysis: `p3_check.py` (spec 3-1) on the Mac, round 1 at `fa5adf2` (exit 0, OK,
`results/p3_round1.json`), round 2 at `ba3ad3c` (clean tree) on copies of all P3 inputs in `logs/exp01_P3_r2/` (282
files; SHA-256 manifest `e0dc97887176…` equal on Bridges-2 and the Mac, 282 of 282 files OK); exit 0;
`results/p3_verdict.json` (sha256 starts `7c79e1184044`). No W&B access.

| Round | Jobs | sacct | SU (elapsed x 2) |
|---|---|---|---|
| 1 | 49492460, 49492463-49492473 (one per method x B, 6 runs each) | all COMPLETED 0:0 | 43.50 (run caps 69.6) |
| 2 | 49499450 AdamW (4 runs, w006), 49499451 SOAP (4, w005), 49499452 Muon (3, w006), 49499453 KL-SOAP (5, w002) | all COMPLETED 0:0; 00:56:17, 01:23:34, 00:47:42, 01:35:47 | 9.44 (limit 25; estimate 10.18) |

- P3 total **52.94 SU**; every job used 0.81-0.99 of its estimate (per-job table in notebook 2026-10-20). Pilot use
  so far 7.49 (P1-P2) + 52.94 = 60.43 SU of the 120 SU pilot cap.

**Verdict: P3: COMPLETE** (completion criteria 1-3 as fixed before the run, with P3-C1 to P3-C8).

| Criterion | Result |
|---|---|
| 1. ledger and job-log line for every run; `protocol_revision` = the commit in the run's job log | PASS, 88 of 88 (round 1 `8289e92`, round 2 `18525ef`; `scripts/` and `third_party/` of both equal those of `f54abb7`) |
| 2. no null in `REQUIRED_AT_START`; valid runs: S steps, finite losses, peak reserved <= 70 GiB; 19 checkpoints per centre run | PASS, 88 of 88; largest 26.10 GiB; 12 of 12 centre runs with 19 checkpoints |
| 3. a centre LR for each of the 12 cells | PASS, 12 of 12 |

- No run diverged or failed; no rerun, no user class. Environment (`env` fields) against P2: no difference. The
  committed round-2 run list equals the list recomputed from the round-1 data.
- Claude recomputed both rounds from the final losses in the JSON with the rule of spec 3-1 sec. 5.3 (scores, best,
  second, gap, s, s_c, flags, interpolation): all 12 cells equal (round 1 on 2026-10-20 ~00:30, round 2 ~09:40 EDT).

**Centre LRs** (`final_val_loss_full_fp32`, whole dev, fp32; selection rule steps 1-6). The round-1 best was confirmed
in all 12 cells (no `centre_moved`); no `edge`, `bounded_by_instability` or `single_scored_lr`; `noisy` in 4 cells.
B = 64, 1024 and 2048 are interpolated (spec 3-1 sec. 5.3 step 7; B = 2048 as in "Upper end of the batch
range"), not measured.

| Method | B = 16 | B = 256 | B = 4096 | B = 64 | B = 1024 | B = 2048 |
|---|---|---|---|---|---|---|
| AdamW | 1e-3 | 1e-3 | 3e-4 | 0.001 | 0.000548 | 0.000405 |
| SOAP | 1e-3 | 3e-3 | 3e-3 | 0.00173 | 0.003 | 0.003 |
| Muon | 0.006 | 0.02 | 0.06 | 0.011 | 0.0346 | 0.0456 |
| KL-SOAP | 1e-3 | 3e-3 | 1e-3 | 0.00173 | 0.00173 | 0.00132 |

Per cell after round 2 (score = mean final loss of the valid runs at that LR, nats/token; gap = second - centre; s =
|P2-LR run - P2-LR `_r2` run|, same job, at the P2 LR; s_c = |round-1 run - round-2 centre run| at the round-1 best,
different jobs; s_c_r2 the same against the `_r2` run where the best is the P2 LR; table generated by code from
`results/p3_verdict.json`):

| Method | B | centre (score, runs) | second (score) | gap | s | s_c | s_c_r2 | gap < s_c | flags |
|---|---|---|---|---|---|---|---|---|---|
| AdamW | 16 | 1e-3 (3.7703, 3) | 3e-4 (3.7948) | 0.0245 | 0.0007 | 0.0222 | 0.0228 | no | - |
| AdamW | 256 | 1e-3 (3.7204, 3) | 3e-3 (3.7252) | 0.0049 | 0.0421 | 0.0425 | 0.0846 | yes | noisy |
| AdamW | 4096 | 3e-4 (5.9944, 2) | 1e-3 (6.2299) | 0.2355 | 0.0576 | 0.0028 | null | no | - |
| SOAP | 16 | 1e-3 (3.7229, 2) | 3e-4 (3.7401) | 0.0172 | 0.0035 | 0.0041 | null | no | - |
| SOAP | 256 | 3e-3 (3.5758, 3) | 1e-2 (3.5962) | 0.0204 | 0.0108 | 0.0089 | 0.0020 | no | - |
| SOAP | 4096 | 3e-3 (5.0883, 3) | 1e-3 (5.3459) | 0.2575 | 0.3023 | 0.0623 | 0.2400 | no | noisy |
| Muon | 16 | 0.006 (3.8002, 2) | 0.002 (3.9725) | 0.1724 | 0.0170 | 0.0001 | null | no | - |
| Muon | 256 | 0.02 (3.7231, 3) | 0.006 (4.0585) | 0.3354 | 0.0015 | 0.0033 | 0.0019 | no | - |
| Muon | 4096 | 0.06 (5.0529, 2) | 0.2 (5.5626) | 0.5097 | 0.0024 | 0.0195 | null | no | - |
| KL-SOAP | 16 | 1e-3 (3.6390, 2) | 3e-4 (3.6462) | 0.0072 | 0.0031 | 0.0002 | null | no | - |
| KL-SOAP | 256 | 3e-3 (3.5804, 3) | 1e-2 (3.5853) | 0.0050 | 0.0136 | 0.0188 | 0.0324 | yes | noisy |
| KL-SOAP | 4096 | 1e-3 (5.3688, 2) | 3e-3 (5.6071) | 0.2383 | 0.7520 | 0.0597 | null | no | noisy |

- Same-configuration spread, recorded only (P3-C7; s and s_c are not pooled): at the same LR, s_c is up to ~34x
  larger than s (AdamW B = 16 at 1e-3: s 0.0007, s_c 0.022 and 0.023) and s up to ~5x larger than s_c (SOAP B = 256
  at 3e-3: s 0.011, s_c_r2 0.0020; SOAP B = 4096 at 3e-3: s 0.30, s_c 0.062 and 0.24). In AdamW B = 16 the centre run is already 0.18 above both round-1 runs at the first
  point evaluation (update 205), before its first save (update 2,043); the two round-1 runs differ by < 0.01 up to
  update 409 (from `figures/p3_fig2_curves_verdict.csv`). At B = 4096 update 1 agrees across jobs in all four cells
  (differences <= 1.2e-6), consistent with the same initialisation and first batch.
- P3-C7 ("s_c clearly larger than s"; no threshold was fixed): s_c / s is ~34x in AdamW B = 16 and 2.0-2.4x in
  AdamW B = 256 (s_c_r2), Muon B = 256 and KL-SOAP B = 256. The GPU check under `--deterministic` (~1 SU, not in the
  protocol) is for the user to decide (notebook 2026-10-20).
- An exploratory look (not pre-registered) at the B = 4096 pairs is recorded in notebook 2026-10-20.

Figures (`p3_check.py`, layout check OK for all; each with its CSV): round 1 `figures/p3_fig1_loss_vs_lr_round1.png`;
final `p3_fig1_loss_vs_lr_verdict.png` (final loss against LR, centre circled), `p3_fig2_curves_verdict.png`
(point-evaluation curves at the centre LR), `p3_fig3_grad_norms_verdict.png` (pre-clip gradient-norm quantiles after
the warmup), `p3_fig4_memory_verdict.png` (peak reserved memory; the P2 markers lie under the P3 markers).

## P3: what the results show and do not show
(The pre-run version of this section is "What P3 can and cannot show" above; this is the version after the results.)
- Show: under the pre-registered rule, the centre LR of each method at B = 16, 256 and 4096 (1x, W = 20, f = 0.10,
  m = 0, unclipped), i.e. the centres of the tuning candidates {1/4, 1/2, 1, 2} x centre (protocol sec. 7.1); round 2
  confirmed every round-1 best. Within the 100x grid every LR trained without divergence, and no centre is at a grid
  end.
- Show: at B = 4096 (160 updates) the centre scores are 5.05-5.99 nats/token, against 3.58-3.72 at B = 256 and
  3.64-3.80 at B = 16; this bears on the upper-end test of P4 (not applied here).
- Show: one same-configuration pair per cell is a poor estimate of the run-to-run spread: at the same LR the cross-job
  pair (s_c) is up to ~34x larger than the same-job pair (s), and s up to ~5x larger than s_c. At B = 4096 the
  same-job spreads s of SOAP and KL-SOAP (0.30, 0.75, at the P2 LR 3e-3) are as large as the LR gaps (0.26, 0.24);
  the cross-job s_c at their centres are about a quarter of the gaps (0.062, 0.060), SOAP's s_c_r2 0.24.
- Show: the decay to LR 0 runs on the GPU for all methods (P3-C8); memory <= 26.1 GiB; cost within the estimates.
- Do not show: the best LR to better than the grid step (half a decade, about 3x); the order of the two best LRs in
  AdamW B = 256 and KL-SOAP B = 256 (gap < s_c) and, given the spread, in SOAP and KL-SOAP B = 4096; centre LRs at
  B = 64, 1024 and 2048 (interpolated) or at 8x (P5); the effect of W, clipping or another seed; any ranking of
  methods (one seed, final-loss criterion, not the steps-to-target criterion of the tuning); the cause of the
  run-to-run differences (GPU non-determinism, node, position in the job or the saves are not separated; P3-C7);
  whether B = 4096 stays in the grid (P4).

## P4: setup (target, evaluation setting, clipping threshold, upper end and knee at 1x)
Status: pre-registration (drafted by Claude in the chat; decisions A-I by the user on 2026-10-20, 11:27-20:20 EDT,
recorded in notebook 2026-10-20 "P4 plan review and decisions A-I", `fe8d4d0`; each decision checked by an independent
reviewer before it was shown; this text reviewed twice by an independent reviewer; P-1 to P-4 below proposed by Claude
and decided by the user on 2026-10-20 21:00 EDT, all as recommended). Committed, with the notebook setup section, before
any P4 job (CLAUDE.md sec. 4.1).

### Purpose
- Protocol sec. 6 step 4 at 1x: choose the primary target and the two sensitivity targets from the development curves
  (after the warmup and the initial drop, evaluable by every main method) and check that the curves at small, middle
  and large B are not linear-scaling everywhere or saturated everywhere.
- Apply the upper-end rule fixed in P3 (sec. 6.3), as revised below.
- Fix the items to be recorded before P4 (handoff 2026-10-15 sec. 5): (i) cells that reach the target in the decay
  (decision G); (ii) W (E); (iii) the clipping threshold and the bias criteria (F); (iv) the evaluation subset and
  precision (C); (v) s and s_c (H).
- Fix the rules for 8x; they are applied in P5 to the 8x curves (decision A; list at the end of this section).
- P4 tests none of H1-H3 and compares no methods. Expected 【推測】: B = 4096 fails the upper-end test (P3 centre
  scores 5.05-5.99 at B = 4096 against 3.58-3.72 at B = 256); no expectation about the knee.

### Revisions of earlier decisions recorded with this pre-registration
- README "P3: setup", "Selection criterion of the main tuning ... steps-to-target on the primary target (fixed in
  P4)": the target is chosen per horizon with the same rule; the 1x primary target is fixed in P4, the 8x primary
  target after P5 and before P6 (decision A). Protocol sec. 6.4 "one target" is read as one primary target per
  horizon. Claims across horizons are limited to differences at the per-horizon targets (target depth and horizon are
  not separable).
- README "P3: setup", "W stays a starting value, judged in P4": W = 20 is fixed (decision E, rule in step 5).
- README "Upper end of the batch range": the untested fallback "if that fails too, the upper end is 1024" is replaced
  by step 4 (decision D: B = 2048, 1024 and 512 tested together, monotone rule) with the noise margin of decision H,
  which makes the test stricter than in P3's text. S - K at B = 2048 is 287 (P3-C1).
- README "P3: setup", Cost, "P5 ... one LR per method at one representative condition (~12 SU)": P5 grows to 8 runs
  (~26 SU), 12 if B = 4096 fails at 8x (decision I).
- P-1 【決定 2026-10-20 21:00】 README "Upper end", "otherwise the centre-LR curves are measured again in P4 with the chosen
  setting", and decision C's note that the knee and W curves then need it. Since step 1 chooses the cheapest passing
  setting and the P3 setting (256, bf16) is the cheapest, a different setting is chosen only if the P3 setting fails the
  criterion. In that case: the targets come from checkpoints in the chosen setting (decision B, no change); B = 4096 is
  judged on its round-2 centre run's checkpoints (decision D, no change); the upper-end runs use the chosen setting (no
  change); W needs no curve (decision E). Only the reference reach steps of the knee check remain. Options: (a) (chosen)
  J-eval also evaluates checkpoints 1 and 2 of the 8 reference runs (+~0.44 SU) and, if the P3 setting fails, the
  reference reach steps come from checkpoints 1-10 in the chosen setting (bracket = 5% of the horizon, wider than the
  point evaluations); not chosen: (b) the 8 reference runs are trained again with the chosen setting (~8 SU; the
  worst-case pilot total would exceed 120 SU); (c) mixed settings recorded and the knee check decided at P6. sigma_m and
  m_m stay in the P3 setting in every case (a failed P3 setting may inflate them, i.e. make the tests more conservative
  【推測】; recorded).
- P-2 【決定 2026-10-20 21:00】 the validity conditions of step 3 (V1, V2), which decision B left to this
  pre-registration.
- P-4 【決定 2026-10-20 21:00】 a P4 limit of 16 SU of use (sacct; the maximum over the branches of the cost section is 15.1
  SU).
- P-3 【決定 2026-10-20 21:00】 decision C says `eval_checkpoint.py` is changed to evaluate several checkpoints per
  start. Instead: a new script `experiments/exp01_pilot/p4_eval_ckpts.py` that calls the same `evaluate` of `train.py`
  (line 906), so that `scripts/` stays equal to `f54abb7` for every scored P4 and P5 run (the code check carried to
  the P4 and P5 specs, notebook 2026-10-19). Same numbers, no change to the training code.

### Variable changed / conditions held fixed
- P4 trains new runs only for the upper-end test (B = 2048, 1024, 512, only if B = 4096 fails). Changed: B; the LR
  follows from B (interpolated). Fixed: the P3 settings (README "P3: setup", "Variable changed / conditions held
  fixed": commit with `scripts/` and `third_party/` equal to `f54abb7`, data, model, seed 101, role pilot,
  `--horizon-ot 1`, `--eval-divisions 200`, `--warmup-steps 20 --decay-frac 0.10 --final-lr-frac 0`,
  `--diag-every 5`, `--clip-norm inf`, `--save-final`, micro-batch min(B, 32), bf16, compile, TF32, H100, upstream
  betas and weight decay, Muon aux LR ratio 0.015), except the point evaluation, which uses the setting chosen in
  step 1 (`--eval-seqs`, `--eval-precision`; evaluation compile off unless the user decides otherwise, step 1).
- The evaluation comparison trains nothing; it reads P3 checkpoints.
- Metrics: the loss differences of step 1; tau; the three targets; sigma_m, m_m; the reach updates; e per segment.

### Inputs from P3 (Mac copies in `logs/exp01_P3/`, `logs/exp01_P3_r2/`; checkpoints on Bridges-2)
- Reference runs (decision B): the round-2 centre run of each method at B = 16 and 256 (8 runs); checkpoint k is at
  update k x N (N = 2043 at B = 16, 128 at B = 256): checkpoints 3, 5, 10 at 15.01 / 25.01 / 50.02% (B = 16) and
  15.04 / 25.07 / 50.14% (B = 256) of the horizon (Claude's computation).
- Point-evaluation curves (`eval_curve.jsonl`, 256 sequences, bf16; 200 points at B = 16 and 256, 160 at 4096) and
  pre-clip gradient norms (`grad_norms.npy`) of every valid centre-LR run (README "P3: results": 2-3 per cell).
- The round-2 centre runs at B = 4096 (checkpoints every 8 updates; checkpoint 18 at update 144 = S - K).

### Step 1: evaluation setting (decision C) 【決定 2026-10-20】
- Job J-eval (W&B group `exp01-pilot-P4`, job type eval): the 8 reference runs, checkpoints 1-10 (80 checkpoints;
  1 and 2 for P-1 (a)), each evaluated with sizes {256, 1024, 2048, all} x {bf16, fp32}, compile off (all = the
  11,791 sequences of `dev.bin`; size n = its first n sequences); sizes 2048 and all also with compile on at
  checkpoint 5. Reference: all, fp32, compile off (the final evaluation).
- For each setting s: d = loss_s - loss_reference at checkpoints 3-10 of the 8 runs (64 values); range_s = max d -
  min d. delta (Claude's addition, computable form of decision C) = min over the 8 runs of (loss at the first point
  evaluation at >= 20% of the horizon tokens - loss at the first point at >= 30%) / (number of evaluation intervals
  between the two points), on the P3 point-evaluation curves. Chosen setting: the first setting with range_s < delta
  in the order of production cost (200 runs x 200 point evaluations, compile off; Claude's computation from the P2
  speeds): 256 bf16 6.5 SU < 256 fp32 12.2 < 1024 bf16 25.9 < 1024 fp32 48.9 < 2048 bf16 51.9 < 2048 fp32 97.8 <
  all bf16 298.7 < all fp32 563.3 (the reference itself, d = 0). Recorded: whether checkpoints 3 and 10 alone pass.
- Compile: off if the chosen size is < 2048 (P3 decision). If it is >= 2048, the user decides compile from the
  compile-on values, the cost (2048 bf16: 51.9 -> 14.8 SU) and the change of the final-evaluation path (`train.py`
  lines 1155, 1255, 1372: the same `eval_model` for the point and the final evaluation).
- Evaluation interval: 200 divisions kept; per reference cell, one interval (updates) is recorded next to the
  cross-job reach-step differences of step 3 (no floor); P6 decides whether to shorten it.
- Recorded for every P4 run and later run: the difference between the last point evaluation and the final whole-dev
  fp32 evaluation (large-B check, no extra cost).

### Step 2: clipping threshold (decision F) 【決定 2026-10-20】
- tau = max over the 12 P3 cells (method x B = 16, 256, 4096) of the 0.999 quantile (`numpy.quantile`, linear) of the
  pooled post-warmup (update >= 21, decay included) pre-clip norms of the valid centre-LR runs. Reported: the cell and
  update that set tau; the firing rates at tau, tau x 0.5 and tau x 2, after and during the warmup, and the shrink
  factor min(1, tau / ||g||), for the P3 runs and for the P4 upper-end runs (unclipped: would-be values). At
  B = 4096 a cell has 280-420 values, so its 0.999 quantile is close to its maximum.
- Bias criteria for the tuning and confirmation runs and the clipping-off slices (F3a): as recorded in notebook
  2026-10-20 (decision F); repeated in the tuning pre-registration.

### Step 3: targets and noise scales (decisions B, H) 【決定 2026-10-20】
- For every setting of step 1: target(p) = the highest loss of the 8 reference runs at checkpoint 3, 5, 10 for
  p = 0.15, 0.25 (primary), 0.5. The P4 targets are the values in the chosen setting; the P3-setting values are used
  with the P3 curves (V2, sigma_m, m_m, the reference reach steps unless P-1 (a) applies).
- Validity (P-2): (V1, "after the warmup and the initial drop") every reference run's loss at checkpoint 1 (5% of
  the horizon) is above target(0.15) in the chosen setting; (V2) every other valid centre-LR run at B = 16 and 256
  (round 1) has a point evaluation at or before S - K at or below the P3-setting primary target. A failure is reported
  and the user decides before the targets are used; the rule is not replaced automatically.
- sigma_m (per method; knee check) = the largest |S_a - S_b| / min(S_a, S_b) of the reach updates to the P3-setting
  primary target over the cross-job centre-LR pairs (round-1 run vs round-2 centre run) at B = 16 and 256; reach update
  = the first point evaluation at or below the target; no floor. Same-job (s-type) pairs: recorded only.
- m_m (per method; upper-end margin) = the largest absolute difference of the point losses at the last evaluation
  point at or before S - K over the method's cross-job centre-LR pairs at B = 256 and 4096 (P3 setting).
- Limitations (decision H): the pairs of a cell share the round-2 run; all pairs share seed 101, so the scales may be
  smaller than the spread between confirmation seeds; the noisiest methods tend to set the upper end.

### Step 4: upper end (decisions D, H) 【決定 2026-10-20】
- Test at a B: every valid run of each method at that B has a point evaluation at or before update S - K (included)
  with loss <= target(0.25) - m_m, in the chosen setting.
- B = 4096 (P3 runs): if the chosen setting is the P3 setting, on the P3 curves of all valid centre-LR runs; otherwise
  the round-2 centre run's checkpoints up to update 144 (every 8 updates) are evaluated with the chosen setting (small
  job, <= 0.3 SU): its failure fails B = 4096; if it passes, the other valid runs are measured again (~3 SU).
- If B = 4096 fails, B = 2048, 1024 and 512 are trained together (one job per method, 3 runs in the order 2048,
  1024, 512): LR (interpolated, README rule) AdamW 0.000405 / 0.000548 / 0.00074, SOAP 0.003 / 0.003 / 0.003, Muon
  0.0456 / 0.0346 / 0.0263, KL-SOAP 0.00132 / 0.00173 / 0.00228 for B = 2048 / 1024 / 512; S = 319 / 638 / 1,276,
  S - K = 287 / 574 / 1,148; 199 point evaluations each (the 200th point falls after S; the last value is the final
  subset evaluation, `train.py` lines 488-499, 1360-1363). Tag `lr<value>_B<b>`, W&B group `exp01-pilot-P4`, ledger
  `experiment=exp01`, `role=pilot`.
- Upper end U = the largest B in {512, 1024, 2048, 4096} that passes and for which every smaller tested B passes
  (monotone rule, Claude's addition); U = 256 if no B satisfies this. With U = 256, the observability of the range (sec.
  6.6, the 5-point grid bracketing the knee, sec. 6 end) and sec. 13.3 are judged at P6, as is the position of the 5
  grid points.
- Run classes, incomplete and diverged runs: as in README "P3: setup", "Selection rule", step 1; reported; a rerun
  needs the user's decision. Limitations: the LR at 512-2048 is interpolated, not tuned (a failure may come from the
  LR); the runs are unclipped (production clipping may change early large-B trajectories).

### Step 5: knee check, W and decay-region reaches (decisions G, E) 【決定 2026-10-20】
- Per method, S(B) = the reach update to target(0.25) at both ends of the reach bracket (the last point above and the
  first point at or below the target): reference runs from the P3-setting curves at the P3-setting target (P-1 (a):
  from checkpoints in the chosen setting if the P3 setting failed), upper-end runs from their chosen-setting curves,
  U = 4096 as in step 4. Segments 16 -> 256 and 256 -> U (one segment if U = 256; the segments through the other
  tested B recorded). e = ln(S(B1)/S(B2)) / ln(B2/B1) from the bracket ends gives [e_min, e_max];
  delta_e = 2 ln(1 + sigma_m) / ln(B2/B1); the interval [e_min - delta_e, e_max + delta_e].
- Outcomes per method (the interval form and the one-segment judgement with U = 256 are Claude's additions): "all
  linear-scaling" if e_min - delta_e >= 0.8 on every segment; "all saturation" if e_max + delta_e <= 0.2 on every
  segment; "undetermined" if neither holds but values inside the intervals could make one of them hold (every segment
  has e_max + delta_e >= 0.8, or every segment has e_min - delta_e <= 0.2); "passes" otherwise; e < 0 and e > 1 reported
  separately. Under the sec. 2.2 model, e >= 0.8 on 16 -> 256 iff Bcrit >= 308 and e <= 0.2 iff Bcrit <= 13; on 256 ->
  512 / 1024 / 2048 / 4096: >= 1,466 / 2,148 / 3,219 / 4,926 and <= 89 / 122 / 163 / 213 (Claude's computation).
- Remedies (p = 0.25 is not changed): all saturation -> an auxiliary endpoint below 16 considered at P6; all
  linear-scaling -> "out of range (above)" at 1x; P6 judges sec. 6.6 and 13.3. Sensitivity targets checked the same
  way, record only; a run that does not reach a sensitivity target is recorded as not reached (censored), never given
  its last step. The check is repeated on the selected development runs after the tuning, before the confirmation
  runs. Bias recorded: the upper-end runs are runs that reached, so e may lean to linear.
- W = 20 (E1): W / (S - K) at U recorded (sec. 6.3, record only); the production fits (sec. 12.2) use S(B) (main) and
  S(B) - W (sensitivity), and a conclusion whose direction differs (order of Bcrit between methods, direction of the
  1x -> 8x change) is reported as "warmup-dependent"; the upper-end runs record the warmup gradient-norm maximum and
  loss rises, and a divergence in or right after the warmup is put to the user before the tuning. Limitations: KL-SOAP
  beta2 = 0.98 (memory ~50 updates) and no bias correction; SOAP and KL-SOAP leave the parameters unchanged in update 1.
- Item (i) (G2a): reaches in the decay count (right-censored only at the end of the run, sec. 12.2) and are flagged;
  sensitivity fits censor at S - K, and a conclusion whose direction changes is reported as "decay-dependent";
  censored runs enter the fits as censored observations (method pre-registered before the confirmation runs).

### Completion criteria (fixed before the run)
1. J-eval complete: every (checkpoint, setting) line finite; a setting chosen by step 1 (or the user's decision).
2. tau and its reports computed (step 2).
3. Three 1x targets in every setting; V1 and V2 checked (pass, or the user's decision recorded); sigma_m and m_m.
4. B = 4096 tested; if it fails, the 12 upper-end runs complete (ledger record, `throughput.steps_done` = S, finite
   losses, `peak_vram_reserved_gb` <= 70 GiB, commit with `scripts/` and `third_party/` equal to `f54abb7`) or their
   failures decided by the user; U determined.
5. Knee outcome per method; W / (S - K) and the warmup records.
**P4: COMPLETE** when 1-5 hold.

### Analysis
`experiments/exp01_pilot/p4_check.py` (spec 4-1, written and tested on synthetic inputs before the results), on the
Mac on copies of the J-eval output, the P3 inputs above, the upper-end ledgers, curves, `grad_norms.npy`, job logs and
sacct (no W&B). Outputs: `results/p4_eval.json` (step 1), `results/p4_verdict.json` (steps 2-5), figures by code
(evaluation offsets d per setting; gradient-norm quantiles with tau; reach update against B per method with the
target and S - K marked) with title, axis meanings and units, and a source line (job id, commit).

### Cost (Claude's computation from the P2 speeds 【推測】)
- J-eval ~2.8 SU (2.32 + 0.44 for checkpoints 1-2); B = 4096 checkpoint re-evaluation <= 0.3 SU and, if needed, ~3 SU;
  upper-end runs ~6.4-9.1 SU (12 runs). Caps: 1.5 x the estimate per run, `--time` = caps + 15 min (as in P3). P4 limit
  16 SU of use (P-4).
- Pilot use: 60.43 used + P4 + P3-C7 check ~1 + P5 26.1-27.9 (+12.7-13.7 if B = 4096 fails at 8x): 90.3 (B = 4096
  passes at 1x), ~96.6 (expected: B = 4096 fails at 1x, P3 setting kept, B = 4096 passes at 8x), up to 118.2 (every
  branch) of 120. Before each submission: used + expected planned pilot use <= 120 SU and budget layer 1 (spent +
  running caps + planned caps + reserve 295 <= remaining).

### What P4 can and cannot show
- Can show: at 1x, development seed 101, the targets fixed by a rule before any target value was computed; the
  evaluation setting meeting the step-1 criterion; tau; the 1x upper end (one run per method at 512-2048, with an
  interpolated LR); the knee-check outcome per method at 1x.
- Cannot show: Bcrit values or any fit (sec. 12.2 needs confirmation seeds); any ranking of methods; 8x targets, upper
  end or knee (P5, tuning); seed-to-seed spread; the effect of clipping on the curves (the P3 and upper-end runs are
  unclipped).
- What had been seen when p was fixed: P3 figures 1-4 (centre-LR curves at every B), `p3_verdict.json`, the B = 4096
  pair curves; no target value.

### Rules fixed here for 8x (applied in P5; decisions A, B, C, G, H, I)
- Target: the rule of step 3 on the P5 B = 256 runs (one per method, production settings with clipping, checkpoints
  every 5%). Depth condition (decision H) on the primary target: every reference run first reaches it (first point
  evaluation at or below it) at or after update u_c = (1 + max_m sigma_m) x 2,298 (2,298 = the first 8x B = 256
  update with >= 90% of the 1x tokens). If it fails, the primary target is lowered to l_min - 1e-4, l_min = the
  lowest point-evaluation loss of all reference runs at updates < u_c, so that no run reaches it before u_c (this
  computable form of decision B's "lowest loss at 0.9 x the 1x tokens minus the margin" is Claude's addition). The
  sensitivity targets keep their rule values and are marked if they fail the same condition (Claude's addition); if
  the lowered primary target is at or below the p = 0.5 target, this is reported and the user decides at P6. Cells
  outside the reference set (e.g. 8x B = 16) may reach a target before u_c and are recorded.
  Limitation: the 8x targets come from clipped runs, the 1x targets from unclipped runs.
- Evaluation setting: P5 checkpoints 3, 5, 10 evaluated with all settings; the step-1 criterion; if the 1x setting
  fails at 8x, 8x production uses the first passing setting in the cost order (only 12 checkpoints: a coarser
  judgement).
- Upper end: B = 4096 first (8x: S - K = 1,148); if it fails, the 1x upper end U is added at 8x (none if U = 4096);
  test with margin max_m m_m; monotone rule; no run added at a borderline result. If U also fails, the 8x upper end
  is "unconfirmed" and P6 judges (sec. 6.6, 13.3); B between U and 4096 is not tested, so the 8x upper end is
  reported as a lower bound.
- Knee: one segment recorded; the 8x check is the post-tuning one (P6 states "8x knee: unconfirmed"); remedies if it
  fails (pre-registered, decision G): all linear-scaling at 8x -> an auxiliary endpoint above the 8x upper end; all
  saturation -> an auxiliary endpoint below 16 considered; both added before the confirmation runs with the user's
  decision on cost.

### Clarifications before any P4 job (2026-10-20; decided by the user after the independent review of spec 4-1)
They take precedence over the text above; no rule, threshold or setting of the pre-registration in `1146424` changes.
- P4-C1 (point evaluations): step 4 says "199 point evaluations each (the 200th point falls after S; the last value
  is the final subset evaluation ...)". This is wrong: the evaluation points use `horizon_tokens = S x B x L`
  (`train.py` line 451), so point 200 is at update S and every run has 200 point evaluations (160 distinct steps at
  B = 4096) and no separate final subset evaluation. Claude computed with 20P instead of S x B x L; the first review
  did not catch it; the review of spec 4-1 did.
- P4-C2 (compile): the rule of step 1 "if the chosen size is >= 2048 ... the user decides compile" is applied as a
  stop of the stage-1 analysis (exit 1, spec 4-1 sec. 4.2); the decided compile setting is passed to every later P4 job.
- P4-C3 (cost of the upper-end runs): the maxima of "Cost" (P4 up to 15.1 SU) hold for a chosen setting up to
  2048 bf16. The 12 upper-end runs cost ~6.35 SU with 256 bf16, ~9.08 with 2048 bf16, ~11.83 with 2048 fp32,
  ~23.89 with all bf16 and ~39.76 with all fp32 (compile off; Claude's computation from the P2 speeds 【推測】). The P4
  limit of 16 SU of use (P-4) is enforced by a stop before the submission (spec 4-1 sec. 4.3); the user decides.
- P4-C4 (cost of the evaluation jobs): J-eval ~2.97 SU with checkpoint loads and two starts (the text above: ~2.8);
  the B = 4096 re-evaluation ~0.57-0.73 SU up to 2048 fp32 and ~1.1-1.6 SU with all, including the job start (the text
  above: "<= 0.3 SU" without the start) (Claude's computation).

## P5: setup (8x long-horizon check, 8x target and 8x upper end)
Status: pre-registration. Drafted by Claude in the chat from the plan review `claude/p5_plan_review_2026-10-21.md` (v8,
project document; a copy marked as decided is `experiments/exp01_pilot/explore/p5_plan_2026-10-21/plan_review_v8.md`),
which three independent reviewers checked in six rounds. Decided by the user on 2026-10-21 08:39 EDT (all items as
Claude recommended) and by 08:59 EDT (two points found by the independent review of this text, below). Committed, with
the notebook setup section (notebook 2026-10-21), before any P5 job (CLAUDE.md sec. 4.1). The 02:31 EDT decision "P4
rules unchanged" covers the 1x rules used in P4; the rules fixed for 8x were put in the scope of this review at 02:39
EDT (the user's confirmation, 08:39 EDT; notebook 2026-10-21).

### Purpose
- Protocol sec. 6 step 5: check, at a representative condition, the update counts of the second half of 8x runs, the
  validation change and the numerical stability. The 1x LR ranking is not checked in P5 (one LR per method); it is
  checked in the 8x tuning (README lines 723-724; revision 4).
- Apply the rules fixed for 8x (README "P4: setup", "Rules fixed here for 8x", decisions A-I) as revised below: the 8x
  targets and their depth condition, the 8x evaluation-setting check, the 8x upper end, one knee segment.
- P5 tests none of H1-H3 and compares no methods. Expected 【推測】: B = 4096 fails the 8x upper-end test ("What had
  been seen"). No expectation is stated about whether the primary target is lowered, about the gate or about U at 8x.

### Revisions of earlier decisions recorded with this pre-registration 【決定 2026-10-21 08:39 EDT】
1. **8x upper-end margin (decision H(d); "Rules fixed here for 8x", Upper end, README 1094-1097).** The loss margin
   max_m m_m (0.252, from the SOAP B = 4096 pair at update 144) is replaced by a **time margin**: a B passes if, for
   every method, its run has a point evaluation at or below the 8x primary target at an update u <= (S - K) / (1 + max_m
   sigma_m), with max_m sigma_m = 0.4689655 (P4 stage 1). The last allowed updates are 12,512 / 6,256 / 3,128 / 1,564 /
   781 at B = 256 / 512 / 1024 / 2048 / 4096 (floors; about 0.612-0.613 of the 8x horizon tokens at every B). Monotone
   rule unchanged. The rule is used for every 8x upper-end judgement: B = 256 and 4096 in P5, the gate, U at 8x, and any
   later check of the 8x range (step 4).
   - Reason: in the 8x constant-LR phase the loss falls slowly, so a loss margin fixed at 1x (where the loss falls fast)
     becomes a long time margin; with 0.252 even the B = 256 reference runs are projected to fail, so the test would say
     nothing about B (exploratory projections, "What had been seen"). sigma_m is the time-type noise scale already used
     by the 8x depth condition (u_c). Fixed before any 8x data.
   - What had been seen: the P4 stage-1 values of m_m and sigma_m with their pairs (`results/p4_stage1.json`), the P3
     curves (projections below). The revision follows the value m_m = 0.252; its reason is the shape of the curves.
   - Departure from decision A ("the same rules applied to each horizon"): at 1x the margin is a loss margin, at 8x a
     time margin. The 1x margins correspond to time factors 1.00-1.235 near the 1x crossings at B = 256, the 8x margin
     to 1.469, so the 8x rule is stricter; comparisons of the upper end across horizons are limited (recorded).
   - CLAUDE.md sec. 4.1 ("never switch between final loss, steps-to-target and wall-clock after seeing the result"):
     this changes the form of a noise margin, not the selection criterion, and is fixed before any 8x result.
   - Recorded only (`p5_check.py` writes them to fields separate from the upper end): the same test with the loss
     margins 0.252 and 0.094 (the largest B = 256 pair) and with the per-method time margin (S - K) / (1 + sigma_m).
     They are never used for the 8x upper end, for adding runs, for choosing between the fallback options of step 4, or
     for choosing the B candidates of the 8x tuning.
2. **U at 8x (decision I; "Rules fixed here for 8x", Upper end, README 1094-1097).** U at 8x is run only if B = 4096
   fails and the **gate** passes: the four B = 256 reference runs pass the rule of revision 1 (last allowed update
   12,512). If the gate fails, U at 8x is not run and is recorded as "not run: predicted to fail under the sec. 2.2
   model" (under B S(B) = Sinf (B + Bcrit) a larger B needs more tokens; the model is an estimate and the LRs are
   untuned, so this is not recorded as a failure). U at 8x is also not run if the budget rule (revision 3) does not
   allow it ("not run: budget"), and its submission waits for the user's decision if the lowered primary target is at
   or below the p = 0.5 target (step 3). U is one B for all methods, the 1x upper end of P4 stage 3; U at 8x waits until
   U is determined. 1x U = 256: no U-at-8x runs (the reference runs are U at 8x). 1x U = 4096: none (README 1094).
3. **Pilot budget (README lines 587-590 and 1067-1068; handoff 2026-10-11 sec. 3.2).** The bound for every pilot
   submission from this decision on is **125 SU** of use (was 120). Use = sacct elapsed x 2 SU per H100 GPU-hour over
   all pilot jobs (P1-P2 7.49, P3 52.94, every `exp01-P4-*`, `exp01-P5-*` and P3-C7 job). Before a submission: the use
   of ended jobs (sacct) + the estimates of running jobs + the expected use of the jobs being submitted + the expected
   use of the other planned pilot work (the P3-C7 check ~1 SU) + a reserve of one rerun (3.9 SU) <= 125 SU; else stop
   and record the protocol sec. 13.3 choice. U at 8x is not counted before it is due (it is conditional). The reserve is
   kept first (one rerun in total; released when used, or when P5 and U at 8x end without a rerun); P4-c and the 1x knee
   experiment (candidate 2) enter only if they fit without the reserve. This is a deviation from protocol sec. 13.1
   (pilot 60 GPUh = 120 SU) of at most 5 SU (2.5 GPUh), fixed before the data; it is bounded and pre-registered, so the
   pilot is not continued without limit (sec. 13.3) 【Claude の判断】. The excess is charged to the LR / memory tuning row of
   sec. 13.1 (the U-at-8x runs can be centre x 1 tuning candidates if U enters the 8x grid; P6 decides, decision I), and
   to the failure / retry reserve row when it comes from a rerun.
4. README "P3: setup" lines 723-724 ("The P5 ranking criterion is fixed in the P5 pre-registration"): P5 uses one LR per
   method, so it has no ranking criterion; the ranking check of protocol sec. 6.5 is done in the 8x tuning with the
   selection criterion of README 599-602 (steps-to-target on the primary target), read per horizon (README 901-905).
5. README "P4: setup", Cost, line 1065 ("P5 26.1-27.9 (+12.7-13.7)"): with all bf16 and compile on, 29.06 SU (+14.2-14.6
   for U at 8x); below.
6. "Rules fixed here for 8x", Target (README 1081-1090): a validity check V3 is added (step 3), and the lowered target
   at or below the p = 0.5 target holds U at 8x for the user's decision (step 3). Evaluation setting (README 1091-1093):
   decision C's "4 runs" are the four B = 256 reference runs; delta at 8x comes from their P5 point evaluations (step
   1); P5's own targets and reaches stay in all bf16 whatever step 1 chooses for production (user, by 08:59 EDT).
7. "Rules fixed here for 8x", Upper end, "If U also fails, the 8x upper end is 'unconfirmed' and P6 judges" (README
   1095-1096): P6's options are narrowed to those of step 4, "If U8 is not obtained", with the details fixed there.
8. P4-C2 (compile, P4 jobs only): P5 point evaluations use compile on (the P4 decision of 01:52 EDT, extended to P5).

### Variable changed / conditions held fixed
- Changed against P3/P4: horizon 8x (`--horizon-ot 8`), production clipping `--clip-norm 19.785115694999902` (tau, P4
  stage 1, passed with all digits and checked against the ledger `clip_norm`), checkpoints every 5% of the horizon,
  point evaluations in all bf16 with compile on (`--eval-seqs 11791 --eval-precision bf16 --eval-compile`; the final
  whole-dev fp32 evaluation then also runs through the compiled model, train.py lines 1155, 1255, 1372).
- Fixed (P3 settings): commit with `scripts/` and `third_party/` equal to `f54abb7`, data
  `$PROJECT/data/fineweb_edu_gpt2_7B` (7.0e9 train tokens; 8x uses ~5.354e9, no repetition, train.py line 472), model
  (P = 33,460,992), seed 101 (development), role pilot, `--eval-divisions 200`, `--warmup-steps 20 --decay-frac 0.10
  --final-lr-frac 0`, `--diag-every 5`, `--save-final`, micro-batch 32, bf16, compile, TF32, H100, upstream betas and
  weight decay, Muon aux LR ratio 0.015.
- W&B group `exp01-pilot-P5`; ledger `experiment=exp01`, `role=pilot`. `eval_compile` is in neither the ledger nor
  `eval_curve.jsonl` (spec 4-1 sec. 6c): each job prints a `cmd` line before each run, and the analysis checks it.

### Runs 【決定 2026-10-20, decision I】
- 4 methods x B = 256 and 4096, one run each, one job per run, the 8 jobs submitted together. LR = the 1x centre:
  AdamW 1e-3 / 3e-4, SOAP 3e-3 / 3e-3, Muon 0.02 / 0.06, KL-SOAP 3e-3 / 1e-3 (B = 256 / 4096).
- 8x horizon (train.py `horizon_steps`, `token_points`): B = 256: S = 20,423, K = 2,042, S - K = 18,381, 200 point
  evaluations (~102 updates apart, the first at update 103, after the warmup); B = 4096: S = 1,276, K = 128, S - K =
  1,148, 200 point evaluations (~6.4 updates apart). `--save-every` 1,022 (B = 256) and 64 (B = 4096): 19 checkpoints
  each plus the final one; checkpoints 3 / 5 / 10 at updates 3,066 / 5,110 / 10,220 (B = 256).
- Cost (Claude's computation from the P2 speeds and `p4_check.py` PER_SEQ_S, cold start 644 s 【推測】): expected 1.77 /
  1.93 / 1.83 / 1.94 GPU-h at B = 256 and 1.76-1.77 at B = 4096 (AdamW / SOAP / Muon / KL-SOAP); `--cap-gpu-hours` = 1.5
  x the estimate of the training run, `--time` = cap + 15 min, plus the step-1 evaluation (~3 min) in the B = 256 jobs.
  The spec computes the values with the code.
- U at 8x (revision 2): 4 runs at B = U, one per method, one job per run, LR interpolated as in P4 step 4, checkpoints
  every 5% (`--save-every` 511 / 256 / 128 at B = 512 / 1024 / 2048), ~14.2-14.6 SU. The submission path takes U as an
  argument, so no code is pulled between the first P5 submission and U at 8x.

### Step 1: 8x evaluation setting (decision C; README 1091-1093) 【決定】
- Inside each B = 256 job, after training: checkpoints 3, 5, 10 evaluated with all 8 settings, compile off, by
  `p4_eval_ckpts.py` (as J-eval). d = loss(setting) - loss(all fp32) at the 12 checkpoints; range = max d - min d per
  setting. delta = the minimum over the four runs of (loss at the first point evaluation at >= 20% of the horizon
  tokens - loss at the first point at >= 30%) / (number of evaluation intervals between them), on the P5 point
  evaluations (P4 step 1 definition).
- As README 1091-1093: all bf16 is kept for 8x production if its range < delta; if not, 8x production uses the first
  setting in the P4 cost order with range < delta (all fp32 if no cheaper setting passes; production point evaluations
  in all fp32 ~563 SU compile off, README line 963), its cost is reported and P6 decides under protocol sec. 13.3. In
  either case P5's own targets, reaches and judgements stay in all bf16 (revision 6), and the failure is recorded.
  Recorded: which settings pass at 8x.
- Recorded only (material for the evaluation-cost question of P6; computed as fixed here): per setting, the spread
  (largest minus smallest) of d within bins [0.2 k, 0.2 (k + 1)) of the all-fp32 loss over the 12 checkpoints; per
  reference run and target, the loss drop over the evaluation interval that brackets the first reach (the last point
  above and the first point at or below the target).

### Step 2: clipping, stability and warmup records (decisions E, F, I)
- Firing rates and shrink factors min(1, tau / ||g||) from `grad_norms.npy`, after and during the warmup; KL-SOAP clamp
  fraction (ledger `klsoap_clamp_fraction_mean`); non-finite values and divergence; the update counts of the second
  half (S minus the update of the first point evaluation at >= 50% of the horizon tokens); the loss change from the
  first point at >= 50% to the last point at or before S - K, and from there to the last point (update S); the warmup
  gradient-norm maximum and loss rises > 0.05 between consecutive point evaluations. Limitation: at B = 256 the first
  point evaluation is after the warmup, so warmup loss rises are not seen there.

### Step 3: 8x targets, depth condition and V3 (decisions B, H)
- As in "Rules fixed here for 8x", Target: the targets are the highest checkpoint-3 / 5 / 10 losses of the four B = 256
  reference runs, from the step-1 evaluations in all bf16 (compile off); reaches are first point evaluations at or
  below a target (all bf16, compile on; at 1x the compile difference was <= 2.4e-5 in all bf16). Depth condition: u_c =
  (1 + 0.4689655) x 2,298 = 3,375.7; every reference run's first reach of the primary target must be at update >= 3,472
  (the first point evaluation at or after u_c); otherwise the primary target is lowered to l_min - 1e-4 (l_min = the
  lowest point-evaluation loss of all reference runs at updates < u_c). The p = 0.15 target is expected to be marked
  (its reference run reaches it before u_c 【推測】; recorded, value unchanged).
- If the lowered primary target is at or below the p = 0.5 target: reported (README 1088, the user decides at P6); P5
  computes and flags every judgement, and the submission of U at 8x waits for the user's decision (user, by 08:59 EDT).
- **V3 (added, revision 6)**: if the primary target was lowered, every reference run has a point evaluation at or
  before update 18,381 (S - K) at or below it. A failure stops the analysis before the target is used, and the user
  decides (as V1 and V2; the rule is not replaced automatically). Recorded only: l_deep (the largest, over the four
  runs, of each run's lowest point loss up to S - K) and whether l_deep < l_min - 1e-4. V2's purpose (other runs of a
  cell) cannot be checked at 8x, where the reference runs are the only B = 256 runs (limitation).

### Step 4: upper end at 8x (revisions 1-3, 7)
- B = 256 (the four reference runs, last allowed update 12,512) and B = 4096 (781), with the rule of revision 1. The
  B = 256 judgement is the gate of revision 2.
- If B = 4096 fails and B = 256 passes, U is determined, the budget rule allows it and step 3 does not hold it: U at 8x
  (4 runs), judged with the same rule (last allowed update by U). The 8x upper end U8 is the largest tested B that
  passes with every smaller tested B passing; B between U and 4096 is not tested, so U8 is a lower bound.
- Outcomes recorded: U8; "unconfirmed" (U also fails, README 1095-1096); "not run: predicted to fail under the sec. 2.2
  model" (gate); "not run: budget"; "not run: incomplete" (run failures); "not run: user's decision" (held by step 3, or
  U not determined before P6, and the user does not submit U at 8x).
- **If U8 is not obtained** (gate, budget, U fails, or B = 256 fails), the margin is not changed. P6 chooses (1)
  protocol sec. 13.3 item 4 (8x limited to a few pre-specified conditions) or (2) a check of the 8x range inside the 8x
  tuning with the rule of revision 1. If (2) is chosen, these details are fixed now: a U that failed in P5 is not judged
  again; the B judged in the tuning are all main-grid B (chosen by P6 from 1x information) not judged in P5, B < 256
  included and B >= a failed U excluded; a pass at B = 256 is not taken to imply a pass at smaller B; the 8x range is
  the contiguous set of passing B that contains 256, and a failure of a B < 256 is recorded and goes to the user;
  decision G's auxiliary endpoint above the 8x upper end stays allowed as an auxiliary endpoint (README 1099-1100); the
  run judged is, per method, the run of the LR selected by the tuning criterion (it may be faster than a confirmation
  seed: lenient, recorded); P6 records the departures of (2) from protocol sec. 6 item 6 and sec. 14 (the grid fixed
  before the screening) and the user approves them. If B = 256 itself fails in P5, (2) is not available.

### Step 5: knee segment (decision G)
- e on one segment, recorded only: 256 -> U if U at 8x was run, otherwise 256 -> 4096; from the reach updates of the
  primary target, right-censored if the larger B does not reach it. The 8x knee check is the one after the tuning (P6
  states "8x knee: unconfirmed").

### Run failures 【決定 2026-10-21 08:39 EDT】
- Classes as README "P3: setup" step 1 (lines 641-645): valid, unstable (`status == "diverged"`), incomplete (any other
  status, or no final loss); a `failed` run with a linear-algebra error is classed by the user (README 644-645).
- A diverged B = 4096 or U-at-8x run is a stability finding (protocol sec. 6.5, 13.3); its method fails the upper-end
  test at that B; no automatic rerun.
- A diverged reference run (B = 256), at any point: the analysis stops and the user decides (protocol sec. 13.3,
  "参照の不正"). No target is built from an unstable run, and a rerun does not replace it in the target or the gate (a
  rerun approved by the user is recorded as exploratory; building the target from non-diverged runs only would amount to
  the "successful runs only" pattern of protocol sec. 12.2, Claude's reading).
- An incomplete run puts its cell on hold (README 641-645): its judgements and the judgements that use it wait; a rerun
  (`_rerun`) needs the user's approval; if the user declines, the cell is recorded "not run: incomplete" (for a
  reference run the 8x target is not determined and goes to P6). An incomplete run does not trigger U at 8x.
- Reruns start from scratch, never from a checkpoint (the GPU check of save/resume in the decay, track B, is not done),
  print `cmd` lines like the first jobs, and are submitted before the P3-C7 code is pulled.

### Records (decision I and the plan review)
- Protocol sec. 6.5 items, step 2; the step-1 check; the 8x targets, depth condition, V3; the upper-end test, the gate,
  U8 or its outcome label; e on one segment; the recorded-only tests (revision 1).
- Recorded only, as a coarse check of decision A's premise: the loss differences at the shared updates (<= 2,298)
  between the 8x B = 256 runs and the 1x B = 256 centre runs. Not used as noise pairs: different evaluation settings
  (256 bf16 vs all bf16; their offset is -0.004 to +0.021 at B = 256), clipping only at 8x, different moment points
  (train.py lines 1160-1161), coarser 8x point spacing.

### Completion criteria (fixed before the run)
1. The 8 runs complete (ledger, `throughput.steps_done` = S, finite losses, `peak_vram_reserved_gb` <= 70 GiB, commit
   with `scripts/` and `third_party/` equal to `f54abb7`, `cmd` lines matching the run list), or their unstable or
   incomplete runs handled as above.
2. Step 1 done (the 8x production setting chosen by the rule, or reported to P6).
3. Three 8x targets, the depth condition and V3 (pass, or the user's decision recorded).
4. B = 256 and 4096 judged; U at 8x run and complete under the conditions of criterion 1, or its outcome label; the 8x
   upper end U8 or its label.
5. The records above.
**P5: COMPLETE** when 1-5 hold.

### Analysis
`experiments/exp01_pilot/p5_check.py` (spec 5-1), on the Mac on SHA-256 checked copies; no W&B. Stage 1 runs after
the 8 runs (steps 1-3, step 4 for B = 256 and 4096 with the gate, the budget check and the step-3 hold, step 2); stage
2 runs in every case after stage 1 (after U at 8x if it is run) and writes the final verdict (U8 or the label, step 5,
completion). Outputs that wait for a user decision are named `_decide_<commit7>` (as in P4). Tested before the results,
on inputs that imitate the projected cases: target lowered and not lowered, V3 failing, the time margin passing and
failing, the gate stopping, the budget stopping, the lowered target at or below the p = 0.5 target, U = 256, U not yet
determined, a diverged reference run, a diverged B = 4096 run, an incomplete run, `cmd` lines that differ from the run
list; the existing tests pass. Reading the P5 outputs needs the user's permission at that time.

### Cost
- First 8 runs ~29.06 SU expected (caps ~43.7 SU), the step-1 check ~0.36 SU, U at 8x ~14.2-14.6 SU, one rerun ~3.5-3.9
  SU (Claude's computation 【推測】). P5 limit of use (sacct): **34 SU** for the jobs of the first 8 runs, the check and
  their reruns, checked before each of these submissions; U at 8x and its reruns are outside it and are governed by the
  pilot rule of revision 3 alone.
- Pilot (use 63.76 SU at 08:30 EDT, sacct: P1-P3 60.43, J-eval 2.846, re-evaluation 0.488): + P4 upper-end runs ~11.0 +
  P3-C7 check ~1 + P5 ~29.4 = ~105.2; with U at 8x ~119.8; with U at 8x and a rerun ~123.7 (<= 125).
- Before each submission: the budget rule of revision 3, budget layer 1 (spent + running caps + planned caps + reserve
  295 <= remaining), and the Ocean free space (P5 checkpoints ~85 GB, U at 8x ~42.5 GB more; `projects`). No pull on
  Bridges-2 while a job runs: P5 is pulled after the P4 upper-end jobs end, the P3-C7 code after the P5 jobs (reruns and
  U at 8x included) end; the P3-C7 code does not change `scripts/` (its spec checks this).

### What P5 can and cannot show
- Can show: at 8x, seed 101, one run per cell, the long-run stability of each method (non-finite values, divergence,
  warmup gradient norms, clipping, KL-SOAP clamp), the update counts and loss changes of the second half, the 8x targets
  fixed by the rule, the B = 256 and 4096 (and, if run, U) upper-end judgements.
- Cannot show: Bcrit or any fit (sec. 12.2 needs confirmation seeds); any ranking of methods; tuned-LR results at 8x
  (the LR is the 1x centre or interpolated, so a failed test may come from the LR); seed-to-seed spread; the effect of
  clipping (the 1x reference values are unclipped); the 8x knee (checked after the tuning); the exact 8x upper end (B
  between U and 4096 untested; U8 is a lower bound).

### What had been seen when these rules were fixed
- P4 stage 1 and 2 values (`results/p4_stage1.json`, `results/p4_upper4096.json`), the P3 curves, no 8x data.
- Exploratory projections 【推測】 from the 1x B = 256 centre-LR curves (expected to follow the first 2,298 updates of
  the 8x B = 256 runs, decision A) and the 1x B = 16 curves, with three extrapolations (constant time ratio; each
  method's own per-doubling loss drop, 12 variants; B = 16 by horizon fraction): with the margin 0.252 even the B = 256
  reference runs fail under all three; whether the primary target is lowered depends on the extrapolation (3 of 12
  variants of the second); with the time margin the reference runs pass under two of the three; B = 4096 needs a large
  Bcrit to pass; at 1x, B = 16 reaches deep loss levels only at 0.915-0.95 of the tokens (B = 256: 0.33-0.76), so 8x
  B = 16 and 64 may not reach the 8x target before S - K (a P6 item). Scripts, the decided plan review and a summary:
  `experiments/exp01_pilot/explore/p5_plan_2026-10-21/`.

## P4: results
(Placed after "P5: setup", so that the README line numbers cited by spec 5-1 and the P5 code stay those of `49f107a`.)
J-eval ran 2026-10-20/21 at main `3ecd1b1` (job 49531803, submitted 23:36 EDT); the B = 4096 re-evaluation at `27689a7`
(job 49535830, submitted 2026-10-21 02:33 EDT); the upper-end runs at `cbbb33a` (jobs 49543542, 49543546-49543548,
submitted 08:31 EDT with `p4_submit.sh upper`; run list `p4_upper_runs.tsv`, written by stage 2 and committed before
the submission). Analysis: `p4_check.py` (spec 4-1) on the Mac; stage 1 at `3ecd1b1` (exit 1, two user decisions;
outputs `69ac634`), stage 2 at `27689a7` (exit 0; outputs `2ce236f`), stage 3 at `49f107a` (exit 0; outputs `9e23d2e`,
merge `a2cb4dc`), on copies of the P4 inputs in `logs/exp01_P4/` (46 files, each with its SHA-256 in
`results/p4_verdict.json`; the upper-end copy `MANIFEST_upper.sha256` `234598a35aae…`, 41 of 41 files equal on
Bridges-2 and the Mac) and of the P3 inputs (90 files); `results/p4_verdict.json` (sha256 starts `2fa9a9c5b8b4`). No
W&B access.

| Jobs | sacct | SU (elapsed x 2) |
|---|---|---|
| 49531803 J-eval | COMPLETED 0:0, 01:25:23 | 2.85 (estimate 2.97) |
| 49535830 B = 4096 re-evaluation | COMPLETED 0:0, 00:14:38 | 0.49 (estimate 0.70) |
| 49543542 AdamW (w005), 49543546 SOAP (w009), 49543547 Muon (w006), 49543548 KL-SOAP (w006); 3 runs each | all COMPLETED 0:0; 01:18:29, 01:17:10, 01:18:25, 01:19:12 | 10.44 (estimate 11.00, caps 16.38) |

- P4 total **13.78 SU** of the 16 SU P4 limit. Pilot use 60.43 (P1-P3) + 13.78 = 74.21 SU (bound 125 SU, README "P5:
  setup", revision 3).

**Verdict: P4: COMPLETE** (completion criteria 1-5 as fixed before the run, with P4-C1 to P4-C4 and the user's
decisions of 2026-10-21 01:52 EDT).

| Criterion | Result |
|---|---|
| 1. J-eval complete, evaluation setting chosen | PASS: all bf16 (only the whole dev set meets range < delta); compile on (user, `p4_user_decisions.tsv`) |
| 2. tau | PASS: 19.785115694999902 (cell SOAP B = 4096) |
| 3. targets, V1, V2, sigma_m, m_m | PASS: V1 failed for 5 of the 8 reference runs and was accepted by the user (`accept_v1` = yes); V2 passed |
| 4. B = 4096 tested; upper-end runs complete or decided; U | PASS: U = 1024; 12 of 12 upper-end runs valid, no failed check; the code check of the three P4 commits against `f54abb7` passed |
| 5. knee outcome per method; W / (S - K); warmup records | PASS: outcomes below; W / (S - K) at U = 20 / 574 = 0.0348 |

Steps 1-3 (stage 1; notebook 2026-10-21): evaluation setting all bf16 (range of d 0.000518 against delta 0.00319); tau
19.785; targets in all bf16 for p = 0.15 / 0.25 (primary) / 0.5: 5.704 / 5.118 / 4.242 nats/token (all three set by
AdamW B = 256); sigma_m AdamW 0.469, SOAP 0.078, Muon 0, KL-SOAP 0.468; m_m AdamW 0.094, SOAP 0.252, Muon 0.012,
KL-SOAP 0.069 nats/token.

**Upper end** (step 4): the first update at or before S - K whose point loss is at or below target - m_m (all bf16,
compile on); B = 4096 from the re-evaluated round-2 centre checkpoints (stage 2). Thresholds in the header, nats/token.

| B (S - K) | AdamW (5.024) | SOAP (4.866) | Muon (5.106) | KL-SOAP (5.050) | Test |
|---|---|---|---|---|---|
| 512 (1,148) | 326 | 179 | 256 | 434 | pass |
| 1024 (574) | 316 | 157 | 198 | 259 | pass |
| 2048 (287) | not reached (lowest 5.435) | 155 | 168 | 182 | fail |
| 4096 (144) | not reached (lowest 6.070) | not reached (5.301) | not reached (5.185) | not reached (5.440) | fail |

- Monotone rule: **U = 1024**. B = 2048 fails only through the AdamW run (LR 0.00040536, interpolated); the other three
  methods pass at 2048.

**Knee check** (step 5): reach brackets of the primary target 5.118 (all bf16) in updates, from the last point above to
the first point at or below. B = 16 and 256 from the J-eval checkpoints (every 2,043 and 128 updates), B = 512-2048 from
the upper-end point evaluations, B = 4096 from the re-evaluated checkpoints. e as [e_min, e_max]; in parentheses the
interval of step 5, [e_min - delta_e, e_max + delta_e] (delta_e on 256 -> 1024: AdamW 0.55, SOAP 0.11, Muon 0, KL-SOAP
0.55).

| Method | 16 | 256 | 512 | 1024 | 2048 | 4096 | e 16 -> 256 | e 256 -> 1024 | Outcome |
|---|---|---|---|---|---|---|---|---|---|
| AdamW | first point (2,043) | 512-640 | 294-300 | 288-291 | not reached by 319 | not reached by 144 | not determined | [0.41, 0.58] ([-0.15, 1.13]) | undetermined |
| SOAP | first point (2,043) | 128-256 | 147-154 | 134-138 | 134-136 | not reached by 144 | not determined | [-0.05, 0.47] ([-0.16, 0.58]) | undetermined |
| Muon | 2,043-4,086 | 256-384 | 249-256 | 195-198 | 165-166 | not reached by 144 | [0.60, 1.00] ([0.60, 1.00]) | [0.19, 0.49] ([0.19, 0.49]) | passes |
| KL-SOAP | first point (2,043) | 128-256 | 422-428 | 249-253 | 174-176 | not reached by 144 | not determined | [-0.49, 0.02] ([-1.05, 0.57]) | undetermined |

- "not determined": the B = 16 reference run reaches the primary target at its first point evaluation (update 2,043);
  recorded together with the V1 failure (both come from early crossings; V1 failed for the four B = 16 runs and SOAP B =
  256; the 1x knee gap, notebook 2026-10-21 P6-4). A segment that is not determined counts as (-inf, inf)
  (`p4_check.py`, outcome), so a method is undetermined when its 256 -> 1024 interval reaches 0.2 or below, or 0.8 or
  above (README "P4: setup", step 5): SOAP and KL-SOAP reach below 0.2, AdamW both.
- Muon passes with delta_e = 0, because its sigma_m is 0 (no floor; README "P4: setup", step 3). With sigma_m of about
  0.241 or more, its 256 -> 1024 interval would reach 0.8 and the outcome would be undetermined (Claude's computation).
- Sensitivity targets (recorded only): p = 0.15 undetermined for all four methods; p = 0.5 passes for SOAP, Muon and
  KL-SOAP and is undetermined for AdamW (B = 1024 does not reach 4.242).

Records (recorded only):
- Warmup (updates 1-20; the runs are unclipped): the largest pre-clip gradient norm is 116.4 in AdamW B = 2048 and 36.9
  in KL-SOAP B = 512, against 4.9-7.8 in the other ten upper-end runs. At tau, AdamW B = 2048 would fire once during the
  warmup (shrink factor 0.17), KL-SOAP B = 512 twice during the warmup and once after it, KL-SOAP B = 1024 once after
  it; no other upper-end run would fire. Each KL-SOAP upper-end run has one loss rise > 0.05 between consecutive point
  evaluations (B = 2048: +0.126 from update 20 to 21, the first point after the warmup, flagged; B = 1024: +0.479 from
  23 to 26; B = 512: +0.082 from 45 to 52); the other nine have none.
- Last point evaluation minus `final_val_loss_full_fp32`: 0.00007-0.00020 nats/token in the 12 upper-end runs (all bf16
  on the whole dev set, compile on, against fp32); -0.022 to +0.024 over the 42 runs in the record (the P3 runs
  evaluate 256 sequences in bf16).

Figures (`p4_check.py`, layout check without text problems; each with its CSV): stage 1
`figures/p4_fig_a_eval_offsets.png`, `figures/p4_fig_b_grad_norms_tau.png` (`69ac634`); stage 3
`figures/p4_fig_c_reach_vs_b.png` (reach update of the primary target against B, per method, with S - K; png sha256
starts `9245810b191a`, csv `efbbb631d69c`).

## P4: what the results show and do not show
(The pre-run version of this section is "What P4 can and cannot show" above; this is the version after the results.)
- Show: under the pre-registered rules (1x, development seed 101, one run per cell, LR interpolated at B = 512-2048,
  unclipped runs), the 1x upper end U = 1024. B = 512 and 1024 pass for all four methods. B = 2048 fails because the
  AdamW run does not reach target - m_m before S - K, nor the primary target within its 319 updates. B = 4096 fails for
  all four methods, as expected before the run.
- Show: the evaluation setting all bf16, tau, the three 1x targets, sigma_m and m_m (stage 1). V1 fails for 5 of the 8
  reference runs (accepted by the user).
- Show: the knee check passes for Muon, with delta_e = 0 because its sigma_m is 0; a sigma_m of about 0.241 or more
  would make it undetermined. For AdamW, SOAP and KL-SOAP it is undetermined: their 16 -> 256 segment is not determined
  (B = 16 reaches the primary target at the first point evaluation) and their 256 -> 1024 interval reaches 0.2 or below.
  So for these three methods the 1x check cannot detect a knee outside the range (P6-4). The check is repeated after the
  tuning (README "P4: setup", step 5).
- Show (an observation, not a criterion): the two upper-end runs whose reach bracket lies entirely above that of the
  next smaller B (AdamW B = 2048 against 1024; KL-SOAP B = 512 against 256) are the two runs with the largest warmup
  gradient-norm peaks (116.4 and 36.9, against 4.9-7.8 in the other ten). Two runs: a co-occurrence, not a cause.
- Do not show: whether the AdamW failure at 2048 comes from B, from the interpolated LR, from the absence of clipping
  (clipping at tau would have scaled the gradient of that warmup update by 0.17) or from the seed; the upper end
  between 1024 and 2048; the effect of clipping on the curves (the P3 and upper-end runs are unclipped); Bcrit or any
  fit (protocol sec. 12.2 needs confirmation seeds); any ranking of methods; seed-to-seed spread; anything at 8x (P5).
- Limits of the knee values: the upper-end runs are runs that reached, so e may lean to linear (README "P4: setup",
  step 5); the reaches at B = 16 and 256 come from compile-off evaluations (J-eval), those at 512-2048 from compile-on
  point evaluations (compile on minus off at most 3.6e-5 in bf16 at checkpoint 5, notebook 2026-10-21, stage 1).

## P5: clarifications before any P5 job (P5-C1 to P5-C3)
Status: clarifications of "P5: setup", found by the independent review before the P5 submission (2026-10-21
13:22-14:58 EDT; Claude and two independent reviewers) and decided by the user on 2026-10-21 (P5-C1 and P5-C2 at
15:35 EDT, P5-C3 at 15:44 EDT, all as Claude recommended), before any P5 job (CLAUDE.md sec. 4.1). Placed at the end
of the file, so that the README line numbers cited by spec 5-1 and the P5 code stay those of `49f107a`. The other rules
of "P5: setup" are unchanged, and the P5 code is unchanged.

- **P5-C1** (step 4, "If U8 is not obtained", lines 1271-1280). The last sentence, "If B = 256 itself fails in P5, (2)
  is not available.", left P6 only option (1). The decision of 2026-10-21 08:39 EDT (plan review v8, sec. 4.0 and
  P6-13; the copy `experiments/exp01_pilot/explore/p5_plan_2026-10-21/plan_review_v8.md`, lines 225 and 345) reads:
  if B = 256 itself fails in P5 (the gate of revision 2, that is, the B = 256 judgement of step 4), (2) is not
  available (judging B = 256 again with tuning runs would be a second chance, as for a failed U), and P6 chooses (1) or
  decides the handling of the 8x target and range under protocol sec. 13.3, the margin unchanged. That decision
  applies; the README sentence had dropped its second part. When B = 256 fails, `p5_check.py` records "option (2) of
  README 1271-1280 is not available", which stays correct.
- **P5-C2** (step 3, V1 at 8x; spec 5-1 sec. 8, Q1 (a)). If V1 fails at 8x, the user's answer is `accept_v1` = yes,
  decided now and committed in `experiments/exp01_pilot/p5_user_decisions.tsv`. Reason: V1 checks that the targets
  lie "after the warmup and the initial drop" (line 985). At 8x, checkpoint 1 is at update 1,022, 40% of the 1x
  horizon at B = 256 (1x S = 2,553), so the targets (checkpoints 3, 5 and 10, at updates 3,066 or later) lie after the
  warmup and the initial drop by construction. At 8x, V1 fails only if a reference run is at or below the highest
  checkpoint-3 loss already at update 1,022, that is, roughly, if the slowest and the fastest reference runs differ by
  a factor of 3 or more in the updates they need for the same loss (Claude's reading; both reviewers found the same).
  V1 is still computed and reported. The depth condition, V3 and the hold of step 3 are unchanged; they remain the 8x
  checks of the target depth.
- **P5-C3** (Cost, the P5 limit of 34 SU, lines 1332-1335; `p5_runs.py budget`). One rerun is kept out of the P5
  limit. If the user approves the rerun of a B = 256 or B = 4096 run (`rerun_<run_id>` = approved), and
  `p5_submit.sh re` refuses it because of the P5 limit alone while the pilot rule of revision 3 passes, the user
  submits it by hand from `~/soap-cbs` with the `sbatch` line that `p5_submit.sh re` would run: `sbatch --job-name
  exp01-P5-re-<method>-B<B> --time <the time of that row in p5_runs.py rows first>
  experiments/exp01_pilot/p5_train.sbatch re <method> <B>`. Before that, the user makes by hand the checks of
  `p5_submit.sh` (no `exp01-` job in the queue, a clean tree, the HEAD of the first P5 submission), and checks that
  `DRY_RUN` is not set in the shell (sbatch passes the environment to the job) and that `logs/` exists. The hand
  submission is recorded in the notebook and in "P5: results". This applies to one rerun only (the reserve of
  revision 3 covers one rerun); any other submission that the P5 limit refuses is not made.
  Reason: a run that stops at its cap (`stopped_cap`, incomplete) or is cut at its `--time` (a `failed` run, which
  the user classes with `class_<run_id>` before any rerun; spec 5-1 sec. 5.2, lines 1288-1289) uses 5.3-6.5 SU
  instead of the expected 3.5-4.0 (Claude's computation from the DRY_RUN rows 【推測】). Unless the other seven jobs
  used about 1-2 SU less than expected, its rerun then exceeds 34 SU by 0.8-2.0 SU while the pilot rule passes
  (about 110-111 of 125 SU). Without the rerun, an incomplete reference run (B = 256) leaves the 8x target
  undetermined (Run failures); at B = 4096 an incomplete run matters only if no other method fails there (a B fails
  if any method fails; spec 5-1 sec. 5.3, item 3). After such a rerun, U at 8x may still be refused by the pilot
  rule: for the KL-SOAP B = 256 job, 124.92 SU after a cap stop (passes) and 125.50 SU after a cut at its `--time`
  ("not run: budget") (an independent reviewer's computation with `p5_runs.py budget` on synthetic sacct rows, the
  other seven jobs and the rerun at their estimates 【推測】). `p5_check.py` does not apply the P5 limit, so such a
  rerun is analysed like any other (Claude's reading of the code, checked by an independent reviewer). No P3 or P4
  run stopped at its cap (P3 jobs used 0.81-0.99 of their estimates, line 797).

## P3-C7 GPU check, with save/resume in the decay: setup
Status: pre-registration, drafted by Claude in the chat. The design was decided by the user on 2026-10-21 16:56 EDT
(seven items, all as Claude recommended; marked 【決定 16:56】 below), the details of spec 3-9 sec. 8 at 17:33 EDT
(Q1 and Q3-Q9, all as Claude recommended; marked 【決定 17:33】); notebook 2026-10-21. The decision of 2026-10-20 called
this check "track B item 1"; the user names it "P3-C7 の確認（保存・再開を含む）" (17:33 EDT). Committed before any job
of this check (CLAUDE.md sec. 4.1). Placed at the end of the file, so that the line numbers cited by spec 5-1 and the
P5 code stay those of `49f107a`. `scripts/` and `third_party/` stay equal to `f54abb7`.

### Purpose
- **P3-C7** (lines 762-772; decided 2026-10-20 10:12 EDT, notebook 2026-10-20): on the GPU, do checkpoint saves (with
  the optimizer-state reads that train.py adds at every planned save, train.py 1157-1163) and the per-step diagnostics
  change the training trajectory? So far this is checked on the CPU only (spec 3-1 T15). The GPU evidence in
  deterministic mode is P1b B4 (`test_small`, B = 16 without gradient accumulation, two runs of SOAP or KL-SOAP in one
  job, weights and losses compared; lines 179-188, 278-281); the reading of the P3 repeats "is not verified for B >=
  64 with accumulation" (lines 771-772).
- **Save and resume in the decay**: does a run resumed in another process from a checkpoint inside the LR decay end
  exactly like the run that wrote the checkpoint? The sec. 9C branches continue from saved checkpoints (protocol sec.
  9: 25%, 50%, 90% of the tokens; with f = 0.10 the 90% checkpoint is at the start of the decay). The GPU resume check
  of P1 (1-A, lines 31, 132) ran without the decay (`scripts/check_correctness.py` line 195, `--horizon-ot 0`). On the
  CPU, the LR continuity (tests/test_lr_schedule.py T5) and the decay totals and gradient-norm file after a resume
  (tests/test_diagnostics.py T8) are tested, not the bit identity of the weights and the optimizer state. With older
  code, fp32, `--deterministic` and no compile, AdamW and SOAP runs resumed in another job on another node were
  identical (notebook 2026-09-29, check 3-D; 【参考値】).
- Inputs to: the P6 checkpoint policy; whether the sec. 9 / 10 experiments use deterministic mode (its speed is
  recorded); the sec. 9C branch code. This check tests none of H1-H3 and compares no methods.

### Setting
- 【決定 16:56】 bf16, compile, `--deterministic` (TF32 off, deterministic algorithms with `warn_only=False`; train.py
  1077-1082; the arguments of P1b B4). B = 64, micro-batch 32 (two accumulation steps).
- Claude's details, decided with spec 3-9 sec. 8 at 17:33 EDT: production data `$PROJECT/data/fineweb_edu_gpt2_7B`
  and model, seed 101 (development), role pilot, upstream betas and weight decay; LR the B = 64 interpolation of the
  P3 centre LRs (geometric mean of the B = 16 and 256 centres, lines 658-659; 6 significant digits as in
  `p4_check.upper_lr`): AdamW 0.001, SOAP 0.00173205, Muon 0.0109545, KL-SOAP 0.00173205; `--horizon-ot 0.04`: S =
  408, K = 41, decay updates 368-408 (spec 3-9 sec. 2); warmup 20, `--decay-frac 0.10 --final-lr-frac 0`,
  `--clip-norm 19.785115694999902` (as P5); `--diag-every 5` except R2. SOAP and KL-SOAP skip update 1 and refresh
  their bases at updates 1 + 10 n, so at 371, 381, 391 and 401 in the decay.
- Evaluation 【決定 17:33, spec 3-9 Q3】: point evaluations of 256 sequences in bf16, compile off, `--eval-divisions
  20` (the same in every run; this differs from P5's whole-dev compiled evaluations); the final full-dev fp32
  evaluation of every run.
- W&B group `exp01-pilot-P3C7`; ledgers in the standard `$PROJECT/ledger/runs/`; checkpoints in
  `$PROJECT/exp01/P3C7/ckpt/` (`--ckpt-dir`).

### Jobs and runs
- Job 0 (short job) 【決定 16:56】: one run per method, 40 updates (`--max-steps 40`), to see that deterministic mode
  runs with the production model and data, and to record its speed.
- Job 1 (one job, one GPU), per method:
  - R0: the reference run, S updates, `--save-final`.
  - R1: R0 with `--save-every 25` (16 saves at 25-400; the 8 at 50, 75, 150, 175, 250, 275, 350 and 375 are not token
    points, so they add optimizer-state reads; 375 and 400 are in the decay and are not refresh updates).
  - R2: R0 with `--diag-every 0`.
  - R3: resumes R1's `step_0000375.pt` in a new process of the same job and runs updates 376-408.
  - No resume in the constant phase in this mode 【決定 17:33, Q4】.
- Job 2 (another job), per method, recorded only 【決定 16:56】: R4 resumes the same checkpoint of R1 as R3; R5 is R0
  again. Submitted only if job 1 passes (else the user decides) 【決定 17:33, Q8】.

### Criteria (fixed before the run)
- Bit identity means: the same keys, shapes and dtypes and a maximum absolute difference 0 for every tensor of the
  model and of the full optimizer state (bases and moments included) in `final.pt`; the same `step`, `cursor` and
  `tokens_seen`; the same torch and CUDA RNG states; exactly the same values of every point evaluation the two runs
  share, of `final_val_loss_full_fp32`, and of the pre-clip gradient norms of the updates they share (aligned by update
  number; a resumed run's `grad_norms.npy` starts at update 376). The Python and numpy global RNG states are recorded
  only (they depend on the process).
- Per method: saves: R1 = R0; diagnostics: R2 = R0; resume: R3 = R1 【決定 17:33, Q7】 (R3 = R0 is recorded; it follows
  when R1 = R0). **P3-C7 check: PASS** when the three hold for all four methods.
- The comparison is valid only if its self-test passes (a copy of R0's `final.pt` changed by one unit in the last place
  in one tensor is found as different; the lesson of 2026-09-24, notebook 2026-09-25), and only for the pairs whose
  saved arguments (run tag, `save_every`, `diag_every`, `resume`) match the run list.
- 【決定 16:56】 A difference is a train.py finding: the analysis reports the first differing tensor and the size of the
  difference; no workaround; P6 and the sec. 9C branches wait until the cause is investigated. The P6 checkpoint
  policy and the mode of the sec. 9 / 10 experiments are decided in their own pre-registrations with this result.
- Recorded only: R4 against R1 and R0, R5 against R0 (another job: if R5 differs from R0, a difference of R4 is not
  attributed to the resume); the tokens/s of every run against the P2 production speed at B = 64 (lines 499-504).

### Run failures
- A run that does not end with `status` complete, or a job cut by Slurm, is incomplete: its comparisons are "not
  determined"; no automatic rerun; the user decides. A determinism error (an operation without a deterministic
  implementation) is a finding, recorded with the operation; no workaround. A file missing from a copy is a copy error
  (no verdict), not an incomplete run.

### When it runs, cost and budget
- The code of this check is pulled on Bridges-2 only after P5 has ended: the final P5 verdict
  `results/p5_verdict.json` committed (no `_decide_` file waiting), so that no P5 rerun, s1 job or U at 8x can still be
  needed (lines 1219-1221, 1299-1301, 1339-1341) 【決定 17:33, Q9】; `p3c7_submit.sh` refuses without that file and with
  any `exp01-` job in the queue. Results before P6 (10/24); if P5 or this check is late, P6 waits.
- Expected use (spec 3-9 sec. 2; Claude's computation 【推測】): 2.7-4.3 SU in total (job 0 ~0.4, job 1 1.5-2.6, job 2
  0.9-1.3), the range being the unknown slowdown of deterministic mode with bf16 and compile (2x-7x; 7x was measured
  with fp32 and no compile, notebook 2026-09-29). The estimates, caps and `--time` use 7x 【決定 17:33, Q6】. Ocean:
  ~50 GB of checkpoints (cleanup: the user's decision).
- Budget: before each job, the pilot rule of "P5: setup", revision 3 (125 SU), with this check's expected use in
  place of "the P3-C7 check ~1 SU". The P5 rules are unchanged: the U-at-8x check counts this check as 1.0 SU
  (`p5_runs.py`), so U at 8x keeps its place 【決定 17:33, Q1】.

### What this check can and cannot show
- Can show: in deterministic mode (bf16, compile, TF32 off), at B = 64 with accumulation, S = 408, on one H100 in one
  job, whether planned saves with their reads, the per-step diagnostics and a resume inside the decay change the
  computation at the bit level; whether the same holds in another job (recorded); the speed of deterministic mode.
- Cannot show: the effect of saves or a resume in the production setting (non-deterministic; not measured, decision
  item 4); the cause of the P3 spread s_c (lines 845-878); a branch that changes B (train.py refuses a resume with
  another B, train.py 80-83 and 1084-1089; checked with the sec. 9C branch code, item 6); other B, longer horizons, or
  resumes in the constant phase in this mode.

## P5: results
(Placed at the end of the file, so that no line number cited so far moves.)
The first 8 jobs ran at `d91600f` (submitted 2026-10-21 16:24 EDT with `p5_submit.sh first` on login013; started
16:26-16:50 EDT, ended 18:10-18:42 EDT). U at 8x ran at `d91600f` (submitted about 20:05 EDT with `p5_submit.sh u8x
1024` on login013, after stage 1 said "U at 8x: due, U = 1024"; the four jobs started at 20:27:02 EDT on w010 and
ended 22:09:33-22:11:50 EDT). No rerun, no `s1` job and no hand submission (P5-C3 was not needed). Analysis:
`p5_check.py` (spec 5-1) on the Mac; stage 1 at `3d0ff90` (19:52 EDT, exit 0; outputs `1452b1a`, merge `474fba7`),
stage 2 at `474fba7` (22:46 EDT, exit 0; outputs `eecca66`, merge `a3b7ffa`), on copies in `logs/exp01_P5/` (53 files
read in stage 2, each with its SHA-256 in `results/p5_verdict.json`). The first copy (`MANIFEST.sha256`
`8d0c2eb35b41…`, 37 files) and the U-at-8x copy (`MANIFEST_u8x.sha256` `8d131e0b18f2…`, 17 files) were each equal on
Bridges-2 and the Mac; the 36 files of the first copy that both stages read have the same SHA-256 in both outputs; the
stage-1 `sacct.txt` is kept as `sacct_stage1.txt` (SHA-256 `fc7c9590c4d3…`, the stage-1 input). The 12 1x B = 256
curves were read from `logs/exp01_P3_r2/`. `results/p5_stage1.json` sha256 starts `3b9f4d89a68d`,
`results/p5_verdict.json` `1d88130c04b0`. No W&B access.

| Jobs (node) | sacct | SU (elapsed x 2) |
|---|---|---|
| 49564985 AdamW 256 (w007), 49564988 AdamW 4096 (w007), 49564989 SOAP 256 (w006), 49564991 SOAP 4096 (w009), 49564998 Muon 256 (w003), 49565003 Muon 4096 (w007), 49565006 KL-SOAP 256 (w005), 49565011 KL-SOAP 4096 (w004) | all COMPLETED 0:0; 01:46:44, 01:43:31, 01:59:25, 01:43:42, 01:53:45, 01:36:58, 01:59:35, 01:46:47 | 29.02 (estimate 29.50, caps 43.66) |
| 49570936 AdamW, 49570938 SOAP, 49570940 Muon, 49570953 KL-SOAP, all B = 1024 (all w010) | all COMPLETED 0:0; 01:42:31, 01:43:57, 01:42:50, 01:44:48 | 13.80 (estimate 14.27, caps 21.44) |

- P5 total **42.82 SU**: the first 8 jobs 29.02 of the 34 SU P5 limit; U at 8x 13.80, under the pilot rule alone
  (revision 3). Pilot use 117.02 SU (bound 125 SU): 60.43 for P1-P3 plus sacct elapsed x 2 of the P4 and P5 jobs,
  13.776 + 42.818; so far below the 120 SU of protocol sec. 13.1. P5 and U at 8x ended without a rerun, so the rerun
  reserve of revision 3 (3.9 SU) is released. The U-at-8x runs used 0.96-0.98 of their estimates; spec 3-9 sec. 9
  found, from the 8 first runs, that the P4 / P5 estimates count the first step's compile twice (2-3% high), and the
  same cause for U at 8x is 【推測】.

**Verdict: P5: COMPLETE** (completion criteria 1-5 as fixed before the run, with P5-C1 to P5-C3). No user decision was
needed during P5: `p5_user_decisions.tsv` holds only `accept_v1` = yes (P5-C2, decided before the data), and V1
passed. Stage 2 computed stage 1 again over its 8 jobs and found the compared values equal to the committed
`p5_stage1.json` (`p5_check.py` exits 3 otherwise).

| Criterion | Result |
|---|---|
| 1. The 8 runs complete | PASS: 8 of 8 valid, status complete; no failed check (S updates, finite losses, peak reserved VRAM <= 70 GiB, commit `d91600f` with `scripts/` and `third_party/` equal to `f54abb7`, `cmd` lines equal to the run list) |
| 2. Step 1 done | PASS: all bf16 kept for 8x production |
| 3. Targets, depth condition, V3 | PASS: primary target lowered by the depth condition; V1 and V3 pass |
| 4. B = 256 and 4096 judged; U at 8x; U8 | PASS: B = 256 passes (the gate), B = 4096 fails; U at 8x at B = 1024: 4 of 4 runs valid and complete, no failed check, pass; **U8 = 1024** (a lower bound) |
| 5. Records | PASS (below) |

Step 1 (8x evaluation setting; stage 1): delta = 0.00181 nats/token, the minimum over the four reference runs (SOAP;
AdamW 0.00386, Muon 0.00348, KL-SOAP 0.00190), from the point evaluations at updates 4,085 and 6,127 (the first at >=
20% and >= 30% of the horizon tokens, 20 intervals apart). Range of d over the 12 checkpoints: 256 bf16 0.00348, 256
fp32 0.00332, 1024 bf16 0.00276, 1024 fp32 0.00277, 2048 bf16 0.00203, 2048 fp32 0.00211, all bf16 0.00019. Only all
bf16 has range < delta (besides the reference all fp32), so 8x production keeps **all bf16**, as at 1x (P4 step 1).
Recorded only (for P6-3, the evaluation subset of the main experiment): the spread of d within the all-fp32 loss bins
[3.4, 3.6) / [3.6, 3.8) (6 checkpoints each) is 0.00015 / 0.00018 in all bf16 and 0.0015-0.0033 in the other settings;
the loss drop over the evaluation interval that brackets each reference run's first reach is 0.0086-0.0171
(target(0.15)), 0.0032-0.0066 (rule target(0.25)), 0.0024-0.0058 (lowered target) and 0.0011-0.0026 (target(0.5))
nats/token (for P6-7).

Step 3 (8x targets, all bf16, nats/token): target(0.15) 3.77562 (marked: all four reference runs reach it before u_c,
at updates 1,430-3,064; value unchanged), target(0.5) 3.56919 (not marked). The rule primary target(0.25) 3.65716 was
reached before u_c = 3,375.7 by SOAP (2,860) and KL-SOAP (2,962), so it was lowered to l_min - 1e-4 = **3.63268**
(l_min 3.63278: SOAP B = 256 at update 3,370, from figure a's CSV). It lies above target(0.5), so U at 8x was not
held. V1 (update 1,022): the reference losses 3.838-4.406 all lie above target(0.15), pass (the `accept_v1` answer was
not used). V3: each reference run's lowest point loss up to update 18,381 (S - K) is 3.499-3.523, at or below the
lowered target, pass; l_deep 3.523 (Muon) < l_min - 1e-4 (recorded).

**Upper end** (step 4): the first point evaluation at or below the lowered primary target 3.63268 (all bf16, compile
on), in updates, with the last point above it in parentheses.

| B (last allowed update) | AdamW | SOAP | Muon | KL-SOAP | Test |
|---|---|---|---|---|---|
| 256 (12,512) | 5,821 (5,719) | 3,472 (3,370) | 6,127 (6,025) | 3,472 (3,370) | pass (the gate) |
| 1024 (3,128) | 2,860 (2,834) | 1,022 (996) | 1,966 (1,941) | 1,251 (1,226) | pass |
| 4096 (781) | not reached by 779 | 607 (600) | not reached by 779 | not reached by 779 | fail |

- **U8 = 1024**: the largest tested B that passes with every smaller tested B passing; B between 1024 and 4096 (2048)
  was not tested, so U8 is a lower bound (step 4). The U-at-8x LRs are the geometric means of the B = 256 and 4096
  LRs, as in P4 step 4: AdamW 0.000547723, SOAP 0.003, Muon 0.034641, KL-SOAP 0.00173205.
- AdamW's B = 1024 reach is at 0.91 of the last allowed update, those of SOAP, Muon and KL-SOAP at 0.33-0.63 (Claude's
  computation).
- The B = 256 gate's pass is not independent evidence. The lowered target 3.63268 lies above target(0.5) 3.56919, the
  highest checkpoint-10 loss of the four reference runs, so every reference run is below the lowered target by
  checkpoint 10 (update 10,220), before the last allowed update 12,512 (Claude's reading; the point losses at
  update 10,212 are 3.539-3.572). SOAP set l_min at update 3,370 and KL-SOAP was 0.0044 above it there; both reach
  at 3,472, the first point evaluation after u_c; AdamW reaches at 5,821 and Muon at 6,127.

Step 5 (recorded only, decision G): e on 256 -> 1024 from the reaches of the lowered primary target: AdamW [0.50,
0.52], SOAP [0.86, 0.90], Muon [0.81, 0.83], KL-SOAP [0.71, 0.75]; no reach right-censored, none in the decay. Not
used for any decision; one run per cell with untuned LRs; P6 states "8x knee: unconfirmed" until the check after the
tuning.

Recorded-only upper-end tests (revision 1; never used for the upper end, for adding runs, for the fallback options or
for the 8x tuning candidates):

| B | Loss margin 0.252 | Loss margin 0.094 | Per-method time margin (last update allowed: AdamW / SOAP / Muon / KL-SOAP) |
|---|---|---|---|
| 256 | no method passes | all pass | all pass (12,512 / 17,046 / 18,381 / 12,522) |
| 1024 | no method passes | SOAP, Muon and KL-SOAP pass; AdamW fails | all pass (3,128 / 4,261 / 4,595 / 3,130) |
| 4096 | no method passes | SOAP passes; the others fail | SOAP passes (1,064); AdamW (781), Muon (1,148) and KL-SOAP (782) fail |

Step 2 (stability and the second half; `grad_norms.npy`, ledgers, point evaluations; loss changes in nats/token from
the first point at >= 50% of the horizon tokens to the last point at or before S - K, and from there to the last
point, update S):

| Run | Warmup pre-clip norm max | Clipping fired | KL-SOAP clamp fraction | Second-half updates | Loss change to S - K, to S | Rises > 0.05 |
|---|---|---|---|---|---|---|
| AdamW 256 | 6.12 | 0 | - | 10,211 | -0.054, -0.113 | none |
| AdamW 1024 | 4.86 | 0 | - | 2,553 | -0.118, -0.064 | none |
| AdamW 4096 | 4.90 | 0 | - | 638 | -0.427, -0.070 | none |
| SOAP 256 | 5.00 | 0 | - | 10,211 | -0.024, -0.160 | none |
| SOAP 1024 | 5.28 | 0 | - | 2,553 | -0.051, -0.087 | none |
| SOAP 4096 | 9.18 | 0 | - | 638 | -0.114, -0.059 | none |
| Muon 256 | 6.19 | 0 | - | 10,211 | -0.049, -0.123 | none |
| Muon 1024 | 6.52 | 0 | - | 2,553 | -0.072, -0.096 | none |
| Muon 4096 | 5.87 | 0 | - | 638 | -0.137, -0.098 | none |
| KL-SOAP 256 | 5.00 | 0 | 0.066 | 10,211 | -0.028, -0.161 | none |
| KL-SOAP 1024 | 12.10 | 0 | 0.085 | 2,553 | -0.064, -0.077 | none |
| KL-SOAP 4096 | 5.97 | 0 | 0.071 | 638 | -0.244, -0.059 | +0.086 (update 281 -> 288), +0.121 (288 -> 294) |

- No non-finite value in any of the 12 runs and no divergence. The pre-clip gradient norm never exceeded
  tau = 19.785115694999902, during or after the warmup, so these 8x runs are in effect unclipped. At B = 256 and 1024
  the first point evaluations (updates 103 and 26) come after the warmup (20 updates), so warmup loss rises are seen
  only at B = 4096 (first point at update 7; limitation of step 2).

Records (recorded only):
- Last point evaluation minus `final_val_loss_full_fp32`: +0.00015 to +0.00030 nats/token in the 12 runs (all bf16 on
  the whole dev set, compile on, against fp32).
- 8x B = 256 against the three 1x B = 256 centre runs of each method (P3 tags `<LR>`, `<LR>_r2`, `<LR>_c`), at the 21
  shared updates 103-2,247 (README "P5: setup", Records): at update 2,247 the difference 8x minus 1x is AdamW +0.024 /
  +0.072 / -0.026, SOAP -0.030 / -0.011 / -0.017, Muon -0.016 / -0.014 / -0.015, KL-SOAP -0.025 / -0.041 / -0.005;
  over all shared updates -0.455 to +0.425. The three 1x runs differ among themselves at update 2,247 by 0.098
  (AdamW), 0.019 (SOAP), 0.002 (Muon) and 0.036 (KL-SOAP). The evaluation settings differ (256 bf16 at 1x, all bf16
  at 8x): at the 8x checkpoints 3, 5 and 10, 256 bf16 minus all bf16 is +0.015 to +0.019 (step 1), about the size of
  the negative differences of SOAP, Muon and KL-SOAP 【推測】 (Claude's computation; not noise pairs, README "P5: setup",
  Records).

Figures (`p5_check.py`, layout check without text problems; each with its CSV): stage 1 `figures/p5_fig_a_curves.png`
(point-evaluation curves at 8x, B = 256 and 4096, with the targets) and `figures/p5_fig_b_eval_offsets.png` (step 1)
(`1452b1a`); stage 2 `figures/p5_fig_a_curves_stage2.png` (B = 256, 4096 and 1024; png sha256 starts `d67744befb95`,
csv `8727ab7140ae`; `eecca66`). Within a panel the B are told apart by colour only (the same solid line); recorded and
kept (a figure for the paper would add line styles).

## P5: what the results show and do not show
(The pre-run version of this section is "What P5 can and cannot show" above; this is the version after the results.)
- Show: under the pre-registered rules (8x, development seed 101, one run per cell, the 1x centre LRs at B = 256
  and 4096 and their geometric means at 1024, tau from P4), the long-run stability of the 12 runs: no non-finite
  value, no divergence, no clipping (warmup maxima 4.86-12.10 against tau 19.79), KL-SOAP clamp fractions 0.066-0.085,
  one transient loss rise (KL-SOAP B = 4096 at updates 281-294; its point loss is below the update-281 value again
  from update 319, figure a's CSV).
- Show: in every run the point loss falls in the second half, both before the decay and in the decay (step 2), over
  10,211 / 2,553 / 638 updates at B = 256 / 1024 / 4096.
- Show: at 8x the evaluation setting all bf16 still passes the step-1 rule (range 0.00019 < delta 0.00181); the three
  8x targets, with the primary target lowered by the depth condition (3.65716 -> 3.63268); V1 and V3 pass.
- Show: B = 256 passes the 8x upper-end test (the gate; by construction, see Limits), B = 4096 fails as expected
  before the run (AdamW, Muon and KL-SOAP do not reach the primary target by update 781; SOAP reaches it at 607), and
  B = 1024 passes for all four methods: U8 = 1024.
- Do not show: whether the B = 4096 failures come from B, from the LR (not tuned at 8x) or from the seed; whether
  the 1x LR ranking holds at 8x (checked in the 8x tuning; protocol sec. 6 item 5, revision 4); the 8x upper end
  between 1024 and 4096 (U8 is a lower bound; 2048 untested); any ranking of methods (one LR per method, one run per
  cell; the e values and the recorded-only margins are not comparisons); Bcrit or any fit (protocol sec. 12.2 needs
  confirmation seeds); seed-to-seed spread at 8x; the effect of clipping (it never fired); the 8x knee (checked after
  the tuning); B < 256 at 8x (P6-15).
- Limits: the B = 256 gate passes by construction once the lowered target lies above target(0.5) (step 4 above), so it
  is not independent evidence about B = 256; the information about the upper end comes from B = 1024 and 4096. V1's
  pass says little at 8x: at update 1,022 the targets lie after the warmup and the initial drop by construction, and
  V1 fails only if the slowest and the fastest reference runs differ by a factor of about 3 or more in the updates
  they need for the same loss (P5-C2, Claude's reading; here the target(0.15) reaches differ by a factor of 2.1, 1,430
  against 3,064). The 8x margin is a time margin, stricter than the 1x loss margins (revision 1), so the 1x U = 1024
  and U8 = 1024 do not compare like for like. Three of the first 8 jobs shared w007 and the four U-at-8x jobs shared
  w010; their elapsed times are not used for any judgement.
- Inputs to P6 (P6 decides; notebook 2026-10-21, carry-overs P6-1 to P6-17): U8 = 1024 for the 8x range and grid
  (P6-9); all bf16 kept for the 8x production point evaluations (P6-3; P6-14 did not arise); the three 8x targets; the
  P5 and U-at-8x runs as possible centre x 1 tuning candidates if U enters the 8x grid (revision 3, P6-11); the flat
  8x curves near the targets (P6-7, the bracket drops above); "8x knee: unconfirmed" until the check after the tuning
  (step 5); P6-8 (V3 failing), P6-10 (a lowered target at or below target(0.5)) and P6-13 (B = 256 failing the rule)
  did not arise; pilot use 117.02 of 125 SU with the reserve released (P6-6).

## P3-C7: clarification before job 2 (P3C7-C1; decided 2026-10-22 03:02 EDT)
- Job 1 (49578771, commit `5aa8058`; `results/p3c7_verdict.json`, analysis commit `ed9f44c`, committed in `d3842b5`):
  **P3-C7 check: DIFFERENCE**. The one failing criterion is the KL-SOAP resume (R3 != R1; the recorded R3-R0 differs
  too); every other criterion passes (AdamW, SOAP, Muon: saves, diagnostics, resume; KL-SOAP: saves, diagnostics). By
  "Criteria" this is a train.py finding: P6 and the sec. 9C branches wait until the cause is investigated. The verdict
  stands whatever job 2 shows; no criterion, run or analysis of this section's setup is changed.
- First visible effect (verdict and copy): the pre-clip gradient norms of R3 and R1 are equal at updates 376-382 and
  differ from 383 on (26 of 33; train.py takes the norm of update u before that update's optimizer step). So the
  weights are equal after update 381 and differ after 382: the difference arises in `GG` or `eigen_sqrt_inv` in updates
  376-381, in the basis refresh at 381, or in update 382's own computation.
- KL-SOAP here is train.py's composite (lines 321-332): kl_opt.py for the 2-D block weights, nikhilvyas SOAP for the
  embedding and the norm gains; both sides refresh at the same updates (train.py 680-683; kl_opt.py: `state['step']` is
  u - 1 at update u >= 2, lines 285-287, refresh when it is a multiple of 10, lines 240-244, so at 381). On the
  kl_opt.py side the weight update uses only the basis `Q` and the moments (lines 289-299, 325-337); `GG` and
  `eigen_sqrt_inv` are updated every update but reach the weights only through a refresh (lines 168-192, 233,
  426-457). The SOAP side runs the code that resumes exactly in the SOAP runs (other parameters 【推測】).
  `model.embed.weight` (SOAP side) is the first difference in key order only.
- Candidate causes left after reading the code (notebook 2026-10-22): **A**, the code that `@torch.compile` produces
  for kl_opt.py's preconditioner methods (lines 101, 107, 124, 167; `soap.py` has none) depends on the history of the
  process, so a process that starts at update 376 runs different kernels from one that started at update 1 【推測】
  (the model is compiled for all four methods, train.py 1141, and the other three resume exactly, which argues against
  the model compile); **B**, a non-deterministic operation that appears only in the resumed process. Excluded by the
  code: kl_opt.py state outside the optimizer state (all of it is in `self.state[p]`, saved by `state_dict`), and a
  dtype change on loading (the KL-SOAP state is fp32, train.py 68, and the parameters are fp32, train.py 1112; bf16 is
  used only under autocast, 1292; torch's `load_state_dict` casts optimizer state to the parameter dtype).
- Decision (user, 03:02 EDT, Claude's recommendation): submit job 2 as written ("Jobs and runs": "Submitted only if
  job 1 passes (else the user decides)"), with no change to its runs, pairs, comparison or analysis, and add one
  comparison not planned before: **R4 (job 2) against R3 (job 1)**, by the bit-identity rule of "Criteria", all four
  methods. Before job 2 is submitted, the SHA-256 of job 1's `final.pt` of R0, R1 and R3 and R1's `step_0000375.pt`
  (all methods) is recorded (`$PROJECT/exp01/P3C7/sha256_job1_ckpt_before_job2.txt`); these files are kept.
  - `final.pt` (one Python run on a Bridges-2 login node after job 2 has ended; functions of `p3c7_compare.py` at
    `5aa8058` and `p3c7_runs.py`; paths `$PROJECT/exp01/P3C7/ckpt/<run_id>/final.pt`, loaded with `p3c7_compare.load`):
    valid only if (i) `self_test(R3, R3 loaded again, method, True)` passes, (ii) `check_saved_args` finds no mismatch
    for R3 against `saved_args(R3, job 1)` and for R4 against `saved_args(R4, job 2, job 1)` (both name job 1's R1
    `step_0000375.pt` as `resume`), and (iii) as a control of the login-node environment, `compare_checkpoints(R3, R1,
    True)` gives the same state, `n_different` and first difference as job 1's `compare_49578771.json` for every
    method. Then `compare_checkpoints(R4, R3, True)`. Output (with the three checks, host and torch version;
    non-finite values as null with `p3c7_compare.strict`): `$PROJECT/exp01/P3C7/diag_R4_R3_<job 2 id>.json`, never
    overwritten, copied to the Mac with job 2's copy.
  - The shared point evaluations (388, 408), `final_val_loss_full_fp32` and the pre-clip gradient norms of updates
    376-408 of R4 against R3 (and the first differing update of R4 against R1 and against R3), with
    `p3c7_check.compare_points`, `compare_final` and `compare_norms` (the rules of "Criteria", null and NaN included)
    on the runs `p3c7_check.read_jobdata` reads from the copies of jobs 1 and 2, on the Mac. Output
    `results/p3c7_diag_r4_r3.json`, never overwritten, committed with job 2's record. Recorded for R3 and R4: host,
    position in the job, the ledger's environment fields (torch, CUDA, cuDNN, GPU, compile cache directories),
    `import_s` and `startup_s`.
- How R4 against R3 is read for KL-SOAP, fixed before job 2. No reading if a KL-SOAP run of job 2 is not complete, a
  KL-SOAP pair of job 2 is "not determined", or a validity check (i)-(iii) fails; that is reported.
  1. R5 = R0 and R4 = R3: a resume in another job reproduces the difference. This is consistent with a deterministic
     cause in the resumed process; B is made less likely but not excluded (one repeat); A is not separated from other
     deterministic differences of the resume path. Separating A needs its own pre-registration (for example the
     compile logs of R1 and R3, or kl_opt.py's methods run eagerly, one change).
  2. R5 = R0 and R4 != R3 (whether or not R4 = R1): R3 is not reproduced by R4; B or a job-specific factor (node,
     position in the job, compile caches) is favoured, and the two are not separated.
  3. R5 != R0: KL-SOAP runs differ across jobs, and R4 against R3 does not separate A from B ("Criteria": a difference
     of R4 is not attributed to the resume).
  For AdamW, SOAP and Muon, R4 = R3 = R1 and R5 = R0 are expected (recorded). A difference there is reported as a
  finding; it does not change rules 1-3, which use KL-SOAP's own R5 = R0.
- Cost: job 2 is expected at 1.25 SU with the 7x slowdown of the caps (about 0.55-0.6 SU at the ratio of job 1,
  1.12 / 2.59 【推測】); pilot rule 118.57 SU after job 1 + 1.25 = 119.83 <= 125 SU (unrounded terms); Ocean ~6.7 GB.
  The R4-R3 comparison runs on a login node and uses no SU.
- Not done here: no fix and no workaround ("Criteria"). Bridges-2 is not pulled for job 2 (this section changes no
  code), so all three jobs run at `5aa8058`.

## P3-C7: results (jobs 0-2)
(The pre-run version is "What this check can and cannot show" in "P3-C7 GPU check, with save/resume in the decay:
setup"; the reading of job 2 was fixed in "P3-C7: clarification before job 2 (P3C7-C1)". Records: notebook
2026-10-22.)
- Jobs (sacct; all at commit `5aa8058`, one H100 each): job 0 49578301 (w008, 00:12:41, 0.42 SU), job 1 49578771
  (w002, 00:33:42, 1.12 SU), job 2 49579993 (w006, 00:20:39, 0.69 SU). Every run complete; no determinism error; no
  `final_eval_error`. The P3C7-C1 checkpoint comparison ran as `srun` job 49590837 at `c9dbd22` (w009, 00:02:15,
  0.075 SU; see the deviation below).
- **P3-C7 check: DIFFERENCE** (`results/p3c7_verdict.json`, SHA-256 `85d19e88…2c2a`, commit `d3842b5`; self-tests
  passed for all four methods):
  - AdamW, SOAP, Muon: saves R1 = R0, diagnostics R2 = R0 and resume R3 = R1 all pass. They are bit-identical in every
    judged item of `final.pt` (all but `args`; the Python and numpy RNG states are recorded only, and they differ
    between processes), every shared point evaluation, `final_val_loss_full_fp32` and every shared pre-clip gradient
    norm.
  - KL-SOAP: saves and diagnostics pass; the resume does not (R3 != R1; R3 != R0 recorded):
    - pre-clip gradient norms equal at updates 376-382, different at 383-408 (26 of 33; first 0.4833820 / 0.4834094);
    - point evaluations 4.741051 / 4.741092 at 388 and 4.688719 / 4.688734 at 408;
    - `final_val_loss_full_fp32` 4.685926 / 4.685929;
    - `final.pt`: all 58 model and all 358 optimizer tensors differ; the 255 non-tensor items and the torch and CUDA RNG
      states are equal; first difference in key order `model.embed.weight`, maximum absolute difference 0.00695.
- Job 2 (recorded only; `results/p3c7_job2.json`, SHA-256 `77ba3a08…588e`):
  - R5 = R0 for all four methods (another job, node and GPU).
  - R4 = R1 = R0 for AdamW, SOAP and Muon.
  - KL-SOAP R4 != R1 and R4 != R0, with the same numbers as R3 != R1.
- P3C7-C1, R4 (job 2) against R3 (job 1), all four methods (`logs/exp01_P3C7/diag_R4_R3_49579993.json`, SHA-256
  `93a51d44…79d3`; `results/p3c7_diag_r4_r3.json`, SHA-256 `13ae38fd…8ac6`):
  - the validity checks (i)-(iii) passed;
  - R4 = R3 bit-identical: every judged item of `final.pt` (all but `args`; the recorded Python and numpy RNG states
    are equal too), the point evaluations at 388 and 408, the final loss and the gradient norms of 376-408.
  - For KL-SOAP this is reading 1 of P3C7-C1: "a resume in another job reproduces the difference. This is consistent
    with a deterministic cause in the resumed process; B is made less likely but not excluded (one repeat); A is not
    separated from other deterministic differences of the resume path."
  - Recorded: R3 ran on w002 as the 16th run of its job (startup 16.5 s), R4 on w006 as the 7th (32.9 s), on
    different GPUs (`gpu_uuid`); the other environment fields of the ledgers are equal.
- Speed (job 0, recorded): deterministic mode with bf16 and compile ran 1.55-1.80x slower than F14 at B = 64 (20
  updates per method).
- **Deviation from P3C7-C1**: P3C7-C1 placed the `final.pt` comparison on a login node (no SU). On login012 it was
  stopped with Ctrl-C after more than 15 minutes on AdamW alone, with nothing written; job 1's in-job comparison of the
  same kind took 12.6 s for the four methods. It then ran once on a compute node (`srun`, GPU-shared, `--time 00:30:00`).
  The script, the checks and the reading were not changed. A second `srun` (49591168), the same command pasted by
  mistake without its guards, exited 3 with "exists; never overwritten" and wrote nothing; the JSON's SHA-256 is
  unchanged. Both `srun` jobs are named `exp01-P3C7-diag` and count in the budget.

## P3-C7: what the results show and do not show (jobs 0-2)
- **Show**: the setting is deterministic mode (bf16, compile, TF32 off), B = 64 with accumulation, S = 408, one H100.
  In that setting:
  - for all four methods, planned saves (with their optimizer-state reads) and the per-step diagnostics do not change
    the computation at the bit level;
  - a resume at 375, inside the decay, reproduces the uninterrupted run bit for bit for AdamW, SOAP and Muon;
  - for KL-SOAP a resume at 375 does not. The resumed KL-SOAP run is reproduced bit for bit by a second resumed run,
    in another job, on another node and GPU (one repeat);
  - for all four methods, a run repeated in another job is bit-identical (one repeat).
- **Show** (timing, from the gradient norms and the code): the KL-SOAP difference first appears in the gradient norm of
  update 383. That is consistent with a difference that reaches the weights through the basis refresh of update 381:
  `kl_opt.py` builds the weight update from Q and the moments only, before the preconditioner update and the refresh
  (lines 287-299, 240-244, 325-337).
- **Correction (2026-10-22)**: P3C7-C1 states "the weights are equal after update 381". That is an inference from the
  gradient norms of 376-382, not an observation: under bf16 autocast, a difference in the fp32 weights below bf16
  resolution need not change the gradients 【推測】. Job 3 (P3C7-C2) checks it directly.
- **Do not show**:
  - where the KL-SOAP difference comes from: a state-restore mismatch, or a different computation in the resumed
    process on the same state (job 3, P3C7-C2);
  - its mechanism;
  - whether it is a rounding difference or a wrong result;
  - the effect of saves or resumes in the production (non-deterministic) setting;
  - other B or horizons, other checkpoints, or resumes in the constant phase;
  - the cause of the P3 spread s_c. Saves do not change the computation in deterministic mode, but the P3 runs were
    not deterministic.
- **For P6** (P6 decides, README "Criteria"):
  - in deterministic mode at B = 64, saves changed the computation for no method; the production setting was not
    tested;
  - P6 and the sec. 9C branches still wait for job 3 (P3C7-C2) before they use KL-SOAP checkpoints;
  - the deterministic-mode cost (job 0, 1.55-1.80x) is an input to whether sec. 9 / 10 use deterministic mode.

## P3-C7 job 3 (P3C7-C2): where the KL-SOAP resume difference arises: setup
Status: pre-registration, drafted by Claude in the chat.
- Decisions: the design was recommended by Claude at 11:12 EDT, after the reading of jobs 0-2 and an independent check
  (notebook 2026-10-22), and decided by the user on 2026-10-22 at 15:07 EDT (【決定 15:07】). The details of spec 3-18
  sec. 8 (Q1-Q3, all (a) as Claude recommended) were approved by the user at 15:56 EDT (【決定 15:56】).
- Implementation: spec 3-18 (`specs/exp01/3-18_p3c7_job3.md`). Where the spec and this section disagree, this section
  rules.
- Committed before job 3 (CLAUDE.md sec. 4.1).
- Unchanged:
  - `scripts/` and `third_party/` (equal to `f54abb7`);
  - `p3c7_runs.py`, `p3c7_compare.py`, `p3c7_check.py`, `p3c7.sbatch`, `p3c7_submit.sh` and `tests/test_p3c7_*.py`
    (equal to `5aa8058`);
  - every job-1 file that job 3 reads.

### Purpose
- "Criteria" makes the KL-SOAP resume difference of job 1 a train.py finding: P6 and the sec. 9C branches wait until
  its cause is investigated (README "P3-C7: results (jobs 0-2)").
- Protocol sec. 13.3 makes a state-restore mismatch an immediate stop condition for a cell, and sec. 9 A, B and C start
  from saved checkpoints. So P6 needs to know which of these two the difference is:
  - (1) a restore mismatch: the state that train.py loads differs from the saved state;
  - (2) a computation difference: the resumed process computes differently on the same state.
- Job 3 answers this for job 1's checkpoint and tests one concrete mechanism of (2). It tests none of H1-H3 and
  compares no methods.
- 【決定 15:07】 The cause counts as investigated for P6 when Z has answered (1) or (2) and Y and S have been read as
  below, whatever they show. If a part is not determined (a validity condition fails), the user decides how P6
  proceeds.

### Known before job 3 (code and torch source; nothing here is measured)
- **The order of one KL-SOAP update** (`third_party/kl_opt.py`, update u >= 2):
  - The update direction `norm_grad` is computed from Q, exp_avg and exp_avg_sq (lines 287-290, 325-337).
  - The compiled `update_2d_preconditioner` then updates GG and eigen_sqrt_inv (line 293 -> 233 -> 167-192, which
    calls the compiled `update_S` and `update_eigen_value`, lines 101-121).
  - When the state step is a multiple of 10, Q is refreshed and exp_avg is re-projected onto the new Q (lines
    229-230, 240-244). Here that happens at update 381.
  - Only then is the direction applied to the weights (299).
  - So GG and eigen_sqrt_inv reach the weights only through a refreshed Q. A difference in them changes the weights
    first in update 382 and the gradient norm first in update 383. Jobs 1-2 show this pattern, and a restore mismatch
    of GG or eigen_sqrt_inv would show the same pattern.
- **The weights after update 381**: that they are equal is an inference from the gradient norms of updates 376-382,
  not an observation. Under bf16 autocast, a difference in the fp32 weights below bf16 resolution need not change the
  gradients 【推測】.
- **The restore path**:
  - train.py loads the checkpoint with `torch.load(map_location="cpu")`, then calls `model.load_state_dict` and
    `opt.load_state_dict` (train.py 1086, 1136-1140).
  - torch moves each state tensor, list elements included, with `.to(dtype=param.dtype, device=param.device)`: fp32 to
    fp32 here (`KLSOAP_SETTINGS` `cast_dtype=torch.float32`, train.py 68-69).
  - KLOpt keeps its mutable state only in `self.state`; its other attributes are constructor settings (kl_opt.py
    56-76).
  - States mapped to the wrong parameters would change the weights from update 376, because exp_avg is in the same
    per-parameter dict as GG; they did not.
  - The code shows no restore mismatch, and none has been measured.
- **Mechanism ii-1** 【推測】. The label is the independent check's: class (ii), "the restored state is correct but the
  resumed process computes differently", first candidate.
  - torch 2.14.0 defaults. Claude read `torch/_dynamo/config.py` in the Mac's `.venv` (2.14.0); Bridges-2 runs
    2.14.0+cu130.
    - `automatic_dynamic_shapes` is True (lines 184-190): the first compile of a frame is static; after a guard fails
      on a shape, the frame is recompiled with the changed shapes dynamic.
    - `automatic_dynamic_exclusion_guard` is False (lines 195-213): a newer dynamic entry can take inputs that matched
      an older static entry.
  - Reading of the independent checks on the torch v2.14.0 source; Claude did not check these 【未確認】:
    - Agent `a463f9c6d9c968b47` found how the entries are used. In a process, the first update that calls
      `update_2d_preconditioner` runs `blocks.0.qkv` through a static entry, and `blocks.0.proj`, `w1` and `w3`
      through an entry with dim 0 dynamic. These are KL-SOAP optimizer-state indices 0-3. From the next update on,
      every parameter uses the fully dynamic entry.
    - Agent `aad33831e50c5ae9d` confirmed the order in `csrc/dynamo/extra_state.cpp` 274-327 and 388: a new entry goes
      first and the lookup starts from the first.
    - The nested compiled methods are inlined into `update_2d_preconditioner` (`variables/user_defined.py`
      3616-3618).
  - That first update is update 2 in R0 and R1, and update 376 in R3 and R4. So in update 376, R3 computes GG and
    eigen_sqrt_inv of indices 0-3 with other kernels than R1 does. Whether those kernels give other bits is 【推測】.
  - ii-1 fits every observation of jobs 1-2:
    - R4 = R3 and R5 = R0;
    - AdamW, SOAP and Muon have no compiled optimizer code (none in `soap.py`; none in Muon@f98f1ca, checked by the
      first reviewer);
    - the logs of jobs 1 and 2 have no "torch._dynamo hit config." line.

### Runs (job 3: one job, one H100, KL-SOAP only, in this order)
Every run has the arguments of job 1's KL-SOAP R1 (`p3c7_runs.train_argv`, README "Setting"), with the replacements of
the table (replaced, not added); `--run-tag`, `--cap-gpu-hours` and `--est-gpu-hours` are per run.
| n | tag | Starts | Replaced in job 1's KL-SOAP R1 command | Saves |
|---|---|---|---|---|
| 1 | Z | job 1's R1 `step_0000375.pt` | `--max-steps 375 --save-every 0`, `--resume` | `final.pt` only |
| 2 | Y0 | update 1 | `--max-steps 376 --save-every 375` | `step_0000375.pt`, `final.pt` (376) |
| 3 | Y1 | update 1 | `--max-steps 381 --save-every 376` | `step_0000376.pt`, `final.pt` (381) |
| 4 | Y3 | job 1's R1 `step_0000375.pt` | `--max-steps 381 --save-every 376`, `--resume` | `step_0000376.pt`, `final.pt` (381) |
| 5 | S1 | update 1 | none; environment `TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES=0` 【決定 15:56, Q2】 | as R1: 25, ..., 400, `final.pt` (408) |
| 6 | S3 | S1's `step_0000375.pt` (this job) | as job 1's KL-SOAP R3 but `--resume` names S1's file; the same environment 【決定 15:56, Q2】 | as R3: 400, `final.pt` |
- **Z** runs no update. The loop `while step < max_steps` does not run (train.py 1281); the run then does the
  final_subset evaluation, writes `final.pt` and does the final evaluation (1355-1386). Its `final.pt` is the state
  after loading.
- **Y0** 【決定 15:56, Q3】 checks Y1's starting state. A from-scratch run of job 3 must reach R1's exact state at 375
  (`step_0000375.pt`), and Y1 must be on the same path at 376.
- **Arguments**:
  - `max_steps`, `save_every` and `save_final` may differ on a resume (`RESUME_MAY_DIFFER`, train.py 80-83).
  - Every run uses the LR schedule of S = 408 (`--max-steps < S` is allowed for role pilot, train.py 462-464).
  - Precision, compile, `--deterministic`, seed, data, LR, clip, evaluation and diagnostics are those of job 1.
- **Saves**: job 1 showed that saves and the moment reads at saves do not change the computation (R1 = R0 for all
  methods). Y1 and Y3 have the same saves and moment points.
- **W&B**: group `exp01-pilot-P3C7`.
- **Not added**: compile logs (`TORCH_LOGS=recompiles`). They record compilations but not which entry a call uses,
  and they would add a second change to the S pair.

### Validity (if a condition fails, the part it guards is not read; the failure is reported)
- **All parts**:
  - Every run of the part is complete: ledger status complete, the job not cut by Slurm, no file absent. There is no
    determinism error.
  - Before the runs, the job checks:
    - job 1's four KL-SOAP files in `$PROJECT/exp01/P3C7/sha256_job1_ckpt_before_job2.txt` (`final.pt` of R0, R1 and
      R3, and R1's `step_0000375.pt`) are unchanged;
    - the code equals the commits above;
    - the tree is clean.
  - In the comparison (compute node):
    - the self-test of `p3c7_compare` passes on Y1's `final.pt`;
    - every file's saved arguments match the run list (`run_id`, `run_tag`, `max_steps`, `save_every`, `save_final`,
      `diag_every`, `resume`);
    - job 1's R3-R1 comparison is reproduced: the same state, n_different and first difference as job 1's
      `compare_49578771.json`.
- **Y only**:
  - Y0's `step_0000375.pt` equals job 1's R1 `step_0000375.pt`, and Y0's `final.pt` (376) equals Y1's
    `step_0000376.pt` (all judged items).
  - Y1's pre-clip gradient norms of 1-375 and its point evaluations at 21-368 equal R1's.
  - Y3's gradient norms of 376-381 equal Y1's, as R3's equalled R1's in job 1.
- **Y and S**: the job's printed environment has neither `TORCH_COMPILE_JOB_ID` nor `TORCH_COMPILE_STICKY_PGO_KEY`.
  In torch 2.14.0 either variable sets `torch.compiler.config.job_id` (`compiler/config.py` 48-51), and with a job id
  the dynamic-shape profile carries over between processes (`_dynamo/pgo.py` 602-625). That would void the premise
  of ii-1.
- **S only**:
  - The job log shows `automatic_dynamic_shapes False` from a one-line Python check with the S environment before S1,
    and `True` without it.
  - Both S command lines carry the variable.
  - The log of S1 and S3 has no line containing `torch._dynamo hit config.` (torch 2.14.0 `convert_frame.py` 2009). A
    frame that hits the limit is not compiled again, and that could make the two processes differ. The `function:`
    line of any such message is recorded; if one appears, the user decides whether S is repeated.

### Criteria and readings (fixed before job 3)
Bit identity is as in "Criteria": `p3c7_compare` judges every item except `args`. The Python and numpy RNG states are
recorded only.
1. **Z, the restore**: Z's `final.pt` against job 1's R1 `step_0000375.pt`, plus the layout of every tensor of both
   files (shape, stride, storage offset, which tensors share storage).
   - **Values equal, layout equal**: the state train.py loads from this checkpoint equals the saved state, in values
     (model, full optimizer state, step, cursor, tokens_seen, torch and CUDA RNG) and in layout.
     - Then the KL-SOAP resume difference is not a state-restore mismatch of this checkpoint.
     - By elimination it comes from the computation in the resumed process: the code, the state and the data cursor
       are the same.
   - **Values equal, layout different**: the restore is exact in value but not in layout.
     - This is not a state-restore mismatch in the sense of sec. 13.3, which concerns the values.
     - It is reported as a resume-path difference that can change the compiled kernels (guards include strides). Job
       3 does not separate it from the compile history; P6 decides.
   - **Values different**: a state-restore mismatch (protocol sec. 13.3).
     - The sec. 9 cells that would resume KL-SOAP checkpoints stop until it is fixed.
     - Y and S are recorded; they do not change this.
2. **Y, where the difference arises**: Y3 against Y1 at 376 (`step_0000376.pt`) and at 381 (`final.pt`). ii-1
   predicts two things.
   - **P-Y1 (376)**: at least one item differs, and every differing item is a GG or eigen_sqrt_inv tensor of KL-SOAP
     optimizer-state index 0, 1, 2 or 3 (`blocks.0.qkv`, `proj`, `w1`, `w3`).
   - **P-Y2 (381)**: every model tensor and every exp_avg_sq is equal; at least one Q differs; and every differing
     item is a GG, eigen_sqrt_inv, Q or exp_avg tensor of index 0-3.
   - Both hold: "consistent with ii-1: the difference first arises in update 376, in the preconditioner statistics
     of the first block's matrices, and reaches the basis at the refresh of 381 while the weights are still equal".
   - One fails: "ii-1 as stated is rejected". Every differing item is reported, without a cap, and no mechanism is
     fitted afterwards.
   - Recorded for each differing tensor: the maximum absolute difference, and that difference divided by the maximum
     absolute value of Y1's tensor (null when that is 0). This gives the scale of the difference.
3. **S, the intervention**: S3 against S1 by all job-1 criteria (`final.pt`, the point evaluations at 388 and 408,
   `final_val_loss_full_fp32`, the gradient norms of 376-408).
   - Equal: at S1's checkpoint, with automatic dynamic shapes off, the resume is exact (one repeat). This is
     consistent with ii-1. S1's checkpoint is not R1's file: S1's history differs from R1's.
   - Different: the difference does not need automatic dynamic shapes, or not only it; ii-1 is not supported. The next
     check (all compilation off, (α)) needs its own pre-registration.
   - Recorded:
     - S1 against job 1's R1: `final.pt`, the first differing gradient norm, the point evaluations, and S1's tokens/s
       against R1's.
     - This pair is not a test of ii-1. Equal bits would show that the fully static graphs give R1's bits, but they
       would say nothing about the partly dynamic entry of `proj`, `w1` and `w3`.
4. **Combined, for P6** (P6 decides; "Criteria"):
   - Z values different: stop (restore mismatch).
   - Z values equal and S equal: the restore is correct in value. With automatic dynamic shapes off, the resume was
     exact at S1's checkpoint. P6 chooses between two options:
     - KL-SOAP with automatic dynamic shapes off (its speed from S1);
     - comparisons only against runs resumed from the same checkpoint (R4 = R3).
   - Z values equal and S different: the restore is correct in value, and the difference is another computation
     difference of the resumed process. P6 chooses between resumed controls and eager mode (after (α)).
   - The Z layout and Y are records of how and where the difference arises; they do not change these options. A
     layout difference is named in P6's input.

### Cost and budget
- **Estimate** (the p3c7_runs model: F14 upper ends, 7x, a cold start for run 1; Claude's computation, checked by the
  spec's tests):
  - est / cap (GPU-h): Z 0.16 / 0.23, Y0 0.09 / 0.14, Y1 0.09 / 0.14, Y3 0.02 / 0.03, S1 0.10 / 0.15, S3 0.03 / 0.04;
  - expected use with 300 s for the comparison: 1.09 SU;
  - caps 0.73 GPU-h (1.46 SU);
  - `--time` 01:09:00.
- **Likely use** 【推測】: about 0.6 SU at job 1's measured use (KL-SOAP R1 0.070 SU, R3 0.027 SU; a cold first run
  about 0.30 SU).
- **Pilot rule**: the use so far from sacct + 1.09 <= 125 SU. Before the second `srun` 49591168 this is 119.33
  (unrounded sum) + 1.09 = 120.43.
- **Budget layer 1**: as for jobs 0-2.
- **Ocean**: about 19.4 GB of checkpoints (26 files of 745.9 MB: Z 1, Y0 2, Y1 2, Y3 2, S1 17, S3 2).

### What job 3 can and cannot show
- **Can show**, for one checkpoint (KL-SOAP, job 1's R1 at 375; deterministic mode, bf16, compile, B = 64; this code
  and torch 2.14.0):
  - whether the loaded state equals the saved state, in values and in layout;
  - where and when the resume difference first appears, against a fixed prediction;
  - whether turning off automatic dynamic shapes removes the difference (at S1's checkpoint);
  - the speed of KL-SOAP with it off (one run).
- **Cannot show**:
  - other checkpoints, steps, B or horizons;
  - the production (non-deterministic) setting;
  - whether the compiled difference is a rounding difference or a wrong result: there is no eager reference here, and
    the recorded scale is only an indication;
  - which kernel differs;
  - whether eager mode resumes exactly ((α) is not run);
  - the effect on the conclusions of sec. 9 experiments.

### Not done here
- No change to train.py, kl_opt.py, the model or the code of jobs 0-2.
- No fix and no workaround.
- Neither (α) nor an intervention that needs a code change.

## P3-C7 job 3 (P3C7-C2): results
(The pre-run version is "P3-C7 job 3 (P3C7-C2): where the KL-SOAP resume difference arises: setup". The comparisons
C0-C8 are those of spec 3-18 sec. 2: C0 the self-test, C1 the control, C2 Z, C3 and C4 the checks of Y1's starting
state, C5 and C6 Y at 376 and 381, C7 S, C8 the S1-R1 record. Records: notebook 2026-10-22.)
- **Job**: 49609040 at commit `843fd31`, which holds the job-3 code `3dd2658` and its review fixes `70d939c`, merged
  after the setup `7fcc492`. It ran on w004, 18:05:03-18:21:05 EDT, 00:16:02, 0.53 SU (sacct).
  - The log has the line `checks passed: …`; `env default: automatic_dynamic_shapes True` and `env S:
    automatic_dynamic_shapes False`; `run 1 Z klsoap exit 0` to `run 6 S3 klsoap exit 0`; and `compare exit 0`.
  - The copy holds 21 files and none is absent (`MANIFEST.sha256`
    `006a6c5f7983ecf992ab82c9b208e7de0ab386e1e7d558613a8f59efd0bb88be`).
  - Analysis: `p3c7_j3_check.py 49578771 49609040 --commit 843fd31…` -> exit 0, `results/p3c7_job3.json` (SHA-256
    `eb29dcf1…8e6c`).
- **Validity**: every condition of the setup holds, so all three parts are read.
  - All six runs are complete, with no determinism error.
  - The C0 self-test passed. C1 reproduced job 1's KL-SOAP R3-R1 comparison (different, 416 items, the same first
    difference). Every file's saved arguments match the run list.
  - Every cmd line equals the run list (a difference would have given no verdict), so both S command lines carry the
    variable.
  - The printed environment has no TORCH* or TRITON* variable. No run's log has a `torch._dynamo hit config.` line.
  - Y's checks:
    - C3: Y0's `step_0000375.pt` equals job 1's R1 `step_0000375.pt`;
    - C4: Y0's `final.pt` (376) equals Y1's `step_0000376.pt`;
    - Y1 equals job 1's R1 on the gradient norms of 1-375 and on the 18 point evaluations 21-368;
    - Y3 equals Y1 on the gradient norms of 376-381.
- **Z** (C2): Z's `final.pt` equals job 1's R1 `step_0000375.pt` in every judged item (n_different 0). The layout of
  every tensor is the same (shape, stride, storage offset), and no tensor shares storage in either file. The KL-SOAP
  Q tensors are column-major in both (e.g. `optimizer.state.0.Q.0`, 1152 x 1152, stride (1, 1152)).
  - Reading, values equal and layout equal: "the state train.py loads from this checkpoint equals the saved state, in
    values (…) and in layout. Then the KL-SOAP resume difference is not a state-restore mismatch of this checkpoint;
    by elimination it comes from the computation in the resumed process (the code, the state and the data cursor are
    the same)".
- **Y**: P-Y1 and P-Y2 both hold. Reading: "consistent with ii-1: the difference first arises in update 376, in the
  preconditioner statistics of the first block's matrices, and reaches the basis at the refresh of 381 while the
  weights are still equal".
  - At 376 (C5), 5 items differ. All are `eigen_sqrt_inv` tensors of KL-SOAP optimizer-state indices 0-3
    (`blocks.0.qkv`, `proj`, `w1`, `w3`): `0.0` (2 elements), and `1.1`, `2.0`, `2.1`, `3.1` (1 element each). The
    other three `eigen_sqrt_inv` tensors of indices 0-3 and every GG are equal; nothing else differs.
  - Size of the difference at 376:
    - The first differing element of each of the five tensors differs by one fp32 ulp (Claude's computation from the
      recorded values; e.g. `0.0`: 67.006187 in Y3 against 67.006180 in Y1).
    - The second differing element of `0.0` is not recorded. Its difference is at most 7.6e-6; its number of ulps is
      【未確認】.
    - The maximum absolute differences are 7.6e-6 and 1.5e-5 (2^-17, 2^-16). The recorded scale (that difference
      over the maximum absolute value of Y1's tensor) is 5.5e-8 to 1.1e-7.
  - At 381 (C6), 20 items differ, all in indices 0-3: exp_avg (4), GG (6), Q (6: `0.0`, `0.1`, `1.0`, `2.0`, `2.1`,
    `3.0`) and eigen_sqrt_inv (4). Scales: 1e-9 to 5e-8 for GG, 1.7e-7 to 2.3e-7 for exp_avg, 6e-7 to 1.2e-5 for Q.
  - Every model tensor and every exp_avg_sq is equal at 381. So, for this pair, the weights after update 381 are
    observed to be equal.
- **S** (C7): S3 equals S1 by every job-1 criterion. Reading: "equal: at S1's checkpoint, with automatic dynamic shapes
  off, the resume is exact (one repeat). This is consistent with ii-1. S1's checkpoint is not R1's file: S1's history
  differs from R1's".
  - `final.pt`: every judged item is equal (58 model, 358 optimizer, 255 non-tensor items, 2 RNG states). The recorded
    Python and numpy RNG states are equal too.
  - The point evaluations at 388 and 408, `final_val_loss_full_fp32` (4.686211 in both) and the gradient norms of
    376-408 are equal.
- **Combined**: the line of `values.combined.line` in `p3c7_job3.json` (case `s_equal`, `investigated` True), from
  README "Criteria and readings" 4: "Z values equal and S equal: the restore is correct in value; with automatic
  dynamic shapes off, the resume was exact at S1's checkpoint. P6 chooses between KL-SOAP with automatic dynamic shapes
  off (its speed from S1) and comparisons only against runs resumed from the same checkpoint (R4 = R3); Y: consistent
  with ii-1".
- **Recorded**:
  - C8, S1 against job 1's R1: different (416 items).
    - The gradient norms are equal up to update 142 and differ from 143 (0.4206592 against 0.4206729).
    - The point evaluations are equal up to 123 and differ from 143 on. `final_val_loss_full_fp32` is 4.686211
      against 4.685929.
    - Whether the states were equal before 143 is not observed (the same point as the correction in "jobs 0-2").
  - Speed (ledger tokens/s): S1 445,830 against job 1's R1 441,916 (ratio 1.009; one run each, in different jobs and
    on different nodes); Y0 441,001, Y1 441,195.
  - Cold start: import_s is 1.2-1.4 s in every run, so none was cold by the reading rule (import_s >= 10 s).
  - Startup and wall time: Z ran no update (wall 268 s, startup_s null by design). Y0's startup was 93.6 s and the
    other runs' 13.8-15.5 s. That Y0 paid the first compilation of the job is 【推測】: Z compiled nothing.

## P3-C7 job 3 (P3C7-C2): what the results show and do not show
- **Show**, with one repeat, in deterministic mode (bf16, compile, B = 64), with this code and torch 2.14.0. Z and Y
  use job 1's KL-SOAP R1 checkpoint at 375; S uses S1's checkpoint at 375 (another history):
  - train.py restores the saved state exactly, in values and in layout. The KL-SOAP resume difference is not a
    state-restore mismatch of that checkpoint (protocol sec. 13.3).
  - The difference first appears in update 376, the first update of the resumed process, in the `eigen_sqrt_inv` of
    KL-SOAP indices 0-3 (`blocks.0.qkv`, `proj`, `w1`, `w3`): 6 elements in 5 tensors. Five of them differ by one fp32
    ulp; the sixth is not recorded.
  - At the refresh of 381 it reaches Q and exp_avg, while the weights and exp_avg_sq are still equal. This is the
    pattern that mechanism ii-1 predicted (P-Y1, P-Y2).
  - With `TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES=0` the resume at S1's checkpoint is bit-identical. This is consistent
    with ii-1.
  - With it off, S1 ran at 1.009 times R1's tokens/s (one run each).
- **Status, not a result**: by the rule decided at 15:07 (setup, "Purpose"), the cause counts as investigated for P6,
  because Z, Y and S were all read. So P6 and the sec. 9C branches no longer wait for it. This does not establish the
  mechanism.
- **Do not show**:
  - that ii-1 is the mechanism. The results are consistent with it, and S is an intervention at one checkpoint with
    one repeat;
  - other checkpoints, steps, B or horizons, or that automatic dynamic shapes off makes every KL-SOAP resume exact;
  - the production (non-deterministic) setting;
  - which kernel differs, and whether the static and the partly dynamic entries both differ from the dynamic one. The
    cache order is the reviewers' reading of the torch source 【未確認】;
  - that the difference is a rounding difference and not a wrong result. Its size (one ulp in five recorded elements)
    points to rounding, but no eager reference was run 【推測】;
  - whether eager mode resumes exactly ((α) was not run);
  - what the C8 record means (S1 equal to R1 in the gradient norms up to update 142). It is not a test of ii-1
    (setup, reading 3);
  - the effect on the conclusions of sec. 9 experiments, any property of AdamW, SOAP or Muon beyond jobs 0-2, or any
    of H1-H3.
- **For P6** (P6 decides, in its own pre-registration):
  - The KL-SOAP checkpoint policy and the mode of sec. 9 / 10. Option (a): KL-SOAP with automatic dynamic shapes off.
    Its resume was bit-identical once, at S1's checkpoint, at R1's speed (one run each, deterministic mode only).
    Option (b): compile as now, with KL-SOAP compared only against runs resumed from the same checkpoint (R4 = R3).
  - Whether (a) needs its own check at another checkpoint before the main runs.
  - That (a) changes KL-SOAP's computation: S1 differs from R1 from update 143 (C8). So runs under (a) are not
    bit-comparable with KL-SOAP runs made with the default setting 【推測 for the production setting】.
  - The other inputs of P3-C7, as in "P3-C7: what the results show and do not show (jobs 0-2)".

## P6: setup (the execution decision, protocol sec. 6 item 6, and the production plan)
Status: pre-registration. Each item below was decided by the user in the chat (AskUserQuestion; every item as Claude
recommended) after Claude's written recommendation and an independent reviewer (two to six passes each; the last pass
of E1, E2-E3, E4-E7 and E19 found a must-fix that was fixed in the version the user saw, and that version was not
reviewed again). The decision documents are Mac files under `logs/drafts_2026-10-2x/` (not in git) or project documents
(claude.ai); this section is the pre-registration and is committed, with the notebook setup section (notebook
2026-10-23), before any production job (tuning, confirmation or the GPU check; CLAUDE.md sec. 4.1). The inputs were the
pilot results (P1-P5, P3-C7) and the exp02 cost, variance and deterministic-probe jobs (T1); no tuning or confirmation
run exists. E1-E11 are also recorded in notebook 2026-10-23 ("P6 decisions E1-E8", "P6 decisions E9-E11").

### Decision documents
SHA-256 of the current file, which includes the amendments appended after the decision; older versions (`_v*.md`) sit
in the same folders.
| Item | Decided (EDT) | Document (decision section) | SHA-256 | Reviewer |
|---|---|---|---|---|
| F1-F3 | 2026-10-22 20:10-20:55 | project `claude/p6_f2_cost_update_2026-10-22.md` (created 2026-10-22) | — | — |
| E1 | 10-22 22:43 | project `claude/p6_e1_grid_recommendation_2026-10-22.md` sec. 9 | — | `af5d64e2b3618f1ae` |
| E2, E3 | 10-22 23:13 | project `claude/p6_e2_e3_recommendation_2026-10-22.md` sec. 7 | — | `aad934d61d2aa6aea` |
| E4-E7 | 10-22 23:47 | Mac `drafts_2026-10-22/p6_e4_e7_2345/p6_e4_e7_recommendation_2026-10-22.md` (no decision section; the decision is notebook 2026-10-23 "P6 decisions E1-E8", item E4-E7, with the rules of that document's sec. 3 for option (A)) | `1848d6ad…140e` | `a55eb5b61e055f4c2` |
| E8 | 10-23 00:20 | Mac `drafts_2026-10-23/p6_e8_0005/p6_e8_recommendation_2026-10-23.md` sec. 9 | `59bd7606…3871` | `a25a5ddd2878f5d49` |
| E10 | 02:49 | `p6_e10_0230/p6_e10_recommendation_2026-10-23.md` sec. 9 | `18fb41b5…eb2f` | `af9722f46597d5c99` |
| E11 | 08:25 | `p6_e11_0820/p6_e11_recommendation_2026-10-23.md` sec. 9 | `58493832…f61d` | `aa685d6014acbdf23` |
| E9 (i), (iii) | 08:48 | `p6_e9_0850/p6_e9_recommendation_2026-10-23.md` sec. 9 | `495bf7a5…c520` | `a6aa7937e878b39b4` |
| E12 | 12:33 | `p6_e12_1230/p6_e12_recommendation_2026-10-23.md` sec. 9 | `dc9162e7…ceaf` | `afcf9e8063d249803` |
| E13 | 13:01 | `p6_e13_1245/p6_e13_recommendation_2026-10-23.md` sec. 9 | `56784dc1…5a3c` | `ae1625907eca6140e` |
| E14 | 13:38 | `p6_e14_1310/p6_e14_recommendation_2026-10-23.md` sec. 9 | `134e4fe8…778d` | `a3d523733c498f6df` |
| E15 | 14:04 | `p6_e15_1345/p6_e15_recommendation_2026-10-23.md` sec. 9 | `77c29c03…30ff` | `af9510feb1e49dc34` |
| E16 | 14:32 | `p6_e16_1410/p6_e16_recommendation_2026-10-23.md` sec. 9 | `5c0278c3…d477` | `acd5e83834c12a8b8` |
| E17 | 15:02 | `p6_e17_1445/p6_e17_recommendation_2026-10-23.md` sec. 9 | `e28c1f76…3d5d` | `a8b15a6bfc088d73d` |
| E18 | 15:28 | `p6_e18_1515/p6_e18_recommendation_2026-10-23.md` sec. 9 | `989f3b63…927f` | `a36899ebe52126b08` |
| E18b | 16:07 | `p6_e18b_1535/p6_e18b_recommendation_2026-10-23.md` sec. 9 | `6cc9ad69…934a` | `a76260ae309a40fe5` |
| E19 | 16:35 | `p6_e19_1620/p6_e19_recommendation_2026-10-23.md` sec. 9 | `94e976de…f2de` | `a4530e9f494b0e767` |
| E20 | 17:44, 21:03 | `p6_e20_1640/p6_e20_recommendation_2026-10-23.md` sec. 10 and the addition at its end | `ecb06bc6…6db2` | `aa49034308edce29d`; the 21:03 addition from the review `aaaa078e6ce621e7b` of this section |
| E21 | 18:10 | `p6_e21_1755/p6_e21_recommendation_2026-10-23.md` sec. 9 | `731644af…f0dc` | `a765f843cd1e49efe` |
| E9-(ii) | 18:35 | `p6_e9ii_1825/p6_e9ii_recommendation_2026-10-23.md` sec. 9 | `ffbd73f2…e654` | `ad1c3a8758ee26633` |

Where this section and a decision section differ, the decision section governs and the difference is recorded as an
error of this section.

### What had been seen before these decisions
- The pilot results: P3 centres and curves (256 bf16), P4 (1x targets, V1 failing for 5 of 8 reference runs, U = 1024,
  the knee check: Muon passes, AdamW, SOAP and KL-SOAP undetermined), P4-d (exploratory 16 -> 256 e of 0.29-0.70 from
  P3 curves), P5 (8x targets, U8 = 1024, the recorded-only 256 -> 1024 e: AdamW [0.50, 0.52], SOAP [0.86, 0.90], Muon
  [0.81, 0.83], KL-SOAP [0.71, 0.75]; the 8x reaches at 256, 1024, 4096), P3-C7 (the KL-SOAP resume difference), the
  P3 warmup gradient norms (`grad_norms.npy`, E16), the pilot ledgers (actual against estimated SU, start times, E19,
  E20), and the exp02 jobs (times, V3, V4, the D-against-N differences of Δ, the between-probe SD / D-infinity
  `sd_between_probes_over_dinf` of the cost job; D_act, R(B) and B90 were not computed by the `--costs-only` and
  `--det` analyses (their reading rules, exp02 README) and not read).
- Choices made after seeing related values are disclosed where they are made (Departures 4, 5).
- The exp02 ĉ scan results (jobs 49697033-49697038, 12.11 SU by sacct; README exp02 "ĉ scan: results", main
  `78beac6`, as reported by the T1 chat) arrived at 2026-10-23 21:17 EDT, after every P6 decision, and changed none.
  They are inputs to the sec. 9 pre-registration (C from 1/64 to 2 at spacing √2, 15 points; |E_sel| = |E_eval| =
  8,192; 64 + 64 probes per B); the sec. 9 cost at these settings is not yet estimated and is settled inside its frame
  (E19 sec. 5).

### 1. Grid, targets, evaluation (E1-E7)
- **Grid (E1).** 1x: B = 16, 64, 256, 512, 1024. 8x: the same five points; B = 2048 is run for all four methods as an
  auxiliary end point (tuned like the others; not in the main fit, the knee judgement or the method comparison; a
  sensitivity fit with 2048 for the methods whose selected run passes the revision-1 time margin, last allowed update
  1,564). 8x B = 16 and 64 stay in the grid even if they do not reach the target by S (right-censored); a sensitivity
  fit with 8x B >= 64 only; no point is removed afterwards to build the main fit.
- **Upper-end re-check after tuning (E1 sec. 5 item 3, E18-1).** On the selected runs (clipped, LR tuned per B), before
  the confirmation runs: 1x by the P4 step-4 loss margin m_m at 512 and 1024, 8x by the revision-1 time margin at 512
  and 1024 (2048 recorded only), monotone rule. If B = 1024 fails for a method, that horizon's upper end is 512 for all
  methods (common, monotone) and 1024 is recorded above the upper end; its confirmation runs are not submitted.
- **Targets (E2).** The pilot targets unchanged, fixed now (nats/token, whole dev, all bf16), read at full precision
  from
  the committed JSON (`experiments/exp01_pilot/results/p4_verdict.json` stage1.steps_2_3.targets["all bf16"];
  `experiments/exp01_pilot/results/p5_stage1.json` values.step3.targets_used): 1x p = 0.15 / 0.25 (primary) / 0.5:
  5.704090433805794 / **5.118305660772239** / 4.24207841610951; 8x: 3.7756193807011655 / **3.6326768524086774** (the
  rule
  value lowered by the depth condition) / 3.5691891601396857. Not rebuilt from tuning or confirmation runs. Reach = the
  first point evaluation at or below the target, with its bracket; reaches in the decay counted and flagged; right
  censoring only at S (a non-reaching run is never given its last step); S - K and S(B) - W only in sensitivity fits
  ("decay-dependent", "warmup-dependent"). The fraction of the horizon tokens at the first reach of each target is
  recorded. If E4 were not all bf16, E2 would be reopened (it is all bf16).
- **1x knee gap (E3).** No extra 1x experiment before the main runs. At 1x B = 16 and 256 the P3 runs are not tuning
  candidates. Stated: "1x knee: AdamW, SOAP and KL-SOAP not confirmed before the tuning".
- **Evaluation (E4-E7).** Point evaluations in all bf16 (whole dev, 11,791 sequences), compiled (E6). 200 divisions,
  800 at 1x B = 16 and 64 (E5; an added B = 8 gets the interval of B = 16); the division counts are fixed. Every run
  whose reach enters a cell has that cell's division count. The estimates, `--cap-gpu-hours` and `--time` are computed
  with the division count (required). No smoothing; the loss drop across each reach bracket is recorded. Interpolated
  reaches may be reported as point estimates (protocol sec. 12.2) but are never called observed reaches. Protocol
  sec. 12.2 "constant token intervals" is read as constant within a run (reading 1); every result is also reported on
  the common 200 points (the nested division counts share them) as a sensitivity result. No P4-c (E7).

### 2. Checkpoints, compile and deterministic mode (E8-E10, E9-(ii))
- **Compile and resume (E8).** All tuning and confirmation runs use the default compile, as P3-P5
  (`TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES` not set). A resumed process is compared only with processes resumed from the
  same checkpoint, never with the continuation of the run that wrote it (all four methods). The compile settings inside
  sec. 9 / 10 processes belong to their specs. A state-restore mismatch at any checkpoint is an immediate stop
  (sec. 13.3). Option (a) is not checked at another checkpoint (E8-2). A run that stops before S (`failed`,
  `stopped_cap`) is rerun from scratch with a new run_id after the user's approval, with the same seed, linked to the
  failed run (E8-3, E17-2). Amended: a tuning run whose only failure is the final evaluation is recorded "valid (no
  final evaluation)" and not rerun (E12); a confirmation run whose only failure is the final evaluation (complete with
  `final_eval_error`, or `failed` by SIGTERM during the final evaluation after training reached S, with `final.pt`) is
  re-evaluated from `final.pt` with `eval_checkpoint.py --sizes all --precisions fp32 --compile on`, not retrained; the
  test evaluation then is the user's decision; without `final.pt`, E8-3 (E17-4).
- **Deterministic mode (E9).** Training runs (tuning, confirmation) in the default mode, no `--deterministic` (E9-(i));
  separate deterministic parent runs for sec. 9 (about 21-24 SU 【推測】) are considered in the sec. 9 pre-registration
  if needed. The sec. 9A probes (E9-(ii); sec. 9B and 10 are decided in T2, sec. 9C in T3, E9-(iii)): scored in the
  default mode (the run's TF32 and kernel settings); every scored checkpoint also gets a separate deterministic check
  process, run before the scoring process: probe 0 of each B twice (bitwise V3), L_E(w) on the first 256 sequences of
  E_sel in bf16 and fp32 twice (V4), and the D-against-N relative difference of Δ (whole, `qkv`, `w1`) recorded only;
  about 0.02-0.25 SU per checkpoint 【推測】, charged to the "Checkpoint と state 介入" (checkpoint and state
  intervention) row. The checks do not catch an error on the N-only path (D reads train.bin by memmap, N in memory).
  - A checkpoint whose default-mode V3 exceeds the rule-7 tolerance 0.242 is not read and not replaced (by a default-
    or deterministic-mode recomputation). The tolerance is not changed after any V3 is seen (a change needs a
    value-independent reason).
  - A failed deterministic check (V3 or V4 not bitwise, or V2 failing): the checkpoint is not read and its scores are
    not looked at; new sec. 9 submissions stop, queued sec. 9 jobs are cancelled, running jobs end (their N processes
    run after D, as in the deterministic-probe check); checkpoints read before are kept out of the analysis output
    until the cause is known. Cause: a new D process on the same checkpoint; bitwise with V2 passing = "a mismatch not
    reproduced in a new process" (node recorded), otherwise an implementation error (fixed code, N and D rerun, the
    first results reported). Re-reading needs the decision and its value-independent reason recorded first.
  - Every checkpoint with a V3 excess, a non-finite value or a V5 flag is diagnosed in a deterministic process (not a
    score; node recorded). A mode change after any scored checkpoint means rerunning every checkpoint in the new mode
    and reporting both.
  - Recorded per probe process: the mode (`default` / `deterministic`), TF32, `deterministic`, GPU, driver and torch
    versions, node, every default-mode V3 (per checkpoint, B, method), the probe index and batch ids; only the D Δ
    files of the checks are kept.
  - Limits: (a) the scored Δ do not repeat bit for bit (the default-mode spread, up to 2.6e-2 relative for Muon, enters
    the probe values; if independent between probes, it is inside the between-probe variance used by rule 3); (b) D's Δ
    differ systematically from N's (median 0.2-6.5 % relative; Muon 4-6.5 %) and which is closer to the run's own step
    is not shown (a train.py one-update comparison is not done); (c) the conversion from Δ differences to A is not
    measured; (d) offsets shared within a process or node are not measured; (e) the mode difference varies by method.
  - The two sides of a difference (an intervention and its native) use one mode; a predictor-against-outcome
    comparison in another mode (sec. 9A predictors against sec. 9C branches) carries the mode difference as a stated
    limit. The deterministic GPU T2 at P3-C7 R1 continues as an implementation check.
- **Checkpoints (E10, amended by E12).** The 120 main-grid confirmation runs keep the 25 / 50 / 90 % checkpoints
  (200-division token points k = 50, 100, 180; a new train.py save option, its argument in `RESUME_MAY_DIFFER`) and
  `final.pt`; the 8x B = 2048 confirmation runs keep `final.pt` only. E10-2's condition (the save option on Bridges-2
  before the first tuning submission) is met when gate (7) is passed (E20-1 puts E10-4 in that commit); then the (D1)
  runs (B = 256; 1x
  centre x each memory, 8x a_m x each memory; 14 runs) keep 25 / 50 / 90 %; the 1x (D1) runs keep no `final.pt`. 8x
  tuning runs keep `final.pt`; other 1x tuning runs keep none. About 338 GiB in all 【推測】. Nothing is deleted now;
  before the first confirmation submission the user decides from `du` and the estimates, with the unit of the free 390
  checked; label-free-ocr (31G) is counted as in use (E10-5). The pin of the T1 code is revised in the sec. 9
  pre-registration (E10-4).

### 3. Tuning (E11-E16)
- **Memory candidates (E11).** L = (beta1, beta2) = (0.95, 0.99), memory about 100 updates, for SOAP and KL-SOAP
  (`shampoo_beta = -1`; the SOAP side of KL-SOAP the same); AdamW also (0.9, 0.99); Muon upstream only (a limitation;
  no `--beta1` / `--beta2` for Muon). Recorded with each run.
- **Centres (E12-1).** The P3 measured centres at 16, 256, 4096; 64 and 1024 the geometric mean of the neighbours; 512
  and 2048 = lr_256^(3/4) lr_4096^(1/4) and lr_256^(1/4) lr_4096^(3/4) (README lines 658-659, 1003-1005, 1693-1694).
  Shown rounded (B = 16, 64, 256, 512, 1024, 2048): AdamW 1e-3, 1e-3, 1e-3, 7.40e-4, 5.48e-4, 4.05e-4; SOAP 1e-3,
  1.73e-3, 3e-3, 3e-3, 3e-3, 3e-3; Muon 0.006, 0.0110, 0.02, 0.0263, 0.0346, 0.0456; KL-SOAP 1e-3, 1.73e-3, 3e-3,
  2.28e-3, 1.73e-3, 1.32e-3. The spec fixes each centre as the pilot's 6-digit string (e.g. 0.000547723) and passes
  candidates "centre x 2^k" as `repr` strings (E15-2).
- **1x (E12-2).** {1/4, 1/2, 1, 2} x centre x each memory, all full length (140 runs, seed 101, role `tune`, production
  settings). Edge extension once per memory (one point outward if that memory's best is at an edge; at most 35 runs).
  If every candidate of a memory diverges, one automatic point at 1/8 x centre (inside the extension budget, E16-3); if
  that diverges too, that memory has no a_m in that cell and is not run at 8x there (nor at 8x B = 2048 when it is the
  1x B = 1024 cell). F2's "screening at most 160 runs" is replaced by this design, and E11-3's "1x screening" is read as
  this full-length tuning.
- **8x (E12-3, E12-5, amended by E13-3 and E16-3).** After the 1x tuning, two stages: stage 1, per memory a_m and
  a_m / 2 (84 runs; a_m = that memory's 1x best; B = 2048 uses the 1x B = 1024 a_m x centre(2048) / centre(1024));
  stage 2, one point outside m* (24 runs; m* = the 8x memory chosen from stage 1 by E13-4), after stage 1 of that
  method's five main-grid cells (held cells excepted); in a cell where no candidate reaches, stage 2 runs in the
  direction given by E13-3; if both stage-1 points of m* diverge, stage 2 is a_m* / 4 automatically, and if that
  diverges, "bounded by instability" to the user. If stage 2 is still at an edge: recorded "edge", any addition is the
  user's decision. Muon the same number of LR points. Switching a cell to the centre-based design (8C) when its 1x
  tuning is late is not pre-registered; if done, the user decides it and it is recorded as a departure (E12 sec. 5
  item 3, decided 21:03).
- **No short screen (E12-4).** A departure from the protocol's 8x starting design and from the sec. 13.1 allocation
  (tuning about 708-804 SU against 210 GPUh = 420 SU; tuning and confirmation together inside the two rows' 840 GPUh);
  revision 4 recorded only; the 1x-8x first-half comparison as a diagnostic.
- **Selection (E13).** Score = the observed reach update of the primary target (reaches in the decay counted, flagged);
  no score for non-reaching or diverged candidates ("bounded by instability" for a diverged extension point). Ties: the
  interpolated reach, then the smaller LR, then upstream. A cell where no candidate reaches: the candidate with the
  lowest point-evaluation loss up to S (diverged excluded), inside the selection only (the analysis target unchanged);
  an exact tie of that loss goes to the earlier observed update of that level, then the E13-2 order. Memory once per
  method and horizon over the five main-grid B: the number of reaching cells, then the geometric mean of the reach
  ratios
  L / upstream, then upstream; 8x m* from stage 1 only; not revisited if B = 1024 drops. A held cell is one with a run
  of
  either memory that is incomplete and waiting for an E8-3 rerun, or that went to the user under E13-1 (complete with a
  missing or non-finite point evaluation); held cells are excluded from the memory comparison, which is made when every
  non-held cell has ended; after the rerun the held cell selects its LR with the same memory (8x: stage 2 with the same
  m*). A 1x memory without a_m is "not reaching" at 8x in that cell; if that memory becomes m*, the cell is held and
  goes to the user ((a) the other memory's a_m and a_m / 2, (b) bounded by instability). The same rule for a_m,
  extension, stage 2 and the final choice; no reselection on the confirmation seeds. Recorded only (E13-6): the
  revision-4 table, the memory difference across horizons, the 8x B = 256 depth condition (u_c = 3,375.7), selections at
  the sensitivity targets, on the common 200 points and at S - K.
- **No 8x duplicate run (E14-1).** The 8x knee check uses delta_e from max_m sigma_m = 0.4689655 for every method and
  segment (E14-5, U0b, decision H(d)); the same check with the per-method sigma_m recorded. Limit: the 8x check leans to
  undetermined for every method.
- **No reuse of pilot runs (E15-1).** Pairs of new runs with the same specification as a pilot run are recorded only:
  not used for selection, sigma_m, delta_e or targets, and the 1x KL-SOAP and 8x B = 256 pairs are not called noise
  pairs. Reuse may be reopened only before the 1x tuning submission.
- **W and tau unchanged (E16-1, E16-2).** W = 20, tau = 19.785115694999902 for every method, B, horizon, memory and
  auxiliary B. No probe before (E16-3 (P0)); warmup peaks, the peak just after, clipping and loss rises are recorded; a
  tuning divergence is a recorded result, not a reason to revisit W or tau. If every L candidate (with its 1/8
  extension) diverges, E13-4 selects upstream and the user decides whether to reopen E11. If every memory of a cell
  lacks a_m, the user chooses (ii) unstable B (handled by E18-3) or (iii) a per-cell W review; either is recorded as a
  departure. A non-finite value in a confirmation run is the sec. 13.3 immediate stop (the remaining seeds of that cell
  stop; seeds not changed); the LR is not reselected. Clipping bias inside the warmup reported only (E16-4); 8x B = 2048
  gets F3a recorded but no slice. Limits: W = 20 is shorter than L's memory (about 100) and KL-SOAP's beta2 = 0.98
  (about 50); tau came from upstream-centre P3 runs.

### 4. Confirmation runs and the analysis (E17, E18, E18b)
- **Seeds (E17).** 3 confirmation seeds 211, 307, 419, the same for every method, B, horizon and auxiliary B; seed 101
  for development. A fourth seed is considered only before the first confirmation submission, under the E19-3
  admission rule, not for a reason from the knee re-check, and not changed after the confirmation submission; other
  added seeds only as a new revision for a reason independent of results (after seeing confirmation runs: a sensitivity
  result). F3a slices: the same 3 seeds, no test, a separate group and flag, from the reserve. The test split is
  evaluated at the end of each confirmation run (`--eval-test-at-end`), used for no decision, its fields not opened
  until the E18b fits and the reported numbers are fixed; the analysis reads only `kind == "point"` rows of
  `eval_curve.jsonl` (procedural blinding; limit: the test values are in the files).
- **Post-tuning checks (E18).** Order: selection, then the upper-end re-check, then the knee re-check (segments 16 ->
  256 and 256 -> U; delta_e per method from sigma_m at 1x, max_m sigma_m at 8x; counted as in P4 over (-inf, inf) for
  censored, diverged and missing runs and for a reach at the first point evaluation, one-sided bounds recorded). Held
  cells: a provisional re-check; remedies only after
  the final re-check; while held, only confirmation runs of cells whose B cannot change the range are submitted. passes
  and undetermined do not stop. All linear-scaling: "out of range (above)". All saturation: B = 8 for all four methods
  (centre by log extrapolation, not in the main fit) only if the ledger admission rule (E19-3) admits it, in the order
  1x B = 8, 8x B = 8, a fourth seed; not at a horizon whose lower end became 64; otherwise "out of range (below)".
  Sec. 6
  item 6 is read as "keep every point and cost and continue"; the re-check results do not stop the runs. Recorded: the
  re-check on the common 200 points, the sensitivity targets, reaches in the decay, the pilot values side by side.
- **Unstable B (E18-3 (c)).** Used only when a cell is "bounded by instability" and the user chooses E16-3 (ii): 512
  or 1024 lower U by the upper-end rule; 16 raises the lower end to 64 for all methods; 64 or 256 drop for that method
  only; the same across horizons and at 8x; if U = 512 at 8x, no 2048 confirmation runs.
- **Recorded only after the confirmation runs (E18-4).** (U0a); (R1) the knee judgement with sigma_seed = the largest,
  over cells in the range where all 3 seeds reached the primary target, of (max - min) / min of the 3 observed reaches
  (1x per method, 8x the maximum over methods; cells with a missing or non-reaching seed excluded); (R2) per-seed e on
  the E18-1 segments, censored, diverged or missing seeds (-inf, inf) for that seed, the union over the 3 seeds, partial
  seeds listed per seed only.
- **Main fit (E18b).** Per method x horizon: log S_{b,s} = log Sinf + log(1 + Bcrit / b) + eps, eps ~ N(0, sigma^2),
  sigma >= 0.01; interval-censored maximum likelihood (bracket (lo, hi], lo = 0 for a reach at the first point, right
  censoring at S_end). A diverged cell is dropped whole (a sensitivity fit keeps its completed seeds; if its cause is an
  implementation error, a new revision); missing or partial seeds are not in the main fit; fewer than 3 B points:
  "unidentified (too few points)". Seeds are not in the model; E17-2's block factor is read as paired resampling and
  per-seed ratios. 95 % interval: profile likelihood of log Bcrit with the Bartlett-type threshold 3.84 x mean(LR*)
  (999 parametric-bootstrap sets; search [B_min / 100, B_max x 100]); the 27 (10 distinct) paired seed-bootstrap fits
  with sigma fixed and the per-seed fits recorded. Judgement order: too few points -> misfit (likelihood ratio against
  the saturated model, Bartlett-calibrated, p < 0.05; 999 sets for main fits, 199 for sensitivity fits) -> unidentified
  (above / below) -> Bcrit; flags "knee out of range" (point estimate outside [B_min, B_max]) and "interval reaching
  outside the range"; diagnostics (a)-(d), (c) = seed-specific Sinf with seed-specific against common Bcrit
  (df = seeds - 1, significant at p < 0.05).
- **Comparisons (E18b-4).** 16 (6 method pairs per horizon, each method 1x -> 8x) of log(Bcrit_A / Bcrit_B); p from the
  ratio-1 likelihood ratio simulated from the Bcrit-equal fit (Bartlett-calibrated); undetermined comparisons kept with
  p = 1; Holm with m = 16 at alpha 0.05; a direction is claimed only if it passes Holm, every common-seed per-seed ratio
  has the same sign (fewer than 2 common seeds: no claim; |log ratio| < 1e-9 counts as not agreeing) and diagnostic (c)
  is not significant in either fit (these filters after Holm). A comparison with a fit that is misfit or unidentified
  (too few
  points) is undetermined (p = 1); with a fit unidentified (above / below) the direction may still be claimed, the
  magnitude written as unidentified. Sensitivity fits 1-9 (S - W, S - K, the common 200 points, 8x B >= 64, the
  auxiliary points, the sensitivity targets, sigma by B group, diverged cells' completed seeds, least squares on
  interpolated points); a claimed direction is "warmup-dependent" / "decay-dependent" if in the S - W / S - K fit the
  ratio's sign reverses, its calibrated 95 % interval (no Holm) contains 0, or either fit is misfit or unidentified.
- **Simulation checks before the first confirmation submission (E18b-6, E20-3).** On the Mac, random seed fixed (e.g.
  20261023), conditions, counts and results recorded before the first confirmation run is submitted: (A) coverage and
  unidentified rate of the uncalibrated interval (48 conditions x 200, record only); (A') the production interval (8
  conditions x 100; pooled coverage >= 0.90 and >= 0.85 in each condition with at least 50 identified fits); (B) the
  misfit test level (12 conditions x 100; pooled 0.035-0.065, each <= 0.10); (C) the family-wise error of the
  comparisons under the complete null (100 runs; <= 0.10). Remedies fixed now: (A') fails -> the 95 % point of LR* as
  the threshold; (B) fails -> the full parametric-bootstrap p (N = 999); (C) fails -> alpha 0.025 and (C) rerun; if that
  fails, the user decides before any confirmation result. About 120 CPU-hours 【推測】. The method is not changed after
  any confirmation result (a change is a new protocol revision; earlier results kept as exploratory).

### 5. Ledger and budget (E19)
- **Rows (SU).** Before 2026-10-11 43 (2,500 - 2,457); pilot (exp01) 119.87; other 0.71 (exp00 data) plus the
  reconciliation difference (tolerance +-2 SU; beyond it, the excess is taken from the main row); main comparison and
  tuning 1,441.78 (= 2,324 - 20.08 queued caps - (600 - 12.78 - 20.08) - 295); "Checkpoint と state 介入" 360 (12.78
  used by T1, 20.08 queued for the ĉ scan); Hyperball and matched Signum 240; reserve 295; Ocean and the Mac CPU in
  separate columns.
- **Plan (E19, amended by E20).** 419 runs (415 tuning, extension and confirmation runs, and 4 GPU-check runs): about
  1,098-1,100 SU warm, 1,239-1,241 cold 【推測】 (F2/E12 formula: P2 speeds at the pilot micro-batch min(B, 32), 3.976 s
  per point evaluation, 30 s final evaluation, 60 s for confirmation runs with test, 0.82 s per save, start 33 s warm /
  643.9 s cold); cold remainder about 201-203 SU.
- **Caps and the check before each job (E19-2 (K1)).** `estimated_gpu_hours` = the cold estimate; `hard_gpu_hour_cap`
  = 1.3 x that (protocol line 278 "stop beyond the estimate" read as "beyond 1.3 x the estimate"); Slurm `--time` >= the
  sum over the job of (cap + final evaluation and save) + KillWait 400 s + a margin. Before each submission: spent
  (2,500 - `projects` remaining, reconciled with sacct per row) + the `--time` x GPUs x 2 of every running or queued job
  + the cold estimates of the adopted, not yet submitted main-row runs + max(0, the sec. 9-11 frame remainder) + max(0,
  the reserve remainder) <= 2,500. Runs funded by the reserve are not adopted main-row runs. Per group (horizon x
  first or
  later run in its job), once 3 runs have ended, a largest actual / cold above 1.0 multiplies the group's remaining
  estimates and caps.
- **Admission of optional additions (E19-3 (B-a)).** B = 8, a fourth seed, user-approved additions and the second scale
  are added only if 1,441.78 - main-row spent (sacct; a run stopped at its cap included; reserve, sec. 9-11, pilot and
  F3a
  slices excluded) - main-row running caps - caps (1.3 x cold) of the adopted unsubmitted main-row runs >= the caps of
  the addition. Expected 【推測】: 1x B = 8 and the fourth seed are not admitted, so decision G's lower auxiliary point
  is not expected to run at either horizon.
- **Reserve (E19-1).** Order: E17-4 re-evaluations, E8-3 reruns of confirmation runs, of tuning runs, reruns after an
  implementation error, then F3a slices (only while the reserve remainder after the slice, at caps, stays >= 100 SU;
  cells in ascending cost order, which leans to 1x and large B; otherwise the user decides; not running a frequent
  cell's slice reopens decision F). The used part of a run stopped at its cap is charged to the main row, its rerun to
  the reserve. A fourth seed comes from the main row, not the reserve (a reading of the sec. 13.1 reserve row, which
  names "additional seeds"; the reserve keeps the confirmation reruns first).
- **Conditions (E19 sec. 5).** If a check before a submission fails, submissions stop and the user decides in the
  sec. 13.3 order (never by cutting seeds or one side's tuning); reserve use above 150 SU is reported to the user; Ocean
  free below 338.2 + 20 GiB means the numbers are redone before E21's gates; a production micro-batch other than the
  pilot's means the speeds are re-measured; sec. 9 or 10 estimates above their frames are settled in their own
  pre-registrations, not from the main row.

### 6. Schedule and job layout (E20)
- One commit of `~/soap-cbs` from the first tuning submission to the last confirmation run (tuning driver, selection
  scripts, ledger check, E10-4, production micro-batch, confirmation jobs, job script); sec. 9-11 run from a separate
  clone; a third, job-free clone is used to run the selection scripts on Bridges-2 if the Mac cannot be reached; the
  shared environment (`envs`, compile cache) is not changed during the main flow.
- Per phase about 12 jobs, runs packed longest first; confirmation runs packed in seed layers (in each job the seed-211
  runs first, then 307, then 419, longest first within a seed; decided 21:03); when two phases share jobs, the runs
  needed first come first (stage-2 runs before 1x confirmation runs). The job script checks the remaining time before
  each run (cap + final evaluation and save + 400 s), does not stop on one run's failure, wraps each run in `timeout`,
  records each run's start and end, and ends after two consecutive GPU-fault failures. A job that stops: runs not
  started go to a new job without approval; a run that had started is an E8-3 rerun (reserve, after approval).
- A GPU check job before the tuning: 1x B = 256 x 4 methods, short horizon (e.g. `--horizon-ot 0.1`), role `check`, a
  seed used neither for tuning nor confirmation (e.g. 7), loss not looked at; about 3-5 SU; pass criteria (saved files,
  ledger fields, the production micro-batch, the job-script rules, targets and tau read at full precision, the W&B
  record) and the path on failure (fix, review again, rerun the check) fixed in the spec.
- Confirmation runs only after the E18b simulation record; 1x confirmation runs may go with the 8x stage 2; E10-5
  before the first confirmation submission; held cells and E8-3 reruns as later phases. sec. 9-11 jobs are not
  submitted while a main job waits on a per-user limit; on days when they share the GPUs, the main phases are planned
  with 8 concurrent jobs.
- Expected 【推測】: tuning submitted about 10/26, confirmation done about 10/30; sec. 9 pre-registration by 10/27,
  T2/T3 specs reviewed by 10/27 and code by 10/30, sec. 9-11 GPU by 11/03; results frozen 11/05 (at the latest 11/08).
  Reopened if the tuning is submitted after 10/27, T2/T3 code is not in its clone by 10/30, fewer than 8 jobs run
  concurrently, two or more extra 8x phases occur, or the E18b checks are not recorded by the end of the 8x stage 2.

### 7. The execution decision (E21)
- **Budget**: met under the E19-2 counting (main comparison and tuning expanded per run; sec. 9-11 as frames only;
  reruns as the reserve frame); sec. 6 item 6's "expand every cost into the ledger" is read in this sense. At caps the
  plan (about 1,610-1,613 SU) would not fit the 1,441.78.
- **Targets**: met (E2 values); limits (E2 sec. 2 item 7): V1 failed for 5 of 8 1x reference runs (accepted), the
  shallow 1x primary target, 1x targets from unclipped and 8x targets from clipped runs, cross-horizon claims limited to
  differences at each horizon's target (README lines 901-905), 8x B = 16 and 64 untested (may be censored).
- **Range**: upper ends 1x U = 1024 and 8x U8 = 1024 (a lower bound), one run per cell with interpolated or untuned LRs,
  1x unclipped. Bracketing of the knee (README lines 1010-1011): before the tuning confirmed only for Muon at 1x, and
  that pass rests on sigma_m = 0 (README lines 1460-1461); AdamW, SOAP and KL-SOAP undetermined at 1x; 8x unconfirmed
  (the P5 e values are not used); the 8x delta_e scale was chosen after the P5 e values (E14-5).
- **Decision: proceed** with the range unconfirmed, a **departure from sec. 6 item 6, which requires both conditions to
  be met before proceeding**. Reasons: (1) the pre-registration places the decisive check after the tuning (README
  lines 1033-1034, 1098); (2) none of the conditions pre-registered for a P6 judgement occurred (U = 256, all
  saturation, all linear-scaling, U8 not obtained; README 1010-1012, 1030-1031, 1095-1096); (3) an extra pilot would
  not settle it (E3 candidate 2 gives no tuned-LR value and cannot decide AdamW or KL-SOAP); (4) protocol sec. 13.3, no
  unlimited pilot. Proceeding while undetermined is a decision taken after the P4 results (E18-2, E21).
- **Gates before the first production job (E21-2)**, each failing gate reopening its item: (1) no job queued or running
  from `~/soap-cbs`; (2) `projects` remaining = 2,324 - every job's sacct use since 2026-10-23 15:11 EDT, +-2 SU; (3)
  Ocean free >= 358.2 GiB with the unit of the 390 checked (if 10^9-byte GB, 363.2 GiB: tight; if not met, the E10-5
  clean-up decision comes before the first job); (4) partition MaxTime above the jobs' `--time` (about 24 h) and a
  per-user concurrency limit >= 8 (8-12: the C = 8 schedule); (5) the production micro-batch decided; (6) this section
  and the notebook committed after an independent review, with main's HEAD checked with the user; (7) the main clone's
  commit reviewed and DRY_RUN passed, `~/soap-cbs` clean at that commit, the GPU-check criteria in the spec. Before the
  1x tuning submission: the GPU check passed, and if the micro-batch differs from min(B, 32), E19 and E20 recomputed
  with the speed ratio measured at 1x B = 256 (training tokens/s against P2; applied to other B: 【推測】). From the
  first submission, the E19-2 check before every job.
- **sec. 13.3 record (pilot end)**: item 1, the second scale (240 SU) is deferred (not in the plan; decided after the
  confirmation runs by E19-3, unlikely to be admitted 【推測】; the 2026-10-22 estimate for the mentor said it fitted,
  changed by the E12 design; to be told in the next mentor report); Hyperball's paired-slice scope in its own
  pre-registration within its 240 SU; items 2-4 not chosen for knee-identifiability reasons (for budget reasons, the
  sec. 13.3 order with the user); item 5 entered by a rule fixed now: from the E18b **main fit only** (no sensitivity
  fit, no fourth-seed fit, no E18-2 re-check label), a method x horizon flagged "unidentified" (too few points, above,
  below), "misfit" or "knee out of range" gets no claim of its Bcrit value, interval or position; "interval reaching
  outside the range" alone may be claimed with its flag; E18b-4 directions are unchanged; if all eight method x horizon
  fits are so flagged, the training-knee results are reported within sec. 13.3 item 5 (a local stateful batch response
  paper) and sec. 15; claims other than the knee are outside this rule. Which cells enter a main fit follows their own
  rules (E13, E16-3, E18-3), which keep some user decisions during the confirmation runs. This makes E18-2's reading
  ("report within sec. 13.3 item 5 and sec. 15") concrete per method x horizon. E1 sec. 5 item 5 ("if 8x cannot bracket
  the knee, sec. 6.6 and sec. 13.3 item 4 decide") is amended: this rule decides, and item 4 is not chosen for
  identifiability reasons.

### Departures recorded with this pre-registration
1. Sec. 6 item 6: proceeding with the range (knee bracketing) unconfirmed (E21).
2. Sec. 13.2, handoff 2026-10-11 sec. 3.2, CLAUDE.md sec. 4.4 item 3: planned runs counted at their cold estimates
   (E19-2). Readings recorded with it: the caps as 1.3 x the estimate; a fourth seed taken from the main row although
   the sec. 13.1 reserve row names "additional seeds" (E19-1); sec. 13.3 item 1 split, its first half chosen (E19-4).
3. Sec. 13.1: tuning above its 210 GPUh row; no short screen; the 8x starting design changed (E12).
4. 8x B = 2048 added as an auxiliary point after P5 (E1); what had been seen: the P5 reaches.
5. The 8x delta_e scale (max_m sigma_m) chosen after the P5 e values were seen (E14-5).
6. Amendments of earlier decisions: E1 sec. 5 item 5 (E21-3); E8-3 for tuning and confirmation runs (E12, E17-4);
   E10-2 / E10-3 ((D1) scope and `final.pt`, E12-6); E12-3 stage 2 (E13-3, then E16-3); E13-3's held stage 2 and
   E13-4's rule for a 1x memory without a_m (E16-3);
   E16-4's F3a slices (E19-1); E17 sec. 5 item 1, the fourth-seed counting (E19-3); E18-2's terms (E19); E19's plan
   (+4 GPU-check runs, E20); E20 additions of 21:03 (no (8C) switch pre-registered; seed layers).
7. D9-2 extended to AdamW (E11-2).
8. Protocol sec. 6 end, decision G: the auxiliary lower end point is expected not to run at either horizon (E14,
   E19-3); E16-3 (ii) or (iii), if chosen, recorded as departures.

### Not decided in P6 (open)
- The production micro-batch (tuning spec; gate (5)), the Muon package commit (pilot `f98f1ca`), the analysis spec of
  E18b, the sec. 9 pre-registration, the T2 and T3 specs (sec. 9B, 10, 9C modes included).

### What this setup cannot show
- Whether each method's knee lies inside 16-1024 (except Muon at 1x), whether 8x B = 16 and 64 reach the target,
  whether the production costs stay inside the estimates, the sec. 9-11 costs, and anything about H1-H3.
