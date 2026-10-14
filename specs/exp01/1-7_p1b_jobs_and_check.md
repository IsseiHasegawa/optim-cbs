# spec 1-7: P1b stages 1 and 2 — job scripts and analysis

- Status: 【決定】 2026-10-13 (written by Claude in the chat; approved by the user the same day, including the job
  split, the per-run caps 0.25 / 0.1, the P1b cap 16.3 SU and the analysis on Bridges-2 in a V100 job). Implements the
  P1b pre-registration in
  `experiments/exp01_pilot/README.md` ("P1b: setup"); it changes no setting, definition or threshold of it. If the
  implementation shows that one must change, Claude Code stops and asks (CLAUDE.md sec. 9).
- Branch: `feat/1-7-p1b-stages-1-2` (from main `a93fead`). Implementer: Claude Code. Reviewer: Claude (chat).
  No job is submitted by this spec.

## 1. Facts this spec relies on
| # | Fact | Where |
|---|---|---|
| F1 | J2 sbatch pattern (clean-tree and kl_opt.py checks, DRY_RUN, per-run exit codes, job exit 1 if any run failed) | `experiments/exp01_pilot/p1_j2_gpu_paths.sbatch`, spec 1-2 |
| F2 | `train.py`: `--run-tag`, `--cap-gpu-hours`, `--micro-batch`, `--log-every`, `--save-every`, `--no-compile`, `--deterministic`, `--precision`; `TORCH_COMPILE_DISABLE` recorded in env | `train.py` 826-827, 938, 944, 956, 997-1001, 1074-1081 |
| F3 | Checkpoints `$PROJECT/checkpoints/<run_id>/step_XXXXXXX.pt` (`--save-every`) and `final.pt`; ledger `$PROJECT/ledger/runs/<run_id>.json` | `train.py` 1124, 1266, 1348-1349 |
| F4 | Stage-0 functions for O1/O2 and `per_tensor_diff` | `p1b_stage0_state.py`, `check_correctness.py` |
| F5 | `p1_check.read_wandb` (and the W&B rows without `train/loss`, spec 1-4 sec. 5a-4) | `p1_check.py`, `p1_figures.py` |

## 2. What must NOT change
- No existing Python file, test or sbatch. The P1 records.

## 3. Job scripts (`experiments/exp01_pilot/`)
Common: as F1 (GPU-shared, `h100-80:1`, `logs/%x-%j.out`, clean-tree check, kl_opt.py check, `WANDB_DIR`,
`nvidia-smi`, DRY_RUN, continue after a failed run, job exit 1 if any failed). `test_small`, B = 16, seed 101,
seed role development, role pilot, experiment exp01, 100 steps, `--horizon-ot 1 --eval-divisions 2000
--warmup-steps 20 --save-final`, `--est-gpu-hours 0.05`. Per-run `--cap-gpu-hours`: 0.25 for the first run of a job,
0.1 for the others. W&B groups: `exp01-pilot-P1b-s1-r1` (stage 1), `exp01-pilot-P1b-s2-r1` (stage 2).

### 3.1 Stage 1 (`p1b_s1_j{1,2,3,4}.sbatch`, `--time=01:36:00` each)
Run tag `<cond>p<pair>r<1|2>` (e.g. `B0p1r1`). Settings per condition as the README. In each job the runs of a
pair are consecutive (r1 then r2), pairs in order.
| Job | Runs |
|---|---|
| j1 | KL-SOAP B0 pairs 1-3, B1 pairs 1-3 (12) |
| j2 | KL-SOAP B2 pairs 1-3, B3 pairs 1-3 (12; B2 runs with `TORCH_COMPILE_DISABLE=1` set for that command only) |
| j3 | KL-SOAP B4 pairs 1-3, B5 pairs 1-3 (12) |
| j4 | SOAP B0 ... B5, one pair each (12) |
LR 3e-3 for both methods except B5 (1e-3).

### 3.2 Stage 2 (`p1b_s2_j1.sbatch`, `--time=01:15:00`)
4 runs: SOAP A, SOAP B, KL-SOAP A, KL-SOAP B; tags `A`, `B`. `--precision fp32 --deterministic --no-compile
--save-every 5 --log-every 1`; A `--micro-batch 16`, B `--micro-batch 8`; LR 3e-3; per-run cap 0.25.

### 3.3 Analysis job (`p1b_analysis.sbatch`, V100: `--gpus=v100-32:1`, `--time=01:00:00`)
Runs `p1b_check.py` (sec. 4) on Bridges-2 after all P1b jobs have ended (submitted with
`--dependency=afterany:<the five job ids>`), reading ledgers and checkpoints in place; writes its outputs to
`$PROJECT/exp01/P1b/analysis_<jobid>/` (JSON, CSV, PNG), which are then copied to the Mac (small files only).

## 4. Analysis script `experiments/exp01_pilot/p1b_check.py`
Arguments: the five training job ids, `--commit` (40 hex), `--out-dir`, `--no-wandb`. Reads ledgers, `eval_curve.jsonl`,
checkpoints, W&B (rows without `train/loss` dropped and listed, as spec 1-4). Implements the README exactly:
- Stage 1: per pair d (primary), recorded quantities; B4 criterion (bit-identical: d = 0 and `per_tensor_diff` = 0 on
  the final weights, both methods) with PASS / FAIL / ERROR (a B4 run that failed: its failure reason from the
  ledger and the Slurm log); R(c) for c = B1 ... B5 and the classification (R <= 0.1); the SOAP pairs alongside.
- Stage 2: for each method and saved step: per-tensor weight differences A vs B of every block matrix, their median;
  near-zero eigenvalue fractions per side (run A and B) and overlaps (stage-0 functions, imported); the per-step
  training-loss difference (W&B); s_sep, s_zero, growth rates, the three conditions and the classification.
- Every run that failed or is missing makes the quantities that need it null with the reason; it never counts as
  supporting or contradicting.
Outputs: `p1b_check.json` (inputs with sha256, commit, job ids, every value and classification), CSV per figure,
figures with the spec 1-4 rules:
| File | x | y |
|---|---|---|
| `p1b_s1_d_by_condition.png` | condition B0-B5 | d (nats/token, log scale): three KL-SOAP pairs and the SOAP pair |
| `p1b_s2_weight_diff.png` | step | median per-tensor relative weight difference A vs B (log scale), SOAP and KL-SOAP, s_sep marked |
| `p1b_s2_near_zero.png` | step | KL-SOAP: fraction of near-zero eigenvalues per block side (run A), s_zero marked |
| `p1b_s2_train_loss_diff.png` | step | abs training-loss difference A vs B (nats/token, log scale), both methods |

## 5. Tests (`tests/test_p1b_check.py`, CPU, synthetic ledgers/checkpoints, fake W&B)
| # | What |
|---|---|
| T1 | Stage 1: known d values -> correct medians, R(c), classification at R = 0.1 exactly ("strongly involved") and just above |
| T2 | B4: identical pair -> PASS; a pair differing by one value -> FAIL; a failed run -> ERROR with the reason |
| T3 | Stage 2: synthetic growth curves -> correct s_sep (first step >= 0.01), growth slopes (least squares up to s_sep), s_zero, and each classification branch (supports, contradicts by (1), contradicts by s_sep < s_zero, undecided, other finding) |
| T4 | A missing run gives null with a reason, never a classification |
| T5 | The sbatch files: `bash -n`; DRY_RUN prints, per job, exactly the runs of sec. 3 in order (checked against a table written independently from this spec) |
| T6 | Figures and CSV written with titles, axis labels with units, source line, layout check |

## 6. Acceptance
1. `pytest -q` from the root: all pass; the only skip is the known V3 compiled test.
2. `git diff --stat main` touches only the six sbatch files, `p1b_check.py`, the test file and this spec.
3. Claude Code reports the outputs of T5 (all DRY_RUN command lines), `git diff --stat main`, and the details it decided.
4. No job is submitted by Claude Code. Submission after Claude's review, the pre-submit checks and the user's consent.

## 6a. Implementation review (Claude, 2026-10-13; decisions by the user the same day)
1. Claude Code stopped on four cases of the stage-2 classification that the README did not decide (Q1-Q4). Decided
   by the user as Claude Code proposed and recorded in the README ("Stage 2 classification: clarifications before any
   P1b job") before any P1b job.
2. Correction of this spec: sec. 3.1 named `TORCH_COMPILE_DISABLE=1` for j2 only; the README's B2 applies to both
   methods, so the SOAP B2 pair of j4 runs with it too (Claude Code's detail 1, correct).
3. DRY_RUN of the six sbatch files matches the README (conditions, order, per-run caps 0.25 / 0.1, LRs, B5 1e-3, stage-2
   flags).
4. Details decided by Claude Code, all approved (its report, items 1-14): SOAP B2 with the variable; caps computed
   per run position; job names `exp01-P1b-S1-J1..J4`, `exp01-P1b-S2-J1`, `exp01-P1b-analysis`; job ids passed to the
   analysis sbatch as arguments, `--commit` = HEAD of the clean tree at analysis time, kl_opt.py required, an existing
   output directory stops it; `p1b_check.py` arguments `--s1-jobs`, `--s2-job`, `--ledger-dir`, `--ckpt-dir`,
   `--log-dir`; commit mismatches listed, not nulled; a run fails if its ledger is missing, its status is not
   complete or steps_done != 100 (reasons from ledger and Slurm log); B4 per pair PASS / FAIL / ERROR, overall
   FAIL > ERROR > PASS; stage-1 weight difference with `per_tensor_diff` (r1 reference) over all tensors; R(c) only with
   all three d of c and of B0, null if the B0 median is 0, label "not strongly involved" above 0.1; stage-2 block
   matrices = 2-D `blocks.<i>.*.weight` (40), A as reference, near-zero fractions and overlaps on every side, s_zero
   from run-A block sides, natural-log least squares needing two positive points, nulls propagate, a failed A or B
   nulls the method's stage-2 quantities; inputs hashed as read; figures (source line for P1b, SOAP orange, KL-SOAP
   yellow, pairs by marker, undrawable counts noted, near-zero one thin line per side, 0.01 dotted, legends outside,
   no loss-difference figure with `--no-wandb`); exit 0/1 (B4 not in the exit code); tests with a fake git and a
   10-step stage-2 run.
5. Analysis-job time (option a, decided by the user): before submission Claude Code measures, on the Mac, the time to
   read one P1 `final.pt` pair and to run the stage-0 eigen-analysis on it, scales it to the P1b inputs, and sets
   `--time` of `p1b_analysis.sbatch` to twice the estimate. If the P1b cap then exceeds 16.3 SU, the user approves the
   new cap before any submission.

6. Second report of Claude Code (classification finished, analysis time measured): `classify()` follows the README
   stage-2 rules and Q1-Q4 in this order: failed or missing run -> null; s_zero not reached -> "other finding";
   s_sep not reached -> "undecided" if (1) holds, else "contradicts"; (1) fails or s_sep < s_zero -> "contradicts";
   otherwise (3) decides ("supports" if it holds, "undecided" if not or if a group is empty). pytest 243 passed,
   1 skipped (Claude Code's report); seven deliberate classification faults each detected.
   Analysis job: 21.8 min estimated (95.5 GB at 134 MB/s from Ocean plus CPU time measured on the Mac, slowest of
   three); `--time` 0:45 (twice, rounded up to 5 min) -> 0.75 SU; planned P1b caps 12.8 + 2.5 + 0.75 = 16.05 SU, within
   the approved 16.3 SU (README "Cost" updated before any P1b job).
   New details, approved by the user: a failed or missing stage-2 run makes the classification null even when no
   near-zero eigenvalue appears (Q1 assumes all four runs); a matrix growth rate that cannot be computed makes the
   classification null (distinct from an empty group, Q3 iii); s_zero = s_sep satisfies (2) (README "<="); the
   estimate method (slowest of three, 134 MB/s, rounded up to 5 min); 20 files per stage-2 run (steps 5-95 and
   `final.pt`; `train.py` line 1348 saves `step_*.pt` only for step < max_steps).

## 7. Out of scope
- Stage 3 (intervention). Any change of `kl_opt.py`, `soap.py`, `train.py`. K of the diagnostics (still to be discussed).
