# spec 1-3: P1 analysis script (applies the pre-registered criteria)

- Status: 【決定】 2026-10-13 (written by Claude in the chat while J1 49111397 and J2 49111398 were queued; no P1
  output had been looked at; approved by the user the same day, including the three points the README does not
  state: the overall verdict rule of sec. 3.5, the "ran as registered" settings check of sec. 3.1, and the exit codes
  0 / 1 / 2 of sec. 3.5).
- Why: the P1 criteria (README `cad85c0`, clarified before any result in the commit that adds this spec's branch)
  must be applied mechanically, by a script written before the results are seen (protocol sec. 7.2, 12.2; CLAUDE.md
  sec. 4.1). The script implements the README; it does not add, drop or loosen a criterion. If the README is
  ambiguous for a case, Claude Code stops and asks.
- Branch: `feat/1-3-p1-check` (from main `9f882e7`). Implementer: Claude Code. Reviewer: Claude (chat).
- Runs on the Mac, on copies of the outputs (decided 2026-10-13, option a), after both jobs have ended.

## 1. Facts this spec relies on (main `9f882e7`)

| # | Fact | Where |
|---|---|---|
| F1 | Ledger: one file `$PROJECT/ledger/runs/<run_id>.json` per run (strict JSON; non-finite values are null and listed in `nonfinite_fields`). `steps_done`, `tokens_seen`, `first_train_loss`, `final_train_loss`, `step_time_median_s` are under `throughput`; `status`, `protocol_revision`, `train_seqs_consumed`, `data_manifest_hash`, `optimizer_config_hash`, `lr_schedule_hash`, `final_val_loss_full_fp32` at the top level | `train.py` 74-77, 848-870, 1124, 1165-1198, 1355, 1371, 1388-1414 |
| F2 | Status `diverged` on a non-finite training loss (the run stops); `stopped_cap` on the GPU-hour cap; `complete` otherwise | `train.py` 1318, 1351, 1355 |
| F3 | Evaluations: one line per evaluation in `$PROJECT/checkpoints/<run_id>/eval_curve.jsonl` with `kind` (`point`, `final_subset`, `final_dev_full_fp32`), `step`, `tokens`, `val/loss`, `eval_seqs`, `eval_precision` | `train.py` 1147, 1251-1260, 1361, 1371 |
| F4 | Checkpoint `$PROJECT/checkpoints/<run_id>/final.pt` with `model` (state dict), `optimizer`, `step`, ... | `train.py` 896-901, 1266 |
| F5 | Training loss per step is only in W&B, at the log points (step 1 and every 10 steps), key `train/loss` | `train.py` 1325-1331 |
| F6 | `check_correctness.py` writes `correctness_summary.json` (`all_passed`, `results` rows with `resume_ok`, `accum_ok`, `learning_ok`, `passed`, values; `settings`); `per_tensor_diff(a, b)` takes lists of `(name, tensor)` | `check_correctness.py` 94, 210-235 |
| F7 | J2 prints `run <n> <run-tag> <optimizer> exit <code>` per run in `logs/exp01-P1-J2-<job>.out` | `p1_j2_gpu_paths.sbatch` |
| F8 | `train.token_points(horizon_tokens, tokens_per_step, n_points)` gives the evaluation steps | `train.py` 488 |

## 2. Inputs (copied to the Mac before the script runs; the copy commands are given in the chat after both jobs end)
Under one input directory `IN` (default `logs/exp01_P1/`, gitignored):
- `j1/correctness_summary.json` (from `$PROJECT/exp01/P1/j1_49111397/`);
- `ledger/<run_id>.json` for the 10 J2 runs and every ledger file with `"experiment": "exp01"` and the J1 job's child
  run ids (role `test`) — the J1 children are reported (count, statuses), not judged;
- `ckpt/<run_id>/eval_curve.jsonl` for the 10 J2 runs; `ckpt/<run_id>/final.pt` for the 8 r1/r2 runs;
- `final_pt_stat.txt`: `stat -c '%n %s'` of the 10 J2 `final.pt` on Bridges-2 (existence of all 10 without copying
  the two nodiag checkpoints);
- `slurm/exp01-P1-J1-49111397.out`, `slurm/exp01-P1-J2-49111398.out`;
- `sacct.txt`: `sacct -j 49111397,49111398 -X -P --format=JobID,JobName,State,ExitCode,Elapsed,NodeList`.
W&B: read with the public API (entity `hasegawa01-allegheny-college`, project `soap-cbs`, group
`exp01-pilot-P1-r1`), through one small adapter function so that the tests can replace it.

## 3. The script: `experiments/exp01_pilot/p1_check.py`
Arguments: `--in-dir` (default above), `--j1-job 49111397`, `--j2-job 49111398`, `--commit` (full hash of `9f882e7`;
required), `--out` (JSON, default `experiments/exp01_pilot/results/p1_verdict.json`), `--no-wandb` (skip the W&B
parts; they are then reported as NOT CHECKED, never as PASS).
The J2 run ids are built as `exp01-pilot-P1-r1_<method>_B16_ot1_s101_j<j2>_<tag>` for the table of spec 1-2 sec. 3.3.

### 3.1 1-A (README "1-A correctness")
For each of adamw, soap, muon, klsoap: the row exists and `resume_ok`, `accum_ok`, `learning_ok`, `passed` are true;
`all_passed` is true; `settings.wandb_group == "exp01-pilot-P1-r1"` and `settings.child_cap_gpu_hours == 0.05`
(that the job ran as registered). Report the row values (noise floor, resume diff and tensor, grad diff and tensor).
J1 `sacct` State and ExitCode are reported.

### 3.2 1-B, per J2 run (README "1-B production-path runs", criteria 1-6)
1. the J2 log has `run <n> <tag> <opt> exit 0` for it, and ledger `status == "complete"` and
   `throughput.steps_done == 100`;
2. `first_train_loss` and `final_train_loss` not null and `final < first` (finite at every step follows from
   status `complete`, F2);
3. every field of `train.REQUIRED_AT_START` present and not null (import the tuple; do not copy it);
4. a W&B run with `name == run_id` in the group (API);
5. `protocol_revision == --commit` (exact; any `-dirty` fails);
6. `eval_curve.jsonl` has `point` lines at exactly the steps `{u <= 100 : u in token_points(horizon_tokens,
   16 * 1024, 2000)}` = {21, 41, 62, 82} (both computed and the README value; a mismatch between the two is an
   error of the script, not a FAIL of the run), one `final_dev_full_fp32` line; ledger
   `final_val_loss_full_fp32` not null; the run's `final.pt` listed in `final_pt_stat.txt` with size > 0.
A run passes 1-B when 1-6 all pass.

### 3.3 1-C, per method (r1 vs r2) (README "1-C", option a′)
1. stop condition: both runs `status != "diverged"`, empty `nonfinite_fields`, all `val/loss` values non-null;
2. exact equality: `throughput.steps_done`, `throughput.tokens_seen`, `train_seqs_consumed`, `data_manifest_hash`,
   `optimizer_config_hash`, `lr_schedule_hash`, and the list of `(kind, step, tokens)` of `eval_curve.jsonl`;
3. recorded only (no verdict): |Δ final training loss|; max |Δ train/loss| over the logged steps 1, 10, ..., 100
   (W&B; the step sets of the two runs must be equal, else the value is null and the reason is reported);
   max |Δ val/loss| over the `point` lines; |Δ final_val_loss_full_fp32|; max per-tensor relative difference of
   the final weights, `check_correctness.per_tensor_diff` over `[("model."+k, v) for k, v in ckpt["model"].items()]`,
   with the tensor that sets it.
A method passes 1-C when 1 and 2 pass.

### 3.4 1-D (README "1-D", decided definitions)
For adamw and klsoap: overhead = mean(`step_time_median_s` of r1, r2) / `step_time_median_s` of nodiag − 1;
the decision uses the larger of the two: overhead <= 0.03 -> "keep per-step diagnostics"; 0.03 < overhead <= 0.10 ->
"compute every k steps"; > 0.10 -> "redesign". Also report |r1 − r2| of the medians, relative to their mean.
1-D is a decision, not a pass/fail.

### 3.5 Output
- `--out` JSON: inputs (paths, sha256 of each input file), the commit, job ids, every criterion with value, verdict
  (PASS / FAIL / NOT CHECKED) and source; 1-C ③ values; 1-D numbers and decision; SU per job from `sacct.txt`
  (elapsed x 2 on H100, CLAUDE.md sec. 4.2).
- stdout: one table per check, then the overall line: `P1: PASS` only if 1-A passes, all 10 runs pass 1-B and all
  4 methods pass 1-C ①②; otherwise `P1: FAIL` with the failed items; `P1: INCOMPLETE` if any item is NOT CHECKED.
- Exit code 0 for PASS, 1 for FAIL, 2 for INCOMPLETE.

## 4. Tests: `tests/test_p1_check.py` (CPU, synthetic inputs, fake W&B adapter, no network)

| # | What |
|---|---|
| T1 | A synthetic input directory that meets every criterion -> `P1: PASS`, exit 0 |
| T2 | One failure at a time, each turning exactly its own criterion to FAIL (and the overall to FAIL): J1 `all_passed` false; a J2 run `stopped_cap`; `steps_done` 99; final loss >= first; a null required field; `-dirty` commit; a missing `point` line at step 62; missing `final_dev_full_fp32`; a `final.pt` absent from `final_pt_stat.txt`; a W&B run missing; a J2 log line `exit 1` |
| T3 | 1-C: `nonfinite_fields` non-empty -> ① FAIL; `tokens_seen` differing -> ② FAIL; ③ values on known numbers (including the per-tensor weight difference on two small synthetic state dicts) |
| T4 | 1-D: arithmetic on known medians; boundaries exactly 0.03 (keep) and 0.10 (every k), and just above each |
| T5 | `--no-wandb` -> 1-B ④ and the W&B part of 1-C ③ NOT CHECKED, overall `P1: INCOMPLETE`, exit 2 |
| T6 | The expected evaluation steps computed from `train.token_points` equal {21, 41, 62, 82} |

## 5. Acceptance
1. `pytest -q` from the root: all pass; the only skip is the known V3 compiled test.
2. `git diff --stat main` touches only `experiments/exp01_pilot/p1_check.py`, `tests/test_p1_check.py`, this spec,
   and the README/notebook clarification commit of this branch.
3. Claude Code reports: changed files, pytest result, `git diff --stat main`, and the T1 stdout.
4. The script is not run on the real P1 outputs before the review and the merge.

## 5a. Implementation review (Claude, 2026-10-13; decisions by the user the same day)
Reviewed against Claude Code's report and `experiments/exp01_pilot/p1_check.py` in the working tree (no P1 output
had been read; the tests use synthetic job ids 11111111 / 22222222):
1. `combine`, 1-A, 1-B 1-6, 1-C 1-2, 1-D and the evaluation steps implement sec. 3 and the README. 1-C 1 requires
   empty `nonfinite_fields`; a normal run has none (`tests/test_diagnostics.py` line 685; `--clip-norm` inf is written
   as null with `clipping: false`, `train.py` line 1192, so it is not counted as non-finite).
2. pytest 212 passed, 1 skipped (known V3 compiled) — Claude Code's report (Mac `.venv`; not rerun by Claude in
   the chat). Claude Code also checked that five deliberate faults in the script each make a test fail.
3. `read_wandb` (the only real W&B access) has not been executed; if it fails on the real data the script exits 3
   (no verdict) and the cause is isolated before any change.
4. Details decided by Claude Code, all approved by the user: FAIL takes precedence over NOT CHECKED in the overall
   line; expected evaluation steps from the README's P via `train.horizon_steps` and `token_points` (not from each
   run's ledger), with a mismatch against the README an error (exit 3); a missing input file makes the criteria that
   need it FAIL with the note "<file> missing" (recorded-only values become null with the reason; every input file
   is listed with its sha256 or null); exit 3 for no verdict (argument errors, unreadable inputs, a constant that
   disagrees with the README, unexpected exceptions); `--commit` must be 40 lowercase hex characters; an existing
   `--out` is not overwritten (exit 3); 1-B 1 needs exactly one J2 log line for the run, with exit 0; 1-B 6 needs the
   point steps to equal [21, 41, 62, 82] (no duplicates) and exactly one `final_dev_full_fp32` line; 1-C 1 checks
   non-null `val/loss` on every eval_curve line, and a missing ledger or eval_curve fails it; 1-C 2 counts a null on
   both sides as not equal; 1-C 3 weight difference with r1 as the reference side, null with a reason if the two
   state dicts differ in structure; 1-C 3 W&B values only when exactly one W&B run has each name (1-B 4 passes with
   one or more); J1 children counted by the ledger's `slurm_job_id` (reported, not judged); 1-A missing optimizer row
   fails its four flags; 1-D overhead not rounded, boundaries tested with `math.nextafter`; output JSON strict (as the
   ledger), SU summed only when both jobs are in `sacct.txt`.

## 6. Out of scope
- Copying the outputs from Bridges-2 (commands given in the chat).
- Any judgement beyond the README criteria; observations go to the notebook by hand.
