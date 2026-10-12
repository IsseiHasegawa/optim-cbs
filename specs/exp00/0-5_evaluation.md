# spec 0-5: train.py — evaluation at token points, final full-dev fp32 evaluation, test split, eval curve file

- Status: 【決定】 2026-10-12 (written by Claude, approved by the user; Q1 offline evaluator, Q2 complete runs, Q3 eval_curve.jsonl).
- Scope: the fourth of five train.py specs (notebook 2026-10-12, "train.py work split").
- Decisions implemented: handoff D6-1 (token interval = horizon / 200; tokens_seen and step recorded), D6-2 (subset
  size fixed by the pilot; final evaluation on the whole dev split), D6-3 (bf16 during the run, compared with fp32 in
  the pilot; final evaluation in fp32), D6-4 (whether to compile the evaluation is measured in the pilot), and the
  test-split rule (once, at the end of confirmation-seed runs).
- Protocol: sec. 12.2 (validation at a constant token interval, step recorded; bracket of the reaching step),
  sec. 4.1 (important slices checked against FP32), sec. 7.2 (test split not used for search or target choice),
  sec. 13.2 (evaluation time is part of the cost), sec. 14 (validation loss in the minimal log).
- Branch: `feat/0-5-evaluation`, from `main` (`d6efcd2`).
- Implementer: Claude Code. Reviewer before any job: Claude (chat).

## 1. Purpose

Evaluate every run at the same token positions whatever its batch size, so that steps-to-target can be bracketed
(protocol sec. 12.2); end every finished run with one full-dev fp32 number (D6-2, D6-3); and give the pilot the tool
it needs to fix the subset size and the precision.

## 2. What must NOT change

- Everything specs 0-2 to 0-4 protect. Evaluation never changes training: the model is put back in train mode, no
  RNG is consumed, the data cursor is untouched (test T2).
- `dev.bin` is read as now (the first `--eval-seqs` sequences; `dev.bin` is already written in a seeded shuffled
  order by spec 0-1, so a prefix is a sample of the whole dev split).

## 3. Changes

### 3.1 Evaluation points (D6-1)
1. When OT > 0: evaluate at the token points of spec 0-4 sec. 3.5.4 (same helper; u = ceil(k S / D), k = 1..D),
   with D = `--eval-divisions` (default 200; protocol sec. 12.2 allows a finer interval if the bracket is too coarse).
   Several k on one update give one evaluation. A run truncated by `--max-steps` evaluates only the points it reaches.
2. When OT = 0 (tests, throughput runs): `--eval-every` (steps) as now.
3. Each evaluation records, in W&B and in the eval curve file (3.5): `step`, `tokens`, `k_first`, `k_last`,
   `val/loss`, `eval_seqs`, `eval_precision`, `eval_seconds`.
4. When OT > 0 and `--eval-every` > 0 is given, it is ignored (token points only), a one-line note goes to stderr, and
   the ledger records `eval_every_ignored: true` (false otherwise). [added 2026-10-12, implementation question 2]

### 3.2 Evaluation during the run (D6-2, D6-3, D6-4)
1. Subset: the first `--eval-seqs` sequences of `dev.bin` (default 256; the pilot fixes the size).
2. Precision: `--eval-precision {bf16, fp32}` (default: the same as `--precision`, so bf16 for the production runs
   and unchanged `final_val_loss` for fp32 runs; the pilot fixes it; the precision used is recorded at every
   evaluation). [default revised 2026-10-12, implementation question 1] fp32 disables autocast and TF32
   for the evaluation only, and restores the previous TF32 settings afterwards.
3. Compile: `--eval-compile / --no-eval-compile` (default off, as now). The pilot measures speed and memory (D6-4).

### 3.3 Final evaluation (D6-2, D6-3)
1. When a run ends with status `complete` (it reached `--max-steps`, including truncated pilot runs), it evaluates the
   whole dev split (11,790 sequences of the 7B data) in fp32 once: `final_val_loss_full_fp32`. Q2.
2. Recorded in the ledger with its time (`final_eval_seconds`), and in W&B summary.
3. The existing subset value at the last step stays as `final_val_loss` (unchanged name and meaning). If the last step
   is an evaluation point, that evaluation's value is reused (one evaluation); otherwise (truncated run, OT = 0) it is
   evaluated as before and `eval_curve.jsonl` gets a `kind: "final_subset"` line. [added, implementation question 3]
5. Order at the end: `final_val_loss` -> checkpoint `final` (if `--save-final`) -> full dev fp32 -> test fp32. If a
   final full evaluation raises after the checkpoint is saved, the status stays `complete`, `final_eval_error` holds the
   exception and the missing values are null (they can be recomputed with `eval_checkpoint.py`); a failure of the full
   dev evaluation also leaves the test value null. SIGTERM is not covered: the run is `failed` as before.
   [added, implementation question 4]
4. D6-4 check: the ledger records the peak GPU memory before and after the final evaluation
   (`peak_vram_before_final_eval_gb`, `peak_vram_after_final_eval_gb`), to test the open hypothesis that the final
   evaluation sets the peak (notebook 2026-09-25 【未確認】).

### 3.4 Test split (protocol sec. 7.2)
1. `--eval-test-at-end` evaluates the whole `test.bin` in fp32 once, after the final dev evaluation:
   `final_test_loss_full_fp32`.
2. Allowed only with role `confirm` and seed role `confirmation`; otherwise refused before the first step.

### 3.5 Eval curve file
1. Every evaluation appends one JSON line to `<ckpt-dir>/<run_id>/eval_curve.jsonl` (strict JSON with `nonfinite_fields`
   as in the ledger, the fields of 3.1.3, and `kind` on every line: `point`, `every`, `final_subset`,
   `final_dev_full_fp32`, `final_test_full_fp32`; the test line names its loss `test/loss`);
   the final evaluations append lines with `kind: "final_dev_full_fp32"` / `"final_test_full_fp32"`.
2. At the end the file is attached to the W&B run (same mechanism as `grad_norms.npy`, spec 0-4). Q3.
3. After a resume, the file of the resumed run holds its own evaluations only (spec 0-4 sec. 3.3.5: measured quantities
   cover this run); the ledger's `parent_checkpoint` links the runs.

### 3.6 Offline evaluator for the pilot — `scripts/eval_checkpoint.py` (D6-2, D6-3, D6-4; Q1)
1. Loads a checkpoint and evaluates it on a list of subset sizes (e.g. 256, 1024, 2048, all) and precisions
   (bf16, fp32), optionally compiled, with the same `evaluate` function as `train.py`.
2. Writes one JSON line per (size, precision, compile) with loss, seconds, peak GPU memory, and the checkpoint's
   run_id, step and tokens; logs them to W&B (group given on the command line, job_type `eval`).
3. Does not train and does not touch the checkpoint.

## 4. Tests (CPU, Mac, no network, no W&B) — `tests/test_evaluation.py`

| ID | Test | Pass condition |
|---|---|---|
| T1 | eval points | with OT > 0, evaluations happen exactly at u = ceil(k S / D) (deduplicated), with the right tokens and k range; D = 200 and D = 50 |
| T2 | no effect on training | runs with and without evaluations give bit-identical losses, weights, optimizer state and data cursor |
| T3 | precision | `--eval-precision fp32` gives the same loss as a direct fp32 computation in the test; bf16 differs from it; TF32 settings are restored after the evaluation |
| T4 | final evaluation | a `complete` run has `final_val_loss_full_fp32` equal to a direct fp32 computation over all dev sequences; a `diverged` or `stopped_cap` run has it null |
| T5 | test split rule | `--eval-test-at-end` is refused for roles other than `confirm` or seed roles other than `confirmation`; accepted for confirm/confirmation and gives `final_test_loss_full_fp32` |
| T6 | eval curve file | one strict-JSON line per evaluation plus the final line(s); attached to W&B (fake module) at the end |
| T7 | truncated run | a pilot run with `--max-steps` < S evaluates only the points up to max_steps and still runs the final full-dev evaluation |
| T8 | offline evaluator | on a saved checkpoint, `eval_checkpoint.py` reproduces the in-run subset loss for the same size and precision, and gives the full-dev fp32 value equal to T4's |
| T9 | earlier specs | all spec 0-1 to 0-4 tests pass |

## 5. Acceptance
1. T1-T9 pass on the Mac (`.venv`).
2. `git diff` touches only `scripts/train.py`, `scripts/eval_checkpoint.py`, `tests/test_evaluation.py`, and the
   comparison in spec 0-4's T13 (`tests/test_diagnostics.py`): that test asserted "exactly one W&B save", narrower than
   spec 0-4 T13 ("save is called for grad_norms.npy at the end"); it now checks grad_norms.npy is saved once, after the
   last log and before finish. [added, implementation question 5]
3. No GPU job. Speed, memory and the subset / precision choices are measured in the pilot.

## 6. Questions (settled by the user, 2026-10-12)
- Q1 **Decided: offline evaluator** on saved checkpoints (3.6). Keeps the comparison cost out of the training runs whose
  speed P2 measures. Rejected: several variants at every in-run point (multiplies eval cost, distorts step time); both.
- Q2 **Decided: status `complete` only** (3.3.1), truncated pilot runs included (recorded with
  `horizon_fraction_reached`). Rejected: also cap-stopped runs (a mid-horizon value, repeated by the continuation);
  every run (NaN for diverged); full-horizon runs only (no full-dev value for short pilot runs, saves < 1 min each).
- Q3 **Decided: `eval_curve.jsonl`** appended at every evaluation and attached to W&B at the end (3.5). It survives a
  run killed by Slurm. Rejected: W&B history only; the ledger JSON (written only at start and end).

## 6a. Notes from the implementation review (2026-10-12)
- `--eval-test-at-end` also checks before training that `test.bin` exists.
- fp32 evaluation turns TF32 off during the evaluation, so fp32 runs on a GPU evaluate slightly differently from
  before (TF32 used to stay on). Intended (3.2.2).
- `--eval-compile` is not exercised on the Mac CPU 【未確認】; the pilot checks it (D6-4).

## 7. Out of scope
Choosing the subset size, precision and compile setting (pilot, criteria recorded before P4); target selection;
checkpoint positions for sec. 9; KL-SOAP (0-6).
