# spec 0-8: fixes before P2 — diagnostic interval K = 5 by default, experiment-id examples, documentation drift

- Status: 【決定】 2026-10-15 (written by Claude in the chat; scope a-d and this text approved by the user on
  2026-10-15, 18:54 PDT; committed by the user on the branch below).
- Why now: handoff 2026-10-13 sec. 7 "before P2: fix together what P1 found, before any run reads the 14 GB data
  (spec 0-8 if needed)". P1 1-D (overhead of the per-step diagnostics, B = 16: AdamW +5.3%, KL-SOAP +6.6%) gave the
  decision "compute every k steps" (notebook 2026-10-12 rule: <= 3% keep, 3-10% every k steps, > 10% redesign).
- Decisions implemented (user, 2026-10-15, notebook 2026-10-15):
  - K = 5 for every run (option A). Reason: with an overhead of ~1/K of the K = 1 value 【推測】, K >= 3 keeps B = 16 under
    3%; K must divide the log interval 10 (`--log-every` default) so that every interval holds the same number of
    computed steps; K = 10 leaves one point per interval (mean = max). P2 checks that K = 5 costs <= 3% at B = 16
    (`--diag-every 5` against `0`); no separate pilot for K.
  - a: the default of `--diag-every` becomes 5 (not only `--diag-every 5` in the job scripts), so that a run that
    omits the flag cannot fall back to K = 1.
  - b: the experiment-id examples become `exp01` (the user's reminder of 2026-10-13).
  - c: CLAUDE.md sec. 10 records matplotlib 3.11.2 in the Bridges-2 environment.
  - d: documentation drift listed in spec 0-7 sec. 7.
- Rule of handoff 2026-10-13 sec. 4 (a code change after P1 started): Claude's assessment, accepted by the user on
  2026-10-15, is that no P1 check needs to be repeated. a changes which steps compute the diagnostics; the
  diagnostics only read tensors (spec 0-4 T2: losses, weights and optimizer state bit-identical for K = 0, 1, 2).
  b changes help and error strings only. P1 1-D measured K = 1 explicitly and stays valid as a measurement of K = 1.
  The passing test suite is part of the acceptance (sec. 5).
- Branch: `feat/0-8-pre-p2-fixes`, from `main` (`8c97f40`). Merge with `git merge --no-ff`.
- Implementer: Claude Code. Reviewer before any job: Claude (chat).

## 1. Facts this spec relies on (main `8c97f40`; the code is as at `4a3159a`)

| # | Fact | Where |
|---|---|---|
| F1 | `--diag-every` has default 1; help "per-step update diagnostics every K steps; 0 = off (roles pilot and test only)"; K < 0 and K = 0 outside pilot/test are rejected | `train.py` 992-993, 1032-1035 |
| F2 | The ledger records `diag_every`; W&B gets it through `config=vars(args)` | `train.py` 1197, 1216-1221 |
| F3 | `--log-every` has default 10; the diagnostic mean and max are over the computed steps of each log interval | `train.py` 999, 608-622 |
| F4 | Some tests rely on the default K = 1 without passing `--diag-every`, e.g. `test_diagnostics.py` 214 (asserts `diag_every == 1`), 231 (diagnostics ran at step 1), the T6 brute-force comparison (around 354-412), `test_klsoap.py` 518 | `tests/` |
| F5 | The test at `test_diagnostics.py` 205-216 compares the current code with a base copy (an older commit) using the same argument list `common`; the base copy may not accept `--diag-every` | `tests/test_diagnostics.py` 205-216 |
| F6 | `exp02` examples: `train.py` 937 (help "e.g. exp02") and 1014 (error "must look like exp02"); `eval_checkpoint.py` 12 (`--wandb-group exp02-pilot-P2-r1`); `CLAUDE.md` 94-96; spec 0-2 lines 42, 43, 46 | as listed |
| F7 | `exp02` in spec 0-2 T1/T2 (lines 104-105) and in `tests/` (16 lines) are test values, not examples (handoff 2026-10-13 sec. 7) | as listed |
| F8 | The ledger is one file per run, `$PROJECT/ledger/runs/<run_id>.json` (`--ledger-dir`); the old `runs.jsonl` is no longer written | `train.py` 945, 1124; spec 0-2 |
| F9 | `soapcbs/` does not exist (planned: "after P1, move common code to a `soapcbs/` package", handoff 2026-10-13 sec. 7); `scripts/branch.py` does not exist (planned for protocol sec. 9C) | `ls` at `8c97f40` |
| F10 | The KL-SOAP composite gives its SOAP side the klsoap run's LR, betas, eps, weight decay, precondition frequency and max_precond_dim (`args.*`, klsoap defaults betas (0.9, 0.98)); spec 0-6 sec. 3.2.2 says "(the same arguments a SOAP run gives these parameters ...)", while sec. 3.2.4 and D7-3 say both sides use the klsoap betas | `train.py` 90-95, 327-331; spec 0-6 sec. 3.2.2, 3.2.4 |
| F11 | `notebook/TEMPLATE.md`: line 5 and 43 `runs.jsonl`; 35 `soapcbs/....py`; 41 data `$PROJECT/data/fineweb_edu_gpt2` (the data is `$PROJECT/data/fineweb_edu_gpt2_7B`, exp00); 54 `--cap-su` (the argument is `--cap-gpu-hours`) | `notebook/TEMPLATE.md` |
| F12 | spec 0-4 sec. 3.4-3 states "default 1" | spec 0-4 |
| F13 | Bridges-2 `$PROJECT/envs/soap` got contourpy 1.4.0, cycler 0.12.1, fonttools 4.67.0, kiwisolver 1.5.1, matplotlib 3.11.2, pillow 12.3.0, pyparsing 3.3.3 on 2026-10-15 (for the P1b analysis job; `pip freeze` before/after in `$PROJECT/envs/`); no existing package changed | notebook 2026-10-15 |

## 2. What must NOT change

- The training computation, the diagnostics' formulas, the log points, the ledger fields (names and meaning), the
  W&B keys, the rules for `--diag-every` 0 and < 0.
- Test values (F7) and the assertions of the existing tests; a test that relied on the default K = 1 gets
  `--diag-every 1` added to its arguments and keeps its assertions (sec. 3.1-3).
- Dated records: `notebook/2026-*.md` (including the "PR" wording of notebook 2026-10-12, already corrected in that
  file), experiment READMEs, results, figures. `kl_opt.py`, `soap.py`.
- Any file not listed in sec. 3.

## 3. Changes

### 3.1 a — `--diag-every` default 5 (`scripts/train.py`, tests, spec 0-4)
1. `train.py` 992: default 5. Help: "per-step update diagnostics every K steps (default 5, decided 2026-10-15 from
   P1 1-D); 1 = every step; 0 = off (roles pilot and test only)".
2. No other code change: the ledger and W&B already record the value (F2).
3. Tests that relied on the default K = 1 (F4): add `--diag-every 1` to the run's arguments, assertions unchanged.
   Where a base copy is compared (F5), add it to the current-code side only (like `aux` at line 212), so the base
   copy is not given an argument it may not know.
4. New test T1 (sec. 4).
5. spec 0-4 sec. 3.4-3: append one sentence, keeping the original text: "[Revised by spec 0-8, 2026-10-15: the
   default is 5 (P1 1-D: 5.3% / 6.6% at K = 1).]"

### 3.2 b — experiment-id examples `exp01`
1. `train.py` 937: help "experiment id, e.g. exp01 (CLAUDE.md sec. 5)". `train.py` 1014: error "--experiment must
   look like exp01". If a test asserts the old message text, report it before changing that test.
2. `eval_checkpoint.py` 12: `--wandb-group exp01-pilot-P2-r1`.
3. `CLAUDE.md` 94-96: `experiments/exp01_pilot/`, `exp01-pilot-P1-r1`, `experiment=exp01`.
4. spec 0-2 lines 42, 43, 46: `exp01`, `exp01-pilot-P1-r1`, `exp01-pilot-P1-r1_soap_B256_ot1_s101`. Lines 104-105
   (T1, T2) unchanged (F7).

### 3.3 c — `CLAUDE.md` sec. 10
After the "Versions pinned" lines add: "Bridges-2 `$PROJECT/envs/soap` also has matplotlib 3.11.2 (with contourpy
1.4.0, cycler 0.12.1, fonttools 4.67.0, kiwisolver 1.5.1, pillow 12.3.0, pyparsing 3.3.3), added 2026-10-15 for the
analysis jobs; no other package changed (`pip freeze` before/after in `$PROJECT/envs/`). Training does not import it."

### 3.4 d — documentation drift (spec 0-7 sec. 7)
1. `CLAUDE.md` sec. 6 tree: `soapcbs/  library code (planned; not created yet)`; `scripts/  entry points (train.py,
   check_correctness.py, eval_checkpoint.py, ...)`. Line 120: `$PROJECT/ledger/runs/<run_id>.json` (one file per run)
   instead of `$PROJECT/ledger/runs.jsonl`.
2. `notebook/TEMPLATE.md` (F11): line 5 and the Ledger row: `$PROJECT/ledger/runs/<run_id>.json`; Library code row:
   `scripts/....py` (and `soapcbs/` once it exists); Data row: `$PROJECT/data/fineweb_edu_gpt2_7B` (manifest sha256:
   ...); Cost line: `--cap-gpu-hours` instead of `--cap-su`.
3. spec 0-6 sec. 3.2.2: replace the parenthesis "(the same arguments a SOAP run gives these parameters; embedding
   one-sided, norm gains Adam-type)" by "(the klsoap run's LR, betas, eps, weight decay, precondition frequency and
   max_precond_dim, sec. 3.2.4 and D7-3; embedding one-sided, norm gains Adam-type, as in a SOAP run) [corrected by
   spec 0-8, 2026-10-15, to match the code, `train.py` 327-331]".

## 4. Tests (CPU, Mac, no network, no W&B)

| # | Test | Pass condition |
|---|---|---|
| T1 | default K | `parse_args` without `--diag-every` gives `diag_every == 5`; a short run without the flag records `diag_every: 5` in the ledger and logs `diag/...` keys only at log points whose interval contains a step divisible by 5 |
| T2 | whole suite | `pytest` passes; the tests changed under sec. 3.1-3 are listed with the reason, and their assertions are unchanged |
| T3 | strings | `train.py --help` shows the new texts of 3.1-1 and 3.2-1; `--experiment exp1` gives the new error text |

## 5. Acceptance

1. `git diff --stat main` touches only: `scripts/train.py`, `scripts/eval_checkpoint.py`, `CLAUDE.md`,
   `notebook/TEMPLATE.md`, `specs/exp00/0-2_train_run_identity.md`, `specs/exp00/0-4_clipping_decay_diagnostics.md`,
   `specs/exp00/0-6_klsoap.md`, `tests/` (only the files of sec. 3.1-3 and the new tests), and this spec.
2. `git diff main -- scripts/train.py` shows only lines 937, 992-993 and 1014 (no change to the computation).
3. pytest: all pass (the known V3 compiled skip on the Mac stays skipped); Claude Code reports the counts and the list
   of changed tests.
4. Claude Code reports the outputs of T1-T3, `git diff --stat main`, and any detail it decided.

## 6. Questions
- None open. Settled with the approval of this text (user, 2026-10-15): the default instead of a job-script flag (a);
  spec 0-4 and 0-6 annotated rather than rewritten; spec 0-6 sec. 3.2.2 is corrected to match the code and D7-3 (the
  text, not the code, was wrong); the spec is numbered 0-8 under `specs/exp00/` as named in handoff 2026-10-13;
  notebook 2026-10-12 is not edited (dated record, already corrected in that file).

## 6a. Implementation-plan review (Claude, 2026-10-15; Claude Code's plan of 2026-10-15, decisions by the user)
Claude Code ran the whole suite on two scratch copies before changing anything: default 1 (`be9ebe6`) 243 passed,
1 skipped (V3 compiled, known); default 5 only: 7 failed; default 5 with `--diag-every 1` added to those 7: they pass.
1. Tests that rely on K = 1 (replaces the examples of F4, which were partly wrong: lines 231 and 354 already pass
   `--diag-every` explicitly, and `test_klsoap.py` 482 was missing): `test_diagnostics.py`
   `test_t1_unchanged_computation` [adamw, muon, soap] (call at 213, current-code side only, as `aux`),
   `test_t6_soap_first_update` (378), `test_t7_adamw_decay_split` (408); `test_klsoap.py`
   `test_t12_clamp_fraction_logged` (482), `test_t13_diagnostics` (504). `--diag-every 1` is added, assertions
   unchanged.
2. Not changed (they pass with K = 5 and keep their meaning): `test_klsoap.py::test_t10` and
   `test_preflight_provenance.py::test_t10` (old copy K = 1, new code K = 5; they compare losses and state, which K
   does not change, spec 0-4 T2); `test_diagnostics.py::test_t15_float32_norms_suffice` (its tensors come from hooks
   around `opt.step()`, `tests/test_diagnostics.py` 118-141, not from the diagnostic steps; checked by Claude).
3. No test asserts the old help or error text (`test_train_run_identity.py` 108-109 checks `SystemExit` only).
4. The new help text takes two lines (120-column limit). Sec. 5-2 then reads: old lines 937, 992-993, 1014 = new
   lines 937, 992-994, 1015. Accepted.
5. New tests in `tests/test_pre_p2_fixes.py`. T1: adamw, role test, `--log-every 3 --max-steps 12`, no
   `--diag-every`: `diag/...` keys at steps 6 and 12 only (the intervals (3, 6] and (9, 12] hold steps 5 and 10),
   not at 3 and 9; ledger `diag_every: 5`. T3: `parse_args(["--help"])` output with whitespace normalised; the error
   text with `--experiment exp1`; the report also shows `python scripts/train.py --help`. Accepted.
6. Resume: `diag_every` is not in `RESUME_MAY_DIFFER`, so a checkpoint written with K = 1 (P1, P1b) resumes only with
   `--diag-every 1`; otherwise the run stops with a RuntimeError before training. Safe; not changed in this spec.
7. The P1 and P1b job scripts relied on the default K = 1 (`p1_j1_correctness` through `check_correctness.py`,
   `p1_j2` r1/r2, `p1b_s1_j1`-`j4`, `p1b_s2_j1`). After this spec they would run with K = 5 if resubmitted unchanged:
   same training computation, different diagnostics and step times. The scripts and records stay as they are
   (sec. 2); a rerun that must reproduce them passes `--diag-every 1` (recorded in notebook 2026-10-15).
8. `notebook/TEMPLATE.md` Ledger row keeps "(N records added)" (one record = one file).

## 7. Out of scope (later, recorded so they are not lost)
- From spec 0-7 sec. 7 and handoff 2026-10-13 sec. 7, not needed for P2 (checked against `train.py` on 2026-10-15,
  user's decision to defer): W&B `tags` argument (tags can be added after a run); refresh step indices in the ledger
  (they follow from `step % precondition_frequency`, and the refresh timing fields exist); the duplicate save at a cap
  stop (only cap-stopped runs, cost only time and disk).
- `p1_check.py` W&B rows without `train/loss` (separate spec, when next needed).
- `check_correctness.py` run names and W&B group format; `--eval-divisions` vs the fixed 200 moment points.
- Moving common code into `soapcbs/`; `scripts/branch.py` (protocol sec. 9C).
- `soap_sources.json` contains the full `kl_opt.py`: decide before the repository is made public.
- For the P2 design (not code): with K = 5 the diagnostic steps are 20% of the steps, so `step_time_p90_s` may be set
  by diagnostic and refresh steps 【推測】; the P2 pre-registration states how p90 is read.
