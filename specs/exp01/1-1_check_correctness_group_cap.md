# spec 1-1: check_correctness.py — W&B group from the run's group, child-run cap as an argument

- Status: 【決定】 2026-10-13 (written by Claude in the chat; the user chose option X and approved this text on
  2026-10-13; committed by the user on branch `feat/1-1-check-correctness-group-cap`).
- Why now: P1 check 1-A (protocol sec. 6.1) runs `scripts/check_correctness.py` on the H100 (job J1,
  `experiments/exp01_pilot/README.md`). Two of its fixed values break project rules. A code change after P1 has
  started would repeat the affected P1 checks (handoff 2026-10-13 sec. 4), so the fix comes before P1.
- Rules implemented: CLAUDE.md sec. 5 (the experiment id matches in folder, W&B group, ledger and branch);
  the project instruction "experiment logs go to W&B"; handoff 2026-10-13 sec. 6 (a run's GPU-hour cap well below
  the job's `--time`; plan A of 2026-09-29).
- Branch: `feat/1-1-check-correctness-group-cap`, from `main` (`dc57440`). Merge with `git merge --no-ff`.
- Implementer: Claude Code. Reviewer before any job: Claude (chat).

## 1. Facts this spec relies on (main `dc57440`)

| # | Fact | Where |
|---|---|---|
| F1 | The summary W&B run uses the fixed group `"correctness"` and the name `correctness_<stamp>`; `job_type="test"` | `check_correctness.py` 222-228 |
| F2 | The child runs get `--no-wandb`; `--experiment` and `--wandb-group` reach them only through the passthrough arguments (train.py requires both, even with `--no-wandb`) | `check_correctness.py` 144, 164, 182; `train.py` 937, 947 |
| F3 | Every child run gets the fixed `--cap-gpu-hours 0.5`. One call makes 5 child runs per optimizer: 20 runs, 10 GPU-hours of caps for 4 optimizers | `check_correctness.py` 180, 186-192 |
| F4 | A child run killed by Slurm leaves its ledger file with status `"running"` | `train.py` 21, 1204 |
| F5 | `train.py` already builds the Slurm suffix `_j<job>[_a<task>]` (`_local<time>` outside Slurm) | `train.py` 1051 `run_id_suffix` |
| F6 | spec 0-7 sec. 7 listed "check_correctness.py run names and W&B group format" as out of scope for later | spec 0-7 sec. 7 |

## 2. What must NOT change

- The computation and the criteria of every check (resume, accumulation, learning), the row fields and the
  summary JSON fields (fields are only added), the child-run arguments other than the cap value.
- The default behaviour: without the new argument the child cap stays 0.5; with `--no-wandb` nothing goes to W&B.
- `train.py`, `kl_opt.py`, `soap.py`: not touched.

## 3. Changes (both in `scripts/check_correctness.py`)

### 3.1 Summary W&B run in the run's own group (F1, F2, F5, F6)
1. Read the value of `--wandb-group` from the passthrough arguments (`--wandb-group X` and `--wandb-group=X`).
   If it is missing, exit with an argument error **before any child run**, with or without `--no-wandb`
   (the children need it anyway).
2. The summary run: `group=<that value>`, `name=<that value>_correctness<suffix>` with `<suffix>` from
   `train.run_id_suffix(None)` (e.g. `exp01-pilot-P1-r1_correctness_j12345678`), `job_type="test"` (the children's
   ledger role; CLAUDE.md sec. 5). Entity and project unchanged.
3. The group value and the summary run name are added to `settings` in `correctness_summary.json`.

### 3.2 Child-run cap as an argument (F3, F4)
1. New argument `--child-cap-gpu-hours` (float, default 0.5 = the current value). It must be finite and > 0
   (same rule as `train.py --cap-gpu-hours`, spec 0-7 sec. 3.3-6); otherwise exit with an argument error before
   any child run.
2. Every child run gets `--cap-gpu-hours <that value>` instead of the fixed `0.5`.
3. The value is in `settings` (it is part of `vars(args)`).
4. Not in this spec: choosing the value. P1 job J1 passes 0.05 (decided 2026-10-13, README of exp01).

## 4. Tests (CPU, Mac, no network, no real W&B)

| # | What | How |
|---|---|---|
| T1 | 3.1-1 | No `--wandb-group` in the arguments: `SystemExit` before any child run (monkeypatch `run_train` to record calls; the list stays empty), with and without `--no-wandb` |
| T2 | 3.1-2, 3.1-3 | A fake `wandb` module in `sys.modules` records the `init` arguments; a tiny end-to-end call in the test process (1 optimizer, `--k 2`, tiny data as in spec 0-7 T8, both `--wandb-group exp00-t11 ...` and the `=` form): `group == "exp00-t11"`, `name == "exp00-t11_correctness" + suffix`, `job_type == "test"`; with `SLURM_JOB_ID=123` set, the suffix is `_j123`. The summary JSON `settings` has the group and the name |
| T3 | 3.2-1, 3.2-2 | Monkeypatched `run_train` captures the child arguments: default -> `--cap-gpu-hours 0.5` in every child; `--child-cap-gpu-hours 0.05` -> `0.05` in every child; no other child argument differs between the two calls |
| T4 | 3.2-1 | `--child-cap-gpu-hours` nan, inf, 0, -1: `SystemExit` before any child run |
| T5 | 2 | Full suite from the root: all earlier tests pass. The one adapted earlier test is in sec. 6a-1 (the earlier text "spec 0-7 T8 already passes `--wandb-group`" was true of `test_t8_named_rows_end_to_end` only); any other adaptation is listed with the reason |

## 5. Acceptance
1. `pytest -q` from the root: all pass; the only skip is the known V3 compiled test (Mac).
2. `git diff --stat main` touches only `scripts/check_correctness.py`, the new test file, `tests/test_preflight_provenance.py`
   (the adaptation of sec. 6a-1 only) and this spec (review notes).
3. Claude Code reports: changed files, pytest result, `git diff --stat main`, the child-argument lists of T3
   (default and 0.05), and the `init` arguments seen in T2.
4. After the merge: no Bridges-2 job for this spec. The change is first used by P1 job J1.

## 6. Questions
- None open. If the implementation needs a decision this spec does not cover, Claude Code stops and asks in its
  report (CLAUDE.md sec. 9).

## 6a. Implementation review (Claude, 2026-10-13; decisions by the user the same day)
Reviewed against the working tree of `feat/1-1-check-correctness-group-cap` (`9c8a81a` + uncommitted changes):
sec. 3.1, 3.2 and T1-T4 are implemented as written; the new tests fail on the `main` version of the script.
1. Earlier test `tests/test_preflight_provenance.py::test_t8_cublas_set_in_the_parent` (spec 0-7 T8) failed: its
   arguments have no `--wandb-group`, so sec. 3.1-1 now stops it before the first child run. Cause: the earlier T5
   text of this spec was wrong (only `test_t8_named_rows_end_to_end` passes `--wandb-group`). Decision **A**: add
   `"--experiment", "exp00", "--wandb-group", "exp00-t8"` to that test's arguments; its assertions do not change
   (it still checks that `CUBLAS_WORKSPACE_CONFIG` is set in the parent before the first child run). Rejected:
   B (put the new tests in the spec 0-7 test file), C (require `--wandb-group` only with W&B on; contradicts 3.1-1).
   `test_t8_argument_errors_before_any_run` is not changed: its four cases stop at earlier checks (LR count,
   `--data-dir`, `--out-dir`) and keep testing their own reasons.
2. Details proposed by Claude Code, approved:
   - settings fields are named `wandb_group` and `wandb_name`;
   - `--wandb-group` given last without a value is an argparse error, before any child run;
   - `--wandb-group=` (empty) is not checked here; the first child run stops in `train.py`'s argument check
     (group must start with `<experiment>-`), before any data is read;
   - T2 restores the torch deterministic/TF32 flags after the test (as spec 0-7 T5).

## 7. Out of scope (recorded so they are not lost)
- The `exp02` examples in CLAUDE.md sec. 5, spec 0-2, `train.py` (lines 937, 1014) and `eval_checkpoint.py`
  (line 12): the user's reminder of 2026-10-13, decided later (handoff 2026-10-13 sec. 7).
- Child-run names `check_<opt>_<name>_<stamp>` (not in the CLAUDE.md run-name form): they are role `test`, not in
  W&B; left as they are.
