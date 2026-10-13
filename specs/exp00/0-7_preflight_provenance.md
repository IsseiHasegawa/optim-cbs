# spec 0-7: pre-pilot fixes — checks before the data load, run provenance, Muon aux LR, check_correctness

- Status: 【決定】 2026-10-12 (written by Claude, approved by the user: commit 67ef217; Q1 and Q2 settled before the
  text was written; implementation-plan review and the added sec. 3.3-6 in sec. 6a).
- Why now: the pre-pilot readiness check of 2026-10-12 (independent reviewer ①, Mac run ②, Bridges-2 check ③).
  The user decided to fix, before P1, everything that affects a P1 verdict, a P1 record, or a condition that would
  otherwise change between pilot phases, so that P1-P6 run on one commit.
- Rule added with this spec: if the code changes after P1 has started, the P1 checks that the change can affect
  are repeated on the new commit and the repetition is recorded in the notebook.
- Decisions implemented: handoff D7-3 (one LR multiplier for all groups; Muon aux/Muon ratio 0.015), protocol
  sec. 6.1 (correctness checks), sec. 13.2-13.3 (no compute spent on a run that must stop), sec. 14 (code version,
  code diff, optimizer settings, routing, environment).
- Branch: `feat/0-7-preflight-provenance`, from `main` (`e760e9e`).
- Implementer: Claude Code. Reviewer before any job: Claude (chat).

## 1. Facts this spec relies on (main `e760e9e`)

| # | Fact | Where |
|---|---|---|
| F1 | `git_commit()` sends stderr to DEVNULL; a non-zero exit gives `None` (the run stops at the required-field check, after the data load); exit 0 with empty stdout gives `""` and the run continues with a wrong record; a dirty tree only appends `-dirty` | `train.py` 681-689, called at 1084 |
| F2 | On Bridges-2 `/jet` (Lustre), git printed "Interrupted system call" errors and still exited 0 (2 of 3 progress-on clones, 2026-10-12) | notebook 2026-10-12 (to be added) |
| F3 | No CUDA: the run silently continues on the CPU (`gpu_model "cpu"` passes the required-field check) | `train.py` 1001, 1088-1089 |
| F4 | `train.bin` is read (`--data-in-memory`, 14 GB) before: the step/data-amount checks that need S, the optimizer imports and SHA checks, the run_id check | `train.py` 1031-1049, 1122-1128 |
| F5 | Muon aux AdamW LR is the fixed `--aux-lr` (default 3e-4); the LR schedule then scales it, but changing `--lr` does not | `train.py` 87, 357-361, 920 |
| F6 | TF32 is on whenever `--deterministic` is off; not recorded | `train.py` 1009-1010 |
| F7 | `MUON_COMMIT` is recorded as a string, never checked against the installed package. Bridges-2 `direct_url.json`: commit `f98f1cacc0263b04290753e32be8d498c1efc806` (③, 2026-10-12) | `train.py` 59, 388 |
| F8 | The ledger keeps only `optimizer_config_hash`; the settings, the routing table and `klsoap_settings` are only in W&B | `train.py` 1093, 1136-1140; ② R3 |
| F9 | `check_correctness.py`: `rel_diff_lists` divides the largest difference by the largest \|value\| over all tensors (weights and optimizer state). KL-SOAP's `eigen_sqrt_inv` can reach 384-1152 | `check_correctness.py` 57-61; `kl_opt.py` 118; ② R2: den 4.689 after 40 steps |
| F10 | `check_correctness.py` zips `--optimizers` with `--lrs` (silent truncation); sets deterministic mode in the parent without `CUBLAS_WORKSPACE_CONFIG`; `--out-dir` defaults to `correctness_out` in the cwd (not git-ignored); `--data-dir` falls through to the 14 GB default | `check_correctness.py` 83-85, 110-117, 126 |
| F11 | `pytest -q` from the repository root collects `scripts/gpu_smoke_test.py` (fails without CUDA) and `wandb_test.py` (creates W&B runs on import) | ② R1 |

## 2. What must NOT change

- Everything specs 0-2 to 0-6 protect: run_id format, ledger fields and their meaning (fields are only added),
  LR schedule, evaluation, diagnostics, routing, KL-SOAP composite, `kl_opt.py` (never modified or committed).
- Numerics: AdamW, SOAP and KL-SOAP runs compute exactly what they compute at `e760e9e`. Muon runs at `--lr 0.02`
  compute exactly the same (`0.02 * 0.015 == 3e-4` in IEEE double, checked on the Mac); at another `--lr` the aux LR
  now follows `--lr` (sec. 3.4).
- Roles `test` keep working on the Mac CPU with a dirty tree (development and `check_correctness.py`).

## 3. Changes

### 3.1 Run provenance read first and checked (Q1; F1, F2)
1. The first thing `train()` does (before reading a resume checkpoint, the manifest or any data) is to read the
   code version: `git -C REPO --no-optional-locks rev-parse HEAD` and `git -C REPO --no-optional-locks status
   --porcelain`, each with a timeout of 120 s, stdout and stderr captured.
2. The run stops (before any data is read; no ledger record) with a message that includes git's stderr if any of:
   the exit code is not 0; stderr is not empty (fail closed: on `/jet` git reported errors with exit 0); the timeout
   is reached; the commit is not 40 lowercase hex characters.
3. Dirty tree (status output not empty): role `test` continues and records `<commit>-dirty` as now; **every other
   role stops** (Q1 a). With this rule a run of a non-test role always ran committed code, which is the code diff
   protocol sec. 14 asks for (an empty diff).
4. The value is used for `protocol_revision` as now (the git calls are not repeated after the data load).

### 3.2 CUDA required except for role `test` (F3)
- If `torch.cuda.is_available()` is false and the role is not `test`, stop before any data is read.

### 3.3 Checks before the data load (F4)
Before `TokenStream(..., in_memory=args.data_in_memory)` reads `train.bin`, run every check that can fail without it:
1. manifest checks (as now);
2. `n_seq` from the file size: `(size_bytes // 2 - 1) // seq_len` (equal to `TokenStream.n_seq`; asserted after
   the load);
3. the model's parameter count P (build the model as now, or count without allocating; P must equal the value
   used after the load), S and K, `check_schedule`, `check_data_amount` with that `n_seq`;
4. building the optimizer's imports and their pinned-version checks: SOAP SHA (as now), KL-SOAP SHA (as now),
   Muon commit (3.6);
5. the ledger file for this run_id must not exist (the exclusive create later stays as the final guard);
6. `--cap-gpu-hours` must be finite and > 0 (readiness 5-4: nan or inf disables the cap). `--est-gpu-hours` is not
   checked (it is only recorded; `tests/test_diagnostics.py:723` passes nan on purpose).
Order inside the existing code is free; the test (T3) is that each of these failures raises before `train.bin` is
read.

### 3.4 Muon aux LR tied to `--lr` (Q2 a; F5; D7-3)
1. `--aux-lr` is removed. New `--aux-lr-ratio` (default `0.015`, source: KellerJordan/Muon README at f98f1ca usage
   example, 3e-4 / 0.02). The aux AdamW group's LR is `args.lr * args.aux_lr_ratio`.
2. `optimizer_config` records `aux_lr_ratio` and the resulting `aux_lr`; the routing table's aux rows show the
   resulting LR.
3. Checkpoints written before this spec carry `aux_lr` and are refused by `--resume` (argument mismatch). None of them
   is needed.

### 3.5 TF32 recorded (F6)
- `env` gains `tf32_matmul` and `tf32_cudnn`: the values of `torch.backends.cuda.matmul.allow_tf32` and
  `torch.backends.cudnn.allow_tf32` after `train()` sets them. Behaviour unchanged (whether to change it is a P1
  design decision).

### 3.6 Muon commit checked (F7)
- When `--optimizer muon`: read `direct_url.json` of the `muon-optimizer` distribution; its
  `vcs_info.commit_id` must equal `MUON_COMMIT`, else stop (before the data load) naming both values.
- `env` gains `muon_commit` (the installed commit, or null if the package is absent) for every run.

### 3.7 Settings in the ledger (F8; protocol sec. 14)
- The ledger record gains `optimizer_config` (the full dict whose hash is `optimizer_config_hash`; the hash is
  unchanged and must equal `sha256_json(optimizer_config)`) and `routing` (the routing table as built by
  `build_optimizer`). `klsoap_settings` is inside `optimizer_config` for klsoap runs.

### 3.8 `scripts/check_correctness.py` (F9, F10)
1. Per-tensor relative difference: for each tensor pair `d_i = max|a_i - b_i| / max|a_i|` (if `max|a_i| < 1e-12`,
   `d_i = max|a_i - b_i|`); `resume_diff`, `noise_floor` and `grad_accum_diff` are `max_i d_i`. The pass rule is
   unchanged in form: `resume_diff <= max(10 * noise_floor, --abs-tol)`, `grad_accum_diff <= --grad-tol`.
   Each tensor is named (`model.<name>` / `opt.<param name>.<state key>[<index>]`); the row reports the name of the
   largest `d_i` for resume and noise, and keeps the old global value as `resume_diff_global_info` (not a criterion).
2. `len(--optimizers) != len(--lrs)`: exit with an error before any run.
3. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` in the parent process (if not already set) before deterministic mode.
4. `--out-dir` has no default (required). `--data-dir` must be given in the pass-through arguments; if absent, exit
   with an error before any run.

### 3.9 pytest collection (F11)
- Add `pytest.ini` at the repository root with `testpaths = tests`.

## 4. Tests (CPU, Mac, no network, no W&B)

| # | What | How |
|---|---|---|
| T1 | 3.1 | Fake git (monkeypatched subprocess): non-zero exit, exit 0 with stderr, empty stdout, non-hex commit, timeout -> each stops before `train.bin` is read; dirty + role `pilot` stops; dirty + role `test` records `-dirty`; clean records the commit |
| T2 | 3.2 | Role `pilot` on CPU stops before the data load; role `test` on CPU runs |
| T3 | 3.3 | Each of: schedule violation, data amount too small (n_seq from size), kl_opt.py missing or wrong SHA, Muon commit mismatch, existing ledger file, `--cap-gpu-hours` nan / inf / 0 -> raises before `train.bin` is read (instrument the read). `n_seq` from size equals `TokenStream.n_seq` on the tiny data |
| T4 | 3.4 | Muon `--lr 0.02`: aux group LR within 1 ulp of 3e-4; `--lr 0.04`: aux LR 6e-4 (same tolerance); `--aux-lr` is rejected by the parser; `optimizer_config` has `aux_lr_ratio` and `aux_lr`; a checkpoint with `aux_lr` in its args is refused by `--resume` |
| T5 | 3.5 | `env.tf32_matmul` / `env.tf32_cudnn` exist and equal the torch flags, deterministic on and off |
| T6 | 3.6 | Installed commit equal -> runs; mismatch or missing (monkeypatched metadata) -> stops before the data load; `env.muon_commit` present for every method |
| T7 | 3.7 | Ledger has `optimizer_config` and `routing`; `sha256_json(optimizer_config) == optimizer_config_hash`; klsoap record contains `klsoap_settings` |
| T8 | 3.8 | Synthetic tensors: a large-valued tensor (values ~1000) identical, a small one (~0.02) shifted by 1e-4 -> per-tensor metric about 5e-3 and named; the old global metric about 1e-7. Length mismatch exits before any run. Missing `--data-dir` or `--out-dir` exits before any run. `CUBLAS_WORKSPACE_CONFIG` set in the parent |
| T9 | 3.9 | `pytest --collect-only -q` from the root collects only `tests/` |
| T10 | 2 | AdamW, SOAP and KL-SOAP: weights and optimizer state after a few fp32 deterministic steps equal those at `e760e9e` (same procedure as spec 0-6 T10); Muon (`--lr 0.02`) exactly equal too |
| T11 | all | Full suite: all earlier tests pass (adapted only where they use `--aux-lr` or the old `git_commit` behaviour; each adaptation listed in the report) |

## 5. Acceptance
1. `pytest -q` from the root: all pass; the only skip is the known V3 compiled test (Mac).
2. `git diff --stat` touches only `scripts/train.py`, `scripts/check_correctness.py`, `pytest.ini`, test files, and
   this spec (review notes).
3. Claude Code reports: changed files, pytest result, `git diff --stat`, each adapted earlier test and why.
4. After the merge, the Mac run ② is repeated on the new commit: R1, R2 (4 optimizers), R3 (4 optimizers, role
   `test` because of 3.2). Then Bridges-2: `git pull -q`, `git fsck --no-progress`, `git log -1`, and the two git
   calls of sec. 3.1 run by hand on the login node with stderr captured: stderr must be empty (sec. 3.1-2 applies to
   every role, including the role `test` runs of `check_correctness.py` in P1).

## 6. Questions settled (user, 2026-10-12)
- Q1 dirty tree: a — stop for every role except `test`.
- Q2 Muon aux LR: a — `--aux-lr-ratio` (default 0.015) only; `--aux-lr` removed.

## 6a. Implementation-plan review (Claude, 2026-10-12; answers to Claude Code's questions)
1. The spec is approved (the user committed it as 67ef217); Status set to 【決定】.
2. Earlier tests of non-test roles (7 functions): a fixture in `tests/conftest.py` that replaces
   `read_code_version` with a clean fixed commit and `require_cuda` with a no-op, attached explicitly (not autouse)
   to exactly those functions; nothing in `train.py` changes for tests. The report lists the 7 functions.
3. Row fields: `resume_diff_tensor`, `noise_floor_tensor`, `grad_accum_diff_tensor`, `resume_diff_global_info`.
4. Optimizer-state names: `check_correctness.py` builds the model and the optimizer once per optimizer **on the
   CPU** and maps `param_groups` order to names; it checks that the number and the shapes of the named tensors equal
   the checkpoint's, and stops otherwise. `build_optimizer` is not changed for this.
5. Muon in T10 and in the earlier comparisons: exact equality (`--lr 0.02`; earlier tests at `--lr 1e-3` pass
   `--aux-lr-ratio 0.3` on the new side only, `1e-3 * 0.3 == 3e-4`).
6. Sec. 3.1-2 (stop on any stderr) applies to every role, including `test`. Bridges-2 is checked after the merge
   (sec. 5.4).
7. `tests/conftest.py` counts as a test file for sec. 5.2.
8. Added by the user's decision (2026-10-12): sec. 3.3-6 (`--cap-gpu-hours` finite and > 0) and its test in T3.

## 7. Out of scope (later, recorded so they are not lost)
- Documentation drift: `notebook/TEMPLATE.md` (old data path, `runs.jsonl`, `--cap-su`, `soapcbs/`),
  `CLAUDE.md` (`runs.jsonl`, `soapcbs/`), spec 0-6 sec. 3.2.2 wording vs 3.2.4, notebook 10-12 "PR" wording.
- W&B tags argument; refresh step indices in the ledger; duplicate save at a cap stop; `check_correctness.py` run
  names and W&B group format; `--eval-divisions` vs the fixed 200 moment points.
- Slurm time limit vs `--cap-gpu-hours` (readiness 5-3): handled in the pilot sbatch (notebook 2026-09-29 plan A);
  the common launcher stays open.
