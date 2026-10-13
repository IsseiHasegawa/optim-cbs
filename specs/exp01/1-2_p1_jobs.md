# spec 1-2: P1 job scripts (J1 correctness, J2 GPU paths)

- Status: 【決定】 2026-10-13 (written by Claude in the chat; the six items first marked 【提案】 — DRY_RUN, default
  ledger for J1's children, `--est-gpu-hours 0.05`, J2 continues after a failed run, C1-C4 by hand, analysis script
  as spec 1-3 — approved by the user the same day). The rest restates the P1 pre-registration.
- Why: P1 of the pilot (protocol sec. 6.1 and the GPU-only checks), pre-registered in
  `experiments/exp01_pilot/README.md` (commit `cad85c0`, branch `feat/1-2-p1-jobs`). This spec turns the
  pre-registered settings into two sbatch files. It does not change any setting or criterion of the README; if the
  implementation shows that one must change, Claude Code stops and asks (CLAUDE.md sec. 9).
- Branch: `feat/1-2-p1-jobs` (same branch as the pre-registration; decided 2026-10-13, option a).
- Implementer: Claude Code. Reviewer before any job: Claude (chat). No job is submitted by this spec.

## 1. Facts this spec relies on (main `2cbc84a`)

| # | Fact | Where |
|---|---|---|
| F1 | Existing job scripts: `GPU-shared`, `--gpus=h100-80:1`, `--output=logs/%x-%j.out` (`logs/` is gitignored), `set -euo pipefail`, `cd "$SLURM_SUBMIT_DIR"`, repository-root check, `WANDB_DIR=$PROJECT/wandb`, `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv` | `checks/check3_repro/prod_repeat.sbatch`, `experiments/exp00_setup/prepare_data_7B.sbatch` |
| F2 | `train.py` defaults: ledger `$PROJECT/ledger/runs`, checkpoints `$PROJECT/checkpoints`, data `$PROJECT/data/fineweb_edu_gpt2_7B` (so `--data-dir` must be given for `test_small`) | `train.py` 945, 951, 1000 |
| F3 | `train.py` itself stops, before reading `train.bin`, on: a dirty tree (roles other than `test`), no CUDA, git stderr, missing or wrong `kl_opt.py`, Muon commit mismatch, an existing ledger file | spec 0-7 |
| F4 | `--run-tag` exists for two runs of one configuration in one job; run_id = run name + `_j<job>` + `_<tag>` | `train.py` 938, 1051 |
| F5 | `third_party/kl_opt.py` is gitignored and fetched per machine by `scripts/fetch_kl_opt.py` (SHA-256 checked). The Bridges-2 clone was replaced on 2026-10-12; whether `kl_opt.py` is present there is 【未確認】 | `.gitignore`, `fetch_kl_opt.py`, notebook 2026-10-12 |
| F6 | `check_correctness.py` (after spec 1-1): `--child-cap-gpu-hours`, summary W&B run in the group given by `--wandb-group`; children are role `test`, FP32, deterministic, no compile; `--out-dir` and `--data-dir` required | `check_correctness.py` |
| F7 | `test_small`: train 1,965 sequences, dev 98 sequences (2026-10-13, login014) | README "Open before submission" |

## 2. What must NOT change
- No Python file is changed by this spec (`train.py`, `check_correctness.py`, tests). Only the two sbatch files
  are added (and review notes in this spec).
- Every setting and criterion of the P1 pre-registration (README, `cad85c0`).

## 3. Files

### 3.1 Common to both files
1. Header: `--partition=GPU-shared`, `--gpus=h100-80:1`, `--output=logs/%x-%j.out`; job names `exp01-P1-J1` and
   `exp01-P1-J2`; `--time` 01:15:00 (J1) and 02:45:00 (J2).
2. `set -euo pipefail`; `cd "$SLURM_SUBMIT_DIR"`; stop unless `scripts/train.py` exists (repository root).
3. `export WANDB_DIR=$PROJECT/wandb` and `mkdir -p` it.
4. Print once: job id, host, `git --no-optional-locks rev-parse HEAD`, the `nvidia-smi` line of F1.
5. Stop before any run if `git --no-optional-locks status --porcelain` prints anything (both jobs; J1's children
   would accept a dirty tree as role `test`, but the P1 record must name one clean commit).
6. Stop before any run if `third_party/kl_opt.py` is missing (the SHA-256 check stays in `train.py`).
7. `PY=$PROJECT/envs/soap/bin/python`; `DATA=$PROJECT/data/test_small`; group `exp01-pilot-P1-r1`.
8. 【決定】 `DRY_RUN=1` prints every command instead of running it (and skips the `nvidia-smi` line), so the commands
   can be reviewed on the Mac before submitting. Without `DRY_RUN` the behaviour is as written.

### 3.2 `experiments/exp01_pilot/p1_j1_correctness.sbatch` (check 1-A)
One command:
```
$PY scripts/check_correctness.py --out-dir "$PROJECT/exp01/P1/j1_$SLURM_JOB_ID" \
  --optimizers adamw soap muon klsoap --lrs 1e-3 3e-3 0.02 3e-3 \
  --k 15 --global-batch 16 --micro-batch 16 --child-cap-gpu-hours 0.05 \
  --data-dir "$DATA" --experiment exp01 --wandb-group exp01-pilot-P1-r1
```
- Stop before running if the out-dir already exists (never overwrite).
- Child ledger records go to the default ledger (F2) with role `test` 【決定: default ledger, not a separate one】.
- The exit code of `check_correctness.py` (0 = all passed, 1 = a check failed) is the job's exit code.

### 3.3 `experiments/exp01_pilot/p1_j2_gpu_paths.sbatch` (checks 1-B, 1-C, 1-D)
Common arguments of the 10 runs:
```
--experiment exp01 --role pilot --seed 101 --seed-role development --wandb-group exp01-pilot-P1-r1
--data-dir "$DATA" --global-batch 16 --micro-batch 16 --max-steps 100 --horizon-ot 1 --eval-divisions 2000
--warmup-steps 20 --save-final --cap-gpu-hours 0.25 --est-gpu-hours 0.05
```
- 【決定】 `--est-gpu-hours 0.05` (3 min per run: cold start up to ~0.14 h for the first run, ~1-2 min later).
- Precision, compile, TF32, `--diag-every 1`, `--measure-skip 20`, `--log-every 10`, `--eval-seqs 256`
  (= 98 on `test_small`), ledger and checkpoint directories: `train.py` defaults (not repeated in the file).
- Per run, in this order (README, decided): 

| # | `--optimizer` | `--lr` | `--run-tag` | extra |
|---|---|---|---|---|
| 1 | adamw | 1e-3 | r1 | |
| 2 | adamw | 1e-3 | nodiag | `--diag-every 0` |
| 3 | adamw | 1e-3 | r2 | |
| 4 | soap | 3e-3 | r1 | |
| 5 | soap | 3e-3 | r2 | |
| 6 | muon | 0.02 | r1 | |
| 7 | muon | 0.02 | r2 | |
| 8 | klsoap | 3e-3 | r1 | |
| 9 | klsoap | 3e-3 | nodiag | `--diag-every 0` |
| 10 | klsoap | 3e-3 | r2 | |

- 【決定】 A failed run does not stop the job: each run's exit code is printed as `run <n> <run-tag> <optimizer>
  exit <code>`, the remaining runs continue (each is independent; protocol sec. 13.3 stops the failing cell), and
  the job exits 1 if any run exited non-zero. Reason: one failing method should not hide the GPU-path results of
  the others in the same job. (`set -e` must not end the job at the first failure.)

## 4. Checks by Claude Code (Mac; no Slurm, no GPU)

| # | What | How |
|---|---|---|
| C1 | syntax | `bash -n` on both files |
| C2 | commands | with `DRY_RUN=1`, `SLURM_SUBMIT_DIR=<repo>`, `SLURM_JOB_ID=0`, `PROJECT=<tmp dir>`: the printed J1 command equals sec. 3.2; the 10 printed J2 commands are, in order, the table of sec. 3.3 with the common arguments; no other argument appears |
| C3 | stops | with `DRY_RUN=1`: an untracked file in the tree -> stops before any command; `third_party/kl_opt.py` absent -> stops; J1 out-dir present -> stops |
| C4 | argument parsing | each of the 11 command lines (J1 and the 10 J2 runs) is accepted by the argument parser: `train.parse_args` for J2 and `check_correctness.py`'s parser up to the first child run for J1 (monkeypatched, no run), as in spec 1-1 T3 |
| C5 | nothing else changed | `git diff --stat main` lists only the two sbatch files, this spec, and the pre-registration commit `cad85c0` |
C1-C4 are run by hand (not added to `tests/`), and their output is pasted into the report 【決定】.

## 5. Acceptance
1. C1-C5 pass; Claude Code reports the outputs, the full text of both files, and `git diff --stat main`.
2. Claude (chat) reviews the files against the README line by line before any submission (CLAUDE.md sec. 2 step 4).
3. Before submitting (step 7, not part of this spec): `git pull -q` on Bridges-2, `git fsck --no-progress`,
   `git log -1`; `third_party/kl_opt.py` present with the pinned SHA-256 (fetched if missing); no job running from
   `~/soap-cbs`; budget layer 1; then the announcement "これからpilotのフェーズに入る" and the user's consent.

## 5a. Implementation review (Claude, 2026-10-13; decisions by the user the same day)
Reviewed against Claude Code's report and the files in the working tree of `feat/1-2-p1-jobs` (`042da04` + the two
untracked sbatch files).
1. Both files match sec. 3.2 and 3.3 and the README (J1 command; J2 common arguments, order, LRs, tags,
   `--diag-every 0` only for the two nodiag runs; `--time`, caps, output path). C1-C5 passed (Claude Code's report).
   C2-C4 were run in a temporary clone at `042da04` with the two files copied in (identical by `cmp`), because in the
   real tree the untracked sbatch files themselves make the clean-tree check stop — the check working as intended.
   The text pasted into the chat had lost lines (no `--output` in J1, no `COMMIT=` and `fi` in J2); the files on
   the Mac have them (J1 line 6, J2 lines 26 and 41).
2. Details proposed by Claude Code, approved:
   - git output is assigned to a variable before it is tested, so a failing git stops the job (`set -e`) instead of
     being read as a clean tree;
   - any non-empty `DRY_RUN` means print only;
   - a failing `nvidia-smi` stops the job, as in the existing sbatch files;
   - only constructs that work in the Mac's bash 3.2 and in bash 4 or later.
3. Note for submission (step 7): `sbatch` passes the submitting shell's environment (`--export=ALL`); a `DRY_RUN`
   left in that shell would make the job print and exit 0. The submit command starts with `unset DRY_RUN`.
4. Found while reviewing, fixed in the same branch: the README Status line committed in `cad85c0` still read
   "DRAFT ... Not committed yet." (Claude copied the file before editing the line). Decision a: correct only the
   Status line in a later commit; settings and criteria unchanged since `cad85c0`.

## 6. Out of scope
- The analysis script that applies the P1 criteria to the ledger, W&B and checkpoints (1-B 1-6, 1-C 1-3, 1-D):
  a separate item, written before the results are looked at 【決定: spec 1-3, while the jobs wait or run】.
- Changing the `exp02` examples (the user's reminder; handoff 2026-10-13 sec. 7).
