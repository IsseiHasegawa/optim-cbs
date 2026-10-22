# spec 3-9 — P3-C7 GPU check, with save/resume in the decay

Status: decided (2026-10-21). The design was decided by the user at 16:56 EDT (sec. 0), the questions of sec. 8 at
17:33 EDT (all (a), as Claude recommended). Two independent reviewers checked draft v1 and one of them the changes of
v2 (findings applied; notebook 2026-10-21). The pre-registration is README "P3-C7 GPU check, with save/resume in the
decay: setup" (appended at the end of the README with this spec; "the README section"). Where both give a setting,
the README section rules (checklist of handoff 2026-10-15 sec. 4b, item 7; as spec 5-1 lines 7-8). The decision of
2026-10-20 called this check "track B item 1"; the user's name is "P3-C7 の確認（保存・再開を含む）". Drafted in the
chat as spec 3-2; numbered 3-9 because work item 3-2 is the P3 round-1 submission (`feat/3-2-p3-submission`; CLAUDE.md
sec. 3). Setup on `feat/3-9-p3c7-setup`, code on `feat/3-10-p3c7-code`. `scripts/` and `third_party/` are not changed
(equal to `f54abb7`).

## 0. Decisions (user, 2026-10-21 16:56 EDT, all as Claude recommended)
1. bf16, compile, `--deterministic` (the arguments of P1b B4).
2. B = 64 (micro-batch 32, two accumulation steps).
3. Job 2 (resume and repeat in another job), recorded only.
4. No measurement in the production (non-deterministic) setting.
5. A run without diagnostics (R2).
6. Branches that change B (protocol sec. 9C) are checked with the branch code, not here.
7. A difference in R1, R2 or R3 is a train.py finding: stop, report, investigate before P6 and sec. 9C. The P6
   checkpoint policy and whether sec. 9 / 10 use deterministic mode are decided in their own pre-registrations.
- Also in the approved explanation: a short job first (job 0); a self-test of the comparison (one ulp).

## 1. Facts (read in `1cce7ea`; the implementation plan checks each against the files)
| F | Fact | Source |
|---|---|---|
| F1 | `--deterministic` sets `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `use_deterministic_algorithms(True, warn_only=False)`, `cudnn.benchmark = False`, and TF32 off | `scripts/train.py` 1077-1082 |
| F2 | compile defaults to on with CUDA, before the resume argument check | train.py 1075-1076, 1084-1089 |
| F3 | `--resume`: every saved argument outside `RESUME_MAY_DIFFER` must be equal (run_id, run_tag, max_steps, resume, ckpt_dir, save_every, save_final, ledger_dir, est_gpu_hours, cap_gpu_hours, no_wandb, log_every, measure_skip, data_in_memory may differ); model, optimizer, step, tokens_seen, cursor and RNG are restored | train.py 80-83, 667-678, 1084-1089, 1136-1140 |
| F4 | a checkpoint holds model, optimizer, step, cursor, tokens_seen, rng (python, numpy, torch, cuda) and args | train.py 881-894, 896-903 |
| F5 | S = round(OT 20 P / (B L)), K = round(f S), exact, half to even; `check_schedule`: W + K <= S, `--max-steps < S` for roles pilot and test only | train.py 429-435, 453-464 |
| F6 | LR multiplier u / W in the warmup, 1, then m + (1 - m)(S - u) / K for u > S - K | train.py 438-445 |
| F7 | moment points: the token points (200), every planned save `range(save_every, max_steps, save_every)`, and `max_steps` with `--save-final` | train.py 1157-1163 |
| F8 | evaluation points: the token points with D = `--eval-divisions` | train.py 1149-1151 |
| F9 | `step_{step:07d}.pt` when `step % save_every == 0 and step < max_steps`; `final.pt` with `--save-final`; `grad_norms.npy` holds this process's updates only (ledger `grad_norms_first_step`); `eval_curve.jsonl` | train.py 1264-1277, 1349-1350, 660-664, 1147-1148 |
| F10 | SOAP and KL-SOAP skip update 1 (`SKIPPED_UPDATES`); a basis refresh when the state step (u - 1) is a multiple of 10 | train.py 113, 680-687; tests/test_klsoap.py 218-233 |
| F11 | `--diag-every 0` only for roles pilot and test; the moment reads stay | train.py 1033-1036, 572-581, 1297 |
| F12 | role pilot runs committed code only (a dirty tree stops the run) | train.py 713-740 |
| F13 | `--wandb-group` must start with `exp01-`; run name `{group}_{method}_B{B}_ot{OT:g}_s{seed}` | train.py 1016-1017, 1047-1049 |
| F14 | P2 production speed at B = 64 (tokens/s): AdamW 1.075e6, SOAP 0.709e6, Muon 0.891e6, KL-SOAP 0.685e6; startup 506-511 s (first run of a job), 12.5-28.1 s (others); final full-dev fp32 evaluation 25.0-27.1 s; point evaluation of 256 sequences 0.29-0.32 s; save 0.32-0.82 s | README 499-504, 518-523 |
| F15 | fp32 + `--deterministic` + no compile ran at 1.66-1.68 s per update at B = 256, ~7x slower than the production setting (old code, 【参考値】); runs resumed in another job on another node were identical (AdamW, SOAP) | notebook 2026-09-29 185-190, 219-231 |
| F16 | P1b B4 (`test_small`, B = 16, micro-batch 16, 100 updates, bf16, compile, `--deterministic`): the two runs of a pair in one job (SOAP and KL-SOAP) are bit-identical (weights and losses) | README 179-188, 278-281 |
| F17 | P1 1-A: resume difference 0 for all four methods (fp32, deterministic, no compile, `--horizon-ot 0`) | README 31, 132; scripts/check_correctness.py 146, 195 |
| F18 | the B = 64 LR rule: geometric mean of the B = 16 and 256 centre LRs; 6 significant digits as `p4_check.upper_lr` | README 658-659, 815-823; p4_check.py 536-538 |
| F19 | P5 reruns and s1 jobs are submitted before the P3-C7 code is pulled; no pull from the first P5 submission until P5 ends | README 1219-1221, 1299-1301, 1339-1341 |
| F20 | the pilot rule (125 SU) and its reserve (released when used, or when P5 and U at 8x end without a rerun); P4-c and candidate 2 only without the reserve | README 1169-1180 |

## 2. Values
Computed with the functions `horizon_steps`, `lr_multiplier` and `token_points` of train.py, taken from the source
with `ast` and run unchanged (torch is not installed in the review container); test T1 checks them by importing
train.py on the Mac.
- B = 64, L = 1024, P = 33,460,992, `--horizon-ot 0.04`: S = 408, K = 41; decay updates 368-408; multiplier 0.05 at
  u = 1, 1.0 at 20-367, 0.97561 at 368, 0.0 at 408. 26,738,688 tokens per full run.
- SOAP / KL-SOAP refreshes in the decay: 371, 381, 391, 401.
- Token points: 200 distinct updates; 208 updates are not token points.
- R1 `--save-every 25`: saves at 25, 50, ..., 400 (16); not token points: 50, 75, 150, 175, 250, 275, 350, 375; in the
  decay: 375 and 400, neither a refresh. R3 and R4 resume `step_0000375.pt` (between the refreshes 371 and 381) and run
  376-408.
- `--eval-divisions 20` (Q3 (a)): point evaluations at 21, 41, 62, 82, 102, 123, 143, 164, 184, 204, 225, 245, 266,
  286, 306, 327, 347, 368, 388, 408; R3 and R4 share 388 and 408 with R0 and R1.
- LR strings (F18): AdamW `0.001`, SOAP `0.00173205`, Muon `0.0109545`, KL-SOAP `0.00173205`.
- Cost (【推測】; F14, a deterministic slowdown of 2x-7x, 300 s for each comparison step): job 0 0.41-0.44 SU; job 1
  1.46-2.58 SU (0.73-1.29 h); job 2 0.86-1.25 SU; total 2.72-4.28 SU.
- Storage on Ocean: R1's 16 saves x 4 methods ~36 GB + the `final.pt` files ~13 GB (F14 sizes x runs; 【推測】).

## 3. Files (new; nothing else changes)
1. `experiments/exp01_pilot/p3c7_runs.py` (standard library; constants of sec. 2 checked against train.py's functions
   when train.py can be imported, as `p5_runs.py`): the run list (job, method, tag, kind, arguments, resume source),
   `rows <job>`, `budget <job>` (sec. 4); est per run = startup + 7x the production training time (F14) + evaluations
   + saves (Q6); cap = 1.5 x est; `--time` per job = the sum of the caps + 10 min for the comparison + 15 min.
2. `experiments/exp01_pilot/p3c7.sbatch <job> [<job 1 id>]` (job 0, 1 or 2; job 2 needs job 1's id for its paths):
   the checks of `p5_train.sbatch` (header, `set -euo pipefail`, repository root, job name `exp01-P3C7-j<job>`,
   `WANDB_DIR`, commit printed, `nvidia-smi`, clean tree, `kl_opt.py` present, `scripts/` and `third_party/` equal to
   `f54abb7`), then the runs in order; before each run `cmd <n> <tag> <command>`, after it `run <n> <tag> <method> exit
   <code>`; a failed run does not stop the job; a run whose resume source is missing prints `run <n> <tag> <method>
   skipped: no <path>`. Jobs 1 and 2 end with `p3c7_compare.py` on the compute node and `compare exit <code>`. DRY_RUN
   prints and creates nothing (for job 2 with a placeholder id when job 1 does not exist).
3. `experiments/exp01_pilot/p3c7_submit.sh <job>`: HEAD printed; clean tree; code check; refuses if
   `experiments/exp01_pilot/results/p5_verdict.json` is missing or not committed (P5 ended, F19; Q9), and if any
   `exp01-` job is in the queue in any state; job 2: job 1's id from sacct (refused unless job 1 has ended; DRY_RUN
   goes on with a placeholder); budget (sec. 4); `sbatch --job-name exp01-P3C7-j<job> --time <time>`. DRY_RUN as
   `p5_submit.sh`.
4. `experiments/exp01_pilot/p3c7_compare.py` (compute node; torch on the CPU): for each pair of the run list (job 1:
   R1-R0, R2-R0, R3-R1, R3-R0; job 2: R4-R1, R4-R0, R5-R0 with job 1's files), first checks that each file's saved
   arguments (run tag, `save_every`, `diag_every`, `resume`) match the run list (else exit 3); then compares every
   tensor of `model` and `optimizer` (nested, by name and index: keys, shape, dtype, max abs difference), `step`,
   `cursor`, `tokens_seen`, the torch and CUDA RNG states (the Python and numpy states recorded only); per pair: equal
   or not, the first differing item and its difference. The self-test (one tensor of a copy of R0 changed with
   `torch.nextafter`) must report a difference. Writes `$PROJECT/exp01/P3C7/compare_<jobid>.json` (never
   overwrites).
5. `experiments/exp01_pilot/p3c7_check.py` (Mac, on SHA-256 checked copies; no W&B): inputs per job, from an expected
   file list (ledgers, `eval_curve.jsonl`, `grad_norms.npy`, the compare JSON, the job log, `sacct.txt`); a missing
   file is a copy error (exit 3), not an incomplete run. Checks the cmd lines against the run list; compares the
   shared point evaluations, `final_val_loss_full_fp32` and the shared gradient norms (aligned by update with
   `grad_norms_first_step`) exactly; reads the compare JSON. Writes `results/p3c7_verdict.json`: per method the three
   criteria (pass / difference with its evidence / not determined), the records (R3-R0, R4, R5, tokens/s against F14,
   elapsed, SU). Exit 0 PASS; 1 a difference or not determined (the user decides); 3 no verdict (input or copy error,
   run-list mismatch, self-test failed, an existing output).
6. Tests `tests/test_p3c7_runs.py`, `tests/test_p3c7_jobs.py`, `tests/test_p3c7_check.py` (sec. 6).

## 4. Budget
- Before each submission (`p3c7_runs.py budget <job>`), from sacct: the use of every pilot job (60.43 for P1-P3 + 2 x
  the elapsed hours of every `exp01-P4-*`, `exp01-P5-*` and `exp01-P3C7-*` row, any state) + the expected use of this
  job and of this check's later jobs (7x, Q6) + the reserve of one rerun (3.9 SU) unless a P5 rerun is in sacct or P5
  has ended (F19, F20: the committed final `p5_verdict.json`) <= 125 SU. Printed with each term; refused if it fails.
  P4-c and the 1x knee candidate 2 are not planned work here (F20).
- If it fails (Q1 (a)): job 2 is not submitted; if job 1 does not fit, stop and the user decides (protocol sec. 13.3).
  The P5 rules are unchanged: the U-at-8x check counts this check as 1.0 SU (`p5_runs.py`).
- Budget layer 1 (spent + caps of the job + reserve 295 <= remaining) is printed for the user, as P5.

## 5. Order of work and acceptance
1. This spec, the README section and the notebook setup: independent review; the user's answers to sec. 8; committed
   on `feat/3-9-p3c7-setup` and merged into `main` before any job of this check (the commit date is the evidence).
2. Claude Code: implementation plan (checked against sec. 1-4) -> code and tests -> report -> review -> merge into
   `main`. Bridges-2 does not pull it before P5 has ended.
3. After P5 has ended (the final `p5_verdict.json` committed): Bridges-2 pull with no `exp01-` job in the queue, `git
   fsck`, code check, DRY_RUN of the three jobs -> the user's "P3-C7 に入る" -> job 0 -> its outputs read (the user's
   permission) -> job 1 -> copy (expected file list, SHA-256 manifest staged outside the repository or under `logs/`)
   -> permission -> `p3c7_check.py` -> if PASS, job 2 (Q8) -> copy -> permission -> `p3c7_check.py` with both jobs ->
   README "results" and notebook.
- Acceptance: pytest on the Mac (existing tests unchanged); `git diff --quiet f54abb7 -- scripts third_party`;
  DRY_RUN outputs of the three jobs reviewed.

## 6. Tests
| T | What |
|---|---|
| T1 | `p3c7_runs.py`: S, K, the decay updates, the refreshes, the token points, the saves off the token points and the evaluation points of sec. 2, from train.py imported in the test; the LR strings from the P3 centres with the F18 formula; est, cap and `--time` with 7x |
| T2 | `p3c7.sbatch` DRY_RUN for jobs 0, 1 and 2: the printed train.py commands equal a table written independently from the README section (order, method, tag, LR, `--save-every`, `--diag-every`, `--resume` path with job 1's id, `--max-steps`, `--ckpt-dir`, evaluation arguments, `--clip-norm` with all digits, `--deterministic`) |
| T3 | `p3c7_submit.sh` with stub Slurm and git: refusal without the committed `p5_verdict.json`, with an `exp01-` job in the queue (any state), a dirty tree, a code difference, a failed budget; job 2 before job 1 has ended; DRY_RUN of job 2 with a placeholder |
| T4 | `p3c7_compare.py` on synthetic state dicts: equal -> equal; a one-ulp change in one tensor of a nested optimizer state -> that tensor and its difference; a dtype, shape or key change -> different; the self-test; a file whose saved arguments do not match the run list -> exit 3 |
| T5 | `p3c7_check.py` on synthetic copies: all equal -> PASS; R1 differs -> exit 1 with the evidence; R3 differs from R0 but equals R1 -> resume passes, saves differ; a missing run -> not determined; a missing file -> exit 3; R5 differs -> recorded only; a cmd line that differs from the run list -> exit 3 |
| T6 | CPU, train.py unchanged: R0-R3 of the README section on the tiny model and the generator data of `tests/test_diagnostics.py` (fp32, `--deterministic`, `--no-compile`, a horizon with a decay, a resume inside the decay between two refreshes) are bit-identical for all four methods; a failure is a train.py finding: stop and report |

## 7. Where it runs
- `p3c7.sbatch` and `p3c7_compare.py` on a compute node (`$PROJECT/envs/soap`: torch, numpy; no new package);
  `p3c7_submit.sh` and `p3c7_runs.py` on a login node (no computation); `p3c7_check.py` on the Mac (`.venv`).

## 8. Questions for the user — decided 2026-10-21 17:33 EDT: Q1, Q3-Q9 all (a), as Claude recommended
- Q1 Budget, if a job does not fit the 125 SU rule: (a) 【推薦】 job 2 is not submitted; if job 1 does not fit, stop and
  the user decides (protocol sec. 13.3); the P5 rules stay as pre-registered, so U at 8x is judged with 1.0 SU for
  this check and keeps its place. (b) charge the resume parts (R3, job 2) to the "checkpoint and state intervention"
  row of protocol sec. 13.1.
- Q3 Point evaluations (not decided at 16:56): (a) 【推薦】 256 sequences, bf16, compile off, `--eval-divisions 20`
  (~6 s per run); (b) as P5: the whole dev set, bf16, compile on, 200 per run (~12 min per full run; ~+3.6 h, ~+7 SU
  in total, which does not fit the 125 SU rule after P5); (c) P5's whole-dev compiled evaluation with
  `--eval-divisions 20` (~+73 s per run, ~+0.6-1.1 SU). The evaluation does not change the training and is the same in
  every run (【推測】 for the costs).
- Q4 A resume in the constant phase too (R3c from R1's `step_0000200.pt`, about half a run per method, +0.2-0.4 SU):
  (a) 【推薦】 not added; (b) added.
- Q5 Where the checkpoints are compared: (a) 【推薦】 in the job (`p3c7_compare.py`; only the JSON is copied); (b) on
  the Mac (~13 GB of `final.pt` copied).
- Q6 Estimates, caps and `--time`: (a) 【推薦】 7x the production speed for est and the budget, cap = 1.5 x est (so a
  run is stopped only beyond ~10x); (b) 2x (cheaper requests, but a run may stop at its cap and be "not determined").
- Q7 The resume criterion: (a) 【推薦】 R3 = R1 (R3 continues R1, so the resume is judged apart from the saves; R3 = R0
  recorded); (b) R3 = R0 as in the explanation (a difference in R1 would then hide the resume result).
- Q8 Job 2: (a) 【推薦】 submitted only if job 1 passes; otherwise the user decides; (b) always.
- Q9 When the code is pulled: (a) 【推薦】 after the final P5 verdict `p5_verdict.json` is committed (no P5 job can
  still be needed; `p3c7_submit.sh` checks the file); (b) when the queue is empty after the last P5 job (a stage-2 rerun
  would then be impossible, F19).

## 9. Implementation-plan review (2026-10-21)
- Plan: Claude Code, received 20:08 EDT. F1-F20 and the sec. 2 values were reproduced on the Mac with train.py
  imported (the B4 row of F16 is README line 277, not 278). Reviewed by Claude (chat) and an independent reviewer (T);
  the timing check below used the P5 ledgers (read with the user's permission).
- Decided by the user (21:41 EDT, all as Claude recommended):
  - Q1 (a): the code is written in a git worktree `../soap-cbs-p3c7` on `feat/3-10-p3c7-code`, so that the P5 analysis
    in the main folder is not touched. Before any code: `third_party/kl_opt.py` (gitignored) copied and its SHA-256
    checked (442d743e...9c1a, the value train.py checks); the whole test suite run in the worktree with
    `-rs -p no:cacheprovider` (780 passed, 1 skipped expected, no skip naming kl_opt.py); `train.__file__` checked to
    be in the worktree. Files are committed by name; the merge is done in the main folder.
  - Q2 (a): R3 and R4 use `--save-every 25`, as R1, so that R3 differs from R1 only by the resume (both write
    `step_0000400.pt`; the moment read at 400 happens in both, 400 being a token point). +8 files, ~4.5 GB.
  - Q3 (a): job 0 runs R0's arguments with `--max-steps 40` (with `--save-final`); tags J0 and R0-R5; runs in method
    order. The cold start of each job is recorded from `import_s`, not assumed from the position (in P5 a first run on
    a node used by an earlier job of the user started warm: 30.9 s, `import_s` 1.9 s).
  - Q4 (a): outputs `results/p3c7_job0.json` (speed and the job-1 cap margin; it never changes the caps),
    `results/p3c7_verdict.json` (after job 1; the verdict) and `results/p3c7_job2.json` (after job 2; the records; job
    1 recomputed and compared with the committed verdict). This resolves the conflict of sec. 3.5 (one output, never
    overwritten) with sec. 5.3 (two analyses).
  - Q5 (a): the expected file list of a job comes from `p3c7_runs.py files`. On Bridges-2 the copy lists the present
    files in the manifest and the absent ones in `absent.txt`; on the Mac manifest and `absent.txt` together must
    equal the list exactly. An absent file makes its pairs not determined; a file missing from the copy is a copy
    error (exit 3).
  - Q6 (a): a submission that fits the 125 SU rule only without job 2 is made, and job 2 is printed as out of plan
    (sec. 8 Q1 (a)); the totals with and without job 2 are printed.
  - Q7 (D1): a pair whose saved arguments (run_id with the job id, run tag, `save_every`, `diag_every`, `resume`) do
    not match the run list is not determined (README section, "Criteria"); sec. 3.4's exit 3 for the whole job is
    replaced. Exit 3 stays for a failed self-test, a cmd line that differs from the run list, and a copy error.
  - Q8 (a): `p3c7_submit.sh` requires `results/p5_verdict.json` tracked and unchanged against HEAD, with `stage` 2 and
    `values.verdict` COMPLETE or FAIL (`p5_check.py` writes the final name only then), and prints its `line` and
    `commit`. Jobs 1 and 2 print reminders (job 0's outputs read; job 1 PASS) instead of refusing; the queue check
    already keeps the jobs apart.
  - Q9: (a) `p3c7_runs.py` is standard-library only and T1 checks it against train.py; (b) `--time` follows the sec.
    3.1 formula also for job 0 (00:47:00); (c) method order; (d) a job cut by Slurm leaves its comparisons not
    determined; (e) identity is the README's maximum absolute difference 0, with NaN at the same positions in both
    counted as 0 (the count recorded), NaN against a number a difference, +0 / -0 and equal infinities 0, and bit
    identity recorded separately; the same rules for JSON nulls; (f) default arguments are given explicitly; (g) the
    F14 constants are in the code and `results/` is not read; (h) the budget includes the 300 s comparison.
  - Cost model: F14 as in sec. 2 (startup + 7x the training time + evaluations + saves). In the 8 P5 runs, the run
    time equals startup + all steps at the measured rate + evaluations (the final one included) + saves within -0.4 to
    +17 s, so P2's residual (README 524-526) overlaps the startup and is not added; the 644 s cold start of P4 / P5
    counted the first step's compile twice (P5 estimates 2-3% high).
- Required by the review and applied in the implementation:
  1. Run status first: a pair with a run whose ledger status is not complete, whose job was cut, or whose files are in
     `absent.txt` is not determined, whatever the comparison says; a missing `final.pt` makes only its pairs missing.
     (train.py writes `final.pt` also after a divergence, a cap stop or a SIGTERM in the final evaluation: lines
     1318-1320, 1351-1354, 1365-1366, 1378-1386.)
  2. Comparison rules: floating tensors as Q9 (e); integer and bool tensors (the RNG states included) by exact
     equality, never by subtraction; non-tensor values by type and exact value; containers by keys and lengths; any
     other type gives no verdict; nothing is skipped. Checkpoints are loaded with
     `torch.load(map_location="cpu", weights_only=False)` (as train.py line 1086); a GPU checkpoint without a CUDA RNG
     state gives no verdict.
  3. Self-test, per method: R0's `final.pt` loaded twice; one copy changed by 1 ulp in a model tensor, one in a nested
     optimizer-state tensor (`Q` / `GG` for SOAP and KL-SOAP, `exp_avg_sq` for AdamW, `momentum_buffer` for Muon), one
     by +1 in one byte of the CUDA RNG state (finite elements only); each must show exactly one differing item at the
     expected path and the unchanged copy none; the number of items compared per part is reported and checked against
     an independent count.
  4. The worktree preparation of Q1.
  5. Before any Bridges-2 pull, P5 must have ended (the final `p5_verdict.json` on origin/main, the queue empty);
     Claude (chat) gives the Bridges-2 procedure then. The plan's sec. (7) is not used.
  6. Terminal 1 is the Mac (`~/Documents/soap-cbs`), Terminal 2 Bridges-2 (`~/soap-cbs`).
- Also applied: the budget counts the sacct rows `exp01-P4-`, `exp01-P5-` and exactly `exp01-P3C7-` (P3 rows
  `exp01-P3-r1-` / `-r2-` fall in the window and are in the 60.43 constant), with `sacct -X -P -n -S 2026-10-20`, and
  prints budget layer 1, the Ocean need (~56 GB) and "check projects"; `p3c7_submit.sh 2` takes job 1's id from sacct,
  or an explicit id when sacct has more than one job-1 row (checked: name and end state); `p3c7.sbatch` has
  `--no-requeue`; the expected cmd lines are built from constants (`$PROJECT` and the Python path of CLAUDE.md sec.
  10), never from the logged line; T6 uses enough generated data (no repetition), `TORCH_COMPILE_DISABLE=1` for
  KL-SOAP on the Mac, no `SLURM_*` variables, and a stated save interval for R1.
- Recorded only (added): Python and numpy RNG equality for R3 against R1 and R1 against R0 (the evidence that the
  restore ran); the cold start of each job; the job-2 attribution rule of the README section (if R5 differs from R0, a
  difference of R4 is not attributed to the resume); the limit that job 1 has no same-configuration repeat.

## 10. Implementation review (2026-10-21 23:18 EDT to 2026-10-22 00:04 EDT)
- Report: Claude Code, pasted by the user at 23:18 EDT (commits `17866ac`, `4c56b3c`, `2d771f1`; 951 passed and 1
  skipped on the Mac, the skip being `test_v3_klsoap_side_compiled`). Reviewed by Claude (chat) on a `git archive` of
  `2d771f1` and by an independent reviewer (a new agent that had seen neither the code being written nor Claude's
  review), against sec. 0-9, the README section and the request given to Claude Code (project document
  `claude/p3c7_claude_code_request_2026-10-21.md`). The budget, run with the sacct elapsed times of the 6 P4 and 12 P5
  jobs: 117.02 + 4.29 = 121.31 SU <= 125 SU (the reserve is released: P5 has ended, sec. 4).
- Findings: no change is needed in the four files that run on Bridges-2 (`p3c7_runs.py`, `p3c7.sbatch`,
  `p3c7_submit.sh`, `p3c7_compare.py`): the train.py arguments equal the README "Setting", and the resume paths, the
  run order and `--time` (00:47:00, 02:18:00, 01:17:00) follow sec. 2-3. In `p3c7_check.py`:
  - Must-fix (M1): a failed final evaluation leaves the run complete, with `final_val_loss_full_fp32` null and
    `final_eval_error` set (train.py 1367-1383). Under Q9 (e) (null at both counts as equal), a pair whose two final
    evaluations failed passes although no final loss was compared, and a pair with one failure is a difference
    although the training may be identical. A determinism error raised there is not reported (only `failure_reason` is
    read), and job 0 does not stop on it.
  - Should-fix (S1): job 0's projection of the job-1 runs keeps the F14 startup constants. The GPU-hour cap counts
    from before the imports (train.py 119) and is checked in the training loop only (train.py 1351), so a slow startup
    at a later method's first run, or one-time costs in the updates before `--measure-skip` (20), can stop a run at
    its cap without job 0 showing it.
  - Note (N1): when the comparison ends before it writes its JSON, the pairs say "no compare JSON" without the
    `compare exit` code of the log.
- Decided by the user (2026-10-22 00:04 EDT, all as Claude recommended after the independent check):
  - Q-A (c): a final loss that is null while `final_eval_error` is set (in either run of a pair) was not measured: it
    is not compared. The pair is a difference if the checkpoints, the shared point evaluations or the shared gradient
    norms differ, and otherwise not determined, also when both runs failed. A null without `final_eval_error` (a
    non-finite value written as null) keeps the rule of Q9 (e). A determinism error in `final_eval_error` is reported
    as a finding (README "Run failures") in jobs 0, 1 and 2. Job 0 exits 1 when a J0 run has a `final_eval_error`, so
    that the user decides before job 1. Not chosen: (a) the rule unchanged; (b) any `final_eval_error` makes the pair
    not determined (a checkpoint difference, a train.py finding under sec. 0 item 7, would then be hidden).
  - Q-B (a): a run whose ledger status is complete is complete, whatever its exit line; the exit line is recorded and
    printed. train.py writes the ledger after `final.pt`, `grad_norms.npy` and the curve, so a later non-zero exit
    comes from W&B or the end of the process. Not chosen: (b) not determined (a failed W&B upload would then need a
    rerun).
  - Claude Code's eight decisions (report sec. 6 B) are approved: (1) without R0's `final.pt` the self-test cannot run
    and the method's pairs are not determined; (2) an unknown type in an element present on one side only gives no
    verdict; (3) exit 3 for a ledger without a cmd line, and for a job log or `sacct.txt` listed as absent; (4) a job
    is cut by Slurm when its sacct State is neither COMPLETED nor FAILED; (5) job 0 exits 1 if a run is not complete
    or a job-1 run is projected beyond its cap, and job 2 exits 1 if a recorded pair is not equal (extended by Q-A and
    S1); (6) `import_s` >= 10 s marks a cold start in the records (read together with `startup_s`); (7) T6 uses
    `--clip-norm 1.0`, so that clipping fires on the tiny model (test only); (8) job 2's DRY_RUN uses `<job1id>` only
    when sacct has no job-1 row.
  - S1 and N1 are fixed as below. The caps are not changed (Q4 (a)).
- Changes, in `p3c7_check.py` and its tests only (the four files that run on Bridges-2 stay as in `2d771f1`):
  1. Q-A (c) as decided, with tests: both final evaluations failed gives not determined; one failed and the
     checkpoints differ gives a difference; one failed and all else equal gives not determined; null at both without
     `final_eval_error` passes (unchanged); a determinism error in `final_eval_error` is listed in jobs 0, 1 and 2;
     job 0 with a `final_eval_error` exits 1.
  2. S1: job 0 projects, for each job-1 run, the time from the process start to its last cap check (the startup, the
     training updates, and the point evaluations and saves inside the loop; not the final evaluations and `final.pt`),
     from job 0's ledgers and curves of the same method: the startup is that method's J0 `startup_s` for the first run
     of a method, the largest J0 `startup_s` of positions 2-4 for the other runs, and for adamw R0 the larger of 511.1
     s and J0's; the updates at the measured speed, plus J0's one-time extra time in the updates before the measured
     ones; the point evaluations and saves at the times measured in job 0, or the F14 values where job 0 measures
     none; an allowance of 10 s for the checkpoint load of R3 (【推測】). Margin = cap / projected time; job 0 exits 1 if
     a margin is below 1.1 (the user decides before job 1; the caps are not changed).
  3. N1: when the compare JSON is absent, the reason of each pair names the `compare exit` code of the log, or says
     that the log has none.
