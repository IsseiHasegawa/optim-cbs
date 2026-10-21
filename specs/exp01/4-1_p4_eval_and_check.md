# spec 4-1: P4 evaluation job, conditional jobs and the analysis script `p4_check.py`

- Status: 【決定】 2026-10-20 21:20 EDT (written by Claude in the chat; revised to v2 after an independent review,
  sec. 6b; approved by the user together with the README clarifications P4-C1 to P4-C4).
- Implements: `experiments/exp01_pilot/README.md` "P4: setup", pre-registered in `1146424` (merge `bedb2e0`,
  2026-10-20 21:06 EDT) before any P4 job, with the clarifications P4-C1 to P4-C4 (README, committed with this spec,
  before any P4 job); notebook 2026-10-20 "P4 plan review and decisions A-I" and "P4: setup". Every rule, threshold and
  setting is the README's; this spec only says how to compute and run it. Where the two differ, the README wins and
  the difference is reported.
- Branch: `feat/4-2-p4-code` (from `bedb2e0`). Merge into `main` with `git merge --no-ff` after the review.
- Implementer: Claude Code (first an implementation plan, checked against sec. 1 in the chat, then the code).
  Reviewer before any job: Claude (chat).
- Where things run: `p4_eval_ckpts.py` and the job scripts on Bridges-2 compute nodes (H100, `$PROJECT/envs/soap`, no
  new package); `p4_submit.sh` and DRY_RUN on a login node (no computation); `p4_check.py` and the tests on the Mac
  (`.venv`; numpy and matplotlib, as `p3_check.py`; git for the code check; no new package).
- Must stay unchanged: everything under `scripts/` and `third_party/` (equal to `f54abb7`; README "P4: setup", P-3),
  the P1-P3 scripts and records, the rules of README "P4: setup", the notebooks.

## 1. Facts this spec relies on (read at `bedb2e0`)

| # | Fact | Where |
|---|---|---|
| F1 | `eval_checkpoint.py` loads one checkpoint (`torch.load(..., weights_only=False)`), builds `T.GPT` from `ckpt["args"]`, loads `ckpt["model"]`, opens `dev.bin` with `T.TokenStream(..., seq_len, 0)`, micro-batch = the checkpoint's `micro_batch` unless given, evaluates with `T.evaluate(model, dev, n_seq, micro_batch, device, precision)` per (compile, precision, size), size n = the first n sequences, "all" = `dev.n_seq`; row fields `checkpoint, run_id, step, tokens, size, eval_seqs, precision, compile, loss, seconds, peak_vram_gb`; `T.append_strict_jsonl`; W&B run with `job_type="eval"` and a table | `scripts/eval_checkpoint.py` 48-87 |
| F2 | `evaluate`: mean loss over the first n sequences, bf16 autocast or fp32 with TF32 off for the evaluation only; reads the model and the data only | `scripts/train.py` 906-926 |
| F3 | run_id = `{wandb_group}_{optimizer}_B{B}_ot{OT:g}_s{seed}` + `_j<job>` + `_<tag>`; P3 round 2 used W&B group `exp01-pilot-P3-r1`, jobs 49499450 (adamw), 49499451 (soap), 49499452 (muon), 49499453 (klsoap), centre-run tags `lr<centre>_c`; `p3_check.run_id(method, batch, job, tag)` builds it | `scripts/train.py` 1043-1049; README "P3: results" (line 795), "Round 2"; `experiments/exp01_pilot/p3_check.py` 96 |
| F4 | Checkpoints: `$PROJECT/checkpoints/<run_id>/step_<7-digit step>.pt` at every multiple of N below S, `final.pt`; `eval_curve.jsonl` (`kind` point / final_subset / final_dev_full_fp32, `step`, `tokens`, `val/loss`, `eval_seqs`, `eval_precision`) and `grad_norms.npy` beside them | `scripts/train.py` 1147-1148, 1253-1261, 1349-1353, 1366; spec 3-1 F7 |
| F5 | Point evaluations: `token_points(horizon_tokens, B x L, 200)` with `horizon_tokens = S x B x L`, so point 200 is at update S and every run has its last point at S (200 distinct points for B <= 2048, 160 at B = 4096); `final_val_loss` reuses that point | `scripts/train.py` 451, 488-499, 1150, 1342-1346, 1359-1360 |
| F6 | Centre LRs (B = 16 / 256 / 4096): adamw 1e-3 / 1e-3 / 3e-4, soap 1e-3 / 3e-3 / 3e-3, muon 0.006 / 0.02 / 0.06, klsoap 1e-3 / 3e-3 / 1e-3; valid centre-LR runs per cell 2-3; P3 micro-batch min(B, 32) | README "P3: results"; `experiments/exp01_pilot/p3_r2.sbatch` 99 |
| F7 | N = 2,043 / 128 / 8 and S - K = 36,761 / 2,298 / 144 for B = 16 / 256 / 4096; checkpoint 18 of B = 4096 is at update 144; at B = 512 / 1024 / 2048: S = 1,276 / 638 / 319, S - K = 1,148 / 574 / 287 | `T.horizon_steps`; README "P4: setup" |
| F8 | Helpers to reuse: `p1_check.py` `Inputs`, `Parser`, `ScriptError`, `sha256_file`, `read_sacct`, `su_per_job`; `p3_check.py` `run_id`, `read_ledgers`, `grad_norm_quantiles`, `code_check`, `finish`, `panels`, `tsv_text`; `p1_figures.py` `new_figure`, `style`, `text_problems`, `METHOD_STYLE`. `p3_check.interpolated` covers B = 64, 1024, 2048 only | the three files; `p3_check.py` 523-532 |
| F9 | Mac copies of the P3 inputs (not read in the chat): `logs/exp01_P3/`, `logs/exp01_P3_r2/` with `ledger/`, `ckpt/<run_id>/eval_curve.jsonl`, `ckpt/<run_id>/grad_norms.npy`, `slurm/`, `sacct.txt` | spec 3-1 sec. 5.1; README "P3: results" |
| F10 | P2 cost basis (tokens/s per method and B = 16, 64, 256, 1024, 4096) and the evaluation speeds (bf16 / fp32, compile off / on: 1.14 / 2.15 / 0.309 / 1.87 ms per sequence); time outside the training steps (cold start 644 s, warm 33 s, final evaluation 27.1 s, save 0.85 s) | README "P2: results"; notebook 2026-10-19 lines 34-36 |
| F11 | P3 job safety pattern: commit printed, clean tree, `kl_opt.py` SHA-256 check, `git diff --quiet` against the reference commit for `scripts/` and `third_party/`, job-name scheme `exp01-P3-r<k>-...`, a submit helper that computes `--time` from the run list, a run list with a header line naming the analysis commit, reruns only after the user's approval (tag `_rerun`) | `experiments/exp01_pilot/p3_r2.sbatch` 10-13, 29-32, 51-55, 63-67; spec 3-1 sec. 3.3, 4.1-4.4 |

## 2. Job J-eval: `experiments/exp01_pilot/p4_eval_ckpts.py` and `p4_jeval.sbatch`

### 2.1 `p4_eval_ckpts.py` (README P-3)
- Same evaluation as `eval_checkpoint.py` (F1) for many checkpoints in one process: arguments `--list <file>` (lines
  `<k> <path>`), `--sizes` (positive integers or `all`), `--precisions` (bf16, fp32), `--compile` (off, on), `--out`,
  `--wandb-group`, `--no-wandb`, `--data-dir` (default the checkpoint's). Imports `train.py` as `eval_checkpoint.py`
  does; nothing is added to `scripts/`.
- Builds the model once from the first checkpoint; for every later checkpoint checks that the model fields of `args`
  (`vocab, d_model, n_layer, n_head, d_ff, seq_len`) and `data_dir` equal the first (else exit 2) and loads its
  `model` state into the same model object (with `--compile on` the model is compiled once, before the first
  evaluation). The micro-batch is each checkpoint's own `micro_batch` (16 at B = 16, 32 at B = 256; F6) and is written
  in every row. Row fields: those of F1 plus `ckpt_index` (k), `micro_batch`, `order`; one strict-JSON line per
  evaluation, flushed at once (a cut job keeps what it did).
- One W&B run per invocation (group from the argument, `job_type="eval"`, name `p4_eval_<SLURM_JOB_ID>_<compile>`),
  logging the table at the end; entity and project as in `eval_checkpoint.py` (F1).

### 2.2 Checkpoint list (written by the job script, not by hand)
- The 8 reference runs: `p3_check.run_id(method, B, job, "lr<centre>_c")` for method in adamw, soap, muon, klsoap and
  B in 16, 256 (F3, F6); checkpoints `step_<k x N>` for k = 1..10 (N = 2,043 or 128) = 80 files. Each run directory
  must exist and hold all 10 files, else the job stops before any evaluation (exit 2) and prints what is missing.
- Written to `$PROJECT/exp01/P4/jeval_list_<job>.txt` and printed in the log.

### 2.3 Job script `experiments/exp01_pilot/p4_jeval.sbatch`
1. P3 job pattern (F11: header citing `1146424`, the clarifications commit and this spec; `set -euo pipefail`;
   repository-root check; `WANDB_DIR=$PROJECT/wandb`; commit printed; `nvidia-smi` unless DRY_RUN; clean tree;
   `--no-requeue`; `--output=logs/%x-%j.out`), `#SBATCH --partition=GPU-shared --gpus=h100-80:1`,
   `--job-name exp01-P4-jeval`.
2. Code check before any evaluation: `git diff --quiet f54abb7 -- scripts third_party` (else exit 2).
3. Part 1: all 80 checkpoints, `--sizes 256 1024 2048 all --precisions bf16 fp32 --compile off`, out
   `$PROJECT/exp01/P4/jeval_<job>.jsonl` (640 lines). Part 2: the 8 checkpoints with k = 5, `--sizes 2048 all
   --precisions bf16 fp32 --compile on`, out `$PROJECT/exp01/P4/jeval_compile_<job>.jsonl` (32 lines). W&B group
   `exp01-pilot-P4`.
4. `--time=02:29:00`: estimate 1.49 GPU-hours (80 x 49.7 s of evaluation + 8 x 30.1 s compiled + 2 x 6.4 s compile
   warm-up + 88 checkpoint loads x ~5 s 【推測】 + cold start 644 s + second start 33 s; F10) = 2.97 SU; cap 1.5 x =
   2.23 h; `--time` = cap + 15 min (4.97 SU at most).
5. DRY_RUN prints the checkpoint list (with `ls -l` sizes) and both commands, evaluates nothing.

## 3. Conditional jobs (written now, submitted only when `p4_check.py` says so) and `p4_submit.sh`

### 3.1 B = 4096 re-evaluation `p4_reeval4096.sbatch` (README step 4; only if the chosen setting is not 256 bf16)
- The 4 round-2 centre runs at B = 4096 (tags `lr3e-4_c`, `lr3e-3_c`, `lr0.06_c`, `lr1e-3_c`), checkpoints k = 1..18
  (updates 8..144), evaluated with the chosen size, precision and compile only. The setting is read from the committed
  `experiments/exp01_pilot/results/p4_eval.json` (sec. 4.2); the job stops if the file is missing, not committed, or
  names 256 bf16. Out `$PROJECT/exp01/P4/reeval4096_<job>.jsonl`. Job name `exp01-P4-reeval4096`; F11 checks.
- `--time` from the chosen setting (computed by `p4_submit.sh`: 72 x (size x per-sequence time + 5 s) + cold start,
  cap 1.5 x, + 15 min). Up to 2048 bf16 ~0.6 SU; all fp32 ~1.6 SU (Claude's computation; P4-C4).
- If its centre run passes, README says the other valid runs are measured again: not written now; `p4_check.py`
  stage 2 exits 1 and a spec 4-1b follows (U is not set to 4096 in that case).

### 3.2 Upper-end runs `p4_upper.sbatch <method>` (README step 4; only if B = 4096 fails)
- One job per method (`exp01-P4-upper-<method>`), 3 runs in the order B = 2048, 1024, 512 (P3 run pattern: `run()`
  continues after a failed run; log line `run <n> <tag> <method> exit <code>`; F11 checks incl. `kl_opt.py`).
  `COMMON` = the P3 round-1 `COMMON` (spec 3-1 sec. 3.1.2) with `--wandb-group exp01-pilot-P4` plus
  `--eval-seqs <n> --eval-precision <p>` and `--eval-compile` or `--no-eval-compile` (the chosen setting). Per run:
  `--optimizer`, `--lr <string>`, `--global-batch`, `--micro-batch 32`, `--cap-gpu-hours`, `--est-gpu-hours`,
  `--run-tag`.
- Run list `experiments/exp01_pilot/p4_upper_runs.tsv`, written by `p4_check.py --stage 2` (sec. 4.3) with a header
  line naming the analysis commit (as `p3_check.tsv_text`) and committed before the submission; columns `method, B,
  lr, tag, eval_seqs, eval_precision, eval_compile, est_gpu_h, cap_gpu_h`; the job reads its rows and stops if the
  file is missing or not committed. LR = c256^(1-w) x c4096^w with w = 0.25 / 0.5 / 0.75 for B = 512 / 1024 / 2048
  (README rule; `p3_check.interpolated` lacks 512, so a new function), written with 6 significant digits (Claude's
  addition): adamw 0.000740083 / 0.000547723 / 0.00040536, soap 0.003, muon 0.0263215 / 0.034641 / 0.0455901, klsoap
  0.00227951 / 0.00173205 / 0.00131607 for B = 512 / 1024 / 2048. Tag `lr<string>_B<B>`.
- Estimates: training tokens / P2 tokens/s (B = 2048: mean of the 1024 and 4096 rates, B = 512: mean of the 256 and
  1024 rates 【推測】) + 200 x eval_seqs x per-sequence time (F10, of the chosen precision and compile) + 27.1 s
  final + 0.85 s save + start (644 s the first run of a job, 33 s the others); cap = 1.5 x estimate rounded up to 0.01
  GPU-h; `--time` = sum of caps + 15 min. Expected 6.35 SU (256 bf16), 9.1 SU (2048 bf16), more with fp32 or all
  (P4-C3).
- Reruns only after the user's approval (tag `<tag>_rerun`, as P3-C4).

### 3.3 `p4_submit.sh <jeval|reeval4096|upper>` (login node)
- Prints the checks of README "P4: setup" prerequisites (clean tree, pulled commit, code check, no job running from
  this tree via `squeue --me`), computes `--time` for 3.1 and 3.2 from the committed inputs, prints the planned SU,
  and submits; DRY_RUN prints the `sbatch` lines only. The job status output it prints uses a format without the
  user column (`squeue --me -o "%.10i %.24j %.8T %.10M"`; presentation recording, notebook 2026-10-20).

## 4. Analysis script `experiments/exp01_pilot/p4_check.py` (Mac)

### 4.1 Inputs and arguments
- `--stage 1|2|3`; `--in-dir` (default `logs/exp01_P4/`, gitignored): J-eval outputs and job log (stage 1), the
  re-evaluation output (stage 2, if any), the upper-end ledgers, `ckpt/<run_id>/eval_curve.jsonl`,
  `ckpt/<run_id>/grad_norms.npy`, job logs and `sacct.txt` (stage 3), copied from Bridges-2 with a SHA-256 manifest
  (commands given in the chat); `--p3-dir` (default `logs/exp01_P3_r2/`, F9); `--commit` (40 hex, recorded);
  `--out-dir` (default `experiments/exp01_pilot/results/`); `--fig-dir`.
- The P3 runs used: every valid centre-LR run (README "P3: results"; classes as in `p3_check.py`); S, K from
  `T.horizon_steps`, equal to the ledgers' `horizon_steps` (else exit 3); point steps from `T.token_point_steps(S x B
  x L, B x L)` (F5), equal to the curve's steps (else exit 3).

### 4.2 Stage 1 (README steps 1-3) -> `results/p4_eval.json` (step 1) and `results/p4_stage1.json` (steps 2-3)
1. Step 1: completeness (640 + 32 lines, all finite; else exit 3); d and range_s per setting over checkpoints 3-10
   (64 values); delta = min over the 8 reference runs of (loss(p1) - loss(p2)) / (k2 - k1), with p1, p2 the first
   point evaluations at >= 20% and >= 30% of the horizon tokens and k1, k2 their point indices (README step 1);
   chosen setting = the first in the README cost order with range_s < delta; ranges over checkpoints 3 and 10 alone;
   compile-on minus compile-off values (part 2), recorded.
2. Step 2: tau (README step 2; `numpy.quantile(..., method="linear")`), the cell and update that set it, firing rates
   and shrink factors at tau, tau x 0.5, tau x 2, after and during the warmup, for the P3 runs.
3. Step 3: target(p) for p = 0.15, 0.25, 0.5 in every setting (checkpoints 3, 5, 10); V1 (checkpoint 1, chosen
   setting) and V2 (P3 curves, P3-setting primary target); sigma_m and m_m (README step 3; every pair listed with its
   value; same-job pairs recorded only); per reference cell one evaluation interval next to the cross-job reach-step
   differences.
4. Exit 0 = every check passed and the chosen size is < 2048; exit 1 = complete but the user decides: a failed V1 or
   V2, no passing setting, or a chosen size >= 2048 or "all" (README step 1: compile decided by the user); exit 3 =
   input error. Every value is recorded with its source file and SHA-256.

### 4.3 Stage 2 (README step 4, B = 4096) -> `results/p4_upper4096.json`, `p4_upper_runs.tsv`
- Test of B = 4096 with margin m_m: on the P3 curves if the chosen setting is 256 bf16, else on the re-evaluation
  output (sec. 3.1; a failure of the centre run fails B = 4096; a pass -> exit 1, spec 4-1b). If B = 4096 fails:
  writes `p4_upper_runs.tsv` (sec. 3.2). If it passes with the P3 setting: U = 4096, no runs.
- Budget stop (README P-4): if P4 use so far (sacct) + the planned caps of the next jobs would exceed 16 SU, exit 1
  before writing the TSV (the user decides).

### 4.4 Stage 3 (README steps 4-5) -> `results/p4_verdict.json` (steps 2-5, including the stage-1 values), figure (c)
1. Completion criteria of README "P4: setup" (1-5); per upper-end run the README test with margin m_m; U by the
   monotone rule (U = 256 if no B satisfies it).
2. Knee (README step 5, literally): reach brackets (last point above, first at or below), e_min, e_max, delta_e, the
   outcome per method and target (sensitivity targets recorded; a not-reached run is censored, never given its last
   step), the segment Bcrit thresholds recorded; reference reach steps from the P3 curves, or from checkpoints 1-10
   of the J-eval output if the chosen setting is not 256 bf16 (P-1 (a)).
3. W / (S - K) at U; per upper-end run: warmup gradient-norm maximum, loss rises > 0.05 between consecutive points,
   would-be firing rates and shrink factors at tau; last point evaluation minus the final whole-dev fp32 loss (every
   P4 run and the P3 centre runs); code check (`scripts/`, `third_party/` equal to `f54abb7` at each run's commit).
4. Exit 0 / 1 / 3 as in 4.2 (exit 1 for a failed or incomplete run; an undetermined knee outcome is not a failure).

### 4.5 Figures (rules of spec 1-4 sec. 3.1: title, axis meanings with units, source line with job ids and commit,
layout check), each with its CSV
- (a) d (nats/token) per setting for the 64 checkpoints, delta marked; (b) post-warmup gradient-norm quantiles per
  cell (log scale) with tau; (c) reach update to target(0.25) against B (log-log, sequences per update), one panel per
  method, reference and upper-end runs, S - K marked, not-reached runs marked as censored.

## 5. Tests (CPU, synthetic inputs, no network): `tests/test_p4_eval_ckpts.py`, `tests/test_p4_check.py`,
`tests/test_p4_jobs.py`
- T1 `p4_eval_ckpts.py` on 3 tiny checkpoints with different micro-batches (as `tests/test_evaluation.py` builds
  them): every loss equals `eval_checkpoint.py` on the same checkpoint and setting; other model fields -> exit 2.
- T2 step 1: 256 bf16 passes (chosen, exit 0); only 1024 fp32 passes; only 2048 bf16 passes (exit 1, compile);
  none passes (exit 1); delta with known curves and point indices; the cost order.
- T3 step 2: tau with known arrays (the max of the per-cell 0.999 quantiles), firing rates, warmup excluded.
- T4 step 3: targets as maxima at checkpoints 3 / 5 / 10; V1 and V2 pass and fail; sigma_m and m_m with known pairs;
  same-job pairs not used.
- T5 stages 2-3: B = 4096 pass and fail with and without the margin; re-evaluated centre run passes -> exit 1; the
  monotone rule (512 fail, 1024 pass -> U = 256; all pass -> 2048; only 2048 passes -> 256); a run reaching at
  exactly S - K passes; a diverged run; the 16 SU budget stop.
- T6 knee: all linear, all saturation, undetermined, passes, e < 0, U = 256 (one segment), a censored sensitivity
  target; bracket ends; 200 point steps from `token_point_steps`.
- T7 jobs (DRY_RUN): the 80-line checkpoint list from synthetic run directories; a missing file stops the job; the
  re-evaluation and upper-end jobs refuse a missing or uncommitted input file; the upper-end commands carry the TSV's
  LR strings and the chosen evaluation setting incl. compile; the code check fails on a changed `scripts/` file;
  `p4_submit.sh` computes `--time` from the inputs.

## 6. Order of work
1. This spec and the README clarifications P4-C1 to P4-C4: the user's decision, committed on `feat/4-2-p4-code`.
2. Claude Code: implementation plan (checked against sec. 1) -> code and tests -> report (files, pytest, DRY_RUN on a
   login node) -> Claude's review (6c) -> merge -> Bridges-2 pull and checks -> "P4 J-eval に入る" -> submit.
3. Before stage 1 the user permits Claude to read the copied P3 and P4 inputs and outputs (`grad_norms.npy`,
   `eval_curve.jsonl`, the J-eval output) for the review of the results.
4. Copy the outputs to the Mac (manifest) -> stage 1 -> commit `p4_eval.json`, `p4_stage1.json` -> stage 2 -> (3.1 if
   needed) -> commit `p4_upper_runs.tsv` -> submit `p4_upper.sbatch` x 4 -> stage 3 -> README "P4: results".
5. Recording points for the presentation video (user, 2026-10-20): 2 at the J-eval submission, 3 at stage 1, 4 at the
   upper-end submission, 5 at stage 3; nothing is changed for them.

## 6a. Implementation-plan review (Claude, 2026-10-20 ~21:45 EDT; the answers passed to Claude Code by the user)
- Claude Code's plan (F1-F11 checked against the files, except F9, which it did not read because it is under `logs/`;
  the numbers of this spec recomputed and equal; the design of the files; a rule-to-function table; T1-T7; 15 questions;
  the DRY_RUN steps) was checked against sec. 1 and README "P4: setup": consistent. Answers:
  - Q1 (the 16 SU stop, P-4): P4 use (sacct, every `exp01-P4-` job) + the estimates of the jobs to be submitted
    (2 x GPU-hours) <= 16 SU; not the caps (with 2048 bf16 the caps would stop runs whose expected use is ~12 SU,
    against P4-C3); the caps are checked in budget layer 1.
  - Q2 (user decisions): a committed `experiments/exp01_pilot/p4_user_decisions.tsv` (key, value, decided_at, note);
    keys `compile` (on|off), `accept_v1`, `accept_v2` (yes|no), `chosen_setting` ('<size> <precision>'),
    `upper_run_<run_id>` (fails_b|rerun), `budget_over_16` (proceed|stop, added in 6c); no file means no decision.
  - Q3: arguments `--jobs`, `--p3-verdict`, `--p2-verdict`, `--repo`, `--user-decisions`.
  - Q4: every stage recomputes from its inputs; a difference from the committed `p4_eval.json` / `p4_stage1.json`
    -> exit 3.
  - Q5: `p4_eval_ckpts.py` sets TF32 on, as `train.py` does without `--deterministic` (lines 1081-1082), so that its
    bf16 values match the training-time point evaluations (fp32 turns TF32 off inside `evaluate`); each row records
    `tf32`. Added (Claude Code's proposal, record only): where a checkpoint step equals a point-evaluation step
    (B = 16 k = 1; B = 256 k = 1, 2), the J-eval 256 bf16 value minus the P3 point value.
  - Q6: a B without a valid run of a method does not pass; exit 1, U null until the user decides.
  - Q7: definitions as proposed (order; the order statistics that set tau; firing and shrink per cell and run; one
    interval = the reach-bracket width in updates; e outside [0, 1] flagged; U = 4096 uses the round-2 centre run; a
    run without a reach gives sigma_m null and exit 1), except that a segment whose run reaches at the first point is
    flagged and gets no e (undetermined).
  - Q8: part 2 runs after a failed part 1 and the job exits 1; list files `jeval_list_<job>.txt`,
    `jeval_list_compile_<job>.txt`; DRY_RUN writes no list.
  - Q9: `p4_submit.sh` refuses (not only prints) on a dirty tree, `scripts/` or `third_party/` differing from
    `f54abb7`, or an `exp01-` job RUNNING or PENDING; HEAD printed, no `git fetch`.
  - Q10: P4 versions of `finish` and `tsv_text` in `p4_check.py` (P1-P3 scripts unchanged). Q11: the code check of
    the J-eval and re-evaluation commits is a FAIL. Q12: est rounded up to 0.01 GPU-h, cap = 1.5 x the unrounded
    estimate rounded up (P3-C2), size all -> `--eval-seqs 11791`, LR strings with 6 significant digits. Q13: all fp32
    has d = 0, so "no passing setting" occurs only if delta <= 0. Q14: figures `p4_fig_a_eval_offsets`,
    `p4_fig_b_grad_norms_tau`, `p4_fig_c_reach_vs_b`. Q15: loss rises > 0.05 recorded over the whole run, those in or
    right after the warmup flagged.
  - Correction: `--time` rounded up to the minute (P3-C2); the 2048 bf16 re-evaluation gets 00:45:00.
- Added by Claude Code and accepted: `experiments/exp01_pilot/p4_setting.py` (standard library only; the chosen
  setting completed by the decisions; used by `p4_check.py`, `p4_reeval4096.sbatch` and `p4_submit.sh`).

## 6b. Independent review (2026-10-20, before the user's decision)
- v1 reviewed by a fresh agent (spec, README "P4: setup", `train.py`, `eval_checkpoint.py`, `p3_check.py`, spec 3-1).
  Fixed in v2: stage 2 set U = 4096 when the re-evaluated centre run passed (README: measure the other runs again) ->
  exit 1; the compile decision for a size >= 2048 was missing -> exit 1 and an `eval_compile` column; the cost maxima
  held only up to 2048 bf16 -> conditional `--time`, budget stop (P4-C3); delta divided by points instead of intervals;
  point evaluations are 200 at every B (F5; README text said 199 -> P4-C1); the evaluation micro-batch per checkpoint;
  the P3 job safety checks (F11) for the conditional jobs, `p4_submit.sh`, the TSV header and reruns; LR digits marked
  as Claude's addition and the B = 512 formula; output files aligned with README; the permission to read the
  outputs; the source of the time constants.

## 6c. Implementation review (Claude and an independent reviewer, 2026-10-20 ~22:30-23:15 EDT)
- `7fa4549` reviewed. Claude read `p4_eval_ckpts.py`, `p4_jeval.sbatch`, `p4_upper.sbatch` and `p4_submit.sh` (the last
  lines of `p4_submit.sh`, 136-162, read while writing this record): no change needed at this review (`p4_upper.sbatch`
  is changed later for item 4, below) (per-checkpoint micro-batch, TF32 state in each row, rows flushed at once;
  checkpoint paths `..._j<round-2 job>_lr<centre>_c/step_<k x N>.pt` with N = 2043 / 128 and a stop on a missing file;
  the TSV columns and their checks; job name and `kl_opt.py` checks; refusal conditions; `--time` rounding; a job-status
  format without the user column). A fresh agent checked `p4_check.py`, `p4_setting.py` and `tests/test_p4_check.py`
  against README "P4: setup" rule by rule: the computations of steps 1-5 are as written.
- Fixed in `295436a`: (1) stage 3 is COMPLETE only when criteria 1-5 all PASS; (2) a result waiting for a decision is
  written as `p4_upper4096_decide_<commit7>.json` / `p4_verdict_decide_<commit7>.json`, so that the final names stay
  free for the run after the decision; decision key `budget_over_16`; (3) P4 use is summed over every sacct row
  `exp01-P4-*` (a resubmitted job counts), the `--jobs` sum recorded separately; (4) the upper-end point
  evaluations' `eval_seqs` and `eval_precision` are checked against the chosen setting (exit 3); (5) `tf32` of the
  J-eval rows counted and checked (exit 3); (6) segments through a failed B above U recorded, flagged `above_U`;
  (7) a decisions file must be committed when used; (8) tests for the checkpoint band 3-10, the P-1 (a) path,
  U = 4096, a failing criterion, the second undetermined branch, decide outputs and re-runs, use from sacct.
- Accepted as implemented: stage 1 writes its final names also when a decision is needed (the user commits those
  two files with the decision); a FAIL writes the final names (a re-run after an investigation uses another
  `--out-dir`); est rounded up to 0.01 GPU-h, also in the 16 SU check (Claude Code's report: 6.44 SU with 256 bf16,
  9.20 with 2048 bf16; sec. 3.2 gives 6.35 / 9.1 from the unrounded estimates).
- Pre-existing failure: `tests/test_p3_check.py::test_t9_exit_3_as_a_script` has failed since `5b4b231` (the committed
  `p3_round2_runs.tsv` stops the script before the off-grid LR the test is about); fixed test-only in `a6328fb`
  (runs the script from a copy in a temporary directory; `p3_check.py` unchanged), option (a) approved by the user.
  Exception to sec. 7 "the existing tests unchanged", recorded here.
- Item 4, `eval_compile`: it is in neither the ledger nor `eval_curve.jsonl` (`train.py` 1165-1202, 1258-1260), only in
  the checkpoint args and the W&B config (Claude Code's report; Claude checked that `train.py` at `f54abb7` names
  `eval_compile` only at lines 964 and 1155). Option (i), recommended by Claude and passed by the user to a new Claude
  Code session (~22:53 EDT): `p4_upper.sbatch` logs each `train.py` command ('cmd <n> <tag> <arguments>'), and stage 3
  checks `--eval-compile` / `--no-eval-compile`, `--eval-seqs`, `--eval-precision`, `--lr` and `--run-tag` against the
  TSV (exit 3 on a missing line or a mismatch). Not chosen: (ii) extracting `eval_compile` from `final.pt` on Bridges-2,
  (iii) no check. Implemented in `6627c68`, reviewed by Claude (diff of `p4_upper.sbatch` and `p4_check.py`; `scripts/`
  and `third_party/` equal to `f54abb7`). Accepted as implemented: a rerun is checked against the row of the run it
  replaces, with the tag `<tag>_rerun` (the rerun job script, not written yet, must print the same cmd line); a missing
  job log gives exit 3 (before: a run-check FAIL, exit 1); a run without a ledger may have no cmd line (the job stopped
  before it); an option given twice is a mismatch (`train.py` would use the last one); the values read are recorded in
  `p4_verdict.json` as `upper_runs[].cmd`. Tags of the run list are never '-', so every upper-end command has
  `--run-tag`.
- pytest (Claude Code's reports, on the Mac): after `a6328fb` 532 passed, 1 skipped; after `6627c68` 545 passed,
  1 skipped (13 new tests; the skip is `tests/test_klsoap.py:212`, torch.compile unavailable on the Mac, pre-existing).

## 7. Acceptance
- pytest passes on the Mac (the existing tests unchanged); DRY_RUN output reviewed; `scripts/` and `third_party/`
  unchanged; sec. 6a and 6c recorded.
