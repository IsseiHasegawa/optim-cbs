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

## 6a. Implementation-plan review (Claude) — to be filled
## 6b. Independent review (2026-10-20, before the user's decision)
- v1 reviewed by a fresh agent (spec, README "P4: setup", `train.py`, `eval_checkpoint.py`, `p3_check.py`, spec 3-1).
  Fixed in v2: stage 2 set U = 4096 when the re-evaluated centre run passed (README: measure the other runs again) ->
  exit 1; the compile decision for a size >= 2048 was missing -> exit 1 and an `eval_compile` column; the cost maxima
  held only up to 2048 bf16 -> conditional `--time`, budget stop (P4-C3); delta divided by points instead of intervals;
  point evaluations are 200 at every B (F5; README text said 199 -> P4-C1); the evaluation micro-batch per checkpoint;
  the P3 job safety checks (F11) for the conditional jobs, `p4_submit.sh`, the TSV header and reruns; LR digits marked
  as Claude's addition and the B = 512 formula; output files aligned with README; the permission to read the
  outputs; the source of the time constants.
## 6c. Implementation review (Claude) — to be filled

## 7. Acceptance
- pytest passes on the Mac (the existing tests unchanged); DRY_RUN output reviewed; `scripts/` and `third_party/`
  unchanged; sec. 6a and 6c recorded.
