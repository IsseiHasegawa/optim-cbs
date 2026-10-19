# spec 3-1: P3 job scripts (rounds 1 and 2) and the analysis script `p3_check.py`

- Status: 【決定】 2026-10-19 (written by Claude in the chat; revised after two independent reviews, sec. 6b; Q1-Q2
  decided by the user, 18:09 EDT).
- Implements: `experiments/exp01_pilot/README.md` "P3: setup", pre-registered in `9ea08ac` (branch
  `feat/3-1-p3-jobs`, pushed 2026-10-19 17:34 EDT) before any P3 job, with its clarifications P3-C1 to P3-C8 (README,
  committed with this spec, before any P3 job); notebook 2026-10-19 "Decisions", "P3: setup".
- Branch: `feat/3-1-p3-jobs` (on top of `9ea08ac`). Merge into `main` with `git merge --no-ff` after the review.
- Implementer: Claude Code (first an implementation plan, checked against sec. 1 in the chat, then the code).
  Reviewer before any job: Claude (chat).
- Where things run: the job scripts on Bridges-2 compute nodes (H100, `$PROJECT/envs/soap`, no new package);
  `p3_submit.sh` and DRY_RUN on a Bridges-2 login node (no computation); `p3_check.py` and the tests on the Mac
  (`.venv`; numpy and matplotlib, used by `p2_check.py` on 2026-10-17; git for the code check; no new package).

## 1. Facts this spec relies on (read at `9ea08ac`; `scripts/` identical to `f54abb7` and `9dbffa1`)

| # | Fact | Where |
|---|---|---|
| F1 | P2 job pattern to reuse unchanged: header comment, `set -euo pipefail`, `cd $SLURM_SUBMIT_DIR`, repository-root check, `WANDB_DIR=$PROJECT/wandb`, `COMMIT` read first and printed (`job <id> on <host>, commit <hash>`), `nvidia-smi` unless DRY_RUN, clean-tree check, `kl_opt.py` check, `run()` that continues after a failed run and prints `run <n> <tag> <optimizer> exit <code>`, micro-batch min(B, 32), job exit 1 if any run failed, DRY_RUN prints the commands, `--no-requeue` | `experiments/exp01_pilot/p2_j2_soap.sbatch` (whole file; commit line 28-29, log line 65) |
| F2 | Schedule: `--warmup-steps`, `--decay-frac`, `--final-lr-frac` (f > 0 needs m in [0, 1]); `lr_multiplier`; `horizon_steps`: S = round(OT x 20P / (B x L)), K = round(f x S), exact rationals, half-to-even; `check_schedule` (W + K <= S) | `scripts/train.py` 429-436, 438-459, 976-978, 1019-1025, 1115 |
| F3 | Defaults kept: data dir, `--data-in-memory`, `--eval-seqs 256`, `--eval-divisions 200`, `--eval-compile` off, `--diag-every 5`, `--clip-norm inf`, `--log-every 10`, bf16 (950-1003); compile on CUDA (1075-1076); TF32 on unless `--deterministic` (1081-1082); `--micro-batch` default 64 (must be given) | `scripts/train.py` |
| F4 | run_id = `{group}_{method}_B{B}_ot{OT:g}_s{seed}` + `_j<job>` (+ `_a<task>`) + `_<tag>`; an existing ledger file stops the run; the ledger stores `run_id` and `slurm_job_id` but not the tag (the arguments are in the checkpoint and the W&B config only) | `scripts/train.py` 1043-1062, 1126-1127, 1178, 1209-1211, 901, 1219 |
| F5 | Ledger: `status` in {`running`, `complete`, `diverged`, `stopped_cap`, `failed`} (1166, 1319, 1352, 1356, 1384-1386); `final_val_loss_full_fp32` (set only by the final evaluation of a complete run, 1362-1373); `optimizer_config.lr` (403-426, 1188; corrected in 6a-a); `method`, `global_sequences` (1167); `horizon_steps` (1190); `protocol_revision`; `throughput.steps_done`, `.first_train_loss`, `.final_train_loss`, `.tokens_per_s`, `.peak_vram_reserved_gb` (1390-1412); `grad_norms_path`, `grad_norms_first_step` (1194); `klsoap_clamp_fraction_mean` (1198); non-finite numbers are written as null and listed in `nonfinite_fields` (857-865) | `scripts/train.py` |
| F6 | `REQUIRED_AT_START` (19 fields) | `scripts/train.py` 73-77 |
| F7 | `--save-every N` saves `step_<7-digit step>.pt` at every multiple of N below `max_steps` (and adds moment points, 1160-1161); `--save-final` saves `final.pt` (1366); both in `$PROJECT/checkpoints/<run_id>/`, with `grad_norms.npy` (float32, pre-clip norm of every step from `grad_norms_first_step`; 1147, 1269, 1417) and `eval_curve.jsonl` (one strict-JSON line per evaluation: `kind` in `point`, `final_subset`, `final_dev_full_fp32`, ...; `step`, `tokens`, `val/loss`, `eval_seqs`, `eval_precision`, `eval_seconds`; 1148, 1253-1261) | `scripts/train.py` 1349-1350 |
| F8 | `kl_opt.py` is gitignored; train.py checks its SHA-256 before a KL-SOAP run | `scripts/train.py` 230-236 |
| F9 | Helpers to reuse: `p1_check.py` `Inputs`, `Parser`, `ScriptError`, `sha256_file`, `read_sacct`, `elapsed_hours`, `su_per_job`, `LOG_LINE`, `read_j2_log` (keys log lines by (n, tag, optimizer), 175-182), `criterion`, `combine`, `missing_note`, `fmt`, `table`, `T` (the train.py module); `p1_figures.py` `new_figure`, `style`, `text_problems`, `DPI`, `METHOD_STYLE`; `p2_check.py` its own `finish`/source line | `experiments/exp01_pilot/p1_check.py`, `p1_figures.py`, `p2_check.py` |
| F10 | P2 per method and B (B = 16: run r1 for adamw and klsoap): `runs[].recorded.peak_vram_reserved_gb`, `.tokens_per_s` | `experiments/exp01_pilot/results/p2_verdict.json` |
| F12 | LR use in the optimizers: `kl_opt.py` (gitignored, read on the Mac) uses `group["lr"]` only as the step size and in the weight decay (298-302); `soap.py` likewise (178-204); torch AdamW and Muon scale the update by the LR. Ledger `env` (python, torch, CUDA, cuDNN, numpy, wandb, GPU identity, node load, compile caches) | `third_party/kl_opt.py`, `third_party/soap.py`, `scripts/train.py` 812-830 |
| F13 | The CPU read-only test of the diagnostics (`--diag-every` 1, 2, 0 give identical losses and final states) covers AdamW, Muon and SOAP, not KL-SOAP; no test compares a run with and without `--save-every`; training tests with decay use m = 0.1 only | `tests/test_diagnostics.py` 219-231, `tests/test_lr_schedule.py` 58-59, 92, `tests/test_klsoap.py` 251 (corrected in 6a-a) |
| F11 | Horizon (train.py rules, Claude's computation): S = 40,846 / 2,553 / 160 for B = 16 / 256 / 4096; K = 4,085 / 255 / 16; S - K = 36,761 / 2,298 / 144; `--save-every` N = ceil(S / 20) = 2,043 / 128 / 8, 19 saves each. B = 2048: S = 319, K = 32, S - K = 287 (P3-C1) | computed |

## 2. What must NOT change
- `train.py`, `eval_checkpoint.py`, `kl_opt.py`, `soap.py`, the P1/P1b/P2 scripts and records, README "P3: setup"
  and its clarifications, the notebook.
- Every setting in README "P3: setup".
- `scripts/` and `third_party/` from the round-1 submission to the round-2 submission (P3-C6).

## 3. Round 1: 12 job scripts `experiments/exp01_pilot/p3_r1_<method>_b<B>.sbatch`

### 3.1 Common
1. F1 pattern unchanged. `#SBATCH --partition=GPU-shared --gpus=h100-80:1 --output=logs/%x-%j.out --no-requeue`;
   `--job-name exp01-P3-r1-<method>-B<B>`; `--time` from 3.2. The header comment cites `9ea08ac`, the clarifications
   commit and this spec.
2. `COMMON=(--experiment exp01 --role pilot --seed 101 --seed-role development --wandb-group exp01-pilot-P3-r1
   --data-dir "$PROJECT/data/fineweb_edu_gpt2_7B" --horizon-ot 1 --eval-divisions 200 --warmup-steps 20
   --decay-frac 0.10 --final-lr-frac 0 --save-final)`. No `--max-steps` (the run goes to S). Everything else stays the
   train.py default (F3).
3. Per run: `--optimizer <m> --lr <lr> --global-batch <B> --micro-batch <min(B, 32)> --cap-gpu-hours <c>
   --est-gpu-hours <e> --run-tag <tag>`; the LR is passed as the exact string of the grid (e.g. `3e-3`, `0.002`).
4. Six runs per job, in this order: the five LRs ascending (tags `lr<lr>`), then the repeat at the P2 LR (tag
   `lr<lr>_r2`). Run 1 has the cold-start estimate and cap, runs 2-6 the warm ones. The log line number n is the
   position 1-6.
5. LR grids: adamw, soap, klsoap `1e-4 3e-4 1e-3 3e-3 1e-2`, repeat `1e-3` (adamw) or `3e-3` (soap, klsoap); muon
   `0.002 0.006 0.02 0.06 0.2`, repeat `0.02`.

### 3.2 Estimates, caps and `--time` (GPU-hours; Claude's computation, checked by the reviewer)
Estimate = (1x tokens / P2 tokens/s + n_eval x 256 x 1.14 ms + 27.1 s final evaluation + 3.4 s saves + startup
644 s cold or 33 s warm) / 3,600, with n_eval = min(200, S) (160 at B = 4096); `--est-gpu-hours` = the estimate
rounded up to 0.01; `--cap-gpu-hours` = 1.5 x the unrounded estimate, rounded up to 0.01; `--time` = run caps
+ 15 min, rounded up to the minute.

| Method | B | est run 1 | est runs 2-6 | cap run 1 | cap runs 2-6 | run caps | `--time` |
|---|---|---|---|---|---|---|---|
| adamw | 16 | 0.40 | 0.23 | 0.60 | 0.34 | 2.30 | 02:33:00 |
| adamw | 256 | 0.38 | 0.21 | 0.57 | 0.31 | 2.12 | 02:23:00 |
| adamw | 4096 | 0.38 | 0.21 | 0.56 | 0.31 | 2.11 | 02:22:00 |
| soap | 16 | 0.75 | 0.58 | 1.12 | 0.87 | 5.47 | 05:44:00 |
| soap | 256 | 0.40 | 0.23 | 0.60 | 0.34 | 2.30 | 02:33:00 |
| soap | 4096 | 0.38 | 0.21 | 0.56 | 0.31 | 2.11 | 02:22:00 |
| muon | 16 | 0.55 | 0.38 | 0.83 | 0.57 | 3.68 | 03:56:00 |
| muon | 256 | 0.39 | 0.22 | 0.58 | 0.33 | 2.23 | 02:29:00 |
| muon | 4096 | 0.38 | 0.21 | 0.56 | 0.31 | 2.11 | 02:22:00 |
| klsoap | 16 | 0.80 | 0.63 | 1.20 | 0.94 | 5.90 | 06:09:00 |
| klsoap | 256 | 0.40 | 0.23 | 0.60 | 0.35 | 2.35 | 02:36:00 |
| klsoap | 4096 | 0.38 | 0.21 | 0.56 | 0.31 | 2.11 | 02:22:00 |

Total run caps 34.79 GPU-hours = 69.6 SU; the 12 `--time` values sum to 75.7 SU (P3-C2). The 19 extra saves of a
round-2 centre run add ~15 s (not in the estimate).

### 3.3 Submission helper `experiments/exp01_pilot/p3_submit.sh <round>`
- `p3_submit.sh 1`: `sbatch` on the 12 round-1 files in the order of the table; prints `<job-name> <job id>` per
  line; stops at the first failed `sbatch`. DRY_RUN=1 prints the `sbatch` commands only.
- `p3_submit.sh 2`: sec. 4.3.

## 4. Round 2

### 4.1 Round-2 run list (written by `p3_check.py --round 1`, sec. 5)
`experiments/exp01_pilot/p3_round2_runs.tsv`, committed after round 1 (branch, merged with `--no-ff`) and before the
round-2 submission. Header lines start with `#`: `# round1_commit <40 hex>` (the `protocol_revision` of the round-1
runs as scored, all equal, else no file) and `# written_by p3_check.py <analysis commit>`. One tab-separated row per
run: `method`, `B`, `lr` (grid string), `tag`, `save_every` (N of F11 or 0), `est`, `cap`, `reason` (`centre`,
`edge`, `noise`). Row order: method (adamw, soap, muon, klsoap), then B ascending, then centre, edge, noise.
- Tags: centre `lr<lr>_c`; edge `lr<lr>` at the outward point (adamw/soap/klsoap `3e-5` or `3e-2`; muon `0.0006` or
  `0.6`); noise `lr<lr>_r<k>`, k the smallest integer >= 2 not yet used for that LR in that cell.
- est and cap: the warm values of 3.2 for that method and B; the first row of each method takes the cold values.

### 4.2 Job script `experiments/exp01_pilot/p3_r2.sbatch <method>`
- F1 pattern; `--job-name exp01-P3-r2-<method>` and `--time` given on the `sbatch` command line by `p3_submit.sh 2`.
- Extra checks before any run: the TSV exists and has rows for `<method>`; `git --no-optional-locks diff --stat
  <round1_commit> HEAD -- scripts third_party` is printed and must be empty (README "Round 2", P3-C6), else exit 1 with
  the message. (`kl_opt.py` is gitignored and covered by train.py's hash check, F8.)
- `COMMON` of 3.1-2; each row gives `--optimizer --lr --global-batch --micro-batch --cap-gpu-hours --est-gpu-hours
  --run-tag`, plus `--save-every <N>` when `save_every` > 0. Rows run in file order; the log line number n is the
  row's position among the method's rows.

### 4.3 `p3_submit.sh 2`
Reads the TSV; for each method with rows: `sbatch --job-name exp01-P3-r2-<method> --time <sum of its caps + 15 min,
rounded up to the minute> p3_r2.sbatch <method>`. Prints per method and in total the sum of the estimates and of the
caps (GPU-hours and SU). Refuses (exit 1, nothing submitted) if 2 x the sum of the estimates exceeds 25 SU (the README
limit of use, P3-C2). DRY_RUN prints only.

### 4.4 Reruns (only after the user's approval of a specific run)
A rerun gets tag `<tag>_rerun`, job name `exp01-P3-rerun-<method>`, the settings of the run it replaces, and its own
job script written then (a short addendum to this spec, reviewed in the chat). Not implemented now.

## 5. Analysis script `experiments/exp01_pilot/p3_check.py` (Mac)

### 5.1 Inputs and arguments
- `--in-dir` (default `logs/exp01_P3/`, gitignored), copied from Bridges-2 with a SHA-256 manifest (commands given in
  the chat, as for P2): `ledger/<run_id>.json`, `ckpt/<run_id>/eval_curve.jsonl`, `ckpt/<run_id>/grad_norms.npy`,
  `ckpt_stat.txt` (`stat -c '%n %s'` of every `*.pt` of the P3 runs), `slurm/<job-name>-<job id>.out`, `sacct.txt`
  (`sacct -j <ids> -X -P --format=JobID,JobName,State,ExitCode,Elapsed,NodeList`).
- `--round 1|2`; `--jobs <ids...>` (every P3 job so far); `--commit` (40 hex: the commit of the analysis itself,
  recorded; not compared with the runs); `--out` (default `results/p3_round1.json` or `results/p3_verdict.json`; a
  repeated analysis passes another name, e.g. `results/p3_round1_b.json`; the figure suffix follows the `--out`
  stem); `--fig-dir` (default `experiments/exp01_pilot/figures/`); `--p2-verdict` (default
  `results/p2_verdict.json`); `--user-classes` (default `experiments/exp01_pilot/p3_user_classes.tsv`, optional,
  P3-C4); `--repo` (default the repository of the script, for the code check).
- Round of a run: from the sacct `JobName` of its `slurm_job_id` (`exp01-P3-r1-*`, `exp01-P3-r2-*`,
  `exp01-P3-rerun-*`). Cell: (`method`, `global_sequences`). LR: `optimizer_config.lr` matched to the grid strings
  (incl. outward points) with relative tolerance 1e-9; off the grid -> exit 3. Tag: the part of `run_id` after
  `_j<slurm_job_id>_` (F4).
- S, K and N are computed with `T.horizon_steps` and must equal the ledger's `horizon_steps` (else exit 3).
- Expected runs: round 1 = the 72 runs of sec. 3; round 2 = the rows of the committed TSV, which must equal the rows
  recomputed from the round-1 data (else exit 3). A `<tag>_rerun` replaces `<tag>` of the same cell: in the scoring
  and in the completion criteria the replacing run counts; the replaced run stays in the JSON with its class.

### 5.2 Completion criteria (README "Completion criteria" and P3-C4), per expected run (after replacement)
1. A ledger record exists; its `protocol_revision` equals the commit printed in its own job log (F1); exactly one
   log line `run <n> <tag> <m> exit <code>` for it in its job log, matched by (job id, n, tag, method) with n from
   3.1-4 or 4.2. Code check (recorded with the result): `git diff --quiet f54abb7 <round-1 commit> -- scripts
   third_party` in `--repo` (README: code as `f54abb7`).
2. No null in `REQUIRED_AT_START`; for valid runs (5.3-1): `throughput.steps_done == horizon_steps`, first and final
   train loss not null and not in `nonfinite_fields`, `throughput.peak_vram_reserved_gb <= 70`; each valid round-2
   centre run has the 19 files `step_<N x k>.pt` (k = 1..19) in `ckpt_stat.txt`.
3. (`--round 2`) every cell has a centre (5.3-6).

### 5.3 Selection rule (README "Selection rule" with P3-C4, P3-C5; implemented literally)
1. Class per run: valid (`status == "complete"` and `final_val_loss_full_fp32` not null); unstable
   (`status == "diverged"`, or a `failed` run classed `unstable` in the user-classes file); incomplete (everything
   else, including a `failed` run classed `incomplete` or not yet classed). Any incomplete run in a cell puts the cell
   on hold; for a `failed` run the `failure_reason` is reported for the user's class.
2. Score per LR = mean final loss of its valid runs; no score if any of its runs is unstable or none is valid.
3. Best = lowest score; exact tie -> smaller LR. Second-best likewise among the rest.
4. Edge (round 1): best at the lowest or highest round-1 grid point -> edge run at the outward point.
5. Noise (round 1): s = |loss(P2-LR run) - loss(P2-LR `_r2` run)| if both are valid, else null. If a second-best
   exists and (s is null or best-to-second gap < s): noise run at the second-best. No second-best: no noise run,
   flag `single_scored_lr`. Centre run at the best always. A round-1 cell without any score: hold.
6. Round 2: steps 1-3 once on all runs of both rounds (unstable runs remove their LR's score as in step 2); centre =
   best; flags `edge` (centre is the outward point), `bounded_by_instability` (the outward point is unstable),
   `noisy` (step 5 triggered), `single_scored_lr`, `centre_moved` (centre differs from the round-1 best). A cell
   without any score: hold.
7. Interpolated centres (recorded): B = 64 = sqrt(c16 x c256); B = 1024 = sqrt(c256 x c4096); B = 2048 =
   c256^(1/4) x c4096^(3/4).
8. s_c = |final loss of `lr<x>` - final loss of `lr<x>_c`| at the round-1 best x; if x is the P2 LR also
   |`lr<x>_r2` - `lr<x>_c`|. s and s_c are written as separate fields, labelled "same job, P2 LR" and "cross-job,
   saves on the centre run" (P3-C7); no field combines them. Flag per cell `gap_lt_s_c` (best-to-second gap after
   round 2 < s_c), recorded only. NaN/Inf (unstable) in either P2-LR run is listed under "report before round 2".

### 5.4 Outputs and exit codes
- `--round 1`: the JSON (inputs with sha256, commits and the code check, per cell: runs with round, class, final
  loss, scores, best, second, gap, s, triggers, flags, holds; the round-2 rows; criteria 1-2) and, only if no cell is
  on hold and criteria 1-2 pass, the TSV.
- `--round 2`: the JSON (as above plus centres, flags, interpolated centres, s, s_c, criteria 1-3, recorded values)
  and figs 1-4.
- Recorded only: for every run with a ledger, `throughput.tokens_per_s` and `peak_vram_reserved_gb`, each with its
  difference to P2 at the same method and B (F10), labelled as a check, not a like-for-like measurement (P3-C8: at
  B = 4096 every P3 update is a moment point); memory growth judged at B = 256 and 4096 only; the ledger `env` fields
  compared with P2's (F12; differences listed); for the runs at each final centre LR, the post-warmup
  (`step > 20`) gradient-norm quantiles 0.5, 0.9, 0.99, 0.999 and max; KL-SOAP `klsoap_clamp_fraction_mean`; SU per
  job from sacct (elapsed x 2) and the totals against 69.6 (round 1) and 25 (round 2).
- Exit codes: 0 = round 1: TSV written / round 2: `P3: COMPLETE`; 1 = a criterion failed for a run that is not
  incomplete (`P3: FAIL`); 2 = no such failure but a cell on hold (`P3: HOLD`); 3 = no verdict (argument error,
  unreadable input, an existing `--out`, TSV or figure file, a mismatch of 5.1, exception). stdout: per cell a short
  table (LR, tag, round, class, final loss, score), triggers and flags, then the overall line.
- Strict JSON as the ledger; existing files are never overwritten.

### 5.5 Figures (round 1: fig 1 only; round 2: figs 1-4), rules of spec 1-4 sec. 3.1 (title, axis labels with units,
source line with job ids and commit, methods by colour and marker, `text_problems`), each with its CSV:
1. `p3_fig1_loss_vs_lr`: final whole-dev fp32 loss against LR / P2 LR (log x), one panel per B, one line per method;
   unstable runs as crosses at the top edge; the centre circled (round 2).
2. `p3_fig2_curves`: point-evaluation loss (256 sequences, bf16) against tokens at the final centre LR, one panel per
   B, one line per method; vertical line at the decay start (S - K).
3. `p3_fig3_grad_norms`: the gradient-norm quantiles of 5.4 per method and B.
4. `p3_fig4_memory`: peak reserved memory at the centre LR against B per method, P2 values as hollow markers
   【参考値: 220-step runs】, 70 GiB line.

## 6. Tests: `tests/test_p3_check.py`, `tests/test_p3_jobs.py` (CPU, synthetic inputs, no network)

| # | What |
|---|---|
| T1 | Synthetic round 1, U-shaped final loss in log LR, best inside, gap > s -> exit 0; the TSV holds exactly 12 centre rows with the right tags, N, est and cap (first row of a method cold) |
| T2 | Edge: best at the lowest / highest grid point -> edge row at 3e-5 / 3e-2 (muon 0.0006 / 0.6) |
| T3 | Noise: gap < s; s null (one repeat diverged); one scored LR -> no noise row, flag `single_scored_lr`; tag k skips used suffixes (second-best is the P2 LR -> `_r3`) |
| T4 | Classes: `diverged` -> unstable, no hold; `stopped_cap`, `running`, complete with null final loss, unclassed `failed` -> hold, exit 2, no TSV; a `failed` run classed `unstable` / `incomplete` in the user-classes file -> as classed |
| T5 | Ties -> smaller LR; an LR with one valid and one diverged run is unscored; a round-1 cell without score -> hold |
| T6 | Round 2: the second-best's mean wins -> centre moves, flag `centre_moved`; outward point unstable -> `bounded_by_instability`; a diverged `_c` run removes its LR's score; a cell without score -> `P3: HOLD` |
| T7 | Realistic noise, both directions, with a same-configuration spread drawn from the P1b sizes (KL-SOAP up to 0.36, smaller at lower LR) and the P2 AdamW B16 runs (final losses 6.567, 6.529, 6.280): (a) the round-1 order is wrong and gap < s -> the rule triggers; (b) the order is wrong but s < gap -> the rule does not trigger (recorded as a known limit, not a failure of the code) |
| T8 | Criteria: missing ledger; `protocol_revision` differing from the job log's commit; missing log line; two runs with the same tag in one round-2 job (same LR at two B) both matched correctly by n; `steps_done` = S - 1; a null REQUIRED field; final train loss in `nonfinite_fields`; 70.01 GiB (70.0 passes); a valid centre run with 18 of 19 checkpoints -> the right FAIL with its reason; exit 1 wins over 2 only for runs that are not incomplete |
| T9 | Interpolation (5.3-7) and s_c (5.3-8) on known numbers; S, K, N from `T.horizon_steps` (incl. B = 2048: 319, 32, 287); existing `--out` / TSV / figure -> exit 3; an LR off the grid -> exit 3; a committed TSV differing from the recomputed rows -> exit 3 |
| T10 | Rerun: a `stopped_cap` run plus its `_rerun` (complete) -> the cell is scored with the rerun, criteria pass, the replaced run stays in the JSON |
| T11 | Figures: files written, titles and labels present, `text_problems` empty on synthetic data |
| T12 | Job scripts: `bash -n` on the 14 files (12 round-1, `p3_r2.sbatch`, `p3_submit.sh`); `--no-requeue`; with `DRY_RUN=1` the printed train.py commands of the 12 round-1 files equal, in order, a table written independently from README "P3: setup" and sec. 3 (method, B, micro-batch, LR string, tag, cap, est, COMMON) |
| T13 | Round trip: the TSV written in T1 (and a worst-case 36-row TSV) through `p3_r2.sbatch` DRY_RUN (rows in order, `--save-every` only on centre rows) and `p3_submit.sh 2` DRY_RUN (`--time` per method; the 36-row case is accepted: 2 x estimates <= 25 SU; a TSV over 25 SU is refused); `p3_r2.sbatch` exits 1 when the TSV is missing, has no row for the method, or the fake `git diff` is not empty |
| T14 | Non-DRY_RUN path with a fake python and `nvidia-smi` (as spec 2-1 T8b): a failing run -> job exit 1 and the next run still runs; the log lines parse with `LOG_LINE`; `p3_submit.sh 1` DRY_RUN prints 12 `sbatch` commands in table order with the right `--time` |
| T15 | CPU, train.py unchanged (P3-C7): for each of the four methods, a short run with `--save-every 2` and the same run without saves give bit-identical losses and final states (fp32, `--deterministic`, `--no-compile`, data from the generator of `tests/test_diagnostics.py`; 6a-a). A failure is a train.py finding: stop and report, no workaround |
| T16 | CPU, train.py unchanged (P3-C8): for each of the four methods, a full run to S with `--warmup-steps 2 --decay-frac 0.10 --final-lr-frac 0` ends `complete` with `horizon_fraction_reached` = 1; the multiplier of the last update is 0, and the parameters after the last update equal those before it (no step, no weight decay); a failure: stop and report |

## 6a. Implementation-plan review (Claude, 2026-10-19; decisions by the user, 18:44 EDT)
Claude Code's plan (no code written; HEAD `cbf6ef2`, clean; `scripts/` and `third_party/` identical to `f54abb7` and
`9dbffa1`): 17 files (12 round-1 job scripts, `p3_r2.sbatch`, `p3_submit.sh`, `p3_check.py`, two test files); F1-F13
confirmed in the code with quoted lines; the 3.2 table and F11 recomputed from `p2_verdict.json` (equal); the 72
DRY_RUN commands listed (equal to sec. 3, checked by Claude); bash 3.2 compatible shell (the Mac's `/bin/bash`).
Corrections and decisions:
- a. F5: `optimizer_config` is built at lines 403-426. F13: the m = 0.1 default schedule of `test_lr_schedule.py` is at
  lines 58-59 and the only m = 0 case at line 92 (a unit test of `lr_multiplier`, not a training run); Claude had
  "corrected" a reviewer's right numbers to wrong ones. T15's "test data of `tests/conftest.py`" does not exist: the
  data are generated per test module; T15/T16 use the generator of `test_diagnostics.py`.
- b. Q1 (round1_commit with reruns): `round1_commit` is the commit of the 12 `exp01-P3-r1-*` jobs (from their logs);
  if they differ: no TSV, `P3: FAIL` (exit 1), the JSON is written (Q3). Reruns are covered by the code check (c).
- c. Q2 (code check): every commit of a scored run (round 1, round 2, reruns) is checked with `git diff --quiet
  f54abb7 <commit> -- scripts third_party`; a difference: `P3: FAIL` (exit 1, no TSV); a git error: exit 3. Reason:
  P3 interprets its runs, and compares them with P2, on the premise of the same code (P3-C6, P3-C8).
- d. Q4 (env against P2): `--p2-ledger-dir` (default `logs/exp01_P2/ledger`, the Mac copy of 2026-10-17); the 24
  files' sha256 are checked against `p2_verdict.json` `inputs.sha256`. Software fields compared (python, torch,
  torch_cuda, cudnn, numpy, wandb, nvidia driver, Muon commit, TF32 flags, TORCH_COMPILE_DISABLE); node fields recorded.
  Missing directory or a hash mismatch: recorded as "not compared" with the reason; no effect on the verdict (a
  recorded-only item).
- e. Q5: two flags, `gap_lt_s_c` (`lr<x>` against `_c`) and `gap_lt_s_c_r2` (`_r2` against `_c`, when x is the P2
  LR); never combined (P3-C7).
- f. Q6: figures 2 and 4 draw every valid run at the centre LR (colour = method, line style = tag), so that the
  same-configuration spread is visible.
- g. Q7: `p3_submit.sh 1` runs `sbatch <file>` only; T14 checks the order and each file's `#SBATCH --time` against the
  table.
- h. Q8 additions accepted: `p3_r2.sbatch` checks `SLURM_JOB_NAME == exp01-P3-r2-<method>` outside DRY_RUN;
  `p3_submit.sh` checks the repository root and `logs/`; `p3_check.py` recomputes the 3.2 table from `p2_verdict.json`
  and exits 3 on a difference; the extra exit-3 consistency checks (tag LR against ledger LR, (method, B) against job
  name or TSV row, an unexpected ledger in a P3 job, an unknown job name, a round-2 job in `--round 1`).
- i. The ten small points of the plan are accepted as proposed (own data fixture; figure names from the `--out` stem;
  English labels in figures; `single_scored_lr` recorded for both rounds; rerun log lines matched by (job, tag,
  method); a round-2 cell without score is HOLD; the user-classes file format; a repeated round-1 analysis after the
  TSV exists needs the TSV moved (exit 3 otherwise); rerun SU listed separately; the source line on two lines if
  needed).
- j. T7 as planned: (a) the rule triggers and the round-2 data restore the true best (`centre_moved`); (b) the rule
  does not trigger (a known limit, documented); each with the wrong best on the lower and on the higher LR side.
- k. Acceptance addition: in the Mac `pytest` run, T15 and T16 must run for all four methods (no KL-SOAP skip; the
  Mac has `third_party/kl_opt.py`); their run time is reported.
- l. Implementation order: T15 and T16 first (a failure stops P3 and is reported, no workaround), then the round-1
  scripts and `p3_submit.sh 1` (T12, T14), then round 2 (T13), then `p3_check.py` (T1-T11).
- m. Carried to later phases (notebook 2026-10-19): the code check of (c) goes into the P4 and P5 specs; the Mac
  copy `logs/exp01_P2/` (read by (d)) is kept until the pilot ends.

## 6b. Independent review (2026-10-19, before the user's decision)
A reviewer who had not seen the design checked this spec (v2) against README "P3: setup" and the code. All A and B
findings were taken in this version: log lines keyed by (job, n, tag, method) (A1); the round-2 limit checked on the
estimates, worst-case caps 33.8 SU (A2, P3-C2); a user-classes file for `failed` runs (A3, P3-C4); reruns replace runs
in the criteria and each run's commit is compared with its own job log (A4, P3-C4); round membership, centre runs
after a move, TSV recheck (B1, P3-C5); unstable runs in step 6 (B2); NaN in the P2 pair, a round-1 cell without score,
tokens/s and memory of every run (B3); the cap formula stated (B4); S by half-to-even rounding, B = 2048 S - K = 287
(B5, P3-C1); repeated analyses (B6); the code freeze between rounds (B7, P3-C6); tests T7b, T10, T13 (B8). The C
findings were corrected in sec. 1 and 6. The arithmetic of 3.2 was recomputed by the reviewer and matches.
A second reviewer checked the P3 changes against P1, P1b and P2 (2026-10-19): no earlier conclusion changes (P2 and
P3 run the same `scripts/`; P1/P1b differ only in the `--diag-every` default, judged in spec 0-8); the findings on s_c,
the first GPU use of m = 0 and the limits of the comparisons with P2 became P3-C7 and P3-C8, tests T15-T16 and the
recorded fields of 5.3-8 and 5.4.

## 6c. Implementation review (Claude, 2026-10-19)
Claude Code's implementation (not committed; on `3a0c1a9`): the 17 files of 6a, `git diff --stat` empty (only new
files), `scripts/` and `third_party/` unchanged (checked on the Mac against `f54abb7`), `kl_opt.py` SHA-256 equal to
train.py's pinned value. pytest on the Mac (Claude Code's report): 416 passed, 1 skipped (the known `test_klsoap.py`
compile skip); before: 295 passed; T15 and T16 ran for all four methods (no skip), each in under 2 s. Not rerun by
Claude: the cloud workspace has no torch and the PyTorch wheel index is blocked there.
Checked by Claude:
- The 12 round-1 scripts against a table written independently from sec. 3: job name, `--time`, the six `run` lines
  (LR string, tag, cap, est, order) all equal; the script bodies identical to each other apart from the header and the
  run lines; `bash -n` on `p3_r2.sbatch` and `p3_submit.sh`.
- `p3_r2.sbatch` (TSV checks, `round1_commit`, the `git diff --stat` check of P3-C6, `--save-every` on centre rows
  only, the job-name check of 6a-h) and `p3_submit.sh` (round 1 `sbatch <file>`; round 2 sums in hundredths of a
  GPU-hour, `--time`, the 25 SU check on 2 x the estimates).
- `p3_check.py` against sec. 5.3 step by step: `classify` (step 1, P3-C4), `scores` (step 2), `ranked` (step 3, tie to
  the smaller LR), `round1_cell` (steps 4-5: edge, noise with s at the P2 LR, `single_scored_lr`, centre row always,
  holds), `round2_cell` (step 6, flags, s_c, s_c_r2, `gap_lt_s_c`), `interpolated` (step 7), `criteria` (5.2,
  incomplete runs give HOLD, not FAIL), `overall` (FAIL before HOLD), `main` (TSV only on round-1 OK; round 2 rechecks
  the TSV header and rows; `horizon` and `estimates` recompute F11 and 3.2 and stop on a difference; code check of
  every scored commit against `f54abb7`).
- T7, T15 and T16 read: T15 uses S = 250 so that the saves add moment reads (25 extra), B = 4 with micro-batch 2
  (gradient accumulation as at B >= 64), and compares losses, model and optimizer state, gradient norms, eval curve
  and final loss bit for bit; T16 checks the LR of every update, that update S - 1 changes the parameters and update S
  (LR 0) changes none.
Departures accepted (Claude Code's report, part 4): T13 lives in `test_p3_check.py` (it needs the TSV written by
`p3_check.py`); the 25 SU check also under DRY_RUN; TSV sums in integers and two-decimal rows enforced; extra input
checks in `p3_r2.sbatch`; extra exit-3 checks (ledger file name, `decay_steps`, `round1_commit` of the TSV); a missing
`ckpt_stat.txt` fails criterion 2 of the centre runs instead of exit 3; a `protocol_revision` that is not a 40-hex
commit fails the code check; P2-LR runs classed `unstable` by the user are listed under "report before round 2"; the
round-1 success line "P3 round 1: round-2 run list written (N rows)"; legends below the panels; unstable marks at 97%
of the panel height; **figures 2-4 tell runs apart by role (round-1 run, round-2 centre run, repeat, round-2 edge run)
instead of by tag (6a-f amended: a tag changes with the LR, a role is comparable across B)**; one bug found by the
tests and fixed (the noise tag `_r<k>` recomputed after round 2 counted round 2's own `_r3`; now from round-1 runs
only).
Remaining before submission: acceptance 2 (DRY_RUN of the 12 round-1 scripts and `p3_submit.sh 1` on a Bridges-2 login
node with the real git, after the merge and the pull).

## 7. Questions (settled by the user, 2026-10-19 18:09 EDT)
- Q1: the clarifications P3-C1 to P3-C8 in README, committed with this spec before any P3 job. **Decided: accept.**
- Q2: the round-1 figure (fig 1 with the `--out` stem). **Decided: yes** (it shows the loss against LR before round 2
  is submitted).

## 8. Acceptance
1. `pytest` all pass on the Mac (report counts); T1-T16 present (T15 and T16 test `train.py` as it is).
2. DRY_RUN of the 12 round-1 files and of `p3_submit.sh 1` on the Mac and on a Bridges-2 login node: equal to the T12
   table.
3. The review in the chat finds every row of sec. 1 matched in the plan and the code.

## 9. Out of scope
The P4 target, the upper-end test, the D6-2/D6-3 comparison, the clipping threshold (separate specs with their
criteria, before they are run); rerun job scripts (4.4); the copy commands (given in the chat); any change to
`train.py`.
