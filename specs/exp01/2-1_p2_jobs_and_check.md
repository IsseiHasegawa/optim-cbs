# spec 2-1: P2 job scripts (four methods) and the analysis script `p2_check.py`

- Status: 【決定】 2026-10-15 (written by Claude in the chat; Q1 decided and the text accepted by the user, 19:49 PDT).
- Implements: `experiments/exp01_pilot/README.md` "P2: setup", pre-registered in `f248f57` (branch
  `feat/2-1-p2-jobs`, pushed 2026-10-15 19:43 PDT) before any P2 job; decisions of notebook 2026-10-15 (D1 analysis on
  the Mac, D2 evaluation measurement, D3 caps 14.6 SU).
- Branch: `feat/2-1-p2-jobs` (on top of `f248f57`). Merge into `main` with `git merge --no-ff` after the review.
- Implementer: Claude Code (first an implementation plan, reviewed in the chat, then the code). Reviewer before any
  job: Claude (chat).

## 1. Facts this spec relies on (main `bbaf258`)

| # | Fact | Where |
|---|---|---|
| F1 | P1 job pattern to reuse: `cd $SLURM_SUBMIT_DIR`, repository-root check, `WANDB_DIR=$PROJECT/wandb`, `COMMIT` read first, `nvidia-smi` unless DRY_RUN, clean-tree check, `kl_opt.py` check, `run()` that continues after a failed run and prints `run <n> <tag> <optimizer> exit <code>`, job exit 1 if any failed, DRY_RUN prints the commands | `experiments/exp01_pilot/p1_j2_gpu_paths.sbatch` |
| F2 | `--max-steps` may not exceed the horizon S; `--max-steps` < S only for roles pilot/test; data must not repeat (`max_steps x B <= n_seq`) | `train.py` 458-475 |
| F3 | Defaults: `--data-dir $PROJECT/data/fineweb_edu_gpt2_7B`, `--data-in-memory`, `--micro-batch 64`, `--eval-seqs 256`, `--eval-divisions 200`, `--diag-every 5`, `--measure-skip 20`, `--log-every 10`, bf16, compile, TF32 | `train.py` 930-1003 |
| F4 | Ledger `throughput` fields: `measured_steps`, `tokens_per_s`, `step_time_median_s`, `step_time_p90_s`, `opt_step_median_s`, `soap_refresh_opt_step_median_s`, `soap_refresh_count`, `peak_vram_allocated_gb`, `peak_vram_reserved_gb`, `eval_time_total_s`, `checkpoint_time_total_s`, `startup_s`, `import_s`, `wall_time_s`, `loop_time_s`; record fields `final_eval_seconds`, `final_val_loss_full_fp32`, `nonfinite_fields`, `status`, `steps_done`, `protocol_revision` | `train.py` 1370-1405 |
| F5 | `REQUIRED_AT_START` (19 ledger fields) | `train.py` 73-77 |
| F6 | `eval_curve.jsonl` in `$PROJECT/checkpoints/<run_id>/`: one strict-JSON line per evaluation with `kind` (`point`, `final_subset`, `final_dev_full_fp32`, ...), `step`, `eval_seconds`, ... | `train.py` 1148, 1253-1261 |
| F7 | `scripts/eval_checkpoint.py <ckpt> --sizes ... --precisions ... --compile off|on|both --out <jsonl> --wandb-group <g>`: for each compile setting, precision and size (in the given order) one strict-JSON line `run_id, step, tokens, size, eval_seqs, precision, compile, loss, seconds, peak_vram_gb` (`max_memory_allocated`); W&B run `eval_<run_id>_step<step>`, job_type eval. Duplicated sizes are accepted. No cap argument. With compile on, the first evaluation of a precision includes the compilation | `scripts/eval_checkpoint.py` 29-139 |
| F8 | Helpers to reuse: `p1_check.py` `sha256_file`, `read_sacct`, `elapsed_hours`, `su_per_job`, `LOG_LINE`, `criterion`, `combine`; `p1_figures.py` `new_figure`, `finish`, `style`, `text_problems`, `DPI`, colours and markers per method (`METHOD_STYLE`) | `experiments/exp01_pilot/p1_check.py`, `p1_figures.py` |
| F9 | 2026-09-25 reference values 【参考値】 (job 47066180, commit 75e0ee0, B = 16/64/256/1024/4096, tokens/s): AdamW 974,813 / 1,078,471 / 1,084,750 / 1,086,026 / 1,084,578; SOAP 340,449 / 715,286 / 969,839 / 1,056,765 / 1,080,548; Muon 543,346 / 889,399 / 1,036,914 / 1,073,622 / 1,085,161 | `notebook/2026-09-25.md` 116-119 |

## 2. What must NOT change
- `train.py`, `eval_checkpoint.py`, `kl_opt.py`, `soap.py`, the P1/P1b scripts and records, the README "P2: setup"
  (except a clarification commit decided in sec. 6, before any P2 job).
- Every setting in README "P2: setup" (methods, B, LR, steps, OT, divisions, warmup, micro-batch, K, caps, `--time`,
  order, W&B group, tags).

## 3. Job scripts: `experiments/exp01_pilot/p2_j1_adamw.sbatch`, `p2_j2_soap.sbatch`, `p2_j3_muon.sbatch`, `p2_j4_klsoap.sbatch`

### 3.1 Common
1. `#SBATCH --partition=GPU-shared --gpus=h100-80:1 --output=logs/%x-%j.out`; `--job-name` `exp01-P2-J1-adamw`,
   `exp01-P2-J2-soap`, `exp01-P2-J3-muon`, `exp01-P2-J4-klsoap`; `--time` 02:09:00 (J1), 01:39:00 (J2, J3),
   01:51:00 (J4).
2. The F1 pattern unchanged (checks, `run()`, DRY_RUN, exit code). The header comment cites the README pre-registration
   commit `f248f57` and this spec.
3. `COMMON=(--experiment exp01 --role pilot --seed 101 --seed-role development --wandb-group exp01-pilot-P2-r1
   --data-dir "$PROJECT/data/fineweb_edu_gpt2_7B" --horizon-ot 8 --eval-divisions 200 --warmup-steps 20
   --max-steps 220 --save-final)`. Everything else stays the train.py default (F3), in particular K = 5.
4. Per run: `--optimizer <m> --lr <lr> --global-batch <B> --micro-batch <min(B, 32)> --cap-gpu-hours <c>
   --est-gpu-hours <e>` and, for the K check only, `--run-tag r1|nodiag|r2` (`nodiag` adds `--diag-every 0`).
   Untagged runs get no `--run-tag`; their log line prints `-` as the tag.
5. LR: adamw 1e-3, soap 3e-3, muon 0.02 (aux ratio default 0.015), klsoap 3e-3.

### 3.2 Runs, in this order

| Job | # | B | micro-batch | tag | `--cap-gpu-hours` | `--est-gpu-hours` |
|---|---|---|---|---|---|---|
| J1 adamw, J4 klsoap | 1 | 16 | 16 | r1 | 0.3 | 0.12 |
| | 2 | 16 | 16 | nodiag (`--diag-every 0`) | 0.1 | 0.02 |
| | 3 | 16 | 16 | r2 | 0.1 | 0.02 |
| | 4 | 64 | 32 | — | 0.1 | 0.03 |
| | 5 | 256 | 32 | — | 0.15 | 0.05 |
| | 6 | 1024 | 32 | — | 0.25 | 0.1 |
| | 7 | 4096 | 32 | — | 0.6 | 0.3 |
| J2 soap, J3 muon | 1 | 16 | 16 | — | 0.3 | 0.12 |
| | 2-5 | 64, 256, 1024, 4096 | 32 | — | 0.1, 0.15, 0.25, 0.6 | 0.03, 0.05, 0.1, 0.3 |

24 training runs. `--est-gpu-hours` are Claude's estimates from the F9 speeds 【推測】 (KL-SOAP as SOAP).

### 3.3 Evaluation measurement (J1 only, after run 7)
1. `RID=exp01-pilot-P2-r1_adamw_B1024_ot8_s101_j$SLURM_JOB_ID` (the run_id of run 6; with DRY_RUN and no
   `SLURM_JOB_ID`, the placeholder `j<jobid>`).
2. If `$PROJECT/checkpoints/$RID/final.pt` is missing: print `eval skipped: final.pt missing`, set the job's exit code
   to 1. Otherwise `mkdir -p $PROJECT/exp01/P2` and run
   `$PY scripts/eval_checkpoint.py $PROJECT/checkpoints/$RID/final.pt --sizes <sizes> --precisions bf16 fp32
   --compile both --out $PROJECT/exp01/P2/eval_checkpoint_$SLURM_JOB_ID.jsonl --wandb-group exp01-pilot-P2-r1`;
   print `eval exit <code>`; a non-zero code sets the job's exit code to 1. `<sizes>` = `256 256 1024 2048 all`
   (sec. 6 Q1).
3. DRY_RUN prints the command.

## 4. Analysis script: `experiments/exp01_pilot/p2_check.py` (runs on the Mac, D1)

### 4.1 Inputs
Under `--in-dir` (default `logs/exp01_P2/`, gitignored), copied from Bridges-2 after the four jobs end (commands given
in the chat): `ledger/<run_id>.json` (24); `ckpt/<run_id>/eval_curve.jsonl` (24); `final_pt_stat.txt` (`stat -c
'%n %s'` of the 24 `final.pt`); `eval_checkpoint.jsonl` (the J1 measurement file); `slurm/<job-name>-<job-id>.out`
(4); `sacct.txt` (`sacct -j <4 ids> -X -P --format=JobID,JobName,State,ExitCode,Elapsed,NodeList`). No W&B access
(no criterion needs it).
Arguments: `--in-dir`, `--jobs J1 J2 J3 J4` (adamw, soap, muon, klsoap), `--commit` (40 hex characters), `--out`
(default `experiments/exp01_pilot/results/p2_verdict.json`), `--fig-dir` (default `experiments/exp01_pilot/figures/`).
Run ids are built as in sec. 3 (`exp01-pilot-P2-r1_<m>_B<B>_ot8_s101_j<job>[_<tag>]`).

### 4.2 Criteria (README "Pass criteria", per run unless stated)
1. Exactly one log line `run <n> <tag> <m> exit 0` for the run in its job log (tag `-` or as printed for untagged
   runs, as the sbatch prints it); ledger `status == "complete"`, `steps_done == 220`, `throughput.measured_steps ==
   200`, `nonfinite_fields` empty, `first_train_loss` and `final_train_loss` finite.
2. No null in `REQUIRED_AT_START` (imported from `train.py`), in `throughput.tokens_per_s`, `step_time_median_s`,
   `step_time_p90_s`, `peak_vram_reserved_gb`, `eval_time_total_s`, `checkpoint_time_total_s`, nor in
   `final_eval_seconds`; soap and klsoap runs: `throughput.soap_refresh_count == 20`.
3. `throughput.peak_vram_reserved_gb <= 70`.
4. (adamw and klsoap) overhead = mean(`step_time_median_s` of B16 r1, r2) / `step_time_median_s` of B16 nodiag - 1;
   the larger of the two decides: `<= 0.03` -> "K = 5 stays"; `> 0.03` -> "K = 10 repeat needed" (README). Not
   rounded; the boundary is tested with `math.nextafter`.
Overall: `P2: PASS` if 1-3 pass for all 24 runs and 4 gives "K = 5 stays"; `P2: FAIL` if any of 1-3 fails (listed);
`P2: PENDING (K = 10 repeat)` if 1-3 pass and 4 does not; `P2: INCOMPLETE` if an input is missing and nothing failed.
Exit codes: 0 PASS, 1 FAIL, 2 INCOMPLETE, 4 PENDING, 3 no verdict (argument error, unreadable input, existing `--out`,
unexpected exception), as `p1_check.py` (spec 1-3 sec. 5a-4).
- Recorded, not judged: the ledger `protocol_revision` against `--commit` (a mismatch is listed).

### 4.3 Recorded values (README "Recorded only")
1. Per method and B (the B16 r1 run for adamw and klsoap): every F4 field, `final_eval_seconds`, the `final.pt` size
   (MB, from `final_pt_stat.txt`), the mean `eval_seconds` of the `point` lines and their count, and the cost basis
   `su_per_1e9_tokens = 2e9 / (3600 x tokens_per_s)`; the ratio to the F9 value 【参考値】 for adamw, soap, muon.
2. K check: the three medians per method, both overheads, |r1 - r2| / mean.
3. Evaluation measurement: every line of `eval_checkpoint.jsonl` with `seconds_per_seq = seconds / eval_seqs`; the
   first line of each (precision, compile) pair is flagged `warm_up` (sec. 6 Q1) and left out of the clean values;
   with compile on it includes the compilation.
4. SU per job from `sacct.txt` (elapsed x 2, H100) and their sum; the P2 cap 14.6 SU next to it.

### 4.4 Output
- `--out`: strict JSON (as the ledger) with the inputs (path, sha256), commit, job ids, every criterion (value,
  verdict, source, note), the overall verdict, the recorded values, the figure list.
- stdout: a table per criterion, the cost table (method x B: tokens/s, SU per 1e9 tokens, ratio to 9/25), the K check,
  the evaluation table, then the overall line.
- Figures by code (rules of spec 1-4 sec. 3.1: title, axis labels with units, a source line with job ids and commit,
  methods told apart by colour and marker, layout check with `text_problems`), each with its CSV, in `--fig-dir`:
  1. `p2_fig1_tokens_per_s`: tokens/s against B (log2 x axis), one line per method; the 9/25 values 【参考値】 as hollow
     markers, labelled so in the legend.
  2. `p2_fig2_step_time`: step time median and p90 against B (log-log), per method.
  3. `p2_fig3_peak_memory`: peak reserved (and allocated) GB against B, per method, with the 70 GB line.
  4. `p2_fig4_eval_time`: seconds per sequence by size, for each precision x compile, `warm_up` lines marked.
  5. `p2_fig5_k_check`: B16 step-time medians r1 / r2 / nodiag for adamw and klsoap, overheads written on the figure.
  A layout problem is listed in the JSON and on stdout; it does not change the verdict or the exit code.

## 5. Tests: `tests/test_p2_check.py` and `tests/test_p2_jobs.py` (CPU, synthetic inputs, no network)

| # | What |
|---|---|
| T1 | A synthetic input directory meeting every criterion -> `P2: PASS`, exit 0 |
| T2 | One failure at a time turns exactly its criterion to FAIL and the overall to FAIL: log line `exit 1`; status `stopped_cap`; `steps_done` 219; `measured_steps` 199; a non-empty `nonfinite_fields`; a null `REQUIRED_AT_START` field; a null `step_time_p90_s`; null `final_eval_seconds`; soap `soap_refresh_count` 19; `peak_vram_reserved_gb` 70.01 (70.0 passes) |
| T3 | K check: arithmetic on known medians; 0.03 exactly -> stays, `nextafter(0.03, 1)` -> PENDING (exit 4); the larger of adamw/klsoap decides |
| T4 | Cost basis and SU: `su_per_1e9_tokens` on known tokens/s; SU from a known `sacct.txt`; ratio to F9 |
| T5 | Evaluation table: `seconds_per_seq`; the `warm_up` flag on the first line of each (precision, compile) pair only, with sizes `256 256 1024 2048 all` |
| T6 | Missing ledger of one run -> its criteria FAIL with "<file> missing" (as spec 1-3 5a-4); a missing `eval_checkpoint.jsonl` -> evaluation values null with the reason, verdict unaffected; existing `--out` -> exit 3 |
| T7 | Figures: the five PNG and CSV files are written; titles and axis labels present; `text_problems` empty on the synthetic data |
| T8 | Job scripts: `bash -n` on the four files; with `DRY_RUN=1` and a fake `SLURM_SUBMIT_DIR`, the printed train.py commands equal, in order, a table written independently from README "Jobs and runs" (method, B, micro-batch, tag, caps, est, LR, COMMON), and J1 prints the eval_checkpoint command last |

## 6. Questions (settled by the user, 2026-10-15 19:49 PDT)
- **Q1 `<sizes>` of the evaluation measurement.** README: `--sizes 256 1024 2048 all`. With `--compile both`, the
  first compiled line of each precision includes the compilation (F7), so the 256 line with compile has no clean
  time. Options: (a) keep README as written; the first compiled 256 line of each precision is flagged
  `includes_compile` and no clean compiled time exists for 256; (b) `--sizes 256 256 1024 2048 all`: the first 256
  line absorbs the compilation (and the CUDA warm-up of the uncompiled pass), the second gives the clean time;
  needs a README clarification commit before any P2 job (recorded-only measurement, about 1 extra evaluation of 256
  sequences per setting, seconds). Claude's proposal: (b).
  **Decided: (b)** `--sizes 256 256 1024 2048 all`; README clarified in the same commit as this spec, before any P2 job.
  In the analysis, the first 256 line of each precision x compile setting is flagged `warm_up` (it absorbs the
  compilation or the CUDA warm-up) and the second 256 line is the clean value.

## 7. Acceptance
1. `pytest -q`: all pass; the only skip is the known V3 compiled test.
2. `git diff --stat main` touches only the four sbatch files, `p2_check.py`, the two test files, this spec, and the
   README/notebook commits of this branch.
3. Claude Code reports: changed files, pytest counts, `git diff --stat main`, the full DRY_RUN output of the four
   jobs, the T1 stdout, and every detail it decided.
4. `p2_check.py` is not run on real P2 outputs before the review and the merge.

## 8. Out of scope
- Copying the outputs from Bridges-2 (commands in the chat).
- The K = 10 repeat job (only if criterion 4 fails; written then, after the user's approval).
- The cost ledger of the main grid and budget layer 2 (after P2).
- Deferred items of spec 0-8 sec. 7.
