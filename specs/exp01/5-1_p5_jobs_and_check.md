# spec 5-1: P5 job script, submission script, run list and the analysis script `p5_check.py`

- Status: 【決定】 2026-10-21 09:49 EDT (written by Claude in the chat; v1, v2 and v3 checked by an independent reviewer,
  sec. 9; Q1 (a), Q3 (a) and the proposals of sec. 8 decided by the user, all as recommended).
- Implements: `experiments/exp01_pilot/README.md` "P5: setup", pre-registered in `48d11c4` (merge `49f107a`,
  2026-10-21 09:09 EDT) before any P5 job; notebook 2026-10-21 "P5 plan review and decisions", "P5: setup". Every rule,
  threshold and setting is the README's; this spec only says how to compute and run it. Where the two differ, the
  README wins and the difference is reported. "README n" = line n of `experiments/exp01_pilot/README.md` at `49f107a`.
- Branch: `feat/5-1-p5-code` (from `main` at `49f107a` or later). Merge into `main` with `git merge --no-ff` after the
  review.
- Implementer: Claude Code (first an implementation plan, checked against sec. 1 in the chat, then the code).
  Reviewer before any job: Claude (chat).
- Where things run: `p5_train.sbatch` on Bridges-2 compute nodes (H100, `$PROJECT/envs/soap`, no new package);
  `p5_submit.sh` and DRY_RUN on a login node (no computation); `p5_runs.py` on both (standard library only);
  `p5_check.py` and the tests on the Mac (`.venv`; numpy and matplotlib as `p4_check.py`; git; no new package).
- Must stay unchanged: everything under `scripts/` and `third_party/` (equal to `f54abb7`; README 1199), the P1-P4
  scripts and records (`p4_check.py`, `p4_eval_ckpts.py`, `p4_setting.py` are imported or called, never edited), the
  rules of README "P5: setup", the notebooks.

## 1. Facts this spec relies on (read at `49f107a`; `scripts/` and `third_party/` equal to `f54abb7`)

| # | Fact | Where |
|---|---|---|
| F1 | Options and defaults: `--horizon-ot` required; `--clip-norm` default inf; `--diag-every` default 5; `--save-every` default 0; `--save-final`; `--eval-seqs` default 256 (used as min with `dev.n_seq`); `--eval-precision`; `--eval-compile` / `--no-eval-compile` default off; `--micro-batch` default 64; `--run-tag` | `scripts/train.py` 936-1004, 1133 |
| F2 | S = round(OT x 20P / (B L)), K = round(f S), exact (Fraction, half to even); `max_steps` = S when not given; warmup + K <= S and no data repetition are checked | `scripts/train.py` 429-435, 454-475, 1115-1120 |
| F3 | Point evaluations: point k (1..200) at update ceil(k S / 200) (the first update whose cumulative tokens reach k x S B L / 200); the last point is at S, so no `final_subset` row | `scripts/train.py` 488-499, 1150-1154, 1358-1363 |
| F4 | Checkpoints `$PROJECT/checkpoints/<run_id>/step_<7-digit step>.pt` at every multiple of `--save-every` below `max_steps`, `final.pt` with `--save-final`; `grad_norms.npy` and `eval_curve.jsonl` beside them (`kind` = point, final_subset, final_dev_full_fp32; fields `step, tokens, k_first, k_last, val/loss, eval_seqs, eval_precision, eval_seconds`) | `scripts/train.py` 1147-1148, 1253-1261, 1349-1350, 1364-1372 |
| F5 | `clip_grad_norm_(..., args.clip_norm)` returns the pre-clip norm, stored in `grad_norms.npy` (from update `grad_norms_first_step`); ledger `clip_norm` (null if inf), `clipping`, `clip_count` = stored norms > `clip_norm` (warmup included), `clip_rate`, `klsoap_clamp_fraction_mean` | `scripts/train.py` 1193-1194, 1296, 1417-1421 |
| F6 | `eval_model = torch.compile(model)` if `--eval-compile`, used by the point and the final evaluations; `eval_compile` is in neither the ledger nor `eval_curve.jsonl` | `scripts/train.py` 1155, 1255, 1372; spec 4-1 sec. 6c item 4 |
| F7 | Ledger `status`: complete, diverged (non-finite loss), stopped_cap, failed (exception); `throughput.steps_done`, `throughput.peak_vram_reserved_gb`, `final_val_loss_full_fp32`, `horizon_steps`, `protocol_revision` (commit), `estimated_gpu_hours`, `hard_gpu_hour_cap`. `train()` returns normally for complete, diverged and stopped_cap, so the process exits 0; only failed raises | `scripts/train.py` 1172, 1319, 1352, 1356, 1385, 1392-1405, 1438-1442 |
| F8 | run_id = `{group}_{optimizer}_B{B}_ot{OT:g}_s{seed}` + `_j<job>` + `_<tag>`; with OT = 8: `..._ot8_s101_j<job>_<tag>`; an existing ledger stops the run | `scripts/train.py` 1042-1056, 1125-1126 |
| F9 | `p4_eval_ckpts.py`: `--list` (lines `<k> <path>`), `--sizes`, `--precisions`, `--compile off/on`, `--out`, `--wandb-group`; TF32 on; each checkpoint's own micro-batch; every listed checkpoint is evaluated in every size x precision; one row per evaluation (`checkpoint, run_id, step, tokens, size, eval_seqs, precision, compile, loss, seconds, peak_vram_gb, ckpt_index, micro_batch, order, tf32`), flushed at once; W&B name `p4_eval_<SLURM_JOB_ID>_<compile>`, `job_type="eval"` | `experiments/exp01_pilot/p4_eval_ckpts.py` 37-55, 74-128 |
| F10 | Cost basis: P2 `tokens_per_s` per method and B (`results/p2_verdict.json`, `runs[].recorded.tokens_per_s`, tag None or r1; README "P2: results" table, README 499-504); seconds per evaluated sequence `PER_SEQ_S` (bf16 / fp32, compile off / on: 1.14 / 2.15 / 0.309 / 1.87 ms), final evaluation 27.1 s, one save 0.85 s, cold start 644 s, warm start 33 s; B = 512 / 2048 rates = the means of 256 and 1024 / 1024 and 4096 | `experiments/exp01_pilot/p4_check.py` 86-89, 541-557 |
| F11 | P4 job and submission patterns to copy: job-name check, clean tree, `kl_opt.py` present, `git diff --quiet f54abb7 -- scripts third_party` (exit 2), `cmd <n> <tag> <command>` and `run <n> <tag> <method> exit <code>` lines, `--no-requeue`, `--output=logs/%x-%j.out`; `p4_submit.sh` refusals (dirty tree, code differs, an `exp01-` job R or PD), `--time` = cap + 15 min rounded up to the minute, `squeue` without the user column | `experiments/exp01_pilot/p4_upper.sbatch`, `p4_submit.sh`; spec 4-1 sec. 6a Q9, Q12 |
| F12 | P4 values used by P5, in `results/p4_stage1.json` `values`: `tau.value` = 19.785115694999902; `sigma_m` (max 0.4689655172413793, AdamW); `m_m` (max 0.25224095582962036, SOAP); `pairs` (the largest cross-job `m`-type pair at B = 256: 0.09424605965614319, AdamW); `inputs.p3_sha256` (SHA-256 of the P3 copies of 30 runs; the curves of 12 runs at B = 256, 3 per method). `results/p4_upper4096.json`: B = 4096 fails at 1x. P4 stage 3 writes `results/p4_verdict.json` only when its verdict is COMPLETE or FAIL (a result that waits for a decision goes to `p4_verdict_decide_<commit7>.json`); U is `values.upper_end`, the verdict `values.verdict`; FAIL means a run check or the code check failed, so criterion 4 ("U") does not pass | the files; `p4_check.py` 1140-1185, 1259-1270 |
| F13 | Helpers to import, not change: `p4_check` `reach`, `first_at_fraction`, `split_warmup`, `firing`, `classify`, `cmd_lines`, `upper_lr`, `ref_id`; `p3_check` `read_ledgers`, `tag_of`, `up`, `P_README`; `p1_check` `Inputs`, `ScriptError`, `sha256_file`, `read_sacct`, `elapsed_hours`, `criterion`; `p4_setting` `SETTINGS` (cost order); `p1_figures` figure rules. `p4_check.finish` writes a P4 source line, so `p5_check.py` has its own | the files; `p4_check.py` 791-802 |

Computed from F2-F3 (Claude's computation; `tests/test_p5_runs.py` and `p5_check.py` check it against `train.py`):

| B | S | K | S - K | `--save-every` N = ceil(S/20) | last allowed update floor((S-K)/(1+0.4689655...)) | last point <= it | first points |
|---|---|---|---|---|---|---|---|
| 256 | 20,423 | 2,042 | 18,381 | 1,022 | 12,512 | 12,459 | 103, 205, 307 |
| 512 | 10,211 | 1,021 | 9,190 | 511 | 6,256 | 6,229 | 52, 103, 154 |
| 1024 | 5,106 | 511 | 4,595 | 256 | 3,128 | 3,115 | 26, 52, 77 |
| 2048 | 2,553 | 255 | 2,298 | 128 | 1,564 | 1,558 | 13, 26, 39 |
| 4096 | 1,276 | 128 | 1,148 | 64 | 781 | 779 | 7, 13, 20 |

- 200 distinct point steps at every B above; 19 checkpoints below S at every B, plus `final.pt`.
- B = 256: checkpoints 1 / 3 / 5 / 10 at updates 1,022 / 3,066 / 5,110 / 10,220; point k = 10 is at update 1,022
  (= checkpoint 1); the first point at or after u_c = 3,375.7 is k = 34 at update 3,472; the first points at >= 20% /
  30% / 50% of the horizon tokens are at 4,085 / 6,127 / 10,212 (k = 40 / 60 / 100). B = 4096: 256 / 383 / 638.
- The 8x B = 256 points at or before update 2,298 are 22; 21 of them (all except 1,736) are also 1x B = 256 point steps
  (1x S = 2,553).

## 2. Run list `experiments/exp01_pilot/p5_runs.py` (standard library only)

- The one source of the P5 run rows, used by `p5_submit.sh`, `p5_train.sbatch` and `p5_check.py`:
  `python p5_runs.py rows first` and `python p5_runs.py rows u8x <U>` print a header line (`# p5_runs.py rows first` or
  `# p5_runs.py rows u8x <U>`), the rows (tab-separated) and comment lines with the expected SU (2 x the unrounded
  estimates, step-1 evaluation included); `python p5_runs.py row <method> <B>` prints one row (B = 256 or 4096 from
  `first`, 512 / 1024 / 2048 from `u8x`) and exits 1 for any other method or B.
- Columns: `method, B, lr, tag, S, K, save_every, last_allowed, eval_seqs, eval_precision, eval_compile, clip_norm,
  est_gpu_h, cap_gpu_h, step1_est_gpu_h, time`.
  - `first`: 8 rows, order adamw, soap, muon, klsoap x B = 256, 4096; LR strings of README 1209 (adamw "1e-3" / "3e-4",
    soap "3e-3" / "3e-3", muon "0.02" / "0.06", klsoap "3e-3" / "1e-3").
  - `u8x <U>`: 4 rows at B = U, U in {512, 1024, 2048} only (1x U = 256 or 4096 has no U-at-8x runs, README 1168; any
    other value exits 1); LR = `p4_check.upper_lr` (c256^(1-w) x c4096^w, w = 0.25 / 0.5 / 0.75, 6 significant
    digits), the strings of the P4 upper-end run list: adamw 0.000740083 / 0.000547723 / 0.00040536, soap 0.003, muon
    0.0263215 / 0.034641 / 0.0455901, klsoap 0.00227951 / 0.00173205 / 0.00131607.
  - Tag `lr<lr>` (the B is in the run_id, F8) 【提案】.
  - S, K by the exact rule of F2 with P = 33,460,992, L = 1,024, OT = 8, f = 0.10; N = ceil(S / 20); last_allowed =
    floor((S - K) / (1 + max sigma_m)), with max sigma_m read from `results/p4_stage1.json`, equal to 0.4689655 to 7
    decimals (else exit 1); the five values of the table above are written in the file and checked (else exit 1).
  - eval_seqs 11791 (`dev.bin`, README 1197), eval_precision bf16, eval_compile on; clip_norm = `repr` of
    `values.tau.value`, which must be the string `19.785115694999902` (README 1195; else exit 1).
  - est (unrounded) = (S B L / tokens_per_s + 200 x 11,791 x 0.309e-3 + 27.1 + 20 x 0.85 + 644) / 3,600 GPU-h, tokens/s
    from F10; est_gpu_h = up(est); cap_gpu_h = up(1.5 x the unrounded est) (`p3_check.up`, rounding up to 0.01; spec
    4-1 6a Q12).
  - step1 (unrounded; B = 256 only, also in a rerun of B = 256) = (3 x (256 + 1,024 + 2,048 + 11,791) x (1.14 + 2.15) x
    1e-3 + 3 x 5 + 33) / 3,600 = 0.05478 GPU-h (the 33 s warm start of a second process in the same job);
    step1_est_gpu_h = up(step1) = 0.06; 0 at other B.
  - time = cap_gpu_h x 60 + 15 + 1.5 x step1 x 60 minutes (README 1216: "plus the step-1 evaluation (~3 min)"; the 1.5
    factor is Claude's 【提案】), rounded up to the minute, as `hh:mm:00`; computed in integer hundredths of a GPU-hour
    and integer microseconds where possible, as `p4_submit.sh`.
  - A step-1-only job (kind `s1`, Q3 (a)) is a job of its own, with a cold start: s1 est (unrounded) = (3 x 15,119 x
    3.29e-3 + 3 x 5 + 644) / 3,600 = 0.2245 GPU-h (~0.45 SU); its time = 1.5 x it x 60 + 15 minutes, rounded up = 36
    min (`00:36:00`); `python p5_runs.py s1` prints this row.
- Expected values (Claude's computation from the README P2 table, 【推測】; the code uses `p2_verdict.json`):
  - est 1.77 / 1.94 / 1.84 / 1.95 GPU-h at B = 256 and 1.77 / 1.78 / 1.77 / 1.76 at B = 4096 (adamw / soap / muon /
    klsoap; README 1215's 1.77 / 1.93 / 1.83 / 1.94 and 1.76-1.77 are the same values rounded to nearest).
  - Unrounded sum 14.53 GPU-h = 29.06 SU (README 1332); step-1 evaluation 4 x 0.05478 = 0.22 GPU-h = 0.44 SU (README
    1332's ~0.36 SU includes the checkpoint loads but not the 33 s start); first P5 submission 29.50 SU expected; caps
    43.66 SU.
  - `--time` 02:59:00 / 03:15:00 / 03:05:00 / 03:16:00 at B = 256 and 02:54:00 / 02:55:00 / 02:54:00 / 02:54:00 at
    B = 4096.
  - U at 8x: 14.59 / 14.26 / 14.19 SU expected at U = 512 / 1024 / 2048 (README 1219: 14.2-14.6).

## 3. Job script `experiments/exp01_pilot/p5_train.sbatch <kind> <method> <B> [<run_id>]`

- Kinds and job names (at most 24 characters, so that `squeue -o "%.24j"` shows them whole) 【提案】:
  - `first`: `exp01-P5-<method>-B<B>`, B = 256 or 4096.
  - `u8x`: `exp01-P5-U8-<method>-B<B>`, B = 512, 1024 or 2048.
  - `re` (rerun of a training run): `exp01-P5-re-<method>-B<B>`, any of the five B.
  - `s1` (step-1 evaluation only, of an existing B = 256 run; Q3 (a)): `exp01-P5-s1-<method>`, with
    the run_id of the run as the fourth argument (it must match `exp01-pilot-P5_<method>_B256_ot8_s101_j<digits>_<tag>`
    with the row's tag or `<tag>_rerun`).
  - The job refuses another name (F11).
- One run per job (README 1208). Steps:
  1. `mkdir -p $PROJECT/exp01/P5`; the F11 checks (header citing `48d11c4` and this spec; `set -euo pipefail`;
     repository root; job name; `WANDB_DIR`; commit printed; `nvidia-smi` unless DRY_RUN; clean tree; `kl_opt.py`
     present; code check against `f54abb7`, exit 2).
  2. The row from `p5_runs.py row <method> <B>` (exit 1 if none). Tag = the row's tag, or `<tag>_rerun` for kind `re`.
  3. Training (kinds `first`, `u8x`, `re`): `COMMON` = the P4 upper-end `COMMON` (F11) with `--wandb-group
     exp01-pilot-P5` and `--horizon-ot 8`; per run: `--optimizer`, `--lr <string>`, `--global-batch B`, `--micro-batch
     32`, `--cap-gpu-hours`, `--est-gpu-hours`, `--run-tag`, `--clip-norm 19.785115694999902`, `--save-every N`,
     `--eval-seqs 11791 --eval-precision bf16 --eval-compile`. The line `cmd 1 <tag> <command, printf %q>` is printed
     before the run and `run 1 <tag> <method> exit <code>` after it (F11). No `--resume` (README 1299).
  4. Step-1 evaluation (README 1223; B = 256 in kinds `first` and `re`, and kind `s1`): the job writes
     `$PROJECT/exp01/P5/step1_list_<job>.txt` (`3 <path>`, `5 <path>`, `10 <path>`: `step_0003066.pt`,
     `step_0005110.pt`, `step_0010220.pt` in `$PROJECT/checkpoints/<run_id>/`, run_id by F8, or the argument for `s1`)
     and runs `p4_eval_ckpts.py --list <it> --sizes 256 1024 2048 all --precisions bf16 fp32 --compile off --out
     $PROJECT/exp01/P5/step1_<job>.jsonl --wandb-group exp01-pilot-P5` (24 rows), printing `cmd step1 <command>` before
     and `step1 exit <code>` after. If a file is missing, it prints `step1 skipped: <files>` and the job exits 1. The
     training exit code does not gate it (a diverged run exits 0, F7; its checkpoints are evaluated if present; the
     analysis stops anyway). In DRY_RUN the existence check is skipped and the list and command are printed.
  5. Exit 0 if every step exited 0, else 1. DRY_RUN=1 prints the commands and runs nothing.

## 4. Submission `experiments/exp01_pilot/p5_submit.sh` (login node)

- Forms: `first`; `u8x <U>`; `re <method> <B> (--u8x-due <U> | --u8x-not-due)`; `s1 <run_id> (--u8x-due <U> |
  --u8x-not-due)` (Q3 (a)). The flag states whether `p5_check.py --stage 1` has said "U at 8x: due" (sec.
  5.3); the script cannot know it (no pull, below) and refuses a `re` or `s1` without one of them.
- Checks as `p4_submit.sh` (F11): HEAD printed, clean tree, code check, `logs/` exists, refusal (exit 1) if an `exp01-`
  job is RUNNING or PENDING. No `git fetch`, no pull.
- Rows from `p5_runs.py`: `first` 8 jobs; `u8x <U>` 4 jobs (U in {512, 1024, 2048}, else exit 1); `re` 1 job; `s1`
  1 job (the s1 row of sec. 2: cold start, ~0.45 SU, `00:36:00`).
- Budget rules, computed and enforced before any `sbatch` (refusal = exit 1, nothing submitted); each term printed:
  - Use (README 1170-1171) = 60.43 (P1-P2 7.49 + P3 52.94, README constants) + 2 x the elapsed hours of every row of
    `sacct -X -P -n -S 2026-10-20 -o JobID,JobName,State,Elapsed` whose JobName starts with `exp01-P4-` or `exp01-P5-`,
    all states (a cancelled or resubmitted job counts) 【提案】. P3-C7 jobs: none before P5 ends (README 1340), so its
    planned ~1 SU is added as a constant.
  - Pilot rule (README 1171-1175): use + 2 x the unrounded est of the jobs being submitted + 1.0 (P3-C7) + 2 x the
    unrounded est of the 4 U-at-8x rows if `--u8x-due <U>` and no `exp01-P5-U8-` row is in sacct yet (once submitted,
    their use is in sacct) + 3.9 (reserve; 0 if an `exp01-P5-re-` job is in sacct or this submission is `re`) <= 125.0.
    U at 8x is not counted before it is due (README 1174). A P4 rerun does not release the P5 reserve 【提案】.
  - P5 limit (README 1333-1335), forms `first`, `s1`, and `re` with B = 256 or 4096: 2 x the elapsed hours of the
    `exp01-P5-` rows other than `exp01-P5-U8-` and the `exp01-P5-re-` rows at B = 512-2048, + 2 x the unrounded est of
    the jobs being submitted <= 34.0.
  - Also printed: the caps of the jobs being submitted (budget layer 1, README 1338: the user compares spent + caps +
    reserve 295 with `projects`) and the checkpoint storage of README 1339 (~85 GB first, ~42.5 GB U at 8x; the user
    checks `projects`).
- `u8x <U>` is submitted only when stage 1 says "U at 8x: due, U = <U>"; the script prints this reminder; stage 2
  checks the runs' B against U (exit 3). If the script refuses `u8x` on budget, the user records `u8x_budget` =
  refused (sec. 5.5) and stage 2 labels it "not run: budget".
- `re` and `s1` only after the user's approval, recorded in the notebook and in `p5_user_decisions.tsv`; the script
  prints the reminder.
- DRY_RUN=1 prints the `sbatch` lines (the checks and the budget still apply). Job status printed with `squeue --me -o
  "%.10i %.24j %.8T %.10M"`.
- No pull on Bridges-2 from the first P5 submission until P5 ends (reruns and U at 8x included): they use the same
  commit (README 1220, 1300). So the P3-C7 code must not be on `main` when Bridges-2 pulls for P5 (README 1340).

## 5. Analysis `experiments/exp01_pilot/p5_check.py` (Mac)

### 5.1 Inputs and arguments
- `--stage 1|2`; `--in-dir` (default `logs/exp01_P5/`, gitignored; copies from Bridges-2 with a SHA-256 manifest,
  commands given in the chat): `ledger/<run_id>.json`, `ckpt/<run_id>/eval_curve.jsonl`, `ckpt/<run_id>/grad_norms.npy`,
  `step1_<job>.jsonl`, `slurm/<job-name>-<job>.out`, `sacct.txt` (`sacct -X -P -S 2026-10-20 -o
  JobID,JobName,State,ExitCode,Elapsed,NodeList`); `--p3-dir` (default `logs/exp01_P3_r2/`: the 12 1x B = 256 curves
  of F12, SHA-256 equal to `inputs.p3_sha256`, else exit 3); `--jobs` (job ids); `--commit` (40 hex, recorded);
  `--repo`; `--out-dir` (default `experiments/exp01_pilot/results/`); `--fig-dir`; `--user-decisions` (default
  `experiments/exp01_pilot/p5_user_decisions.tsv`, read only if committed, else exit 1); `--p4-verdict` (default
  `experiments/exp01_pilot/results/p4_verdict.json`; it must be committed; P4 never overwrites an output, so after a
  P4 FAIL and a re-run the final P4 verdict may be at another committed path). Existing outputs are never overwritten
  (argparse error, as P4).
- Committed inputs read from `--repo`: `results/p4_stage1.json` (F12), the `--p4-verdict` file (U, sec. 5.3 item 4),
  `results/p2_verdict.json` (through `p5_runs.py`).
- Input checks (exit 3): S, K, N, last_allowed from `T.horizon_steps` equal `p5_runs.py`; each curve's point steps
  equal `T.token_point_steps(S B L, B L)`; every point row has `eval_seqs` 11791 and `eval_precision` bf16; ledger
  `clip_norm` == 19.785115694999902 exactly and `clipping` true; each training run's `cmd` line has `--optimizer`,
  `--lr`, `--run-tag`, `--global-batch`, `--micro-batch` (32), `--horizon-ot` (8), `--clip-norm`, `--save-every`,
  `--eval-seqs`, `--eval-precision` equal to its row, `--eval-compile` present and `--no-eval-compile` absent (README
  1205, 1312; spec 4-1 6c item 4), each given once; ledger `estimated_gpu_hours` and `hard_gpu_hour_cap` equal the
  row's est_gpu_h and cap_gpu_h.

### 5.2 Runs and classes (README "Run failures", 1287-1300)
- Expected: one `first` job per row of `rows first` (job names from sacct). A `re` job is a rerun of the run of the same
  method and B; it must be approved in the decisions file (else exit 3).
- Class by `p4_check.classify` (valid / unstable = diverged / incomplete). Every `failed` run is reported and needs
  `class_<run_id>` (unstable | incomplete) before the rule continues (README 1289, 644-645: a failed run with a
  linear-algebra error is classed by the user; Claude's reading: the script does not judge the error type) 【提案】.
- Criterion-1 checks per run (README 1311-1312): ledger, `throughput.steps_done` = S, `horizon_steps` = S, finite
  first and final training loss, `peak_vram_reserved_gb` <= 70 GiB, `protocol_revision` = the commit of the job log,
  `scripts/` and `third_party/` at that commit equal to `f54abb7` (git), `REQUIRED_AT_START` not null, the `cmd` line.
  Step-1 rows of each valid B = 256 run: 24, finite, `compile` false, `tf32` true for bf16, `run_id` equal to the run;
  missing or partial rows put the cell on hold (exit 1; Q3), not exit 3. If an approved `s1` job exists for the run,
  its 24 rows are used; the training job's partial rows are recorded and never mixed with them.
- Consequences:
  - Diverged B = 256 reference run: STOP (exit 1): no target, gate or U at 8x; steps 1, 3, 4 not computed. A rerun of
    it is recorded as exploratory and never used (README 1292-1295). Stage 1 becomes final with `stop_<run_id>` =
    acknowledged: the 8x targets, the gate and U8 are "not determined (user's decision)" 【提案: label】, and go to P6.
  - Diverged B = 4096 or U-at-8x run: its method fails the upper-end test at that B; no automatic rerun (README
    1290-1291). A user-approved rerun of it is exploratory and never used.
  - Incomplete run: its cell and the judgements that use it are on hold (exit 1) until `rerun_<run_id>` = approved
    (only then does a rerun replace the run) or declined (the cell is "not run: incomplete"; for a reference run the 8x
    target is not determined and goes to P6) (README 1296-1298). An incomplete run never counts as a failure that
    triggers U at 8x.
- Stage 1 is final only when no run is undecided: a failed run without `class_`, an incomplete run without
  `rerun_`, an approved rerun of an incomplete run or an approved `s1` job whose output is not yet in `--in-dir` all
  give HOLD for the whole stage (exit 1), even if another method already decides a test 【提案】. So a later rerun never
  changes a final stage 1. Exploratory reruns (of unstable runs) never hold stage 1; they are recorded in stage 2.

### 5.3 Stage 1 (README 1322-1324) -> `results/p5_stage1.json`, figures (a), (b)
1. Step 1 (README 1222-1236), needs the four reference runs valid with complete step-1 rows: d = loss(setting) -
   loss(all fp32) at checkpoints 3, 5, 10 of the four runs (12 values per setting, compile off); range = max d - min d;
   delta = min over the four runs of (loss(p1) - loss(p2)) / (k2 - k1), p1, p2 = `p4_check.first_at_fraction(run, 2,
   10)` and `(3, 10)` on the P5 point curves; production setting = all bf16 if its range < delta, else the first setting
   in the cost order of `p4_setting.SETTINGS` with range < delta (all fp32 if none passes; d = 0 there, so it passes
   iff delta > 0). If it is not all bf16: reported "8x production setting <s>; production cost from README 962-963;
   P6 decides" (README 1229-1231), no stop; P5's targets, reaches and judgements stay all bf16. Recorded: the passing
   settings; per setting, the spread of d within each bin `math.floor(5 x loss_all_fp32)` over the 12 checkpoints
   (README 1233-1234).
2. Step 3 (README 1246-1260):
   - target(p) = the largest compile-off step-1 loss of the four runs at checkpoint 3 / 5 / 10 for p = 0.15 / 0.25
     (primary) / 0.5, in all bf16 (used) and in each of the 8 settings (recorded; README 982 through README 1081).
   - Reach = `p4_check.reach(points, target)` on the point curves (all bf16, compile on).
   - Depth condition: no reference run reaches the primary target at an update < u_c, i.e. every first reach is at
     update >= 3,472 (u_c = (1 + max sigma_m) x 2,298 and 3,472 computed and checked against the README values); a run
     that never reaches it does not violate the condition (README 1085: "so that no run reaches it before u_c";
     Claude's reading 【提案】). Else
     the primary target is lowered to l_min - 1e-4, l_min = the lowest point loss of the four runs at updates < u_c.
     The sensitivity targets are marked if they fail the same condition (values unchanged).
   - Hold: lowered <= target(0.5) -> every judgement flagged and U at 8x held (key `u8x_hold`).
   - V3 (if lowered): every reference run has a point at update <= 18,381 with loss <= the lowered target, else STOP
     before the target is used (key `accept_v3`).
   - V1 (Q1 (a)): every reference run's point loss at update 1,022 (point k = 10 = checkpoint 1; all bf16, compile on)
     is above target(0.15) (all bf16, compile off); a failure stops before the targets are used and the user decides
     (`accept_v1`), as at 1x (README 985-988).
   - Recorded: l_deep (the largest over the four runs of each run's lowest point loss up to S - K) and whether l_deep <
     l_min - 1e-4; per reference run and target, the loss drop over the interval that brackets the first reach (README
     1235-1236) and the interval in updates.
3. Step 4 for B = 256 and 4096 (README 1262-1264): method m passes at B if its valid run has a point at update <=
   last_allowed(B) with loss <= the primary target (`reach(points, target, end=last_allowed)`); a diverged run fails;
   an incomplete run holds; a declined one makes the method "not determined". B fails if any method fails; else it is
   held or not determined if any method is; else it passes. Gate = B = 256 passes. Recorded only, in a separate field
   `recorded_only_tests` that no decision reads (README 1157-1160): "a point at or before S - K with loss <= target -
   margin" with margin 0.25224095582962036 (max m_m) and 0.09424605965614319 (the largest B = 256 cross-job pair, F12),
   and the time margin floor((S - K) / (1 + sigma_m[m])) per method.
4. U at 8x (README 1161-1168, 1265-1270). U = `values.upper_end` of the committed `--p4-verdict` file if its
   `values.verdict` is COMPLETE, else "U not determined" (F12) 【提案; was Q2 in v1】. Outcome, first match:
   - a STOP or HOLD of steps 1-3, or B = 4096 held: HOLD (exit 1).
   - target not determined because a reference run is incomplete and its rerun declined, or its `s1` job declined:
     "not run: incomplete" (README 1269, 1296-1298).
   - target not determined by `stop_` acknowledged or `accept_v1` / `accept_v3` = no: "not run: user's decision"
     【提案】.
   - B = 4096 passes: no U-at-8x runs.
   - B = 4096 not determined (declined rerun, no failing method): "not run: incomplete" (if the gate also fails, both
     reasons are recorded).
   - B = 4096 fails and U not determined: WAIT (exit 1; stage 1 is run again after P4 stage 3; key `u8x` = not_submit
     gives "not run: user's decision"). U is waited for even when the gate fails, so that the label does not depend on
     when P4 stage 3 is committed 【提案】.
   - B = 4096 fails and 1x U = 4096: none (README 1168).
   - B = 4096 fails and 1x U = 256: no U-at-8x runs (README 1168: the reference runs are U at 8x); if the
     gate fails, the outcome is "unconfirmed" (U, i.e. B = 256, fails; README 1095-1096) and "B = 256 fails" is
     recorded with it 【提案】.
   - B = 4096 fails, U in {512, 1024, 2048} and the gate fails: "not run: predicted to fail under the sec. 2.2 model".
   - held by step 3: DECIDE (key `u8x_hold`: submit continues to the budget check below; not_submit = "not run: user's
     decision").
   - the pilot rule of sec. 4 with `sacct.txt` and the 4 rows of `rows u8x <U>` (reserve 3.9 unless a P5 rerun is in
     sacct) exceeded: "not run: budget".
   - otherwise "U at 8x: due, U = <U>", the 4 rows printed; exit 0.
5. Step 2 records (README 1238-1244), every run: firing rate and shrink factors at tau after and during the warmup
   (`split_warmup`, `firing`; W = 20); `clip_count` recomputed from `grad_norms.npy` equal to the ledger (exit 3);
   `klsoap_clamp_fraction_mean`; non-finite fields; second-half updates S - u50 (u50 = the first point at >= 50% of
   the horizon tokens); loss change u50 -> the last point <= S - K -> the last point (update S); warmup gradient-norm
   maximum; loss rises > 0.05 between consecutive points (flagged if in or right after the warmup).
6. Records: (README 969-970, "every P4 run and later run") last point loss minus `final_val_loss_full_fp32`, every
   run; (README 1305-1308) per method, the 8x B = 256 point loss minus the 1x point loss of each of the 3 valid
   centre-LR runs at B = 256 (F12) at the 21 shared updates <= 2,298, recorded only, with the four reasons they are not
   noise pairs.
   - The outcome labels are those of README 1268-1270: "not run: predicted to fail under the sec. 2.2 model", "not
     run: budget", "not run: incomplete", "not run: user's decision", "unconfirmed"; "no U-at-8x runs" (B = 4096
     passes, or 1x U = 256 / 4096) is not a label but a case of U8 in stage 2.
7. Exit 0 = final, no decision missing (U at 8x due, or an outcome label); 1 = STOP, HOLD, DECIDE or WAIT without the
   decision (output named `p5_stage1_decide_<commit7>.json`, README 1325); 3 = input error. A STOP or HOLD resolved by
   its decision key gives a final `p5_stage1.json`.

### 5.4 Stage 2 (README 1324-1325) -> `results/p5_verdict.json`, figure (a) again
- Stage 1 computed again over the runs that stage 1 used (the 8 first runs and the reruns and `s1` rows that replaced
  them); its steps 1-4, step-2 records and records must equal the committed `p5_stage1.json` (else exit 3). Not
  compared: the budget terms (sacct grows) and the decision block; the U-at-8x outcome is taken from the committed
  file. The U-at-8x runs and exploratory reruns are new in stage 2.
- U at 8x, if run: the 4 runs (sec. 5.2 checks; their B equal to U, else exit 3), judged with last_allowed(U).
- U8 (README 1266-1271):
  - B = 4096 passes and the gate passes: U8 = 4096.
  - B = 4096 fails, U at 8x run, U passes (every method): U8 = U (a lower bound: B between U and 4096 untested).
  - B = 4096 fails, U at 8x run, U fails (any method fails, a diverged U run included): "unconfirmed" (README 1095-1096,
    1268).
  - B = 4096 fails, 1x U = 256, gate passes: U8 = 256.
  - Otherwise U8 is "not obtained", with the reason: the U-at-8x label of stage 1 (sec. 5.3 item 4) or of stage 2
    ("unconfirmed"; "not run: incomplete" for a U-at-8x run whose rerun is declined; "not run: budget" with
    `u8x_budget` = refused), or "B = 256 fails" when B = 4096 passes and the gate fails (no README label 【提案】).
    Whenever B = 256 fails, the verdict records that option (2) of README 1271-1280 is not available.
- Step 5 (README 1282-1285), recorded only: per method, e = ln(S(B1) / S(B2)) / ln(B2 / B1) on 256 -> U (U at 8x run)
  or 256 -> 4096, from the reach brackets of the primary target over the whole run (`reach(points, target)`):
  [e_min, e_max] from the bracket ends; reaches after S - K flagged (README 1040-1041); if the larger B does not reach
  it, right-censored: only the bound from its last point, flagged; if B = 256 does not reach it, or reaches at its first
  point, e is not computed (as spec 4-1 6a Q7) 【提案】.
- Completion criteria 1-5 (README 1310-1319), each with PASS / not PASS and its note; "P5: COMPLETE" when all PASS.
- Exit 0 = COMPLETE; 1 = a criterion not PASS or a decision missing (`p5_verdict_decide_<commit7>.json`); 3 = input
  error.

### 5.5 User decisions `experiments/exp01_pilot/p5_user_decisions.tsv` (columns `key, value, decided_at, note`, as P4;
committed when used; no file = no decision) 【提案】
- `class_<run_id>`: unstable | incomplete (a `failed` run). `rerun_<run_id>`: approved | declined. `stop_<run_id>`:
  acknowledged (a diverged reference run). `accept_v3`: yes | no (no = the 8x target and every judgement using it "not
  determined (user's decision)", to P6). `accept_v1`: yes | no (Q1 (a) or (b); no has the same consequence as
  `accept_v3` = no). `u8x_hold`: submit | not_submit. `u8x`: not_submit (U not determined). `u8x_budget`: refused
  (`p5_submit.sh u8x` refused on budget). `s1_<run_id>`: approved | declined (Q3; declined = the cell "not run:
  incomplete", the 8x target not determined, to P6).
- Read on the Mac only; Bridges-2 needs none (no pull, sec. 4).

### 5.6 Figures (rules of spec 1-4 sec. 3.1; a P5 source line), each with its CSV 【提案; README lists no figure】
- (a) `p5_fig_a_curves`: one panel per method, point loss against update (log x) for B = 256, 4096 (and U), the three
  targets (lowered primary marked), u_c, last_allowed and S - K per B. (b) `p5_fig_b_eval_offsets`: d per setting at
  the 12 checkpoints, delta marked.

## 6. Tests (CPU, synthetic inputs, no network)
- Files: `tests/test_p5_runs.py`, `tests/test_p5_jobs.py`, `tests/test_p5_check.py`.
- T1 `p5_runs.py`: the table of sec. 1 (S, K, N, last_allowed equal `T.horizon_steps` and the README values); rows
  `first` and `u8x` for each U; LR strings; est, cap, time from a synthetic `p2_verdict.json` against hand values
  (cap from the unrounded est); the s1 row (cold start, `00:36:00`); U = 256 / 4096 / 300 exit 1; a tau or sigma_m
  different from the README exits 1.
- T2 jobs (DRY_RUN, and a fake python outside DRY_RUN as `tests/test_p4_jobs.py`): job-name refusal; the `cmd` line
  carries every option of sec. 3 step 3; the step-1 list at B = 256 (kinds `first`, `re`, `s1`) and not at other B; a
  missing checkpoint gives `step1 skipped` and exit 1; the code check fails on a changed `scripts/` file; tag `_rerun`.
- T3 submission (DRY_RUN, stub `sacct` and `squeue` on PATH): the pilot rule passes / refuses; the reserve released by
  a P5 rerun and kept after a P4 rerun; `--u8x-due` adds the U-at-8x term, but not once an `exp01-P5-U8-` row is in
  sacct; `re` and `s1` without the flag refused; the 34 SU
  limit passes / refuses; refusal on a dirty tree or a running or pending `exp01-` job; `u8x 256` refused.
- T4 stage 1, the cases of README 1326-1328: target lowered and not lowered; a reference run that never reaches the
  primary target; V3 failing; the time margin passing (a reach at exactly last_allowed) and failing (the first reach
  one point later); the gate stopping; the budget stopping; the lowered target at or below target(0.5) (hold); U = 256;
  U not yet determined (WAIT, decide file; `p4_verdict.json` with verdict FAIL counts as not determined); a diverged
  reference run (STOP, then `stop_` acknowledged); a diverged B = 4096 run (fails); an incomplete run (hold, then rerun
  approved / declined; a declined reference rerun gives "not run: incomplete"); an undecided run of one method holds the
  whole stage while another method fails B = 4096; a failed run waiting for `class_`; `cmd` lines that differ from the
  run list (exit 3); a ledger `clip_norm` that differs (exit 3); missing step-1 rows (hold), then an `s1` job's rows
  used and the partial rows not mixed; 1x U = 256 with the gate failing ("unconfirmed"); a `--p4-verdict` file that
  is not committed (exit 1).
- T5 step 1: all bf16 passes; all bf16 fails and a cheaper setting passes (chosen first in cost order, no stop); only
  all fp32 passes; delta with known curves; the bins of the recorded spread; targets in all 8 settings.
- T6 stage 2: U8 = U, U8 = 256, U8 = 4096, "unconfirmed" (B = 256 passes, U fails), B = 4096 passes with the gate
  failing ("not obtained: B = 256 fails"); a U-at-8x run with a B other than U (exit 3); a diverged U run (fails);
  stage 1 equal except the budget terms; step 5 with brackets, decay flags, right-censoring and a first-point reach;
  completion.
- The existing tests pass unchanged.

## 7. Order of work and acceptance
1. This spec: independent review (sec. 9), the user's answers to sec. 8, committed on `feat/5-1-p5-code`.
2. Claude Code: implementation plan (checked against sec. 1) -> code and tests -> report (files, pytest, DRY_RUN outputs
   from a login node after the P4 jobs end) -> Claude's review -> merge.
3. After the P4 upper-end jobs end and P4 stage 3 is done 【提案: P4 stage 3 before the pull, so that a P4 rerun, if
   needed, is written and pulled with P5; once P5 is submitted nothing is pulled until P5 ends】: Bridges-2 pull with
   no `exp01-` job running or pending, checks, DRY_RUN of `p5_submit.sh first` -> the user's "P5 に入る" -> submit.
4. After the 8 jobs: copy (manifest) -> the user's permission to read the P5 outputs -> stage 1 -> commit -> (U at 8x,
   reruns, step-1-only jobs, same commit on Bridges-2) -> stage 2 -> README "P5: results".
- Acceptance: pytest passes on the Mac (existing tests unchanged); DRY_RUN outputs of `p5_submit.sh first` and of
  `p5_train.sbatch` for one B = 256 and one B = 4096 row reviewed; `git diff --quiet f54abb7 -- scripts third_party`.

## 8. Questions for the user (the README does not decide them) — decided 2026-10-21 09:49 EDT
- Q1 V1 at 8x. README 1081 ("the rule of step 3 on the P5 B = 256 runs") includes V1 (README 985-988: each reference
  run's loss at checkpoint 1 is above target(0.15)), and README 1258 says "as V1 and V2"; README "P5: setup" names V2
  (not checkable) and V3, not V1, and step 1 evaluates checkpoints 3, 5, 10 only. At 1x, V1 failed for 5 of the 8
  reference runs (the four B = 16 runs and SOAP B = 256) and the user kept the targets (`p4_user_decisions.tsv`,
  `accept_v1`), so a failure at 8x is plausible 【推測】. Options:
  - (a) V1 applies, computed on the point evaluation at update 1,022 (= checkpoint 1; all bf16, compile on) against
    target(0.15) (all bf16, compile off); a failure stops before the targets are used and the user decides
    (`accept_v1`), as at 1x; no extra cost.
  - (b) As (a), but checkpoint 1 added to the step-1 evaluation (compile off; `p4_eval_ckpts.py` evaluates every listed
    checkpoint in all 8 settings: ~55 s per job, ~0.12 SU for 4 jobs; changes README 1223's checkpoint list).
  - (c) V1 recorded only.
  - Recommended (a): the existing rule read as written; the compile difference (<= 2.4e-5 at 1x, README 1249) is small
    against a typical V1 gap 【推測】.
  - **Decided (a)** (user, 09:49 EDT).
- Q3 A failed or incomplete step-1 evaluation of a complete B = 256 run (cut by `--time`, an error; README does not
  say). Until it is resolved, the 8x targets, the gate and U at 8x are on hold.
  - (a) A step-1-only job (kind `s1`, the same command on the existing checkpoints of the same run, ~0.45 SU with its
    own cold start, `--time` 00:36:00), after the user's approval (`s1_<run_id>`), counted in the 34 SU limit; the
    code exists from the start (no pull). Departure to record: the evaluation runs in a separate job, not "inside each
    B = 256 job" (README 1223); the run, its curve and the evaluated checkpoints are unchanged.
  - (b) The run is classed incomplete (`class_<run_id>` = incomplete, which here overrides `classify`, since a
    pre-registered output is missing) and rerun from scratch (`rerun_<run_id>` = approved, ~3.99 SU with step 1, the
    reserve); the rerun replaces it in everything (curve, step-1 rows, targets, gate). Departure to record: README
    1288-1289 calls a run with status complete and a final loss valid.
  - (c) `s1_<run_id>` = declined: the cell "not run: incomplete", the 8x target not determined, to P6.
  - Recommended (a): the same pre-registered evaluation of the same checkpoints executed again, at about 1/9 of the
    cost of (b); it changes no rule.
  - **Decided (a)** (user, 09:49 EDT); its departure (a separate job) is recorded in the notebook and, if used, in
    README "P5: results".
- Proposals inside this spec, approved with it (**approved, all**, user, 09:49 EDT): run tags `lr<lr>`; job names and
  kinds (sec. 3); the use formula and the P4-rerun reading of the reserve (sec. 4); the `--u8x-due` flag; refusal while
  an `exp01-` job is R or PD; the 1.5 factor on the step-1 time; every `failed` run classed by the user; the decision
  keys and their meanings (sec. 5.5); "U determined" = the final P4 verdict (`--p4-verdict`) with verdict COMPLETE (FAIL
  means criterion 4 failed, F12); stage 1 final only with no undecided run; a run that never reaches the primary target
  does not violate the depth condition; the labels "not determined (user's decision)", "not run: user's decision" after
  `stop_` or `accept_v1` / `accept_v3` = no, "unconfirmed" for 1x U = 256 with the gate failing, and "not obtained: B =
  256 fails"; e not computed at a first-point reach; P4 stage 3 before the P5 pull; figures (a), (b).
- Information (Claude's computation, 【推測】; checked by the reviewer): the pilot rule leaves 1.25 SU of slack for U at
  8x at U = 512 (63.76 + 11.0 + 29.50 + 14.59 + 1 + 3.9 = 123.75; 1.58 and 1.65 SU at U = 1024 and 2048). If the P4
  upper-end runs and the 8 P5 runs together use ~3% more than estimated (~4% at U = 1024 or 2048), U at 8x is "not
  run: budget" (README 1165-1166). A B = 256 rerun before U at 8x (~3.99 SU with step 1, above the 3.9 reserve) leaves
  1.16 SU. Nothing changes now; the first check is the actual use of the P4 upper-end runs (sacct, after they end;
  their 11.0 SU is 2 x rounded-up estimates).

## 9. Independent review (2026-10-21, a fresh agent; the spec, README, code, `p4_stage1.json`)
- Recomputed and equal: the horizon and point tables, the LR strings, the estimates, caps and `--time` values, the
  budget slack.
- Fixed in v2: a diverged U-at-8x run fails its method (README 1290); a rerun replaces only an incomplete run (unstable:
  exploratory); U at 8x counted from "due" (README 1174, `--u8x-due`); the last-point-minus-final record (README 969);
  U8 "unconfirmed" when U fails, the labels when B = 256 fails or 1x U = 256; the `p4_verdict.json` key path
  (`values.upper_end`, `values.verdict`; final file only for COMPLETE / FAIL); a P5 `finish`; stage 2 compares stage 1
  without the budget and decision fields; STOP and HOLD become final with a decision key; the README's 0.36 SU wording
  and Q1 (b)'s cost; rounding (cap from the unrounded est; time from the unrounded step1); DRY_RUN without the
  checkpoint check; HOLD, "not run: incomplete" and 1x U = 4096 in the U-at-8x order; every `failed` run to the user;
  all 3 centre runs per method in the 1x record (README "runs"); decay reaches flagged; a run that never reaches; step-1
  failure as a hold (Q3); `--optimizer`, `--micro-batch` and ledger est/cap in the checks; exact margins; "running or
  pending"; P4 stage 3 labelled as a proposal; targets in all 8 settings recorded (README 982); the proposals list.
- v2 re-checked by the same reviewer: 7 of 9 must-fix and 13 of 15 should-fix items fixed; the U-at-8x order and the
  U8 rules checked against every README combination. Fixed in v3: the `s1` job costed with its own cold start (~0.45 SU,
  `00:36:00`; Q3's ratio ~1/9); a declined reference rerun labelled "not run: incomplete" (README 1269, 1296-1298); the
  `--u8x-due` term not added once U at 8x is in sacct; the stage-2 comparison over the run set of stage 1; stage 1 final
  only with no undecided run; the label list and 1x U = 256 with the gate failing; Q3 completed (hold scope, (b) as a
  replacement of an incomplete run, (c) with a key, the departure of (a)); which step-1 rows are used; `--p4-verdict`;
  `accept_v1` consequence; `u8x_hold` = submit continues to the budget check; F12 wording; integer arithmetic for
  `--time`.
- v3 final check by the same reviewer: no must-fix; four clarifications applied: exploratory reruns never hold stage
  1; `s1` declined -> "not run: incomplete"; Q3 (b) records its departure from README 1288-1289 and `class_` overriding
  `classify`; U is waited for before the gate-dependent labels (WAIT moved before them).

## 10. Implementation-plan review (2026-10-21; the answers passed to Claude Code by the user)
- Claude Code's plan (F1-F13 and the tables of sec. 1 and 2 checked against the files and recomputed: equal; the design
  of the files; a rule-to-function table; T1-T6; 4 questions and 7 readings; the DRY_RUN steps) was checked against
  this spec and README "P5: setup": consistent. Answers:
  - Q1 (a): the budget rules are in `p5_runs.py` (standard library only) and used by both `p5_submit.sh` and
    `p5_check.py` stage 1. Their input is parsed (JobName, State, Elapsed) rows; both sacct forms are tested: the
    4-column `-n` output at submission and the `sacct.txt` with a header line (JobID, JobName, State, ExitCode,
    Elapsed, NodeList).
  - Q2 (a): a criterion-1 check failure found in stage 1 makes stage 1 FAIL: exit 1, written under the final name,
    no "U at 8x: due"; steps 1-4 are still computed and recorded. The checks have the scope of `p4_check.run_checks`:
    commit, job-log line and null fields for valid and unstable runs; steps, losses and VRAM for valid runs only; an
    incomplete run follows the hold rule. Stage 2 then gives criterion 1 not PASS and U8 "not obtained" with the
    reason "stage 1 FAIL". The final name for this exit 1 is an addition to sec. 5.3 item 7.
  - Q3 (a): two `re` jobs of one cell, or two `s1` jobs of one method, give exit 3 with the message that spec 5-1
    does not define this case.
  - Q4 (b): e is not computed when either B of the segment reaches at its first point evaluation (the approved
    proposal of sec. 8, "e not computed at a first-point reach", does not restrict B; as `p4_check.segment`); the note
    "reached at the first point evaluation" is recorded.
  - Readings accepted: (I1) a curve of a run that is not valid (diverged, cut) must equal the first part of
    `T.token_point_steps`; a valid run's curve must equal all of it (the reading of "equal" in sec. 5.1). (I2) missing
    or too few step-1 rows, or `step1 skipped`, put the cell on hold; any other anomaly of the rows (compile, tf32,
    including fp32 rows false, run_id, a repeated or unexpected row, a non-finite loss) is exit 3. (I3) a
    `--p4-verdict` file that does not exist means "U not determined" (WAIT); the path used and "file not found" are
    written in the output and the report; a file that exists but is not committed is exit 1. (I4) `--jobs` must hold
    the 8 first jobs, else exit 3; two jobs of the same first row are exit 3 (as `p4_check.read_jobs`). (I5) DRY_RUN
    creates no directory and writes no list (sec. 3 step 5). (I6) `clip_count` is recomputed as `train.py` does
    (the float32 array against the Python float); firing rates in float64, as P4. (I7) no point lies exactly on
    last_allowed at any B (B = 256: the last point before it is 12,459, the next 12,561), so inclusiveness is tested
    on `reach(..., end)` and on the last point before last_allowed.
  - Out-of-scope proposal accepted in this form: `p5_submit.sh first` and `u8x <U>` do not submit a job whose name
    (`exp01-P5-<method>-B<B>`, `exp01-P5-U8-<method>-B<B>`) is already in sacct; they submit the rest and print that
    this is not the single submission of README 1208; if every job is already there, nothing is submitted (exit 1).
- Further instructions:
  1. `p5_train.sbatch` has the rest of sec. 3 step 1 (header citing `48d11c4` and this spec, `set -euo pipefail`,
     repository root, `WANDB_DIR=$PROJECT/wandb`, commit printed); under `set -e` it catches the exit codes of the
     training and of the step-1 evaluation and always prints `run 1 ... exit <code>` and `step1 exit <code>`.
  2. The tests of `p5_submit.sh` (T3) include the cases: every job already in sacct, some, none.
  3. `p5_runs.py s1` also prints the unrounded estimate (the budget uses unrounded values).
  4. DRY_RUN (no pull is possible during P5, so every path is run before the first submission): besides `first`,
     `p5_submit.sh u8x 1024`, `re adamw 256 --u8x-not-due`, `s1 <a well-formed placeholder run_id> --u8x-not-due`,
     `p5_train.sbatch u8x adamw 1024`, `re adamw 256` and `s1 adamw 256 <placeholder run_id>`; `p5_runs.py rows u8x`
     (512, 1024, 2048) is required.
  5. The Bridges-2 DRY_RUN is done after the merge (after `main` is pulled, before any submission), as in P4. This
     changes the order of sec. 7 item 2 (DRY_RUN outputs before the review and the merge).

## 11. Implementation review (2026-10-21; Claude and two independent reviewers)
- `10baed5` reviewed. `p5_runs.py`, `p5_train.sbatch` and `p5_submit.sh` follow this spec, and every value of sec. 2
  was reproduced. `p5_check.py` implements the core of the rules; fixed in the commit that adds this section (a new
  commit on `feat/5-1-p5-code`; `aed926e` and `10baed5` unchanged):
  1. Stage 1 reads no exploratory rerun (of an unstable run, or of a run not yet classed): listed as ignored, as the
     U-at-8x jobs, and read in stage 2 (sec. 5.2, last item; sec. 5.4). Before, such a rerun entered the stage-1
     runs and code check, so stage 2's comparison failed whenever its output arrived after stage 1. An approved
     rerun of an incomplete run still replaces the run in stage 1.
  2. The report prints the U-at-8x rows only when stage 1 is final and due (`u_at_8x.due`), not with HOLD or FAIL.
  3. A lowered primary target at or below target(0.5) flags every judgement (step 4 at each B, the gate, U at 8x,
     stage 2's U8 and step 5) and the report line (README 1088, 1254-1255; sec. 5.3 item 2). With `accept_v1` or
     `accept_v3` = no, the target, the gate and the judgements that use it are "not determined (user's decision)"
     (sec. 5.5), and so is U8.
  4. Stage 2 computes step 5 only with a usable target (`target_state` ok; sec. 5.5).
  5. An s1 job's commit is checked: without a commit line, or at a commit whose `scripts/` or `third_party/` differ
     from `f54abb7`, its rows are not used and the job is a criterion-1 failure (as `p4_check.code_check_jobs`). A
     training job without a commit line is recorded only if it has no ledger (it never started); with a ledger it is
     a criterion-1 failure.
  6. A valid run without its `eval_curve.jsonl` or `grad_norms.npy` is exit 3 (a copy that lacks a file).
  7. Output names (the user's decision): anything waiting for a decision or an output gives the `_decide_` name, and
     the failed checks and the missing decisions are both written; failed checks alone give FAIL under the final
     name. Stage 1 and stage 2 alike (README 1325 and sec. 5.2; README takes precedence over sec. 5.4's "exit 1 ...
     `_decide_`").
  8. An approved rerun without output holds its cell with "the rerun's output is not in --in-dir" (no decision is
     asked for the rerun).
  9. The report names the `--p4-verdict` path used, and says when the file is not found (sec. 10 I3).
  10. Four U-at-8x jobs expected: another number is exit 3 with "spec 5-1 does not define this case". `if lowered`
     made `if lowered is not None`.
  11. `p5_submit.sh`: `re` and `s1` accept exactly `--u8x-not-due` or `--u8x-due <number>` after the run; any other
      argument is refused (before, a fifth argument reached `p5_runs.py` and could change the rows and `--time`).
  12. `p5_submit.sh` refuses when an `exp01-` job is in the queue in any state (configuring, completing, ...), not
      only running or pending (the user's decision).
  13. `p5_runs.py`: an unreadable sacct Elapsed is an `ERROR:` line and exit 1, not a traceback.
  14. Tests added (`tests/test_p5_jobs.py`): no `git pull` or `git fetch`, checked word by word; an sbatch failing on
      the way, sacct failing, U at 8x refused on budget; items 11 and 12.
  15. Tests added (`tests/test_p5_check.py`): s1 rows and partial rows with different values (not mixed); a norm equal
      to float32(tau) = 19.78511619567871 (0 in float32, 1 in float64); the depth boundary (a first reach at 3,370
      lowers the target, at 3,472 not) and V3 at update 18,381; the U-at-8x order (WAIT with the gate failing, the
      step-3 hold with the gate failing or B = 4096 passing, B = 4096 not determined with the gate failing, a declined
      rerun with `stop_`); the code check with git (not a stand-in), `protocol_revision` against the log, a job that
      never started; the recorded-only tests' values and that no decision reads them; one test per item 1-10.
- Re-review of `11bbb9b` (2026-10-21; Claude and the independent reviewers): the Bridges-2 files need no change.
  `p5_check.py` fixed in the next commit (`11bbb9b` unchanged), with the decisions of this review:
  1. Stage 2 waits (DECIDE, the `_decide_` name, the reasons in the line) while a U-at-8x cell is on hold, also
     without a decision key (an approved rerun whose output has not come); before, it wrote FAIL under the final
     name (item 7).
  2. A rerun whose job left no ledger is told apart by its sacct State. A job that has not ended (pending, running,
     configuring, ...) is waited for (hold; stage 2 DECIDE). A job that ended without a ledger (cancelled, failed
     before training, ...) makes the rerun incomplete ("no ledger", as `p4_check.classify`): its cell waits for
     `rerun_<the rerun's run_id>`; declined gives "not run: incomplete"; approved would be a second rerun of the cell,
     exit 3 (sec. 10 Q3). An exploratory rerun whose job has not ended makes stage 2 wait; one that ended without a
     ledger is recorded only (it enters no judgement, so it holds nothing).
  3. Unused s1 rows (no commit line, or code different from `f54abb7`): the hold line gives the cause and "check the
     copy of the job log; if that does not resolve it, spec 5-1 has no way to resolve this case: ask the user".
  4. Display: no "job X: job X:" (the job is the key, `job <id>` or `s1 job <id>`); no empty "decisions needed: "
     when only holds without a key wait.
  5. `p5_submit.sh`: U of `u8x` must match `^[1-9][0-9]*$` (`01024` passed and printed "U = 01024"); the B of `re` and
     the number after `--u8x-due` are checked the same way (Claude Code's addition, the same fault).
  Tests: the stage-2 wait for an approved U-at-8x rerun (and U8 = U once its output arrives); a rerun job pending,
  running or configuring; a rerun job cancelled without a ledger, undecided, declined and approved (exit 3); an
  exploratory rerun running, cancelled without a ledger, complete; the s1 hold line; leading zeros refused.
- Re-review of `91051fd` (2026-10-21; Claude and the independent reviewers): the Bridges-2 files need no change (42
  end-to-end checks passed, the number forms included). `p5_check.py` fixed in the next commit (`91051fd` unchanged):
  1. A job that has not ended is waited for whatever its outputs: `train.py` writes a ledger with status running at
     its start (lines 1166, 1209), so a copy taken while a job runs has a ledger. Before any other branch of the cell
     rule, a run whose job has not ended (sacct State) is on hold without a key ("its outputs are not final in
     --in-dir yet"; the `_decide_` name), for every kind of run (first, U at 8x, rerun); an exploratory rerun whose
     job has not ended makes stage 2 wait. Before, such runs were classed incomplete (status running) and a `rerun_`
     decision was asked, and stage 2 wrote COMPLETE while an exploratory rerun still ran.
  2. sacct State: the end states are BOOT_FAIL, CANCELLED (also "CANCELLED by <uid>"), COMPLETED, DEADLINE, FAILED,
     NODE_FAIL, OUT_OF_MEMORY, PREEMPTED, REVOKED, TIMEOUT; PENDING, RUNNING, REQUEUED, RESIZING, SUSPENDED,
     CONFIGURING and COMPLETING are a job that has not ended; any other value, or none, is exit 3 (before, an
     unknown state counted as ended).
  3. A job log with "run 1 <tag> <method> exit 0" and no ledger in the copy is exit 3 (a copy that lacks a file). A
     job whose training never started, or ended with another code, stays an incomplete run.
  Tests: a running job with its start ledger (a first run, the rerun of an incomplete run, a U-at-8x rerun, an
  exploratory rerun); unknown and empty States, every end state; an exit-0 line without a ledger (exit 3) next to an
  exit-1 line without one (incomplete).
- Re-review of `f728960` (2026-10-21; Claude and the independent reviewers): its three fixes are correct. The same
  rule applied to s1 jobs in the next commit (`f728960` unchanged): an approved s1 job that has not ended (sacct
  State) is waited for before its commit check ("s1 job X is <State>: its rows are not final in --in-dir yet"; a hold
  without a key, its rows not used even if all 24 are there), and is not counted as a failed check. Before, a pending
  s1 job without a log gave "no commit line" with the ask-the-user text and a failed check, and the 24 rows of a
  running s1 job were used. Tests: an s1 job pending without a log, running with 20 rows, running with 24 rows; a
  B = 256 first job running its step-1 evaluation (training done, ledger complete), held without a key.
