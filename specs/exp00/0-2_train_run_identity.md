# spec 0-2: train.py — new data default, per-run ledger, run naming, parallel-run records, unique-data log

- Status: 【決定】 2026-10-12 (written by Claude, approved by the user, including the additions in 3.1.2 and 3.3.3).
- Scope: the first of five train.py specs (0-2 to 0-6; notebook 2026-10-12, "train.py work split").
- Protocol: `paper/GPU_EXPERIMENT_PROTOCOL_JA.md` sec. 4.2 (no data repetition), sec. 13.2 (ledger record, no null
  in required fields), sec. 14 (run manifest, minimal log: cumulative tokens, unique-data consumption).
- Handoff `claude/handoff_2026-10-11.md`: D2 (data default), sec. 5 (parallel runs: ledger, run_id, compile cache,
  driver/CUDA versions, concurrent jobs per node).
- Branch: `feat/0-2-train-run-identity`, from `main` after the spec 0-1 PR is merged.
- Implementer: Claude Code. Reviewer before any job: Claude (chat).

## 1. Purpose

Make every training run identifiable, recorded even when it is killed, and safe to run in parallel, before any
pilot run uses the new data. Nothing here changes what a run computes (model, optimizer, data order, schedule).

## 2. What must NOT change

- The training computation: model, initialization, optimizer construction, LR multiplier, data order
  (`TokenStream` permutation by seed), gradient accumulation, evaluation. A run with the same arguments must give
  the same losses as before this spec (test T9).
- Checkpoint contents and format (`save_checkpoint`), so existing checkpoints still load.
- The JSON record printed to stdout at the end of a run: `scripts/check_correctness.py` parses it
  (`res.stdout[res.stdout.index("{"):]`). New fields may be added; existing fields keep their names and meaning.
- `parse_args(argv)` and `train(args)` stay importable (`check_correctness.py` imports `train`).
- The old ledger `$PROJECT/ledger/runs.jsonl` and its readers (`scripts/log_pilot_6_2_summary.py`,
  `checks/check1_slurm/check.py`) are not modified. The old file is never written again.
- `third_party/`, `prepare_data.py`, the data files.

## 3. Changes to `scripts/train.py`

### 3.1 Data default (D2)
1. `--data-dir` default: `$PROJECT/data/fineweb_edu_gpt2_7B`. Help text of `--data-in-memory`: ~14 GB.
2. At start, read `manifest.json` and stop with an error before building the model if
   (a) `complete` is not `true`, or
   (b) the planned run needs more training sequences than the file holds:
       `max_steps * global_batch > TokenStream.n_seq`.
   Reason: protocol sec. 4.2 forbids repeating data, and today the run only fails when the data runs out,
   after the compute is spent. 【Claude's addition】

### 3.2 Run naming (CLAUDE.md sec. 5)
1. New required argument `--experiment` (pattern `exp\d\d`, e.g. `exp02`).
2. `--wandb-group` becomes required and must start with `<experiment>-` (e.g. `exp02-pilot-P1-r1`).
   It is required even with `--no-wandb`, because it is part of the run name.
3. Run name: `{group}_{method}_B{global_batch}_ot{horizon_ot:g}_s{seed}`
   (e.g. `exp02-pilot-P1-r1_soap_B256_ot1_s101`).
4. `run_id` = run name + job suffix:
   - in Slurm: `_j{SLURM_JOB_ID}`, plus `_a{SLURM_ARRAY_TASK_ID}` in an array job;
   - outside Slurm: `_local{YYYYmmdd-HHMMSS}`;
   - optional `--run-tag TAG` appends `_{TAG}` (for two runs of the same configuration in one job).
   `--run-id` given explicitly still overrides everything (check_correctness.py uses it).
5. W&B: `name = run_id`, `group = --wandb-group`, `job_type = --role` (unchanged).
6. The checkpoint directory stays `<ckpt-dir>/<run_id>/`.
7. `ArgumentParser(allow_abbrev=False)`: an abbreviated option (e.g. the old `--ledger`) is rejected, not
   matched to a longer one. [added 2026-10-12 after review, item B]

### 3.3 Per-run ledger (handoff sec. 5; protocol sec. 13.2)
1. `--ledger` (a file) is replaced by `--ledger-dir`, default `$PROJECT/ledger/runs/`.
   One file per run: `<ledger-dir>/<run_id>.json`.
2. At start, after the model and optimizer are built and before the first step, write the record with
   `status: "running"`. Create the file exclusively (`open(..., "x")`): if it already exists, stop with an error
   before training. This is how `run_id` uniqueness is enforced.
3. Before writing it, check that the protocol sec. 13.2 fields that must be known at start are not null:
   `run_id, protocol_revision, role, method, horizon_ot, global_sequences, tokens_per_update, seed_role, seed,
   model_parameters, planned_tokens, gpu_model, gpu_count, estimated_gpu_hours, hard_gpu_hour_cap,
   data_manifest_hash, optimizer_config_hash, lr_schedule_hash`, plus `experiment`. A null stops the run.
   (`protocol_revision` is null when git is unavailable; the run stops in that case too.) 【Claude's addition】
4. At the end (the existing `finally` block), replace the file atomically (write `<run_id>.json.tmp`, then
   `os.replace`). The final record keeps every field of the current record.
5. A run killed by Slurm before `finally` (observed 2026-09-29, check 1-C) keeps `status: "running"`.
   An exception raised after the record is created and before the training loop's `try` (e.g. in `wandb.init`)
   replaces the record atomically with `status: "failed"`, `failure_reason` and `ended_at`, then is re-raised.
   [added 2026-10-12 after review, item A]
   Reconciling such records with sacct is out of scope (a later reader script).
6. New record fields: `experiment`, `run_name`, `wandb_group`, `slurm_array_job_id`, `slurm_array_task_id`,
   `started_at` and `ended_at` (ISO 8601 with offset), and the fields of 3.4 and 3.5.

### 3.4 Environment and parallel-run records (handoff sec. 5)
Recorded at start in the ledger record and the W&B config (`env` block):
1. `python`, `torch`, `torch_cuda` (`torch.version.cuda`), `cudnn` (`torch.backends.cudnn.version()`),
   `numpy`, `wandb` versions.
2. `nvidia_driver` and `gpu_uuid` from `nvidia-smi --query-gpu=driver_version,uuid --format=csv,noheader`
   for the GPU in use (`CUDA_VISIBLE_DEVICES`); null on CPU or if the command fails (5 s timeout).
3. `node_jobs_at_start`: number of Slurm jobs on this node (`squeue -h -w $SLURMD_NODENAME`), and
   `node_own_jobs_at_start` (same, `-u $USER`); null outside Slurm or if squeue fails (5 s timeout).
   Also recorded at the end as `node_jobs_at_end`, `node_own_jobs_at_end`. 【works on compute nodes: 未確認】
4. Compile cache: keep the shared default (not separated per job; sec. 6, Q1). Record `TORCHINDUCTOR_CACHE_DIR` and
   `TRITON_CACHE_DIR` as seen by the process, or the default paths if unset.

### 3.5 Unique-data consumption (protocol sec. 14)
1. `TokenStream` exposes `n_seq` (already) and `cursor`. Log `data/unique_fraction = cursor / n_seq` and
   `data/cursor_seqs` at every log point (W&B), next to `tokens`.
2. Ledger: `train_seqs_available` (= n_seq), `train_seqs_consumed` (= cursor at the end),
   `unique_data_fraction` (= their ratio). Data is never repeated, so this is also the epoch-equivalent consumption.

## 4. Tests (CPU, on the Mac, no network, no W&B) — `tests/test_train_run_identity.py`

Use a tiny data directory written by the test (fake `train.bin`/`dev.bin` of random uint16 below the vocab,
a `manifest.json` with `complete: true`) and a tiny model (`--n-layer 1 --d-model 32 --n-head 2 --d-ff 64
--vocab 256 --seq-len 16`), `--no-wandb --no-compile --precision fp32`.

| ID | Test | Pass condition |
|---|---|---|
| T1 | run_id in Slurm | with `SLURM_JOB_ID=123`: `run_id == "exp02-pilot-P1-r1_adamw_B4_ot1_s7_j123"`; with `SLURM_ARRAY_TASK_ID=2` also `_a2`; `--run-tag x` appends `_x` |
| T2 | group check | `--wandb-group exp03-...` with `--experiment exp02` is rejected by `parse_args` |
| T3 | ledger lifecycle | the record file exists with `status: "running"` when the first step starts (check from a hook or by stopping the run with an exception after step 1), and has `status: "complete"` after a normal run |
| T4 | uniqueness | a second run with the same `run_id` stops before step 1; the first file is unchanged |
| T5 | required fields | a record with one required field set to null is refused before step 1 |
| T6 | data guards | `complete: false` in the manifest stops the run; `max_steps * global_batch > n_seq` stops the run, both before step 1 |
| T7 | unique-data | after k steps, `train_seqs_consumed == k * global_batch` and `unique_data_fraction` matches |
| T8 | env block | the record has the keys of 3.4; GPU fields are null on the CPU |
| T9 | computation unchanged | losses and final weights of a 5-step run equal those of `train.py` at the base commit run with the same arguments (old CLI, explicit `--run-id`, old `--ledger`) |
| T11 | failure before the loop | an exception raised where `wandb.init` is called leaves the record with `status: "failed"` and a `failure_reason` [added, item A] |
| T12 | no abbreviations | `--ledger X` is rejected by `parse_args` [added, item B] |
| T10 | check_correctness compatibility | `check_correctness.py` on the tiny data with `--optimizers adamw --lrs 1e-3 --k 2` passes (extra arguments `--experiment` and `--wandb-group` passed through) |

## 5. Acceptance
1. T1-T12 pass on the Mac (`.venv`), and the spec 0-1 tests still pass.
2. `git diff` touches only `scripts/train.py`, the new test file and (if needed) `scripts/check_correctness.py`
   for passing the two new arguments through.
3. No GPU job is part of this spec. The first GPU use of these changes is pilot P1, which checks
   `nvidia_driver`, `gpu_uuid` and the `node_*_jobs` fields on Bridges-2.

## 6. Questions settled (user, 2026-10-12)
- Q1 Compile cache per job? Handoff sec. 5 (4) planned to separate it, with the conflict risk 【未確認】.
  Observed: 4 concurrent array tasks sharing the default cache ran correctly (2026-09-29, check 1-B), and a warm
  node started in ~24 s against 262-425 s on a cold node (same check). Separating per job would pay the cold
  compile in every job. Options: (a) keep the shared default and only record it; (b) one cache directory per job
  on node-local storage. **Decided: (a).** This replaces handoff sec. 5 (4).
- Q2 CLAUDE.md sec. 5 gives the W&B run name without a job suffix. This spec uses `run_id` (with `_j<jobid>`) as
  the W&B name. **Decided: yes**; CLAUDE.md sec. 5 updated with one line.

## 7. Out of scope
LR schedule (0-3), clipping and diagnostics (0-4), evaluation (0-5), KL-SOAP (0-6), optimizer default values and
their source comments (decided 2026-10-12, implemented with 0-4 or 0-6), a ledger reader / sacct reconciliation script.
