# spec 0-1: prepare_data.py — 7.0e9 train tokens and dev/test drawn from the whole read range

- Status: 【決定】 2026-10-12 (handoff `claude/handoff_2026-10-11.md`, D2 and D3)
- Revisions: 2026-10-12 Q2-Q4 and T8; 2026-10-12 sec. 3.8 (process exit) and sec. 5.1 added after the sec. 5 run hung on exit
- Protocol: `paper/GPU_EXPERIMENT_PROTOCOL_JA.md` sec. 4.2 (data and splits), sec. 14 (manifest)
- Branch: `feat/0-1-prepare-data-7b`
- Implementer: Claude Code. Reviewer before any job: Claude (chat).

## 1. Purpose

1. Regenerate the token files with `--train-tokens 7.0e9` so that the 8x horizon (5,353,758,720 tokens) has a 23.5% margin (D2).
2. Draw dev and test from the **whole range of documents read for train**, not only from the first ~1.17M documents (D3). The FineWeb-Edu `sample-10BT` rows are ordered by CommonCrawl dump, so the current rule gives a dev/test set from 2013-2020 dumps only.

## 2. What must NOT change

- Dataset `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` (pin it explicitly; do not resolve "latest").
- Tokenizer `gpt2` (tiktoken), `uint16` output, EOT appended after every document.
- Split rule `md5(doc_id) % 100`: 0 = dev, 1 = test, else = train.
- Train path: documents are written in stream order until the train target is reached, exactly as now. **The first bytes of the new `train.bin` must equal the old `train.bin`** (see test T7).
- Do not touch `scripts/train.py` (its `--data-dir` default is a separate spec). Do not delete or overwrite `$PROJECT/data/fineweb_edu_gpt2`. Do not commit data files.

## 3. Changes to `scripts/prepare_data.py`

1. Defaults: `--out-dir` = `$PROJECT/data/fineweb_edu_gpt2_7B`, `--train-tokens` = `7.0e9`, `--eval-tokens` = `1.2e7` (unchanged), `--revision` = `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` (pinned default; an explicit `--revision` still overrides it). [revised 2026-10-12, Q2]
2. Dev/test candidates: do not drop a dev/test document because its split is "full". Tokenize every dev/test document when it is read and keep, per split, a list of `(row_index, doc_id, tokens_with_eot)` where `row_index` is the 0-based position in the stream. Store tokens as `np.uint16` arrays, never as text (text would need ~1.2 GB; tokens need ~143 MB per split).
3. Stop condition: stop reading when the **train** target is reached (dev/test no longer gate the stop). Record `train_row_index_max` = row of the last train document actually written. **Only dev/test candidates with `row_index <= train_row_index_max` are eligible** (the batch tail read after the last written train document is excluded), so dev/test cover exactly the same row range as train. [revised 2026-10-12, Q3]
4. Selection: function `select_evenly(candidates, target_tokens) -> list[int]`. With N candidates in stream order, find the smallest M such that the indices `[i * N // M for i in range(M)]` give at least `target_tokens` tokens. Deterministic, no random numbers. If all N candidates together have fewer than `target_tokens` tokens, record the shortfall in `missing_tokens` and exit with an error as now.
5. Write order: shuffle the selected documents of each split with `numpy.random.default_rng(eval_shuffle_seed).permutation`, default `eval_shuffle_seed = 0` (new argument `--eval-shuffle-seed`), then write `dev.bin` / `test.bin`. Reason: `train.py` evaluates on the first `--eval-seqs` sequences of `dev.bin`; after the shuffle any prefix is a sample of the whole range.
6. Manifest: keep every existing field and add
   - `selection_rule`: one-line description of 2-5
   - `eval_shuffle_seed`
   - per split (dev, test): `candidate_documents`, `candidate_tokens`, `selected_documents`, `selection_M`, `row_index_stats` = min / q25 / median / q75 / max of the selected rows
   - `train_row_index_max`, `documents_seen`
   - `split_rule`: keep the field, drop the phrase "full splits drop further docs" (no longer true); the selection is described in `selection_rule`. [revised 2026-10-12, Q4]
7. W&B logging (`log_to_wandb`) unchanged: group `data`, run name `data_fineweb_edu_gpt2_7B`.
8. Process exit [added 2026-10-12]. The entry point runs `main()`, then flushes stdout/stderr and ends the process with `os._exit(code)`, skipping interpreter finalization.
   - Reason: on the Mac (Python 3.14.8, pyarrow 25.0.1, datasets 5.0.1, fsspec 2026.6.0) the process hangs after `manifest.json` is written. The pyarrow ThreadPool destructor (`__cxa_finalize_ranges` -> `ThreadPool::Shutdown`) waits for an I/O worker that is reading the HTTPS stream (`PyReadableFile::Read`) and that Python 3.14 parks forever (`PyThread_hang_thread`). With the sec. 5 command it hung 2 times out of 2 with the `5a3bbda` code (runs at commit `76edc7a`) and 1 time out of 1 with the `3d2425a` code, so the cause is not this spec's change. Closing the document iterator (`docs.close()`) before exit did not help (1 run at `3cff6df`, same stack). [count corrected 2026-10-12] Not checked on Bridges-2 (Python 3.12.14); job 46960441 (`7ab0b39`) ended COMPLETED in 00:31:07, with library versions not recorded.
   - Exit code: 0 on success. On `SystemExit`, follow Python's own rule: no code or 0 -> 0, an integer -> that integer, any other value -> print it on stderr and use 1. On any other exception, print the traceback and use 1.
   - `os._exit` is called only after `log_to_wandb()` has returned (run finished) and every output file is closed.
   - `prepare()` and `log_to_wandb()` are unchanged, so the outputs and tests T1-T8 are unaffected.

## 4. Tests (CPU, on the Mac, no network) — `tests/test_prepare_data.py`

Use a fake document iterator passed to `prepare(...)` (the function already takes `documents` as an iterator).

| ID | Test | Pass condition |
|---|---|---|
| T1 | No document in two splits | sets of `doc_id` in train/dev/test are disjoint |
| T2 | Token targets | train >= target; dev and test >= `eval_tokens` |
| T3 | Range coverage | dev/test `row_index_stats` relative to `train_row_index_max`: min within the first 5%, max within the last 5%, median within 40-60%; no selected row exceeds `train_row_index_max` |
| T4 | Determinism | two runs with the same inputs give byte-identical `.bin` files and identical manifests (except timing fields) |
| T5 | Shuffle | with a different `--eval-shuffle-seed` the dev bytes differ but the multiset of documents is the same |
| T6 | Shortfall | too few dev candidates -> exits with `missing_tokens` set |
| T8 | `select_evenly` unit test | returns the smallest M that reaches the target; returns None when all candidates together are short [added 2026-10-12] |
| T7 | Train path unchanged | on the same fake stream, the new `train.bin` starts with exactly the bytes of the train.bin produced by the previous version (`git show 3d2425a:scripts/prepare_data.py`) run with the smaller train target |

## 5. Small real-data run (Mac, network, no SU)

`--train-tokens 5.0e7 --eval-tokens 1.0e5 --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 --no-wandb` into a temporary directory. Record peak RSS (`/usr/bin/time -l`), elapsed time, and the manifest. Pass: completes, manifest fields of 3.6 present, dev/test `row_index_stats` span the range read.

### 5.1 Exit check for sec. 3.8 (Mac, network, no SU) [added 2026-10-12]

1. Same command as sec. 5 into a new directory: the process ends by itself within 10 s after `manifest.json` is written, exit code 0, and the sha256 values equal the sec. 5 run (train `533fc842f6e7cf2966b3e38fbc894675a8bf8e95d98a5ca77149a88b95cef70d`, dev `ed12f4c782aafab807c62474142ec3ee40b8f0a009061f7af29a4a3b4648151b`, test `716c5e42637983b45e29ad7db2ef622fcdca1c9853e36e0261e17b2b0c168aa1`).
2. Shortfall: `--train-tokens 5.0e6 --eval-tokens 1.0e7 --no-wandb` into a new directory: the message `Dataset ran out before targets were reached` is printed, exit code 1, and the process ends by itself.
3. pytest T1-T8: 10 passed.

Not checked on the Mac: the W&B path (`run.finish()` before `os._exit`). It is checked in the production run (the W&B run must exist and be finished).

## 6. Production run (Bridges-2) — `experiments/exp00_setup/prepare_data_7B.sbatch`

- Partition GPU-shared, `--gpus=v100-32:1` (1 SU per GPU-hour; the job is CPU-bound), `--time=01:30:00`.
- Command: `prepare_data.py --out-dir $PROJECT/data/fineweb_edu_gpt2_7B --train-tokens 7.0e9 --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`.
- Expected (Claude's estimate): ~38 min, ~0.63 SU, 14.0 GB `train.bin`.

## 7. Acceptance criteria for the production data (checked by Claude from the manifest and a short check job)

1. `complete: true` and `missing_tokens` empty
2. train tokens = 7.0e9 (up to the last document)
3. dev and test >= 12,000,000 tokens each
4. dev/test `row_index_stats` span the read range (min near 0, max near `train_row_index_max`)
5. train/dev/test doc_id sets disjoint
6. `selection_rule` and `eval_shuffle_seed` recorded
7. `script_git_commit` has no `-dirty`
8. The first 11,000,000,228 bytes of the new `train.bin` (= old 5,500,000,114 tokens x 2 bytes) have sha256 `124c623a96afbbb6b741d7886dd89aa639641689fd3b5aec45049f103f25f539` (old `train.bin`)

Old `dev.bin` / `test.bin` hashes are **not** expected to match.

## 8. Out of scope

Near-duplicate audit, any change to `train.py`, deleting the old data directory.
