# exp00_setup — regenerate the token data (7.0e9 train tokens, dev/test over the train row range)

Status: pre-registration (written 2026-10-12, before the job). Results are added below after the run.

## Purpose
- Give the 8x horizon (5,353,758,720 tokens = 160 x P, P = 33,460,992) a 23.5% data margin: the current
  data (5.5e9 train tokens) leaves 2.66% (handoff 2026-10-11, D1 and D2).
- Draw dev and test from the same row range as train. The `sample-10BT` rows are ordered by CommonCrawl dump,
  and the current dev/test come only from the first ~1.17M documents (D3).
- Protocol sec. 4.2 (data and splits), sec. 14 (manifest). Spec: `specs/exp00/0-1_prepare_data.md`.

## Hypothesis
None. This is data preparation, not a test of H1-H3.

## What changes, what is held fixed
| | Old data (`$PROJECT/data/fineweb_edu_gpt2`, job 46960441) | New data (`$PROJECT/data/fineweb_edu_gpt2_7B`) |
|---|---|---|
| `--train-tokens` | 5.5e9 | **7.0e9** |
| dev/test selection | first documents of each split until 1.2e7 tokens | **evenly from all candidates with `row_index <= train_row_index_max`, smallest M (`select_evenly`)** |
| dev/test write order | stream order | **`default_rng(eval_shuffle_seed=0).permutation`** |
| Held fixed | dataset `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, tokenizer gpt2 (tiktoken 0.14.0), uint16, EOT after every document, split `md5(id) % 100` (0 dev, 1 test, else train), train write path, `--eval-tokens` 1.2e7 | same |

The old data directory is not touched (spec 0-1 sec. 2).

## Job
- Script: `experiments/exp00_setup/prepare_data_7B.sbatch` (V100, GPU-shared, `--time=01:30:00`).
  It stops before running if the working tree is not clean or if the output directory already exists.
- Code: `prepare_data.py` at commit `f1e7692` (spec 0-1 sec. 3 and 3.8); job script at `58f50c9` (criterion 8 check added as its last step).
  The commit actually used is the one printed in the log and recorded in `manifest.json`.
- Outputs: `$PROJECT/data/fineweb_edu_gpt2_7B/{train,dev,test}.bin`, `manifest.json`;
  log `logs/exp00-prepare-data-7B-<jobid>.out`; W&B group `data`, run `data_fineweb_edu_gpt2_7B`.
- Naming exception: the W&B group stays `data` (spec 0-1 sec. 3.7, same as the old data run) instead of the
  `exp00-...` form of CLAUDE.md sec. 5. Decided by the user on 2026-10-12: the code was already reviewed and tested.

## Cost
- Estimate: about 38-40 min on one V100 = about 0.63-0.66 SU (Claude's estimate: job 46960441 took
  00:31:07 for 5.5e9 tokens; 7.0e9 / 5.5e9 x 31.1 min = 39.6 min), plus about 1-1.5 min for the criterion 8 check
  (11.0 GB read at 134-169 MB/s 【参考値: Ocean sequential read, notebook 2026-09-25】).
- Cap: `--time=01:30:00` = 1.5 SU at most.
- Budget check (handoff sec. 3.2, layer 1): remaining 2,457 SU on 2026-10-11 (`projects`), reserve 295 SU.
  Re-check `projects` and sacct before submitting.

## Pass criteria (fixed before the run)
Criteria 1-8 are spec 0-1 sec. 7. The numerical reading of 2, 4 and 5 and criteria 9-10 are added here
(proposed by Claude, approved by the user on 2026-10-12).

| # | Criterion | How it is checked |
|---|---|---|
| 1 | `complete: true`, `missing_tokens` empty | manifest |
| 2 | train tokens reach 7.0e9 and stop at the first document that reaches it | manifest `tokens.train >= 7,000,000,000`; `tokens.train - 7.0e9` is smaller than the length of the last document of `train.bin` |
| 3 | dev and test >= 12,000,000 tokens each | manifest `tokens` |
| 4 | dev/test cover the train row range | manifest `row_index_stats` relative to `train_row_index_max`: min <= 5%, max >= 95%, median within 40-60%, max <= `train_row_index_max` (same thresholds as test T3) |
| 5 | no document in two splits | by construction (each row goes to the single split given by `md5(doc_id)`; tested by T1). The production manifest holds no doc ids, so this is not re-checked on the full data |
| 6 | `selection_rule` and `eval_shuffle_seed` recorded | manifest |
| 7 | `script_git_commit` has no `-dirty` | manifest |
| 8 | the first 11,000,000,228 bytes of the new `train.bin` have sha256 `124c623a96afbbb6b741d7886dd89aa639641689fd3b5aec45049f103f25f539` (the old `train.bin`) | last step of the same job: `head -c 11000000228 train.bin \| sha256sum`, printed with MATCH / MISMATCH in the log (decided 2026-10-12; not on a login node) |
| 9 | the process ends by itself (spec 0-1 sec. 3.8) | sacct: State COMPLETED, ExitCode 0:0, Elapsed < 01:30:00 |
| 10 | the W&B run is logged and finished | W&B group `data`, run `data_fineweb_edu_gpt2_7B` state finished, artifact present |

Any FAIL: the data is not used. The directory is kept and tagged as invalid in the notebook (protocol sec. 13); a rerun writes to a new directory.

## What the result will and will not show (stated in advance)
- Will show: the new files meet the criteria above, and train is an extension of the old train data (criterion 8).
- Will not show: absence of near-duplicates between dev and train (the near-duplicate audit is out of scope of spec 0-1);
  that dev/test are representative of anything beyond the train row range read here.

## Results (2026-10-12)
- Job 49065026, node v002 (V100), commit `f8e754d`. sacct: COMPLETED, Elapsed 00:42:19, ExitCode 0:0.
  `elapsed_seconds` (prepare() only) 2,423.1 = about 2.89M train tokens/s. Cost about 0.71 SU (42m19s x 1 SU/h, from sacct).
- Environment (job log): python 3.12.14, datasets 5.0.1, huggingface_hub 1.33.0, pyarrow 25.0.1, fsspec 2026.6.0,
  tiktoken 0.14.0, numpy 2.5.3.
- Manifest: tokens train 7,000,000,695 / dev 12,073,995 / test 12,236,738; documents 6,804,160 / 11,249 / 11,161;
  `documents_seen` 6,942,873 (71.8% of the 9,672,101 rows); `train_row_index_max` 6,942,543;
  candidates dev 68,970 (71,451,143 tokens), test 69,414 (71,696,842 tokens).
  sha256 train `f34e02f198efb0a13aa6cd1121d6dc9be516232948537431a10b6df20acf5e08`,
  dev `27bc12b67ff0cc10cbd4210622518c2e73bd287dbb84b5cc437c0d3158dd104e`,
  test `0ab5594a4965119e96dc544ed2d06b0d0a1f5f2b27dc285d9d2741581d7a93a4`.
- W&B: run `apm2xjg7` (group `data`), state finished, artifact `fineweb_edu_gpt2_7B:v0`.

| # | Result | Verdict |
|---|---|---|
| 1 | `complete: true`, `missing_tokens` {} | PASS |
| 2 | 7,000,000,695 >= 7.0e9; last document 1,086 tokens > excess 695 (checked from the end of `train.bin`) | PASS |
| 3 | dev 12,073,995, test 12,236,738 | PASS |
| 4 | relative to 6,942,543: dev min 40 / median 3,462,999 (49.9%) / max 6,941,878 (99.99%); test 84 / 3,477,970 (50.1%) / 6,941,981 (99.99%) | PASS |
| 5 | by construction (T1) | PASS |
| 6 | both recorded | PASS |
| 7 | `f8e754d87828e92143f25d009d98f5c2437c4731`, no `-dirty` | PASS |
| 8 | prefix sha256 `124c623a…f539`: MATCH | PASS |
| 9 | COMPLETED, 00:42:19 < 01:30:00, 0:0 | PASS |
| 10 | `apm2xjg7` finished, artifact present | PASS |

Consistency (not criteria): file sizes are 2 x tokens; train documents + dev candidates + test candidates
= 6,804,160 + 68,970 + 69,414 = 6,942,544 = `train_row_index_max` + 1; 329 rows of the last batch excluded.

- What this shows: the new data meets the pre-registered criteria, and its train file extends the old train file byte for byte.
- What it does not show: near-duplicate status between dev and train (audit pending).
- Note on the margin: the 8x horizon (5,353,758,720 tokens = 5,228,280 sequences of 1,024) uses 76.5% of the
  6,835,938 train sequences; the file holds 30.7% more than 8x needs ("23.5%" above means the unused share).
- Decision: `$PROJECT/data/fineweb_edu_gpt2_7B` is the data for all later runs (train.py default from spec 0-2).
