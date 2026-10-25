# third_party/modded_nanogpt

Files taken from KellerJordan/modded-nanogpt (MIT, see LICENSE) by scripts/extract_track3_code.py
(spec 10-1 sec. 3). Commit: `4ea6b937337a4889b8cfe3f38a93d120048d8f71`. Extracted: 2026-10-24T17:43:54-04:00.

Not one character was changed. The two training codes are the leading lines of their logs, up to the
first line that starts with `====`; their last newline comes from the log (the code prints itself into
its log), so each is one newline longer than the original file. #19's code is identical in the logs of
seeds 1-6; it was taken from seed 1.

## track3_12_muonw.py

- source: `4ea6b937337a4889b8cfe3f38a93d120048d8f71:records/track_3_optimization/results/1bd8db7a-f3a3-4195-856d-cab7e0816443.txt`
- lines: 1-373
- SHA-256 of the whole log: `59fc00ea808494ab24074c56c3cc6d5de2e6993524d13680285188e302e9151d`
- SHA-256 of this file: `feeeadea9082448f26303bdc34a8c8c76dfece06a79720dd15be05a31baf649e` (14275 bytes)

## track3_19_klsoap_h.py

- source: `4ea6b937337a4889b8cfe3f38a93d120048d8f71:records/track_3_optimization/results/20260508_klsoap_h_clean_tuple_sweep/b1095_sh090/klsoap-h-b1095_sh090-K3125-seed-1.full.txt`
- lines: 1-487
- SHA-256 of the whole log: `046b9679cc17b6a252df9eb9bf8eb70caa338bb67f60c603bfb0796a4453db27`
- SHA-256 of this file: `a3128b821d31f2ec22151ecd6312523f88a2bb4df35f6c18457cd546126f4d08` (19615 bytes)

## cached_fineweb10B.py

- source: `4ea6b937337a4889b8cfe3f38a93d120048d8f71:data/cached_fineweb10B.py`
- lines: whole file
- SHA-256 of this file: `adcc9f7d81ed1ac115a66d08d94d8d3e5c7425cabaf856da1f1fb106af87d09b` (747 bytes)

## LICENSE

- source: `4ea6b937337a4889b8cfe3f38a93d120048d8f71:LICENSE`
- lines: whole file
- SHA-256 of this file: `8c8d17398ecce3dd3fcb1bb77b5d268a427f8250f364ac655c9b38df5b693f6b` (1070 bytes)

## track3_36_muon.py

Added by `scripts/extract_track3_code.py --add-36` (spec 10-1 revision 1, R2). Extracted: 2026-10-24T20:31:18-04:00.

- source: `4ea6b937337a4889b8cfe3f38a93d120048d8f71:records/track_3_optimization/train_gpt_simple.py`, the repository file itself (not taken from a log)
- identical to `5abb30686e5195c3266e25569f754b9c0e71437e:records/track_3_optimization/train_gpt_simple.py` (the commit the mentor linked)
- lines: whole file (372 lines)
- SHA-256 of this file: `d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec` (14278 bytes)
- the code part of each of the 10 #36 logs (lines 1-373, before the first `====` line) has SHA-256 `43c45a8957136894c08076c5dff00b4b5537d617d83106dc5189816619a82093` and equals this file plus one newline (the code prints itself into its log):
  - `records/track_3_optimization/results/20260610_tuned_baseline_3250/263ea3c4-2b13-4adf-8a71-0410386b20e1.txt` (SHA-256 of the whole log: `0755b91d9ac3ff993da40dedffa71515c644b2c0c61850d878e00713d0319646`)
  - `records/track_3_optimization/results/20260610_tuned_baseline_3250/556e61b9-efe1-44af-a16c-58e4a3371aea.txt` (SHA-256 of the whole log: `00ec5da65eb0854d19a811f383ee4d25408d4aeabec7f5087e1c7e9d2b87121e`)
  - `records/track_3_optimization/results/20260610_tuned_baseline_3250/55cb8434-a6e6-4056-aeca-e105682c8ff7.txt` (SHA-256 of the whole log: `539001bc238b672e130e29ba25737ef6efa0b6b9f5cc6b3bc11b859ebb2b70a4`)
  - `records/track_3_optimization/results/20260610_tuned_baseline_3250/629ead24-9ba5-4853-b60f-2fc4344fe066.txt` (SHA-256 of the whole log: `516bec49c3ae477cb3d33e10031c0f84fb8be08e636045c324a7460f31d2a974`)
  - `records/track_3_optimization/results/20260610_tuned_baseline_3250/78db13a0-5ec8-46bd-871c-8a19e9f61015.txt` (SHA-256 of the whole log: `3c4134269210ceb58f110f2a56d82ed584065b816360c3fdff0751d538ffb17f`)
  - `records/track_3_optimization/results/20260610_tuned_baseline_3250/a7c375e8-c0f3-404b-8522-7b1fd91c7236.txt` (SHA-256 of the whole log: `4dddba4f068e7d0eb625ca9f338f662dd8151fd98f4e4fafceb65b905202509f`)
  - `records/track_3_optimization/results/20260610_tuned_baseline_3250/b199590f-f4a3-47a6-bc5a-aeef94b92000.txt` (SHA-256 of the whole log: `b3cb9fb940c207076eae1f458f18bb4ede1f7875c85b87503aaf75c1cdbe96ff`)
  - `records/track_3_optimization/results/20260610_tuned_baseline_3250/c67512ee-2070-4733-9769-573116e14ad5.txt` (SHA-256 of the whole log: `0d6a2b69a55634f306463fa50226e75e2eb55efabbcc9f93af6117350f8bdbc1`)
  - `records/track_3_optimization/results/20260610_tuned_baseline_3250/f0bcca7d-a146-4cf8-a7c3-ba36733928f4.txt` (SHA-256 of the whole log: `0ea6ab1e0e057efff674f1b4c1c92577e66f78dcae04a14e59066a297a90c7b8`)
  - `records/track_3_optimization/results/20260610_tuned_baseline_3250/fc5b73a0-d67d-4b00-a5dc-934fa01c1505.txt` (SHA-256 of the whole log: `5628e7b555b80931b4384bbfd545b5838ecd709760fdfa5b15838b888433f57d`)
