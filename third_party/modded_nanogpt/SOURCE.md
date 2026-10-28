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

## track3_37_muonh.py

Added by `scripts/extract_track3_code.py --add-37` (spec 11-1 sec. 3). Extracted: 2026-10-28T12:40:04-04:00.

- source: `4ea6b937337a4889b8cfe3f38a93d120048d8f71:records/track_3_optimization/results/20260611_muonh_tuned_aux_3250/train_gpt_simple_muonh_tuned_aux_3250.py`, the repository file itself (not taken from a log)
- lines: whole file (410 lines)
- SHA-256 of this file: `0e6bec478444692ce83f3c94f98f3ea1b09a899310bd38360f0637d0f7958403` (16935 bytes)
- not one character was changed
- the code part of each of the 10 logs in the same folder (lines 1-411, before the first `====` line) has SHA-256 `f612c7c32a219c95c2cf52d3d1d6bb9f063392257c96ed3010481d711c622681` and equals this file plus one newline (the code prints itself into its log):
  - `records/track_3_optimization/results/20260611_muonh_tuned_aux_3250/50b78dd2-73fc-4762-a232-ef3c0af7b214.txt` (SHA-256 of the whole log: `3f3f55598e13f71e23de415652e4a2b2595f89419e208bbf184478652e361eac`)
  - `records/track_3_optimization/results/20260611_muonh_tuned_aux_3250/6a9f2a78-47e2-4153-b817-8727d4d19bd8.txt` (SHA-256 of the whole log: `3b891427dcc15ade4cef8166d80e3e90c470dab5637be311d668406292330aba`)
  - `records/track_3_optimization/results/20260611_muonh_tuned_aux_3250/6e92fa16-0420-4f78-adf8-c02cfc4b4ea5.txt` (SHA-256 of the whole log: `f3182fbfd8aa2cf3ace8e38f9c1c06ed533781c879c2ed3b8c66d24c4dd2eb3f`)
  - `records/track_3_optimization/results/20260611_muonh_tuned_aux_3250/8a063d14-af51-4efc-a1db-beb115251a21.txt` (SHA-256 of the whole log: `0266f15492bcdfd88312a3012a4490cb3b853d0cf75eca60dffdbaf3592b103c`)
  - `records/track_3_optimization/results/20260611_muonh_tuned_aux_3250/93140757-20a2-4f9a-92d3-af71f1a6baad.txt` (SHA-256 of the whole log: `7016302e24eea1a5b3e88a36118a5986f65cc3eda07194897fcecb6f49fb70df`)
  - `records/track_3_optimization/results/20260611_muonh_tuned_aux_3250/9e0afb2c-4fb8-446e-a6b9-e876d191d2bd.txt` (SHA-256 of the whole log: `86d8395aa0c89fd2458a5813c61593e082a41af9c976e94240eb4201b952d707`)
  - `records/track_3_optimization/results/20260611_muonh_tuned_aux_3250/bb99661c-92e0-4691-8168-246d3b47a340.txt` (SHA-256 of the whole log: `23879b6455b4fd8c3c41c21ebdd54a87f3bdd28bb4a64ab72a36b33eb73eb19a`)
  - `records/track_3_optimization/results/20260611_muonh_tuned_aux_3250/eeb36a9a-3a2f-4b6b-bebc-0bc1e37997a0.txt` (SHA-256 of the whole log: `de4a0416c0484f5dd51c8abb8706994e74d4325866e6965e4cc6ec61d680a8e5`)
  - `records/track_3_optimization/results/20260611_muonh_tuned_aux_3250/f02084f1-2e1e-403c-8ba9-812017e6e638.txt` (SHA-256 of the whole log: `cbd0ec586f5377bbce81f607d20df8099216abc0ea42ae7cd979086a723fb370`)
  - `records/track_3_optimization/results/20260611_muonh_tuned_aux_3250/f6649181-6de2-4d67-b243-2b18adb9d594.txt` (SHA-256 of the whole log: `30ea192771f8624bed67c08f7617b394365d9d83dc73cd0df41f5c52547090e9`)
