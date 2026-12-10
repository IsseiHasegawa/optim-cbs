# spec 14-11：GitHub ActionsでCPUのテストを走らせる

- 版：改訂2（2026-12-10 11:0x EST、Claude（chat）。4節を足した。依頼：ユーザー、2026-12-10 11:00 EST「CIが通るようにしたい」）。改訂1（2026-12-10 00:1x EST、3節を足した。依頼：ユーザー、2026-12-10 00:09 EST「1はA」）。初版（2026-12-09 22:2x EST）。依頼：ユーザー（2026-12-09 22:1x EST、「CIを作る」）。レビュー：未。
- 背景：テストはMacでしか走っておらず、READMEは「CIなし」と書いている。成果物の`1.0.0`の前に、GPUの要らないテストを、Mac以外の決まった環境で走らせる。spec 14-10（日付で落ちる29件の時計の固定）がmainに入った後に入れる。
- 避けたい失敗：
  1. 非公開のrepoで、実行時間の無料枠をノートやspecだけのpushで使い切ること。
  2. ライセンスのない`kl_opt.py`をrepoに入れること。
  3. CIの環境がMacや計算機の環境と黙って違うこと。

## 0. 範囲
- 新しいファイル：`.github/workflows/tests.yml`、このspec。
- 変えるファイル：`README.md`（「Status and limitations」のCIの行）。
- 変えないもの：`scripts/`、`tests/`、`experiments/`。

## 1. workflow
1. きっかけ：`main`と`feat/ci-*`へのpushのうち、`scripts/`・`tests/`・`experiments/`の`.sh`と`.sbatch`・`third_party/`・`pytest.ini`・このworkflowを変えたもの。手で走らせる`workflow_dispatch`。
2. 環境：`ubuntu-24.04`、Python 3.12（計算機の環境と同じ版）、CPUのtorch 2.14.0（download.pytorch.orgのCPUの索引）、ほかはREADMEの「Laptop or CPU machine」と同じ版。`pip freeze`をlogに出す。
3. `kl_opt.py`：`scripts/fetch_kl_opt.py`で、固定したcommitから取り、SHA-256を確かめる。commitしない。
4. テストの中の一時的なgitのrepoのために、gitの名前とメールを設定する。
5. `python -m pytest -q -p no:cacheprovider --tb=short -rfE`。上限180分。

## 2. 受け入れ
1. `feat/ci-tests`のpushで走ったworkflowが、0 failed・0 errorsで終わる。
2. skippedは、Macの9件と違ってよい（`TRACK3_REPO`の8件は同じはず。`torch.compile`の1件はLinuxでは走るかもしれない）。違いはlogで確かめて記録する。
3. 落ちたら、Macとの環境の違いか、テストの問題かを切り分けてから直す。

## 3. 改訂1：CIで外すテスト
1. 初版のworkflowの最初のrun（run 48469577957、`feat/ci-tests`の`600b11c`、2026-12-10 04:52 UTCに終了）は、40 failed・6300 passed・9 skipped・28 errors（43分36秒）。68件の原因は3つ（logで確かめた）：
   1. 61件（`test_q2_probe.py` 27、`test_q2_job.py` 28 errors、`test_q2_part2b.py` 5、`test_q2_aggregate.py` 1）：probeは、Modded-NanoGPTの`_load_data_shard`の写し（SHA-256で固定）でデータを読み、`pin_memory=True`でメモリを取る。GPUのないLinuxでは`RuntimeError: pin_memory=True requires a CUDA or other accelerator backend`で、probeが「stop: data」で止まる（理由がlogに出たものはすべてこれ。残りは同じ止まり方の終了コード2）。
   2. 4件（`test_t12_figures_all.py`の32・33・43・44）：図のもとの記録（macOS、Python 3.14）とバイト単位で比べる。Ubuntu・Python 3.12では違う（43はPythonの版そのものを比べる）。32・33・44がPython 3.12とLinuxのどちらで違うかは未確認。
   3. 3件（`test_todo9_s0.py`）：jobのスクリプトが、checkpointに要るディスクの空き（12〜27 GB）を確かめて拒む。runnerの空きは約5 GB。
2. 68件のnode IDと理由を`.github/ci_deselect.txt`に書き、workflowは1行ずつ`--deselect`に渡す（`#`で始まる行と空行は読まない）。68件はどれも、2026-12-09のMacの全体のテスト（`fafe48f`）で通った。
3. 写しのコード（`_load_data_shard`）、テスト、`scripts/`は変えない。
4. 受け入れ：次のrunが、0 failed・0 errorsで終わり、logの`deselected: 68`が出る。

## 4. 改訂2：外すテストを2件足す
1. CIの2回目（`4bbc806`）は1 failed（`test_todo9_s0.py::test_7b_near_zero_relative_differences_and_sign_flips`）。3回目（`37149e5`）は3 failed：spec 14-13の初版の変更で落ちた2件（spec 14-13の改訂1で戻す）と、`test_probe_9a_jobs.py::test_j1_j4_real_baseline_times_and_the_costs_only_output`。
2. 足す2件（`.github/ci_deselect.txt`の4と5）：
   1. `test_7b`：差がちょうどclass 2の許容（`1e-4 × s`）になる値を試し、通るかは、CPUで求めるscaleの最後の桁で決まる。このテストのファイルは、ほかのテストが守る記録なので、変えない（spec 14-13改訂1）。
   2. `test_j1_j4`の確かめK1：実際に測った時間の比が、D-infinityの`1e-9`以内に入らないことを確かめる。runnerの時間が偶然その中に入った。
3. どちらも、2026-12-09のMacの全体のテスト（`fafe48f`）で通った。外すのは70件になる。READMEの件数と理由も直す。
4. 受け入れ：次のrunが0 failed・0 errorsで、logに`deselected: 70`が出る。
