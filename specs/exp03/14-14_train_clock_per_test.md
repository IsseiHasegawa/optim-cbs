# spec 14-14：train.pyのGPU時間の時計を、テストごとに始める

- 版：初版（2026-12-12 17:2x EST、Claude（chat））。依頼：ユーザー（2026-12-12 17:07 EST、GitHub Actionsのlog `logs_132514191037.zip`）。レビュー：未。
- 背景：`main`の`7731b45`のGitHub Actions（2026-12-12、77分）で、`tests/test_train_run_identity.py`の5件が失敗した（6,544件passed、9件skipped、70件deselected）。5件とも、訓練の記録が`"status": "stopped_cap"`、`"failure_reason": "hard GPU-hour cap reached"`で、1 stepで止まっていた。記録の`wall_time_s`は4,550秒、`loop_time_s`は0.012秒だった。
- 原因（codeで確認）：
  1. `scripts/train.py`は、読み込まれたときの時刻を`PROCESS_START`にする（34行目、119行目）。GPU時間の上限は`(time.time() - PROCESS_START) / 3600`で判定する（1243行目）。1 runが1 processのjobでは、これは正しい。
  2. 9つのテストファイル（`test_diagnostics.py`、`test_evaluation.py`、`test_klsoap.py`、`test_lr_schedule.py`、`test_p3_jobs.py`、`test_p4_eval_ckpts.py`、`test_pre_p2_fixes.py`、`test_preflight_provenance.py`、`test_train_run_identity.py`）は、pytestが集めるときに`train.py`を一度だけ読み込み（`T = load_module(...)`）、同じプロセスで`--cap-gpu-hours 1`で動かす。
  3. そのため、pytestのsessionが1時間を超えた後にこれらのテストに着くと、1 step目の後で上限に達したと判定される。
  4. 今まで落ちなかったのは、そこに着くまでが1時間より短かったため。`1.0.0`から`7731b45`までにexp04のテスト（`test_exp04_todo1.py`、`test_exp04_todo2.py`）が増え、集めるテストは6,377件から6,628件になった。この2つは名前の順で`test_train_*`より前に走る。CIの全体は58分（5回目）から77分になった。Macの全体（約40分）では落ちない。
- 読者：ユーザー、レビューするClaude、repoを読む人。
- 避けたい失敗：
  1. `scripts/train.py`を変えること（実際に走った記録のcode。jobでのふるまいは正しい）。
  2. `tests/`の既存のファイルを変えること。`tests/test_muonh_s3.py`が、`fb632b4`の`tests/`の50ファイルのうち46をbyte単位で守っている（9つのテストファイルと`tests/conftest.py`もその中）。2026-12-10に`tests/test_todo9_s0.py`を変えて、この確かめを壊した（spec 14-13 改訂1）。
  3. 上限の判定そのものを確かめるテストを弱めること。
  4. CIで5件を外して、原因を隠すこと。

## 0. 範囲と変えないもの
- 足すファイル：repoの直下の`conftest.py`、`tests/test_train_clock.py`、このspec。
- 変えないもの：`scripts/`、`experiments/`、`tests/`の既存のファイル、`pytest.ini`、`.github/`。
- repoの直下は`KEPT`（`tests/test_muonh_s3.py`）の外で、直下に`conftest.py`はまだない。pytestは、rootdir（`pytest.ini`のあるdirectory）の`conftest.py`も読み込む。

## 1. `conftest.py`（repoの直下）
1. autouseのfixture `train_clock_per_test`：各テストの前に、そのテストのmoduleが持つ`train.py`の写しの`PROCESS_START`を、その時刻にする（`monkeypatch.setattr`。テストの後で元に戻る）。
2. `train.py`の写しとみなすもの：`PROCESS_START`が数値（float）で、`IMPORT_START`も持つmodule。`experiments/exp04_small_scale_colab/todo2_common.py`の`PROCESS_START`は正規表現なので対象外。
3. 探す範囲：テストのmoduleの属性と、その属性のうちこのrepoのmoduleの属性（1段下）。
4. `IMPORT_START`は変えない（`import_s`の意味を保つ）。
5. テストが自分で`PROCESS_START`を変えれば、それが勝つ（autouseのfixtureはテストの本体より前に走る）。

## 2. `tests/test_train_clock.py`（回帰テスト）
1. `train.py`を読み込み、`PROCESS_START`を2時間前にする（2時間たったsessionで、集めるときに読み込まれた状態）。
2. `test_the_clock_starts_at_the_test`：テストの中では`PROCESS_START`が60秒以内。
3. `test_a_run_with_a_one_hour_cap_completes`：上限1時間で3 stepの訓練を動かし、`status`が`complete`。
4. `pytest --noconftest`では、2件とも落ちる（fixtureがないと`stopped_cap`になる）ことを確かめる。

## 3. 確かめ（Mac、`~/Documents/soap-cbs/.venv`）
1. `tests/test_train_clock.py`：2 passed。`--noconftest`では2 failed。
2. 9つのテストファイルと`tests/test_train_clock.py`：すべてpassed（以前のskipは同じ）。
3. 守りの確かめ：`tests/test_muonh_s3.py`、`tests/test_todo9_s2.py`：passed。
4. 全体：0 failed。
5. GitHub Actions：0 failed、`deselected: 70`。

## 4. 確かめの結果（Mac、Python 3.14.11、torch 2.14.0、`7731b45`の上で3ファイルを足した木）
1. `tests/test_train_clock.py`：2 passed（2026-12-12 17:2x）。`--noconftest`では2 failed。落ち方はCIと同じ（`stopped_cap`、`steps_done: 1`、`wall_time_s` 7200.5、`loop_time_s` 0.03）。
2. 9つのテストファイル、`tests/test_train_clock.py`、`tests/test_muonh_s3.py`、`tests/test_todo9_s2.py`：508 passed、1 skipped（145秒）。`tests/test_preflight_provenance.py::test_t9_collection_from_the_root_is_tests_only`もpassed。
3. 全体：6,621 passed、9 skipped（2,576秒、2026-12-12 20:4x）。Macの全体は1時間に届かないので、この実行が確かめるのは、ほかのテストが壊れていないこと。1時間を超えるsessionでの確かめは、5のGitHub Actionsで行う。
