# spec 14-10：日付で落ちる29件のテストの時計を固定する

- 版：初版（2026-12-09 21:4x EST、Claude（chat））。依頼：ユーザー（2026-12-09 21:03 EST、READMEに失敗を書く作業と並行で）。レビュー：未。
- 背景：2026-12-09の全体のテスト（`c3335fc`、Mac、Python 3.14）は、6,377件のうち6,339件passed、9件skipped、29件failed。29件は、spec 14-9 16節の6が許す2種類と同じ：
  1. `tests/test_cmp_s31.py`の15件。`scripts/track3_cmp_s31.py`は本物の時計（`now_utc()`）を`DEADLINE`（2026-11-07 23:59 EST、V6）と比べ、締め切りの後は投入を拒む。テストは締め切りの前（最後の変更は2026-11-05 14:34 EST）に書かれた。
  2. `tests/test_t12s33_jobs.py`のJ4の14件。投入スクリプトは`date +%s`を`PL.CUTOFF`（2026-11-25 23:59 EST）と比べ、後は拒む。テストは締め切りの前（最後の変更は2026-11-21）に書かれた。
- 読者：ユーザー、レビューするClaude、repoを読む人。
- 避けたい失敗：
  1. 投入スクリプト・`scripts/`のコードを変えること（実際に走った記録）。
  2. 締め切りの後のふるまいを確かめるテストを弱めること。
  3. 時計を固定したことで、ほかのテストのふるまいが変わること。

## 0. 範囲と変えないもの
- 変えるファイル：`tests/test_cmp_s31.py`、`tests/test_t12s33_jobs.py`、`README.md`（「Running the tests」の節）、このspec。
- 変えないもの：`scripts/`、`experiments/`の投入スクリプトとjobのスクリプト、ほかのテスト、spec 14-9。

## 1. `tests/test_cmp_s31.py`
1. 時刻は、ファイルにもとからある`BEFORE`（2026-11-06 12:00 EST）。インプロセスのテストが`now=BEFORE`で使う値と同じ。
2. `CLOCK_PY`：`datetime.datetime.now()`を`BEFORE`にする`sitecustomize.py`の本文。`datetime.datetime`を、`now`だけを上書きした子クラスに差し替える。
3. `Tree31.__init__`：`tmp/clock/sitecustomize.py`を書き、pythonの代役（`$PROJECT/envs/soap/bin/python`）の`exec`の直前に`export PYTHONPATH="<tmp>/clock"`を足す。投入スクリプトのR7の確かめ（自分のshellの`PYTHONPATH`）は、代役の中の変数を見ないので、変わらない。
4. `Tree31.s31()`：子プロセスの環境に`PYTHONPATH=<tmp>/clock`を足す。
5. `consts_then_passed`：2回目からの`consts`を直に走らせる行にも`PYTHONPATH="<tmp>/clock"`を足す（1回目は`False`、2回目から`sed`で`True`、という形を時計によらずに保つ）。
6. 締め切りの後を確かめるテストは、それぞれの時刻のまま：`now=AFTER`、`Tree31(deadline=…)`、`consts_then_passed`の`sed`。

## 2. `tests/test_t12s33_jobs.py`（J4）
1. 時刻は`J4_NOW = PL.CUTOFF − 1日`（2026-11-24 23:59 EST）。2026-11-29の確かめ（`notebook/2026-11-29.md`）と同じ値。
2. `submit()`：`FAKE_NOW=J4_NOW`を既定にする。テストが自分の`FAKE_NOW`を渡せば、それが勝つ。代役の`date`（`FAKE_DATE`）は、もとから`FAKE_NOW`を読む。
3. `test_j4_the_cutoff_and_the_queue_are_read_again_after_the_answer`：自分の代役の`date`の1回目を、`/bin/date +%s`から`J4_NOW`に変える。2回目は`CUTOFF + 1`のまま。
4. `test_j4_the_dry_runs_environment_is_the_drivers`：期待する環境に`FAKE_NOW=J4_NOW`を足す（子に渡る環境に入るため）。
5. J3など、J4の外のテストには`FAKE_NOW`を足さない（2026-11-29の確かめで、J3にも偽の時刻を入れると`test_j3_the_outer_job_starts_the_driver`が落ちた）。
6. 締め切りの後を確かめるテストは、それぞれの時刻のまま：`test_j4_refusals[cutoff]`（`CUTOFF + 1`）、3の2回目。

## 3. README
2026-12-09に入れた「29件は日付で落ちる」の段落を、この変更の後の全体のテストの結果に書き換える。mainのREADMEを、このブランチにmergeしてから書く。

## 4. 受け入れのテスト（Mac、`.venv`）
1. `pytest -q -p no:cacheprovider tests/test_cmp_s31.py tests/test_t12s33_jobs.py`：218 passed、0 failed（2つのファイルの件数は変わらない：154と64）。
2. 全体：`pytest -q -p no:cacheprovider --tb=no -rf`：0 failed、9 skipped、6,368 passed（集めた件数は6,377のまま）。
3. テストの前後とも、作業ツリーはclean。

## 5. 実装の前の確かめ（参考、Linuxの仮想マシン）
- `c3335fc`の写し、Python 3.10、torchの代わりにimportだけ通す仮のモジュール。
- 変更の前：`test_cmp_s31.py`は15 failed・139 passed、J4は14 failed（Macと同じ名前と理由）。
- 変更の後：`test_cmp_s31.py`は154 passed。`test_t12s33_jobs.py`は60 passed・4 failed。4件（J2の2件、J4の`the_dry_run_of_all`と`resume`）は、子のプロセスがtorchをimportできずに落ちた（記録のフォルダの出力に`No module named 'torch'`。J2の2件は変更の前も同じく落ちる）。Macの本物の環境では確かめていない。
- `tests/test_cmp_s31_anvil.py`（`test_cmp_s31`をimportする）：変更の前後で同じ結果（仮想マシンで9 failed・155 passed、どれもtorchやGPUのない環境による）。
