# spec 14-12：`test_43`がPythonの版を、マイナー番号まで比べるようにする

- 版：初版（2026-12-10 00:2x EST、Claude（chat））。依頼：ユーザー（2026-12-10 00:09 EST、「2は(ii)」）。レビュー：未。
- 背景：
  1. `tests/test_t12_figures_all.py`の`test_43_every_output_but_d_is_revision_3_4s`は、図の道具の出力を、改訂3.4のもとの記録とバイト単位で比べる前に、走っている環境の`python`・`matplotlib`・`numpy`の版が、もとの記録の版と同じであることを確かめる。`python`はパッチ番号まで比べる（もとの記録は3.14.10）。
  2. Macの`.venv`はHomebrewのPythonを指す。Homebrewが2026-12-09 23:23 ESTに3.14.11を入れ、`.venv`の版も3.14.11になった。
  3. 2026-12-10 00:0x ESTに`tests/test_t12_figures_all.py`だけを走らせると、1 failed・52 passed。落ちたのは`test_43`の版を比べる行（1138行）だけ。ほかのバイト単位の比べ（32・33・44など）は3.14.11で通った。
- 避けたい失敗：
  1. 出力のバイト単位の比べを弱めること。
  2. `matplotlib`と`numpy`の版の確かめを外すこと。

## 0. 範囲
- 変えるファイル：`tests/test_t12_figures_all.py`の`test_43`の版の確かめ（1137〜1138行）、このspec。
- 変えないもの：`scripts/`、もとの記録（`BASELINE_34`）、ほかのテスト。

## 1. 変更
1. `python`は、`major.minor`（`3.14`）が同じことを確かめる。パッチ番号は比べない。
2. `matplotlib`と`numpy`は、今までどおり完全に同じことを確かめる。
3. 出力のバイト単位の比べは変えない。

## 2. 受け入れのテスト（Mac、`.venv`、Python 3.14.11）
1. `pytest -q -p no:cacheprovider tests/test_t12_figures_all.py`：53 passed、0 failed。
