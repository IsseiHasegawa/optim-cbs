# spec 14-11：GitHub ActionsでCPUのテストを走らせる

- 版：初版（2026-12-09 22:2x EST、Claude（chat））。依頼：ユーザー（2026-12-09 22:1x EST、「CIを作る」）。レビュー：未。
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
