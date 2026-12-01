# spec 15-1：TODO13（E1）DeltaAIの学習のjob、ledgerの包み、DeltaAIの確かめ、名前（2026-12-01）

- 状態：改訂1（2026-12-01 12:2x EST）。下書き2は、ユーザーが実装の頼みをClaude Codeに渡した（2026-12-01 12:1x EST）。改訂1は、Claude Codeの報告（2026-12-01 12:17 EST、2節の「最初に確かめること」で止めた）を受けて、3節の差し替えに名前の部分を足し、8節の2を直した。改訂1の承認を待つ。
- 背景：TODO13（`experiments/exp03_track3_baseline/todo/todo13.md`、2026-12-01 11:38 ESTユーザー承認）の13節により、E1の最初のjobはDeltaAIの学習の確かめ（MuonHの2本）。TODO12ではDeltaAIで学習を走らせたことがなく、DeltaAIの学習用のjob・ledgerの包み・投入の道具がない。このspecでそれらを作り、確かめを走らせて判定する。E1の本体（LRの選び方、Kの規則、上限の規則、probe、集計）はspec 15-2で作る。このspecで作るDeltaAIの学習のjobは、15-2の土台になる。
- 読者：Claude Code（実装）、チャットのClaude（コードのレビュー）、ユーザー（投入）。
- 使われる場面：DeltaAIでE1の最初のjobを出す前。
- 避けたい失敗：(1) TODO12の凍結したファイル（改定7の(7)の27のファイル、14-6の道具）を変えること。(2) DeltaAIとAnvilの数える条件を混ぜること。(3) 確かめの値（loss）を、E1の値を開く前に人に見せること（todo13 12節）。(4) DeltaAIのQ2の置き場所（`$PROJECT/q2`、`$PROJECT/q2_transfer`）に書くこと。

## 0. 作るもの（新しいファイルだけ）
1. `scripts/track3_e1_ledger.py`：DeltaAI用のledgerの包み（3節）。
2. `experiments/exp03_track3_baseline/todo13_deltaai_train.sbatch`：DeltaAIの学習のjob。`todo12_anvil_train.sbatch`の写し（4節）。
3. `checks/deltaai_e1_job_check/deltaai_job_check.sbatch`と`checks/deltaai_e1_job_check/nccl_allreduce.py`：投入の前の確かめのjob（5節）。`nccl_allreduce.py`は`checks/anvil_s31_job_check/nccl_allreduce.py`の写し。
4. `experiments/exp03_track3_baseline/todo13_deltaai_submit.sh`：投入のスクリプト。このspecでは`dcheck`のmodeだけ（6節）。
5. `scripts/track3_e1_dcheck.py`：DeltaAIの確かめの判定（7節）。
6. `scripts/track3_e1_names.py`：E1のテスト名とrun名の規則（2節）。15-2も使う。
7. `tests/test_e1_deltaai.py`：CPUだけのテスト（8節）。
8. 文書：READMEのDeltaAIの節、notebook（9節）。

## 1. 前提
### 1-1. repoとDeltaAIの事実【確認：origin/main `8ed154e`】
- DeltaAIの環境（`experiments/exp03_track3_baseline/todo12_q2_job.sbatch`・`todo12_q2_submit.sh`の表）：account `bjyc-dtai-gh`、partition `ghx4`、`--gpus-per-node=1`、`--cpus-per-task=16`、`--mem=100g`、`$PROJECT=/work/hdd/bjyc/ihasegawa`、Python `/projects/bjyc/ihasegawa/envs/soap/bin/python`、`uname -m`は`aarch64`。Q2のjobは、pip freezeのSHA-256 `d14a0a46…`、torch `2.14.0+cu130`、CUDA `13.0`、cuDNN `92400`、NCCL `(2, 30, 7)`、triton `3.8.0`をDeltaAIで確かめて走った（AnvilとGPU・archのほかは同じ）。Q2のjobは`module purge`をし、`CONDA_*`・`PIP_*`・`VIRTUAL_ENV`を外し、表のPythonのbinをPATHの先頭に置き、`PYTHONNOUSERSITE=1`にした。
- `scripts/track3_cmp_ledger.py`：テスト名は小文字と数字の1〜7文字（553行）。`train-start`は`SLURM_CLUSTER_NAME`が`EXPECTED_CLUSTER`でなければ止まる（1160〜1162行）。seed_roleは段階3の3-1のテストならdevelopment、ほかはrepeat（1196行）。
- 同じファイルの名前の作り【確認：Claude Codeの報告と、チャットのClaudeが読んだ行】：`TODO`（97行、`todo12`）、`GROUP_PREFIX`（100行、`exp03-step6-muoncmp-s`）、`group(stage)`（154〜155行、`GROUP_PREFIX`に段階の番号を付ける）、`train_run_id`（181〜188行、`group(stage)`から作る）、`load_all`（240〜245行、`GROUP_PREFIX`のglobと`todo`が`TODO`のledgerだけを読む）、`TRAIN_ROLE`（557行）、`TRAIN_JOB_NAME`（558行、`train-start`がjob名と比べる。1168〜1170行）、`TRAIN_RUN_ID`（559〜560行、`train-finish`がrun_idの形を確かめるだけに使う。1577行）。E1のテスト名は3-1のテスト（`is_s31_test`）に当たらないので、`train-precheck`は段階2と同じ数え方（同じidentityは3本まで、`MAX_RETRIES`＝2）になる（904〜925行）。これはtodo13 5節・6節の「同じ点3本まで」（U12）と同じ。
- Anvilの比べる相手（todo12.md 改定7の(4)、`results/todo12_s31_select.json`の`four`）：`rec_muonh`（job 22145734、K＝3,250、`CMP_SETTING=rec`）と`dref_muonh`（job 22145736、4×、K＝813、`dang`）。値はこのファイルにある（このspecの道具は値を画面に出さない）。
### 1-2. DeltaAIの今の状態【確認：2026-12-01 12:08〜12:09 EST、ユーザーがTerminal 5で実行した出力】
- `$PROJECT/data/track3/manifest_103.json`のSHA-256は`a9c63e452b31436a6b98056e737645a12f02ca43932728e2c0364b9fa442cd28`（Anvilと同じ）。`$PROJECT/data/track3/fineweb10B`は104ファイル・20G。
- `$PROJECT/ledger`はある（Q2が使った）。`$PROJECT/wandb`と`$PROJECT/runs`はない（12節の4で作る）。
- `scontrol show config`の`ClusterName`は`delta-gh`。Q2のjob 3680992の出力：`SLURM_CLUSTER_NAME delta-gh`、`uname -m aarch64`、GPU `NVIDIA GH200 120GB`（driver 595.71.05、memory 97871 MiB）、node `gh059`、pip freezeと版（torch 2.14.0+cu130、CUDA 13.0、cuDNN 92400、NCCL (2, 30, 7)、triton 3.8.0）は期待どおり。
- `~/soap-cbs-q2`はある。`~/soap-cbs-e1`はまだない。
- GPUのdriverはAnvil（610.57.04、615.71.09）と違う。改定7の(3)の(v)と同じく、誤りに数えず記録する。

## 2. 名前（E1全体。CLAUDE.md 5節の「<test>の形はspec 15-1で決める」）
- βの符号：`b00`（0）、`b80`（0.8）、`b90`（0.9）、`b95`（0.95）、`b99`（0.99）。942だけ`b975`（0.975）、`b929`（0.929）。
- テスト名（`T12_TEST`、小文字と数字の7文字以内）：
  | 役割 | 形 | 例 |
  |---|---|---|
  | DeltaAIの確かめ | `chkrec`、`chkdref` | `chkrec` |
  | LRの1段目 | `lr<β><g1〜g5>`（g1〜g5は中心×1/4、1/2、1、2、4） | `lrb90g3` |
  | LRの外側の点 | `lr<β>go`（×1/8か×8。倍率はledgerの`cmp_lr_mult`で区別） | `lrb00go` |
  | LRの2段目 | `lr<β>fn`、`lr<β>fp`（1段目で選んだ点の×1/√2、×√2） | `lrb99fp` |
  | K*のrun | `k<β>` | `kb90` |
  | σのrun（seed 2・3） | `sg<β>` | `sgb95` |
  | 942 | `t<β><n1・c・p1・n2・p2>`（移した中心の×1/√2、×1、×√2、外側×1/2、×2） | `tb975c` |
- run名：`exp03-step7-e1beta_<テスト>_muonh_B<batch tokens>_K<steps>_s<seed>_j<jobid>`。最長は`exp03-step7-e1beta_lrb00go_muonh_B524288_K19475_s20_j12345678`などで61文字（8桁のjob id。4×はK_maxが4,800なのでBの1桁の増えをKの1桁の減りが打ち消す）【計算】。job名：`exp03-todo13-<テスト>`。W&B group `exp03-step7-e1beta`。ledgerのroleとjob_type `step7_e1beta_<テスト>`、method `muonh_dang`（確かめの`chkrec`だけ`muonh_rec37`）。
- `scripts/track3_e1_names.py`に、この表の正規表現、βの符号と値の対応、倍率の対応、run名の組み立てと長さの確かめを置く。
- 最初に確かめること：E1のテスト名とrun名が、`track3_cmp_ledger.py`の入力の規則（`TEST_NAME`、段階、`CMP_*`）を通るか。通らなければ実装せずに報告する（凍結したファイルは変えない）。

## 3. ledgerの包み：`scripts/track3_e1_ledger.py`
- `scripts/track3_cmp_ledger_anvil.py`（spec 14-5の3節）と同じ作り：`track3_cmp_ledger`（CL）を読み込み、`main()`の中でだけ差し替え、`try/finally`で戻す。標準ライブラリだけ。
- 差し替え（どれも`main()`の中だけ。終わったら`try/finally`で元に戻す）：
  0. 名前【改訂1】：`CL.TODO`を`todo13`。`CL.GROUP_PREFIX`を`exp03-step7-e1beta`。`CL.group`を、段階によらず`exp03-step7-e1beta`を返す関数（段階の番号を付けない）。`CL.TRAIN_ROLE`を`step7_e1beta_{test}`（`stage`は受け取って使わない）。`CL.TRAIN_JOB_NAME`を`exp03-todo13-{test}`。`CL.TRAIN_RUN_ID`を、2節のrun名の形（`^exp03-step7-e1beta_(?P<test>[a-z0-9]{1,7})_(?P<method>muonh)_B(?P<batch>[0-9]+)_K(?P<steps>[0-9]+)_s(?P<seed>[0-9]+)_j(?P<job>[0-9]+)$`）。これで、run_id、role、job名、ledgerの`todo`、`load_all`が読むledger、`train-finish`のrun_idの形が2節の形になる。
  1. `CL.EXPECTED_CLUSTER`を`delta-gh`（DeltaAIの`SLURM_CLUSTER_NAME`、1-2）にする。ledgerの`cluster`は`deltaai`と書く（元の記録の`cluster`〔`delta-gh`〕を包みが`deltaai`に書き換え、元の値を欄`slurm_cluster_name`に残す。Q2の記録と同じ呼び方）。`train-cluster`は`delta-gh`を出す。
  2. `CL.train_start_record`を包み、元の記録の後に：(a)`wandb_group`を`exp03-step7-e1beta`にする。(b)`seed_role`：`chk*`はcheck、`lr*`と`t*`はdevelopment、`k*`と`sg*`はrepeat。(c)欄`e1_code_sha256`（包み、`todo13_deltaai_train.sbatch`、`track3_e1_names.py`のパスとSHA-256）を足す。(d)テスト名が2節の形でなければ止まる。
- ledgerの置き場所：`$PROJECT/ledger/e1/runs`だけを受け付ける。`$PROJECT/ledger/runs`、`$PROJECT/q2`・`$PROJECT/q2_transfer`の下は、どのsub-commandも拒む。
- 受け付けるsub-command：`train-code-check`、`train-run-id`、`train-env`、`train-precheck`、`train-start`、`train-finish`、`train-list`、`train-cluster`、`train-blocked`。`invalidate`はこのspecでは拒む（無効の印の規則は15-2で決める）。段階1のsub-commandは拒む。
- 元のledgerとの違いは、0の名前による欄（`run_id`、`role`、`todo`、`job_name`）と、上の(a)〜(c)（`wandb_group`、`seed_role`、`e1_code_sha256`）と、`cluster`・`slurm_cluster_name`だけであることを、8節のテストで確かめる【改訂1】。
- 洗い出し【改訂1】：差し替えの後に、`track3_cmp_ledger.py`の中でTODO12の名前を作る所（文字列`todo12`、`step6`、`muoncmp`、`exp03-todo12`、`S31_JOB_PREFIX`、`ROLE1`、`JOB_NAME1`、`S1_RUN_ID`など）をすべて挙げ、受け付けるsub-commandから届くかを1つずつ報告する。届く所が差し替えの外に1つでもあれば、実装を進めずに止めて報告する（3-1の`s31_*`の関数は、E1のテストが3-1のテストに当たらないので届かない見込み【推論】。届かないことをテストで示す）。

## 4. 学習のjob：`experiments/exp03_track3_baseline/todo13_deltaai_train.sbatch`
- `todo12_anvil_train.sbatch`の写し。違いは下の表の行と「期待の値のまとまり」だけ。表にない行（入力の確かめ、R7で拒む変数、`SHA256SUMS`、7つのコードの確かめ、設定とshardの確かめ、時間の上限の確かめ、precheck、runのフォルダ、dataのリンク、学習、学習の後の確かめ、記録の確認、`train-finish`、W&B、`DRY_RUN`）は変えない。
  | 項目 | Anvil | DeltaAI |
  |---|---|---|
  | `#SBATCH` | `--partition=ai`、`--account=cis261753-ai`、`--gpus-per-node=1`、`--cpus-per-task=12` | `--partition=ghx4`、`--account=bjyc-dtai-gh`、`--gpus-per-node=1`、`--cpus-per-task=16`、`--mem=100g` |
  | 環境をそろえる | `LD_LIBRARY_PATH`・`CC`・`CXX`を記録して外す、`LD_PRELOAD`は残す | 同じことに加え、Q2のjobと同じく、`module purge`（出力は捨て、成否を記録）、`CONDA_*`・`PIP_*`・`VIRTUAL_ENV`を外す、表のPythonのbinをPATHの先頭に、`PYTHONNOUSERSITE=1` |
  | クラスタ | `SLURM_CLUSTER_NAME`が`anvil` | `uname -m`が`aarch64`で、`SLURM_CLUSTER_NAME`が`delta-gh` |
  | ledgerのコマンド | `track3_cmp_ledger_anvil.py` | `track3_e1_ledger.py`（ledgerの置き場所は`$PROJECT/ledger/e1/runs`） |
  | 作業ツリー | `$HOME/soap-cbs-muoncmp` | `$HOME/soap-cbs-e1` |
  | runのフォルダ | `$PROJECT/runs/exp03/<job名>_j<jobid>/` | `$PROJECT/runs/exp03/e1/<job名>_j<jobid>/` |
  | job名 | `exp03-todo12-s<段階>-<テスト>` | `exp03-todo13-<テスト>`（`T12_STAGE`は3） |
- 期待の値のまとまり（`# --- expected values (spec 15-1 sec. 4) ---`と`# --- end of expected values ---`で囲む）：`$PROJECT`（`/work/hdd/bjyc/ihasegawa`）、Python（`/projects/bjyc/ihasegawa/envs/soap/bin/python`）、版（torch `2.14.0+cu130`、CUDA `13.0`、cuDNN `92400`、NCCL `2.30.7`、triton `3.8.0`。Anvilと同じ値で、比べ方もAnvilのjobと同じ型）、pip freezeのSHA-256（`d14a0a46c1925978853a76c5d94a21e2b48553232c816b0fc0e52ca80f7899b0`）、manifestのSHA-256（`a9c63e452b31436a6b98056e737645a12f02ca43932728e2c0364b9fa442cd28`）、GPUの名前（`NVIDIA GH200 120GB`）、CPUの数（16）、`SLURM_CLUSTER_NAME`（`delta-gh`）、arch（`aarch64`）。
- 時間の上限：投入のスクリプトが`--time`と`CAP_MIN`を渡す（6節）。
- 元のjobとのdiffを、期待の値のまとまりを除いて、この表の違いだけであることをテストで確かめる（8節）。

## 5. 投入の前の確かめのjob：`checks/deltaai_e1_job_check/deltaai_job_check.sbatch`
- spec 14-5の4-2と同じ形。`#SBATCH`は4節の学習のjobと同じで、job名`exp03-todo13-djobcheck`、`--time=00:20:00`。
- 中身：(1)記録（`uname -m`、`SLURM_CLUSTER_NAME`、`SLURM_CPUS_ON_NODE`、`module list`、PATH、gcc、`LD_*`、`$PROJECT/wandb`、`AllocTRES`）。(2)学習のjobを`DRY_RUN=1`で（`T12_TEST=chkrec`、`CMP_METHOD=muonh`、`CMP_SETTING=rec`、`CMP_SEED=0`、`CMP_RECORD_MATRIX=1`、`T12_B=524288`、`T12_K=3250`、`CAP_MIN=180`）。最後の行が`DRY_RUN: nothing was run`でexit 0。(3)GPUの名前、`torch.compile`の確かめ（bf16の1024×1024の行列）、`torchrun --standalone --nproc_per_node=1 nccl_allreduce.py`。(4)すべて通れば`CHECK PASSED`。
- ledgerを作らず、確かめの判定にも使わない。費用は0.34 GPU時間以下【計算：20分】。

## 6. 投入：`experiments/exp03_track3_baseline/todo13_deltaai_submit.sh`（このspecでは`dcheck`だけ）
- 使い方：Terminal 5（DeltaAIのログインノード）、`~/soap-cbs-e1`の根で、`bash experiments/exp03_track3_baseline/todo13_deltaai_submit.sh dcheck`（`DRY_RUN=1`で、確かめと`sbatch`の行だけを出す）。
- 出すjob（1 jobに1 run）：
  | テスト | 手法 | 設定 | B | K | seed | `--time` | `CAP_MIN` |
  |---|---|---|---|---|---|---|---|
  | `chkrec` | muonh | rec | 524,288 | 3,250 | 0 | 03:00:00 | 180 |
  | `chkdref` | muonh | dang | 2,097,152 | 813 | 0 | 03:00:00 | 180 |
- 拒むもの：作業ツリーが`$HOME/soap-cbs-e1`でない、cleanでない、HEADがorigin/mainに入っていない、`uname -m`が`aarch64`でない、R7の変数がshellにある、同じテストのjobがqueueにある、そのテストの数えるrun（7節）がすでにある、そのテストのrunが3本（U12）に達した。
- 投入の前に出すもの：HEAD、`squeue --me`、`accounts`の`bjyc-dtai-gh`の行、E1で使った量（`sacct`の、job名が`exp03-todo13-`で始まるjobの経過時間の合計）、出す`sbatch`の行。その後`yes`を待つ。lossの値は出さない。
- `--comment="<HEAD> muonh B<B> <テスト>"`、`--output=logs/%x-%j.out`、`--export=ALL,T12_STAGE=3,T12_TEST=…,CMP_METHOD=muonh,CMP_SETTING=…,CMP_SEED=0,CMP_RECORD_MATRIX=1,T12_B=…,T12_K=…,CAP_MIN=180,SUBMIT_COMMIT=<HEAD>,RETRY_OF=<走らせ直しのときだけ>`。

## 7. 確かめの判定：`scripts/track3_e1_dcheck.py`
- 入力：`$PROJECT/ledger/e1/runs`の`chkrec`・`chkdref`のledgerと、`results/todo12_s31_select.json`の`four`（`rec_muonh`・`dref_muonh`のAnvilの値）。
- 数えるrun：todo12.md 775行の定義を、DeltaAIの数える条件（4節の期待の値）で読み替えたもの。同じテストに数えるrunが2本以上あれば、job idのいちばん小さいもの。
- 判定（todo13 13節、todo12.md 755行）：テストごとにd＝DeltaAI−Anvil。｜d｜÷√2≧0.004なら「確かめが要る」。2本とも数えるrunがあり、どちらも「確かめが要る」でなければ`PASS`。どちらかが「確かめが要る」なら`NEEDS_CHECK`（改定7の(3)の(i)〜(v)で、GPUを使わずに確かめる。(v)はDeltaAIの期待の値で読む。誤りがなければ「DeltaAIで差が出た（誤りなし）」と記録して通る）。数えるrunがそろわない（走り終わっていない、使えない、走らせ直しの上限）なら`INCOMPLETE`。発散したrunがあれば`DIVERGED`（ユーザーに諮る）。
- 画面とcommitする出力（`experiments/exp03_track3_baseline/results/todo13_dcheck.json`）には、判定、テストごとの状態と「確かめが要るか」、run_id、DeltaAIの数える条件（版、GPUの名前、pip freezeのSHA-256、`SLURM_CLUSTER_NAME`）、1 stepの時間（`train_time`から）だけを書く。lossの値とdは書かない（todo13 12節）。lossの値とdは`$PROJECT/e1/dcheck/dcheck_values.json`（DeltaAIだけ。E1の値を開くまでcommitしない）に書く。
- sub-command：`status`（ledgerの状態だけ）、`judge`。

## 8. CPUだけのテスト（Mac、`--tb=no -rN`）：`tests/test_e1_deltaai.py`
1. 名前：2節の全テスト名が7文字以内で`TEST_NAME`を通る。run名が最長でも64文字以内。βの符号と倍率の対応。
2. 包み【改訂1】：差し替え（3節の0〜2）が`main()`の後に戻る。作り物の環境（`SLURM_CLUSTER_NAME=delta-gh`、作り物のledgerの置き場所）で、`train-run-id`・`train-start`・`train-list`・`train-precheck`・`train-finish`が、2節のrun名・role・job名で通る（`train-start`はjob名`exp03-todo13-<テスト>`を受け付け、`exp03-todo12-s3-<テスト>`を拒む）。`load_all`がE1のledgerを読み、TODO12の形のledgerを読まない。ledgerの欄が、3節に挙げた違いのほかは、元の`train_start_record`（`EXPECTED_CLUSTER`だけを`delta-gh`にしたもの）と同じ。3-1の`s31_*`の関数がE1のテストで呼ばれない。拒む置き場所。拒むsub-command。
3. 学習のjob：Anvilのjobとのdiffが4節の表の行だけ（期待の値のまとまりを除く）。期待の値を書き換えた写しで、`DRY_RUN`が、違うarch・クラスタ名・`$PROJECT`・CPUの数・manifestで止まる。
4. 投入：`DRY_RUN`の出力、6節の拒むもの、`yes`でないときに何も出さないこと。
5. 判定：作り物のledgerと作り物の`four`で、`PASS`、`NEEDS_CHECK`、`INCOMPLETE`、`DIVERGED`、走らせ直しの数え方。画面と`todo13_dcheck.json`にlossの値とdが出ないこと。
6. 既存のテスト（全体）を走らせ、前からの既知の失敗（`tests/test_cmp_s31.py`の15件、`tests/test_t12s33_jobs.py`のJ4の14件）のほかに、新しい失敗がないことを報告する。

## 9. 文書
- README：「DeltaAIの注意（TODO13、spec 15-1）」の節（作業ツリー、ledgerの置き場所、投入の使い方、値を出さない決まり）。
- notebook：2026-12-01（または投入の日）の`setup`の節（目的、確かめの規則、費用）。
- todo13.md：このspecでは変えない。確かめの後に、DeltaAIの数える条件を改定の記録で書き足す（チャットのClaudeが下書きし、ユーザーが承認）。

## 10. 報告（チャットに出す）
- 作ったファイルとSHA-256、branchとcommit、テストの出力（8節）、Anvilのjobとのdiffの確かめの出力、2節の「最初に確かめること」の結果。lossの値は出さない。

## 11. 費用【計算・推測】
- 確かめのjob：0.34 GPU時間以下。DeltaAIの確かめ：2本×上限3時間＝6 GPU時間以下。見込みは約2.2〜3時間（AnvilのH100で、recの1× K＝3,250が約1.1時間、drefの4× K＝813が約1.1時間。GH200の速さは【未確認】）。走らせ直しを含めた上限は18 GPU時間（2本×3本×3時間）。todo13 15節の300 GPU時間に入る。

## 12. 作業の順序と受け入れ
1. 1-2の確かめ（済み、2026-12-01 12:09 EST）。
2. ユーザーがこのspecを承認する。
3. Claude Codeが`~/Documents/soap-cbs-e1`で`feat/15-1-e1-deltaai`を作り、0節のファイルを作り、8節のテストを通す。mainへのmergeは、チャットのコードのレビュー（CLAUDE.md 2節の手順4）の後。
4. ユーザーがDeltaAI（Terminal 5）で、`~/soap-cbs-q2`と同じremoteから`~/soap-cbs-e1`をcloneし（`git clone "$(git -C ~/soap-cbs-q2 remote get-url origin)" ~/soap-cbs-e1`）、`mkdir -p $PROJECT/wandb $PROJECT/runs/exp03/e1 $PROJECT/ledger/e1/runs $PROJECT/e1/dcheck`を実行し、5節の確かめのjobを出す。チャットのClaudeが出力を読む。
5. CLAUDE.md 4.4とユーザーの最後の確かめの後、6節の`dcheck`で2本を出す。
6. 2本が終わったら`judge`。`PASS`なら、15-2（E1の本体）に進む。

## 13. 改訂2（2026-12-01、E1のチャット）：投入のスクリプトの`LINES`と手順の2点
- 13-1. 不具合：`todo13_deltaai_submit.sh`（b1f0c94）は、出す`sbatch`の行を配列`LINES`に貯めていた。bash 5は`checkwinsize`が既定で有効で、端末から走らせたスクリプトでも、外部のコマンドの後に端末の行数を`LINES`に書く。配列への代入は0番目を上書きするので、`DRY_RUN`の出力に`DRY_RUN: sbatch 56`の行が混じった【確認：2026-12-01、DeltaAIで`bash -c 'LINES=(); /bin/true; declare -p LINES'`が`declare -a LINES=([0]="56")`】。本番では最初に`sbatch 56`が失敗し、何も出さずにexit 2で終わる。学習のjobと確かめのjob（端末がない）には影響しない。
- 13-2. 直し：配列の名前を`SUB_LINES`に変える（76・111・125・131・142行）。ほかの行は変えない。テスト：E1のシェルスクリプト3つ（投入、学習のjob、確かめのjob）が`LINES`・`COLUMNS`に代入せず、展開もしない。spec 15-2の道具も同じ名前を使わない。
- 13-3. 手順（README）：(a) 確かめのjobの前に`mkdir -p logs`（3708430では`logs/`がなく、PDの間に作った）。(b) DeltaAIでは`$PROJECT`が既定で設定されないので、投入するshellで`export PROJECT=/work/hdd/bjyc/ihasegawa`とする。
- 13-4. 確かめの2本（3709177・3709178）は、b1f0c94のまま`bash experiments/exp03_track3_baseline/todo13_deltaai_submit.sh dcheck 2>&1 | cat`で出した（標準エラーが端末でないと、bashは`LINES`を書かない【推論】）。`DRY_RUN`で`sbatch`の行が2本だけになることを確かめてから出した。2本はb1f0c94のコードで走り、この改訂の影響を受けない。
- 13-5. spec 15-1のコードレビュー（E1のチャット）で、この不具合を見落とした。
