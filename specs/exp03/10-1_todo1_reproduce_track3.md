# spec 10-1：TODO1 Track 3の公開記録の再現（コードの取り込み、データ取得、学習ジョブ、ledger、W&B、判定）

- 作成：2026-10-24（チャットのClaude）。同日、第三者レビュー（13節）を受けて改訂。読んだcommit：soap-cbs `8f1ff46`、Modded-NanoGPT `4ea6b93`
- ブランチ：`feat/10-1-todo1-reproduction`
- 事前登録：`experiments/exp03_track3_baseline/todo/todo1.md`（目的・仮説・走らせ方・合格基準はそちらが正。このspecと食い違ったらtodo1.mdに従い、チャットに報告する）
- ラベル：CLAUDE.md 4.3に従う。12節の項目は2026-10-24にユーザーが承認した（【決定】）

## 0. 目的と範囲
- 目的：Track 3の公開記録2つ（MuonW #12、KL-SOAP-H #19）を、公開コードを1文字も変えずにBridges-2のH100×1、PyTorch 2.14で各3回走らせ、todo1.mdの合格基準で判定するための道具一式を作る。
- 範囲に入るもの：コードの取り込み（3節）、データ取得のジョブ（4節）、学習のジョブ（5節）、ledger（6節）、投入（7節）、W&Bへの登録（8節）、判定のスクリプト（9節）、テスト（10節）。
- 範囲に入らないもの：Track 3のコードへの記録や途中経過の保存の追加（TODO2）、PyTorch 2.11の環境（不合格のときだけ別のspecで作る）、#36、`scripts/train.py`の変更。

## 1. 前提とする事実
### 1.1 一次資料で照合したこと【決定】（2026-10-24、Modded-NanoGPT commit `4ea6b93`。第三者レビューでも照合済み）
| 事実 | 出典 |
|---|---|
| #12のコードはlogの1〜373行。374行目が区切り線（`====`で始まる行）。1〜373行のSHA-256は`feeeadea9082448f26303bdc34a8c8c76dfece06a79720dd15be05a31baf649e` | `records/track_3_optimization/results/1bd8db7a-f3a3-4195-856d-cab7e0816443.txt` |
| #19のコードはlogの1〜487行（488行目が区切り線）。1〜487行のSHA-256は`a3128b821d31f2ec22151ecd6312523f88a2bb4df35f6c18457cd546126f4d08`。seed 1〜6の6つのlogで同一 | `results/20260508_klsoap_h_clean_tuple_sweep/b1095_sh090/klsoap-h-b1095_sh090-K3125-seed-{1..6}.full.txt` |
| logのコードは元のファイルより末尾に改行が1つ多い（コードがprintで自分自身をlogに書くため）。#12のコードとリポジトリの`train_gpt_simple.py`（#36の設定）の違いは次の値だけ：`train_steps` 3350／3250、補助AdamWのlr 0.3・1/320・0.01／0.7・0.004・0.015、補助AdamWのweight_decay 0／0.001、Muonのlr 0.035／0.025、Muonのweight_decay 0.025／0.05。リポジトリのファイルは使えない | 上のlogと`records/track_3_optimization/train_gpt_simple.py`のdiff（267、287〜290、292行） |
| #12のコードは1つのプロセスの中で`num_trials`回の学習を続けて行う（257行：`num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1`）。回ごとにパラメータを初期化し直し（270〜283行、seedの設定なし）、data loaderも作り直す | #12のコード |
| #12の公開logは1つのプロセスで20回走らせたもの（実行環境のヘッダが1つ、`step:0/`が20回）。20回のstep 125の値は回ごとに違う（4.66393、4.69112、4.68014、…）。step 3,325の値の平均3.279047（表示は3.27905）、標本標準偏差0.00098。PyTorch 2.11.0+cu128、H100×8、train_time 492〜497秒 | #12のlog |
| #19のコードは`num_trials = 1`で固定。seedは環境変数`KL_SOAP_SEED`（既定1、`torch.manual_seed`と`torch.cuda.manual_seed_all`に渡す、338〜341行）。6回（seed 1〜6）のstep 3,125の値の平均3.2780033（表示は3.27800）、標準偏差0.00078。版とGPUの記録なし | #19のコードとlog、`summary.md` |
| データは実行ディレクトリの`data/fineweb10B/fineweb_train_*.bin`と`fineweb_val_*.bin`を読む。ヘッダはint32×256（1,024バイト）で、magic 20240520、version 1、3番目がtoken数。本体はuint16 | 両コードの`_load_data_shard`（27〜37行） |
| 学習のlogは実行ディレクトリの`logs/<uuid>.txt`に書く（`os.makedirs("logs", exist_ok=True)`）。コードは`sys.argv[0]`を読んで自分自身をlogに書く | #12の10・230〜232行、#19の10・320行付近 |
| `assert 8 % world_size == 0`。1 GPUでは8個のmicrobatch（各64系列×1024 tokens）の勾配を足して1 stepにする。batch＝8×64×1024＝524,288 tokens | #12の226・249・356行 |
| val tokens＝20×524,288＝10,485,760。val lossは125 stepごと、最後の10%は25 stepごとに出る | #12の248・328行 |
| データ取得スクリプト`data/cached_fineweb10B.py`は、スクリプトと同じ場所の`fineweb10B/`に、Hugging Face `kjj0/fineweb10B-gpt2`からvalの1ファイルとtrainのNファイル（各1億tokens）を落とす。既にあるファイルは落とさない。読み込みでは1ファイルから190 batchが取れるので、3,350 stepには18ファイルが要る | `data/cached_fineweb10B.py`、第三者レビューの計算 |
| リポジトリ直下のLICENSEはMIT（Copyright (c) 2024 Keller Jordan） | `LICENSE` |
| モデルのパラメータ数は162,354,816（語彙50,304、幅768、12層、全Linearにバイアス、RMSNormにgain）。Claudeがコードの定義から計算し、第三者レビューで一致を確認 | #12の55〜150行 |
| Track 3の規則：記録どうしの比較は(差＋step差の換算)÷√(1/n1＋1/n2)≥0.004で有意。計算例：#13と#11で0.00167、#12と#6で0.00648。100 stepで0.0045 | `records/track_3_optimization/README.md`（Pairwise statistical significance） |

### 1.2 soap-cbsの規則・環境（2026-10-24、commit `8f1ff46`）
- 投入前の確認（CLAUDE.md 4.4）：変更がcommitされBridges-2でpull済みで、この作業ツリーから実行中のジョブがない。ledgerの必須項目に空がない。使用済み＋実行中と予定のジョブの上限＋予備≤残りのSU。SUはsacctから数え、`projects`の表示は遅れる（CLAUDE.md 4.2）。
- 大きなファイルはOceanに置く（CLAUDE.md 6節）：`$PROJECT/data/`、`$PROJECT/ledger/runs/<run_id>.json`、`$PROJECT/wandb/`、exp03の作業ディレクトリ`$PROJECT/runs/exp03/`。
- W&B：entity `hasegawa01-allegheny-college`、project `soap-cbs`。`job_type`はledgerのrole（CLAUDE.md 5節）。
- 既存のジョブの書き方（`experiments/exp01_pilot/p2_j3_muon.sbatch`、`experiments/exp00_setup/prepare_data_7B.sbatch`）：`GPU-shared`、`--no-requeue`、`--output=logs/%x-%j.out`、作業ツリーが汚れていたら止める、`DRY_RUN=1`でコマンドを表示するだけにする、コマンドの失敗を`|| code=$?`で受ける、Pythonは`$PROJECT/envs/soap/bin/python`。この割り当てにはCPUのpartitionがないので、CPUだけの作業もV100で行う。
- ledgerの必須項目（`scripts/train.py`の`REQUIRED_AT_START`、19項目）：run_id、protocol_revision、role、method、horizon_ot、global_sequences、tokens_per_update、seed_role、seed、model_parameters、planned_tokens、gpu_model、gpu_count、estimated_gpu_hours、hard_gpu_hour_cap、data_manifest_hash、optimizer_config_hash、lr_schedule_hash、experiment。
- protocol 13.2：失敗したrunを再試行するときは、新しいrun_idを与えて失敗runと紐付ける。

### 1.3 未確認のこと
- 【未確認】KL-SOAP-HがH100の1枚（80GB）のメモリに収まるか。根拠のある推測：SOAP-H（#27、同じ骨格）がH100の1枚で走った記録がある（引き継ぎ資料）。
- 【未確認】V100の計算ノードからHugging Faceに接続できるか。exp00のV100のジョブでは接続できた。
- 【未確認】Bridges-2の環境のhuggingface_hub 1.33.0で`hf_hub_download(..., local_dir=...)`と`HfApi().dataset_info(...)`がそのまま動くか。4節のジョブで確かめる。
- 【未確認】1回の時間。MuonWは8×493秒÷1≈1.1時間（GPUの枚数に比例すると仮定した推測）、KL-SOAP-Hは2.3〜2.5時間（#27のH100 NVL×1の値を当てはめた推測）。
- 【未確認】PyTorch 2.14で2つのコードがそのまま動くか。
- 【推測】seedを設定しない#12のコードを別々のプロセスで走らせると、PyTorchの乱数の既定値が固定のため初期化が同じになる。このため、MuonWは1つのプロセスで3回走らせる（todo1.mdの決定）。
- 【未確認】`$PROJECT/envs/soap/bin/torchrun`があるか。5節のジョブの実行前の確認で確かめる。

## 2. 変えてはいけないもの【決定】
- `third_party/modded_nanogpt/`に置く2つの学習コードは、logの該当行と1バイトも違ってはいけない。SHA-256が1.1の値と一致しなければ、どのスクリプトも実行を止める。
- データ取得スクリプトも`4ea6b93`の`data/cached_fineweb10B.py`と1バイトも違ってはいけない。
- 既存の結果、ledger、W&Bのrun、`$PROJECT/data/`の既存のデータは変えない・消さない（CLAUDE.md 3節）。
- Track 3のコードに渡してよいのは、#12の`num_trials`の引数（`3`）と#19の`KL_SOAP_SEED`だけ（どちらもコードが用意している渡し方）。

## 3. コードの取り込み：`scripts/extract_track3_code.py`（Mac、標準ライブラリだけ）
- 入力：`--repo <Modded-NanoGPTのローカルclone>`。`git -C <repo> rev-parse HEAD`が`4ea6b937337a4889b8cfe3f38a93d120048d8f71`であることを確かめ、違えば止める。cloneはスクリプトの外で行う（11節の手順1）。
- 取り出し方：logを先頭から読み、最初の`====`で始まる行の直前までを、そのままのバイト列で書き出す。行の数が1.1の値（373、487）と違う、またはSHA-256が違えば止める。#19はseed 1のlogから取り出し、seed 2〜6のlogの同じ部分とSHA-256が一致することも確かめる。SHA-256はPythonの`hashlib`で計算する（Macに`sha256sum`がない場合があるため）。
- 出力（`third_party/modded_nanogpt/`、gitに入れる）：
  - `track3_12_muonw.py`：#12のコード
  - `track3_19_klsoap_h.py`：#19のコード
  - `cached_fineweb10B.py`：`git show 4ea6b93:data/cached_fineweb10B.py`のバイト列
  - `LICENSE`：`4ea6b93`の`LICENSE`のバイト列
  - `SOURCE.md`：各ファイルについて、元のcommit、元のパス、行の範囲、元のlogファイル全体のSHA-256、取り出したファイルのSHA-256、取り出した日時、「1文字も変えていない。末尾の改行はlogに由来する」という注記
  - `SHA256SUMS`：GNU `sha256sum -c`の形式。5節のジョブはこのファイルで照合する
- 既に`third_party/modded_nanogpt/`にファイルがあれば上書きせずに止める（`--force`は作らない）。

## 4. データ取得のジョブ：`experiments/exp03_track3_baseline/todo1_fetch_data.sbatch`（Bridges-2）
- `#SBATCH --partition=GPU-shared --gpus=v100-32:1 --time=00:45:00 --no-requeue --output=logs/%x-%j.out`。上限の費用は0.75 SU（V100は1時間1 SU）。
- 手順：
  1. 作業ツリーが汚れていたら止める。`SHA256SUMS`で`cached_fineweb10B.py`を照合する。
  2. `HF_HOME=$PROJECT/.cache/huggingface`（exp00と同じ）。
  3. 保存先は`$PROJECT/data/track3/`。`cached_fineweb10B.py`がまだなければコピーし、既にあればコピーせずにSHA-256だけを照合する（スクリプトが自分と同じ場所に保存するため、コピーして実行する）。
  4. `$PY $PROJECT/data/track3/cached_fineweb10B.py 20`を実行する。既にあるファイルは落とされないので、途中で切れたら同じジョブを投入し直せばよい。
  5. `$PY -c`で`huggingface_hub.HfApi().dataset_info("kjj0/fineweb10B-gpt2").sha`を取得する（データの版）。
  6. `scripts/track3_data_manifest.py $PROJECT/data/track3/fineweb10B --hf-revision <5の値>`を実行して、`$PROJECT/data/track3/manifest.json`を書く。
- `scripts/track3_data_manifest.py`（標準ライブラリだけ）：
  - `fineweb10B/`直下の`.bin`だけを対象にする（`hf_hub_download`が作る`.cache/`などは除く）。ファイルごとに名前、バイト数、SHA-256、ヘッダ（magic、version、token数）を記録し、Hugging Faceの版も記録する。
  - manifestには日時を入れない（同じデータからは同じmanifestになるように）。JSONはキーを並べ替え、`indent=1`、末尾に改行1つで書く。作成日時は別のファイル`manifest_meta.json`に書く。
  - manifestのSHA-256（ファイルのバイト列のSHA-256）をledgerの`data_manifest_hash`に使う。
  - 既にmanifestがあり内容が違えば、上書きせずに止める。
- 受け入れ条件（スクリプトが確かめ、満たさなければexit 1）：
  - `fineweb_val_000000.bin`と`fineweb_train_000001.bin`〜`fineweb_train_000020.bin`の21ファイルがちょうどある（3,350 stepに要る18ファイルを含む）。
  - すべてのヘッダがmagic 20240520、version 1で、バイト数＝1,024＋token数×2である（コードの`_load_data_shard`と同じ）。
  - valのtoken数が10,485,760以上。

## 5. 学習のジョブ：`experiments/exp03_track3_baseline/todo1_train.sbatch <record> [<seed>]`（Bridges-2）
- 引数【決定】：
  - `muonw12`：1つのジョブで`num_trials`＝3を渡し、3回（t1〜t3）を続けて走らせる。seedの引数は取らない。
  - `klsoaph19 <seed>`：seedは7・8・9のどれか（それ以外は止める）。`KL_SOAP_SEED=<seed>`。
- `#SBATCH --partition=GPU-shared --gpus=h100-80:1 --no-requeue --signal=B:USR1@300 --output=logs/%x-%j.out`。
- 時間の上限：7節の投入スクリプトが`sbatch --time=<h>:00:00 --export=ALL,CAP_H=<h>,RETRY_OF=<run_idまたは空>`で渡す。値はmuonw12が5時間、klsoaph19が4時間。ジョブは`squeue -h -j $SLURM_JOB_ID -o %l`の値が`CAP_H`と一致することを確かめ、違えば止める。
- run_id（1回ごと）：muonw12は`exp03-baseline-todo1_muonw12_t<k>_j<jobid>`（k＝1〜3）、klsoaph19は`exp03-baseline-todo1_klsoaph19_s<seed>_j<jobid>`。W&Bのgroupは`exp03-baseline-todo1`。
- 手順：
  1. 実行前の確認（失敗したら学習を始めずにexit 1）：作業ツリーがきれい。`sha256sum -c third_party/modded_nanogpt/SHA256SUMS`が通る。`$PROJECT/data/track3/manifest.json`がある。`$PROJECT/envs/soap/bin/torchrun`がある。これから作るledgerのファイルがまだない。`CAP_H`の一致。
  2. 記録：job ID、ホスト名、commit、`nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv`、Python・torch・CUDA・cuDNN（`torch.backends.cudnn.version()`）・NCCL（`torch.cuda.nccl.version()`）・tritonの版をSlurmのlogに出す。`pip freeze`の出力を作業ディレクトリの`pip_freeze.txt`に保存し、そのSHA-256を記録する。
  3. ledgerを作る：`scripts/track3_ledger.py start`で、muonw12は3つ（t1〜t3）、klsoaph19は1つのledgerを`status=running`で作る（6節）。
  4. 作業ディレクトリ`$PROJECT/runs/exp03/<ジョブ名>_j<jobid>/`を作り、`data/fineweb10B`を`$PROJECT/data/track3/fineweb10B`へのシンボリックリンクにする。
  5. 作業ディレクトリで、torchrunをバックグラウンドで起動して`wait`する：`$PROJECT/envs/soap/bin/torchrun --standalone --nproc_per_node=1 <リポジトリの絶対パス>/third_party/modded_nanogpt/<コード> [3] &`。終了コードは`wait $PID || code=$?`で受ける。コードは作業ディレクトリへコピーせず、リポジトリのファイルをそのまま実行する。
  6. 時間切れの扱い：`trap`で`USR1`（時間切れの300秒前にSlurmが送る）を受けたら、torchrunの子プロセスにSIGTERMを送って`wait`し、手順7を`stopped_cap`として行う。
  7. 終了後：`logs/`にできたTrack 3のlogのパスを特定する（ちょうど1つでなければ、全ledgerを`failed`にする）。`scripts/track3_ledger.py finish`で、logを回ごとに分け、各回の状態を決めて書く（6節）。
  8. W&Bへの登録：`scripts/upload_track3_wandb.py`（8節）を回ごとに実行する。登録の失敗は学習の失敗にしない（Slurmのlogに警告を出し、ledgerに`wandb_status=failed`を書く）。ジョブの終了コードは学習の結果で決める。
- `DRY_RUN=1`では、確認と記録だけを行い、ledgerもディレクトリも作らず、torchrunのコマンドを表示して終わる。
- `TORCHINDUCTOR_CACHE_DIR`などcompileの設定は変えない（コードの既定に任せる）。

## 6. ledger：`scripts/track3_ledger.py`（標準ライブラリだけ）
- `start`：`$PROJECT/ledger/runs/<run_id>.json`を新しく作る（既にあれば止める）。strict JSON（NaNとinfはnull）で書き、19の必須項目に空がないことを確かめる。空があれば作らずに止める（CLAUDE.md 4.4の2）。
- `finish`：Track 3のlogを`scripts/track3_log.py`で回ごとに分け、各回について次の状態を書く。必須項目は変えない。
  - `complete`：最後のstep（muonw12は3,350、klsoaph19は3,125）のval lossの行があり、すべてのval lossが有限。
  - `diverged`：val lossに非有限の値がある。
  - `stopped_cap`：時間切れで止めた（5節の手順6）。最後まで終わった回は`complete`のまま。
  - `failed`：それ以外（logの行がない、torchrunが0以外で終わった、など）。
  - あわせて、終了時刻、経過時間、Track 3のlogのパスとSHA-256、torchrunの終了コード、logのコード部分が「取り出したファイル＋改行1つ」と一致するか（`code_in_log_matches`）を書く。
- 必須項目の埋め方【決定】：

| 項目 | 値 | 根拠 |
|---|---|---|
| run_id | 5節の名前 | CLAUDE.md 5節（例外は5節の追記） |
| protocol_revision | 実行したcommit | `scripts/train.py`と同じ |
| role | `baseline_repro` | 既存のrole（pilot、confirm）のどれにも当たらないため新設 |
| method | `muonw_track3_12`／`klsoap_h_track3_19` | 記録の番号まで入れて、他の実装と区別する |
| horizon_ot | `track3_fixed` | Track 3はstep数が記録ごとに固定で、protocolのovertrainingの倍率に当たらない |
| global_sequences／tokens_per_update | 512／524,288 | 1.1 |
| seed_role／seed | `repro`／muonw12は`torch_default`、klsoaph19は7・8・9 | #12のコードにseedの設定がないため |
| model_parameters | 162,354,816 | 1.1 |
| planned_tokens | muonw12は3,350×524,288＝1,756,364,800、klsoaph19は3,125×524,288＝1,638,400,000（1回あたり） | 1.1 |
| gpu_model／gpu_count | nvidia-smiの値／1 | 5節の手順2 |
| estimated_gpu_hours | muonw12は3.3（ジョブ全体）、klsoaph19は2.5 | 1.3の推測 |
| hard_gpu_hour_cap | `CAP_H`（5／4） | 5節 |
| data_manifest_hash | manifestのSHA-256 | 4節 |
| optimizer_config_hash／lr_schedule_hash | 学習コードのSHA-256（両方とも同じ値） | 最適化手法とLR scheduleはコードに直接書かれ、別の設定ファイルがないため |
| experiment | `exp03` | CLAUDE.md 5節 |

- 追加の項目：record、trial（muonw12の1〜3）、num_trials、job_id、retry_of（再投入でなければnull）、status、コードのファイル名、Track 3のlogのパスとSHA-256、比較するstep、ソフトウェアの版（Python、torch、CUDA、cuDNN、NCCL、triton）、`pip_freeze_sha256`、`code_in_log_matches`、W&Bのrun名、`wandb_status`（`ok`／`failed`／`not_attempted`）、`wandb_url`。

## 7. 投入：`experiments/exp03_track3_baseline/todo1_submit.sh <stage> [args]`（ログインノード）
- 実行前に表示して、ユーザーに確かめてもらうもの（CLAUDE.md 4.4）：`git status`、`squeue -u $USER`、今回のTODO1のジョブのsacctでの使用済みSU（`sacct -X -S 2026-10-24 --format=JobID,JobName,Elapsed,AllocTRES`でジョブ名が`exp03-todo1-`で始まるもの）、これから投入するジョブの上限のSU、下の費用の表。予備と残りのSUの比較はユーザーが行う（自動では比べない）。
- `<stage>`：
  - `data`：4節のジョブを投入する。
  - `muonw`：`todo1_train.sbatch muonw12`を投入する（`--time=05:00:00`、`CAP_H=5`）。
  - `klsoap`：`todo1_check.py --gate`（9節）を実行し、続行の条件を満たしたときだけ、`klsoaph19 7`、`8`、`9`の3つを投入する（`--time=04:00:00`、`CAP_H=4`）。
  - `retry <record> [<seed>]`：同じrecord（とseed）の最新のrunが`complete`でなく、実行中・待機中のジョブもないときだけ投入する。muonw12は3回のうち1つでも`complete`でなければジョブ全体を投入し直す。`RETRY_OF`に元のrun_idを渡す。val lossを見て再投入しないことを、表示の中で注意する。
- 続行の条件（`klsoap`の段階）【決定】：MuonWの3回がすべて`complete`で、`code_in_log_matches`が真で、MuonWがtodo1.mdの合格基準を満たすこと。満たさなければ投入せずに止め、todo1.mdの不合格の調査順序に進む。
- 投入の前後でBridges-2のリポジトリをpullしない。すべてのジョブが終わるまでpullしないことを、表示の中で注意する（ジョブは開始時にリポジトリのファイルを読むため）。
- `DRY_RUN=1`では、確認の表示と、投入するsbatchのコマンドの表示だけを行う。
- 費用の上限：

| ジョブ | ジョブ数 | 上限（時間） | 上限（SU） |
|---|---|---|---|
| データ取得（V100） | 1 | 0.75 | 0.75 |
| muonw12（H100、3回） | 1 | 5 | 10 |
| klsoaph19（H100） | 3 | 4 | 24 |
| 合計 | | | 34.75（todo1.mdの上限43 SU以内） |
| 予備 | | | ユーザーが決める（CLAUDE.md 4.4の3） |

## 8. W&Bへの登録：`scripts/track3_log.py`と`scripts/upload_track3_wandb.py`
- `scripts/track3_log.py`（標準ライブラリだけ）：Track 3のlogを読み、コードの部分と、回ごとの`step`・`val_loss`・`train_time`・`step_avg`の列を返す。1つのlogに複数の回が入っている場合（#12の公開log、今回のmuonw12）は、`step:0/`の行で回を区切る。val lossの行の形式は`step:<s>/<T> val_loss:<v> train_time:<t>s step_avg:<a>ms`で、`<v>`は`nan`・`inf`・`-inf`も読めるようにする（非有限の値を見落とさないため）。
- `scripts/upload_track3_wandb.py <ledgerのパス>`：1回を1つのW&B runとして登録する。
  - entity・project：1.2のとおり。group：`exp03-baseline-todo1`。name：`run_id`。job_type：`baseline_repro`。
  - W&Bのrun idは`run_id`そのもの（64文字以内であることを確かめる）にし、`resume="allow"`で開く。ledgerの`wandb_status`が`ok`なら登録せずに止める（既存のrunを変えないため）。`failed`か`not_attempted`なら、同じidで登録の続きを行う。
  - config：ledgerの内容。history：x軸をstepとし、val_lossとtrain_timeを記録する。summary：比較するstepのval loss、最後のstepのval loss、train_time、状態。
  - Track 3のlogファイルと`pip_freeze.txt`をartifactとして添付する。
  - 終わったらledgerに`wandb_status`と`wandb_url`を書く。
  - `WANDB_DIR=$PROJECT/wandb`。学習ジョブの最後に実行する。失敗したときは、ログインノードかMacから同じスクリプトで登録し直す。

## 9. 判定のスクリプト：`experiments/exp03_track3_baseline/todo1_check.py`
- 2つの使い方：
  - `--gate`（ログインノード、標準ライブラリだけ）：7節の続行の条件を判定する。`$PROJECT/ledger/runs/`のledgerと、そこに書かれたTrack 3のlogを読む。満たせばexit 0、満たさなければ理由を表示してexit 1。
  - 通常（Mac）：`--runs <dir>`（Oceanからコピーした今回のTrack 3のlogとledger）、`--repo <Modded-NanoGPTのclone>`（元のlogを読むため。`HEAD`が`4ea6b93`であることを確かめる）。図にはmatplotlibを使う（図を描く部分だけで読み込む）。
- 元の値：スクリプトに定数として持つ（muonw12：平均3.279047、n＝20、比較step 3,325。klsoaph19：平均983401/300000＝3.2780033…、n＝6、比較step 3,125）。通常の使い方では、元のlogから計算し直して定数と一致することを確かめる（一致しなければ止める）。判定には丸めない値を使う。
- 使うrunの決め方：
  - muonw12：3回すべてが`complete`の1つのジョブの3回を使う。そのようなジョブが2つ以上あれば止める。途中で終わったジョブの回は表に載せるが、判定には使わない。
  - klsoaph19：seed 7・8・9のそれぞれについて`complete`のrunがちょうど1つであること。2つ以上あれば止める。
  - 使うrunのcommitがすべて同じであること、`code_in_log_matches`がすべて真であることを確かめ、そうでなければ止める。
- 計算（todo1.mdの合格基準のとおり。ここで別の判定を足さない）：各runの比較するstepの値、3回の平均、標本標準偏差（n−1）、差（今回−元）、統計量|差|÷√(1/3＋1/n)。0.004未満なら「有意な差なし（合格）」、以上なら「有意な差あり（不合格）」。参考の判定（記録だけ）：係数2の案（|差|≤2×0.0013×√(1/3＋1/n)）と、Track 3の有意性の規則（(3.28−今回の平均)×√3≥0.004）。runが3つそろっていなければ、判定をせずに、そろっているrunの値だけを出す。klsoaph19が続行の条件で止まった場合は「判定なし（停止）」と出す。
- 出力（`experiments/exp03_track3_baseline/results/`と`figures/`）：
  - `results/todo1_runs.csv`：runごとの値（todo1.mdの「各run」の表の列）
  - `results/todo1_verdict.json`：上の計算のすべての値と判定、入力ファイルのSHA-256、スクリプトのcommit
  - `figures/todo1_curves.png`と、図の元データ`figures/todo1_curves.csv`：記録ごとに1枚。x軸はstep、y軸はval loss。今回の3回の曲線と、元のrunの平均・最小〜最大の帯を重ねる。最後の10%を拡大した図も添える。文字が重なっていないことを、チャットのClaudeが画像で確かめる
  - 標準出力：todo1.mdの「元の記録との比較」の表にそのまま貼れるMarkdownの表

## 10. テスト：`tests/test_todo1_track3.py`（CPU、ネットワークなし）
1. 取り出し：合成したlog（コード＋`====`の行＋回の行）から、区切り線の直前までが1バイトも違わずに取り出されること。行の数またはSHA-256が違えば止まること。上書きしないこと。
2. 実際のlogでの照合：環境変数`TRACK3_REPO`がcloneを指すときだけ実行する（ないときはskipと表示する）。取り出したコードのSHA-256が1.1の値と一致すること。`track3_log.py`で元のlogを読むと、#12は20回に分かれてstep 3,325の平均が3.279047、#19のstep 3,125の平均が3.2780033になること。
3. 判定式：READMEの計算例を一般の式（差＋step差の換算）÷√(1/n1＋1/n2)に入れると、#13と#11で0.00167、#12と#6で0.00648（小数5桁）になること。今回の許容幅がMuonWで0.0024766、KL-SOAP-Hで0.0028284になること。
4. 続行の条件：合成したledgerとlogで、MuonWの3回の平均が合格の範囲内なら続行、範囲外・1回でも`complete`でない・`code_in_log_matches`が偽なら停止となること。
5. runの決め方：同じseedに`complete`が2つある、muonw12に3回`complete`のジョブが2つある、commitが混ざっている、のどれでも判定が止まること。途中で終わったジョブの回が判定に使われないこと。
6. logの読み取り：`val_loss:nan`の行が非有限として読まれ、状態が`diverged`になること。1つのlogの複数の回が正しく分かれること。
7. ledger：19項目のどれかが空だと`start`が止まること。NaNがnullとして書かれること。既にファイルがあれば止まること。`retry_of`が書かれること。
8. manifest：合成したヘッダのファイルで、magic・version・バイト数の誤りを検出すること。`.cache/`を無視すること。同じ入力から同じバイト列のmanifestができること。
9. W&B：`wandb`をモックして、`wandb_status=ok`なら登録しないこと、`failed`なら同じidで`resume="allow"`で開くこと。
10. ジョブスクリプト：`bash -n`で文法が通ること。テスト用の一時ディレクトリにgitのリポジトリ（必要なファイルをコピー）と`PROJECT`を作り、`nvidia-smi`・`squeue`・`sbatch`・`torchrun`を偽のスクリプトに置き換えて、次を確かめる。
    - `DRY_RUN=1`で、`muonw12`のtorchrunの引数の最後が`3`であること、`klsoaph19 8`で`KL_SOAP_SEED=8`であること、`klsoaph19 2`が止まること。
    - `todo1_submit.sh`の`DRY_RUN=1`で、各段階のsbatchのコマンド（`--time`、`CAP_H`、`RETRY_OF`）が期待どおりであること、`klsoap`の段階で続行の条件を満たさなければ投入されないこと。
    - 偽のtorchrunを長く眠らせてUSR1を送ると、ledgerが`stopped_cap`になること。

## 11. 作業の順序と受け入れ条件
1. Claude Code（Mac）：`git clone https://github.com/KellerJordan/modded-nanogpt.git`を作業ツリーの外に置き、`4ea6b93`をcheckoutする。
2. Claude Code：3節を実行して`third_party/modded_nanogpt/`を作り、4〜9節のファイルとテストを書く。（CLAUDE.md 5節のrun名の例外は、チャットのClaudeが2026-10-24に追記済み。）
3. Claude Code：テストを実行し、出力をチャットに報告する（CLAUDE.md 3節）。`TRACK3_REPO`を指定した実行と指定しない実行の両方。
4. チャットのClaude：実装のレビュー（CLAUDE.md 2節の手順4）。specとtodo1.mdに合っているかを確かめる。
5. ユーザー：commitしてpushする。notebookのsetup節も同じcommitに入れる（CLAUDE.md 4.1）。
6. ユーザー（Bridges-2）：実行中のジョブがないことを確かめてpullする。`todo1_submit.sh data`。終わったら、manifestの受け入れ条件の結果をチャットで確かめる。
7. ユーザー：`DRY_RUN=1`で学習ジョブのコマンドを確かめてから、`todo1_submit.sh muonw`。
8. ユーザー：MuonWのジョブが終わったら`todo1_submit.sh klsoap`（続行の条件を自動で判定する）。
9. ユーザー：すべて終わったら、logとledgerをMacにコピーして`todo1_check.py`を実行し、結果をtodo1.mdの結果の節に書く（チャットのClaudeが下書きする）。ここまでBridges-2ではpullしない。

受け入れ条件（手順4のレビューで確かめる）：
- 2節の「変えてはいけないもの」が守られている（SHA-256の照合がすべての入口にある）。
- 10節のテストがすべて通る（`TRACK3_REPO`ありの実行で2がskipされていない）。
- 判定の計算がtodo1.mdの合格基準と一致し、それ以外の判定を足していない。

## 12. ユーザーが決めたこと（2026-10-24）
| 項目 | 決めた内容 | 他の候補 | 根拠 |
|---|---|---|---|
| MuonWの走らせ方 | 1つのジョブで`num_trials`＝3 | 別々のプロセスで1回ずつ | #12と同じ走らせ方。別プロセスでは初期化が同じになり、比較式の前提（独立なrun）から外れる【推測】 |
| KL-SOAP-Hのseed | 7・8・9 | 1・2・3 | 元の6回（seed 1〜6）と独立になり、比較式の前提に合う |
| 続行の条件 | MuonWが合格基準を満たしたらKL-SOAP-Hを投入 | 1回目の差が0.0074未満なら続行（旧案） | MuonWで環境の誤りを先に見つける。旧案は丸めと論理に誤りがあった（13節） |
| データの保存先 | `$PROJECT/data/track3/` | `…/fineweb10B_gpt2_track3/` | CLAUDE.md 6節。既存のデータと区別できる |
| runの作業ディレクトリ | `$PROJECT/runs/exp03/<ジョブ名>_j<jobid>/` | `$PROJECT/checkpoints/<run_id>/` | checkpointは作らない。CLAUDE.md 6節に追記済み |
| ジョブの時間の上限 | muonw12：5時間（3回）、klsoaph19：4時間、データ：45分 | 長めの上限 | 推測した時間の約1.5〜1.6倍。途中から再開する仕組みがない |
| run名 | `exp03-baseline-todo1_muonw12_t<k>_j<jobid>`、`exp03-baseline-todo1_klsoaph19_s<seed>_j<jobid>` | CLAUDE.md 5節の形 | Track 3ではotが当てはまらず、MuonWにはseedがない |
| ledgerの、Track 3に当てはまらない項目 | 6節の表 | 空にする | CLAUDE.md 4.4が空を禁じている |
| W&Bへの登録の時期 | 学習ジョブの最後（失敗したら登録し直す） | 全run終了後にまとめて | exp01で計算ノードから書けている |
| W&Bのgroup | `exp03-baseline-todo1` | `exp03-baseline-repro` | todo1.mdと対応して見返しやすい |

## 13. 第三者レビュー（2026-10-24、会話の経緯を知らない新しいエージェント。spec・todo1.md・CLAUDE.md・既存のジョブ・Modded-NanoGPTのclone）
- 1.1の事実は、レビュー役が一次資料で照合し直して、すべて一致した。
- 重大1件：#12は1つのプロセスで20回走らせたもので、今の案（別プロセスで1回ずつ）では初期化が同じになり、比較式の前提から外れる。KL-SOAP-Hのseed 1〜3は元のrunと重なる。→ チャットのClaudeが一次資料（#12の257行、logのヘッダの数とstep 125の値）で確かめ、ユーザーの判断で、MuonWは1つのジョブで3回、KL-SOAP-Hはseed 7・8・9に変えた。
- 中8件：M1 続行の条件の丸め（0.00743）と論理 → 続行の条件を変えたので不要。M2 時間切れのledger → 5節の手順5・6（`--signal`とtrap）。M3 再投入と重複 → `retry_of`、7節の`retry`、9節の使うrunの決め方。M4 時間の上限の受け渡しとテストの環境 → 5節の`CAP_H`、10節の10。M5 続行の判定が手作業 → 9節の`--gate`を標準ライブラリだけでログインノードで実行。M6 W&Bの登録の途中の失敗 → 8節の`resume="allow"`と`wandb_status`。M7 待機中のジョブとpull → 7節・11節の注意と、9節のcommitの照合。M8 実行されたコードの照合 → 6節の`code_in_log_matches`。
- 軽微10件：ソフトウェアの版と`pip freeze`（5節）、Hugging Faceの版とmanifestの決定性（4節）、データの受け入れ条件（4節、21ファイルで足りる）、CLAUDE.md 5節の例外（チャットのClaudeが追記済み）、SUはsacctから数え予備を表に入れる（7節）、1.1の「5か所」を値で書く（1.1）、丸めない元の平均（9節）、logの`nan`・`inf`（8節）、既にあるファイルはコピーせず照合（4節）、Macのsha256（3節でhashlibを使う）とtorchrunの存在（5節の手順1）。
