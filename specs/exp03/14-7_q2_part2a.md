# spec 14-7（2部a）：Q2の確かめのjob ― jobのスクリプト、投入のスクリプト、確かめの報告

- 版：2部aの改訂1（2026-11-19、比較実験のチャットのClaude。改訂0からの直しは8節）。
- 決めの記録と独立レビュー：`claude/spec14-7_part2_decisions_draft_2026-11-18.md`の5-2節（2節より優先する）。
- 上位の文書：todo12.mdの改定12（Q2の事前登録）、spec 14-7の1部（`specs/exp03/14-7_q2_part1.md`、改訂1）。このspecとそれらが食い違えば、改定12、1部の順に優先する。食い違いを見つけたら、実装を止めて報告する。
- 2部b（後で書く）：本番の投入（30 GPU時間の規則）、`select --final`、`transfer-list`、`localize`、driverの3-9の分かれ道、`aggregate`・`upload`の場所、記録の戻し。
- DeltaAIの準備（clone・環境・データ・確かめの組）は済んでいる（`claude/todo12_s33_status_2026-11-16.md`の末尾、`claude/deltaai_setup_steps_2026-11-19.md`）。

## 0. 範囲と、変えないもの
- 新しいファイル：
  1. `experiments/exp03_track3_baseline/todo12_q2_job.sbatch`（jobのスクリプト。DeltaAIとAnvilで同じファイル）
  2. `experiments/exp03_track3_baseline/todo12_q2_submit.sh`（投入のスクリプト。2aは`check`と`check2`だけ）
  3. `tests/test_q2_job.py`（2つのスクリプトと`check-report`のテスト）
  4. このspec：`specs/exp03/14-7_q2_part2a.md`
- 足すもの：`scripts/track3_cmp_q2.py`に命令`check-report`（4節）を足す。既存の命令（`select`・`check-groups`・`status`）の動きは変えない。
- READMEは、2つのスクリプトと`check-report`の行を足すことだけを行う。
- 変えないもの：
  - driver `scripts/track3_cmp_q2_probe.py`（2aでは1文字も変えない）
  - spec 14-6の0節の凍結するファイルと13節の3つのJSON（`1ad7d1f`）、27のファイル（`c3e6025`）、4つのファイル（`53afcca`）
  - 共有のコード（`scripts/track3_cbs_probe.py`、`scripts/track3_cbs_estimators.py`、`scripts/track3_muonh_composite.py`）
  - 既存のテスト、CLAUDE.md、1部のspec

## 1. クラスタの表（投入のスクリプトが持ち、jobのスクリプトが照らす）
| 項目 | `deltaai` | `anvil` |
|---|---|---|
| account | `bjyc-dtai-gh` | `cis261753-ai` |
| partition | `ghx4` | `ai` |
| GPU | `--gpus-per-node=1` | `--gpus-per-node=1` |
| CPU | `--cpus-per-task=16` | `--cpus-per-task=12`（spec 14-6と同じ） |
| メモリ | `--mem=100g`（GH200 1基の110 GB以下なので1時間1 SU） | 指定しない（既定でGPU 1枚あたり240,000 MB。spec 14-6と同じ） |
| `PROJECT` | `/work/hdd/bjyc/ihasegawa` | `/anvil/projects/x-cis261753` |
| Python | `/projects/bjyc/ihasegawa/envs/soap/bin/python` | `/anvil/projects/x-cis261753/envs/soap/bin/python` |
| データ | `$PROJECT/data/track3/fineweb10B` | 同じ |
| clone | `$HOME/soap-cbs-q2` | `$HOME/soap-cbs-q2`（Anvilで測ると決まったときに作る） |
| 見分け | `uname -m`が`aarch64` | `uname -m`が`x86_64`で、`SLURM_CLUSTER_NAME`が`anvil` |
| module | jobの中で`module purge`（出力は捨てる） | 何もしない（spec 14-6と同じ） |
- DeltaAIの`SLURM_CLUSTER_NAME`の値は未確認なので、照らしに使わず記録だけする。driverには`--cluster deltaai`または`--cluster anvil`を渡す（1部3-4の10）。

## 2. 投入のスクリプト：`todo12_q2_submit.sh <cluster> <mode> [<job id>]`
- `<cluster>`：`deltaai`か`anvil`。`<mode>`：
  - `check`：job名`q2-check`、`--time=03:00:00`。組は`q2chk_muonw`、`q2chk_muon1`、`q2chk_muonh`、`q2chk_muon2`の順。
  - `check2`：job名`q2-check2`、`--time=01:00:00`、`--dependency=afterany:<job id>`（`<job id>`は必須で、数字だけ）。組は`q2chk_muonh`だけ（測り直しなので、driverが`_r1`に書く）。
  - ほかのmode（本番）は2部bで足す。今は拒む。
- 投入の前に確かめる（どれかが違えば、出さずにexit 2。理由は1行で、数字とパスを入れない）：
  1. 作業ツリーが`$HOME/soap-cbs-q2`の根で、`git status --porcelain`が空。HEADは40桁。
  2. `<cluster>`が1節の「見分け」と合う（ログインノードで`uname -m`）。
  3. `$PROJECT/q2/select/`に、そのmodeの組の中身のファイルがすべてある。
  4. 1節のPythonが実行できる。
  5. jobの3節の1と同じ変数が、投入するshellの環境にない（queueで待った後に止まらないため）。
- `sbatch`の引数：1節の表の値、`--job-name`、`--time`、`--comment="<HEAD> q2 <mode>"`、`--export=ALL,Q2_MODE=<mode>,Q2_CLUSTER=<cluster>,SUBMIT_COMMIT=<HEAD>`、`--output=logs/%x-%j.out`（`logs/`がなければ作る）。
- `DRY_RUN=1`なら、確かめと、出す`sbatch`の1行を表示するだけで出さない。そうでなければ、その1行を表示して`yes`を1行読み（`echo yes |`でも通る）、`yes`のときだけ出す。出したら、`sbatch`の出力（job id）を表示する。

## 3. jobのスクリプト：`todo12_q2_job.sbatch`
- 形はspec 14-6の`todo12_s33_anvil_job.sbatch`にそろえる（`#SBATCH --no-requeue`、`set -uo pipefail`、`set -x`を使わない、`say`・`stop`の関数、exit 2で止める）。`--signal`は使わない（2aの組は短い。本番の扱いは2部b）。
- 順：
  1. 拒む変数：`TORCHDYNAMO_*`、`TORCH_COMPILE_*`、`TORCHINDUCTOR_*`、`TRITON_*`、`NVIDIA_TF32_OVERRIDE`、`CUBLAS_WORKSPACE_CONFIG`、`PYTHONPATH`、`PYTHONHOME`、`DRY_RUN`がjobの環境にあれば止める。
  2. 入力：`Q2_MODE`（`check`か`check2`）、`Q2_CLUSTER`（`deltaai`か`anvil`）、`SUBMIT_COMMIT`（40桁）、job名がmodeのもの。`SLURM_SUBMIT_DIR`に入り、そこがgitの根で`$HOME/soap-cbs-q2`、未commitの変更なし、HEADが`SUBMIT_COMMIT`。
  3. クラスタ：1節の「見分け」で照らす。
  4. 環境を決める：（deltaaiなら）`module purge`。`CONDA_*`・`PIP_*`・`VIRTUAL_ENV`を外す。`PATH`の先頭に1節のPythonの`bin`。`PROJECT`（1節）、`PYTHONNOUSERSITE=1`、`WANDB_MODE=disabled`、`TMPDIR=/tmp/q2_$SLURM_JOB_ID`（作る）、`TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor`、`TRITON_CACHE_DIR=$TMPDIR/triton`。
  5. 環境の確かめ（外側の出力に、yes/noと版だけを出す。どれかが違えば止める）：
     - `pip freeze`のSHA-256が`d14a0a46c1925978853a76c5d94a21e2b48553232c816b0fc0e52ca80f7899b0`。
     - `torch.__version__`、`torch.version.cuda`、`torch.backends.cudnn.version()`、`torch.cuda.nccl.version()`、`triton.__version__`が、`2.14.0+cu130`、`13.0`、`92400`、`(2, 30, 7)`、`3.8.0`。
     - `torch.cuda.is_available()`が真。
  6. 記録だけ（外側の出力に出してよい。Kを含まない）：GPUの名前・driverの版・メモリ（`nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader`）、ノードの名前、`SLURM_CLUSTER_NAME`、`uname -m`。`module list`、`LD_LIBRARY_PATH`、`command -v gcc cc`は`$PROJECT/q2/logs/q2job_j<job id>.env.log`へ。
  7. 組を順に測る：各組で`torchrun --standalone --nproc_per_node=1 --local-addr 127.0.0.1 scripts/track3_cmp_q2_probe.py --group <組> --data-dir <データ> --cluster <cluster>`。torchrunの標準エラーは`$PROJECT/q2/logs/<組>_j<job id>.torchrun.log`へ足す。標準出力（driverの画面の行）は外側の出力へ。終わるごとに`q2 <組> torchrun exit <n>`の1行。1つの組が止まっても、次の組へ進む。
  8. 終わり：`$TMPDIR`を消し、`q2 job end: groups <n>, exit 0 in <m>`の1行。すべての組がexit 0ならexit 0、そうでなければexit 2。
- torchrunの`--standalone`が、同じノードの別のjob（DeltaAIはノードを分け合う）と待ち合わせのポートでぶつからないかを、実装の前に`torch.distributed.run`のコード（torch 2.14.0）で確かめる。ぶつかりうるなら、空いたポートを使う引数にする。どちらにしたかを報告に書く。`--local-addr 127.0.0.1`は、ノードのホストネームが引けないときに待ち合わせが進まないことを避けるために付ける（2部aの実装の報告の4-1、Macで観測）。1ノード・1プロセスで、driverは`init_process_group`を呼ばないので、測るものは変わらない。

## 4. 道具の`check-report`（確かめの組だけを読む）
- 起動：`PROJECT=<dir> python scripts/track3_cmp_q2.py check-report`。
- 読むもの：`$PROJECT/q2/points/q2chk_<手法>[_r<n>]/j1.json`と`$PROJECT/ledger/runs_q2/q2chk_<手法>_j*.json`だけ。名前が`q2chk_`で始まらないファイルとフォルダは、開かず、数えず、名前も出さない（3-3の値を読まない）。
- 出すもの（B6はQ2の値ではないので、値を出してよい）：
  1. 組ごと：ledgerの`status`と止めた符号、点の`invalid`、NaN・Infの有無（点の記録の数値に非有限がないか）、`null_forms`、`save.keys_as_recorder_save`、`matrix_names`の数（72）と形の一覧が4組で同じか、`seconds`（load、forward_backward、copy_accumulate、decomposition、estimate、total）、`first_call`、`gpu_memory`（max_allocated、max_reserved）、`block.sha256`、`gpu_name`、`cluster`、`torch_version`、`commit`。
  2. 全体：区画0のSHA-256が4組で同じか（yes/noと値）。1点の`seconds.total`の4組の最大t、t×112÷3600（GPU時間）と、それが25以下か（1部6節の3の`MEASURE_HALVES`の規則。`yes`なら全点で前半・後半を測る）。
  3. `muonh_up`の照らし（`q2chk_muonh`）：記録した行列ごとの値と`w_frob`から、`composite_R`を呼ばずに、N・D・n・m・𝔅を素直なループで計算し直し、記録の値との相対の差を出す（1e-9以下で`match yes`）。nullの規則（m≦0、m＝None）も同じく照らす。点の記録に行列ごとの値がない（計算し直せない）ときは、実装を止めて報告する（1部の決めのD9の5の照らしができないため）。
  4. 2回目（`q2chk_muonh_r1`があれば）：主の形（`muonh_up`・`s1_d0`）と`b_simple`の、1回目との相対の差（記録だけ）。ノードの名前が2回で同じか。
  5. 判定の材料（決めの5-2のP6の(1)〜(4)）：(1) 4組とも`complete`で、点が`invalid`偽、非有限なし。(2) `keys_as_recorder_save`が4組とも真で、72行列の名前と形が4組で同じ。(3) 区画0のSHA-256が4組で同じ。(4) `torch_version`が`2.14.0+cu130`。それぞれ`yes/no`。(5)（画面に数字が出ないこと）は人が外側の出力で見る。
- exit：4組の記録がそろっていなければ2（足りない組の名前を出す）、そろっていれば0（判定がnoでも0。判断はチャットのClaudeがする）。

## 5. テスト（CPU、模したデータ。GPUとネットワークなし）
1. 投入のスクリプト：`DRY_RUN=1`で、`deltaai`・`anvil`の`check`・`check2`の`sbatch`の1行が1節の表の値になる。`check2`で`<job id>`がない・数字でないときに拒む。未知のmodeとclusterを拒む。未commitの変更があるとき、組の中身がないときに拒む（作業ツリーとPROJECTは一時フォルダで模す。`uname`・`sbatch`は模したコマンドをPATHの先に置く）。
2. jobのスクリプト：拒む変数、入力の形、job名、HEAD、クラスタの見分けで止まる（exit 2）。環境の確かめが違うときに止まる。組の1つが止まっても次の組へ進み、最後がexit 2になる（`torchrun`・`python`・`nvidia-smi`・`module`を模したコマンドで置き換える）。外側の出力に、組の名前・job id・`yes/no`・版のほかの数字が出ない。
3. `check-report`：模した4組（と`_r1`）の記録から、1〜5の各行が正しい。`q2chk_`でない組のファイルを置いても、開かれず名前も出ない（ファイルを読めない状態にして確かめる）。`muonh_up`の計算し直しが、記録の値と合う例・合わない例。
4. 既存のテストが変わらず通る。

## 6. 受け入れ
- 5のテストがすべて通る。`pytest tests/`の失敗の名前の一覧が、始めたcommit（origin/main）の一覧と同じ。
- 0節の「変えないもの」が変わっていない（exitが0）。driverのSHA-256が`0739b4a`と同じ。
- 報告（チャットのClaudeとユーザーが読む）。

## 7. 確かめのjobの後（チャットのClaudeとユーザー。このspecの実装の範囲の外）
1. DeltaAIで`check`を出し、そのjob idで`check2`を出す（投入の前の最後の確かめを、ユーザーが行う）。
2. `check-report`の出力をチャットのClaudeが読み、決めの5-2のP6の合格の定義で判定する。
3. 区画0のSHA-256を`BLOCK0_SHA256`に、`MEASURE_HALVES`の値をdriverに入れるcommitは、2部bで行う。

## 8. 改訂の記録
- 改訂1（2026-11-19）：2節の5（投入のときに、jobと同じ変数を拒む）、3節の7（torchrunに`--local-addr 127.0.0.1`）。出所：実装の報告（`7f6415a`）と、チャットのClaudeのコードのレビュー1（`claude/14-7_part2a_code_review1_2026-11-19.md`）。
