# spec 17-1：exp04 TODO1 Colab（A100 40GB）での#36の再現（データ取得、環境の確認、実行、記録、判定、ノートブック）

- 作成：2026-12-09（チャットのClaude）。版2：1回目の独立レビューを反映。版3：2回目の独立レビューを反映（todo1.md改定5と合わせて、runをセルから切り離す作りに変更）。版4：3回目の独立レビューを反映（todo1.md改定6）。状態：**実装に渡す版（2026-12-09 23:04 EST、ユーザーの方針：specのレビューはここで終え、実装後のコードのレビューで確かめる）**。
- 事前登録：`experiments/exp04_small_scale_colab/todo/todo1.md`（改定6まで）。**このspecとtodo1.mdが食い違ったら、todo1.mdが優先。Claude Codeは実装せずに止めて報告する。**
- ブランチ：`feat/17-1-colab-reproduce36`。`main`へは`git merge --no-ff`（CLAUDE.md 3節）。
- ラベル：【決定】ユーザー承認済み、【提案】Claudeの提案、【未確認】未検証、【推測】Claudeの推測（CLAUDE.md 4.3）

## 0. 目的と範囲
- todo1.mdの手順（0、0.5、r1〜r3）を、Colab Proのノートブックから、人の手作業を最小にし、結果を見て選べる余地を道具の側に残さずに行えるようにする。
- 作り（版3の要点）：各試行は、ノートブックのセルから**切り離した監督プロセス**（supervisor）が実行する。セルは起動と表示だけを行い、セルの停止ボタンはrunを止めない。runを止める人の操作は、停止のコマンドだけ（todo1.md改定5）。
- 作るもの（新しいファイル。既存のファイルの変更は、CLAUDE.md 5節への追記（12節）だけ）：
  | ファイル | 役割 |
  |---|---|
  | `experiments/exp04_small_scale_colab/exp04_common.py` | 定数、パス、Driveの読み書き、環境変数の許可リスト、プロセスの木の後始末（3節） |
  | `experiments/exp04_small_scale_colab/fetch_data.py` | revisionを固定したデータの取得とmanifestの照合（4節） |
  | `experiments/exp04_small_scale_colab/env_probe.py` | ソフトウェアの版とGPUの状態を、別のプロセスで調べる（5節） |
  | `experiments/exp04_small_scale_colab/session.py` | セッションの記録（ユニットの残り、買い足し、試行の一覧）（6節） |
  | `experiments/exp04_small_scale_colab/todo1_run.py` | 試行の開始・監督・表示・停止（7節） |
  | `experiments/exp04_small_scale_colab/todo1_ledger.py` | 試行の記録の作成・終了・分類（8節） |
  | `experiments/exp04_small_scale_colab/exp04_todo1_check.py` | memcheck・gate（費用の判断を含む）・verdict・図・結果の取り込み（9節） |
  | `experiments/exp04_small_scale_colab/todo1_upload_wandb.py` | W&Bへの登録（10節） |
  | `experiments/exp04_small_scale_colab/notebooks/todo1_colab.ipynb` | ノートブック（11節） |
  | `tests/test_exp04_todo1.py` | CPUだけ・ネットワークなしのテスト（13節）。テストはCLAUDE.md 6節に従いrepo直下の`tests/`に置く（READMEの「新しいコードはこのフォルダ」の例外） |
- 範囲外：GPUでの実行（ユーザーがColabで行う）、`third_party/`・`scripts/`・exp03の既存ファイルの変更。

## 1. 前提とする事実
### 1.1 照合済み（2026-12-09、リポジトリ`8571bf2`とColabで確認。2回の独立レビューでも照合）
- `third_party/modded_nanogpt/track3_36_muon.py`：372行、SHA-256 `d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec`。seedの設定なし、checkpointと再開の機能なし。データは作業ディレクトリからの相対パス（40・251・317行目）。評価はstep 0を含む`step % val_step_freq == 0`と最後のstep（328〜329行目）。logは作業ディレクトリの`logs/<uuid>.txt`（230〜232行目）。コード自身はlogの先頭にだけ書かれ、val lineはlogとコンソールの両方、学習の行はコンソールだけ。logに`Running PyTorch <torch.version.__version__> compiled for CUDA <torch.version.cuda> on <GPU名> with world_size <n>`の行がある（244〜245行目。版は`2.14.0+cu130`のように`+cu130`を含む）。引数がなければ1回だけ走る（257行目）。
- exp03の起動：`torchrun --standalone --nproc_per_node=1 <repo>/third_party/modded_nanogpt/<code>`を作業ディレクトリで（`todo1_train.sbatch` 139行目）。版の調べ方は97〜113行目（`VERSIONS_PY`）。nvidia-smiの列は140行目（`timestamp,memory.used,memory.total,utilization.gpu`、`csv,noheader,nounits`）。止め方は`pkill -TERM -P`（158行目）。
- `scripts/track3_data_manifest.py <dir> --hf-revision <sha>`：`<dir>`直下の.binを読み、`<dir>/../manifest.json`を書く。同じ内容があればexit 0、違えばexit 1。期待するSHA-256 `4dfef810a39025bc070b1d6dcd226f6b488334b5ac5779d36e35d803e607c8de`、revision `889765ea1f903759787add96995d81171b632d0c`、ファイルは`fineweb_val_000000.bin`と`fineweb_train_000001.bin`〜`000020.bin`。
- `scripts/track3_log.py`：`parse`、`read`、`VAL_LINE`（行末まで一致）。
- `scripts/track3_ledger.py`：strict JSON（NaNはnull）、`trial_status`の`failed`の条件（183〜192・229〜238行目）、必須の19項目とexp03 TODO1での値。
- `experiments/exp03_track3_baseline/todo1_check.py`：`gate_value`、`verdict`、`ORIGINAL`（Fraction 3278659/1000000、n＝10）、`THRESHOLD`＝0.004、`STOPPED`。import時にファイルの読み書きはないが、`sys.path`に`scripts/`を足し、`extract_track3_code`（存在を確認済み）・`track3_ledger`・`track3_log`をimportする。`select`は使うrunのコードとcommitの一致を確かめる（148〜153行目）。
- `experiments/exp03_track3_baseline/figures/todo1_curves.csv`：列`series,step,val_loss`。seriesは`original_mean`・`original_min`・`original_max`と`exp03-baseline-todo1_muon36_r{1,2,3}_j{49795101,49796706,49796709}`（各38点）。`original_mean`のstep 3250の値は浮動小数点で`3.2786589999999998`。
- `scripts/upload_track3_wandb.py`：entity `hasegawa01-allegheny-college`、project `soap-cbs`、`resume="allow"`、`wandb_status`が`ok`なら再登録しない。
- `.gitignore`に`wandb/`、`__pycache__/`、`logs/`がある。CLAUDE.mdで固定しているwandbの版は0.30.0。
- Colab（2026-12-09、ユーザーが確認）：A100は`NVIDIA A100-SXM4-40GB`、40,960 MiB、ドライバ580.82.07。最初から入っているPyTorchは2.14.1+cu130。
### 1.2 未確認
- `pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130`がColabで入るか、その後のtritonの版。torchrunの実行ファイルの場所（`/usr/local/bin`の可能性）と、そのshebangが`sys.executable`と同じか。
- Colabのコンテナで`nvidia-smi`にプロセスが表示されるか。
- 2回目のレビューの報告（私は照合していない）：Colabの`!`コマンドは新しいプロセスグループを作らず、停止の1回目でSIGINT、2回目でSIGTERMと0.5秒後にSIGKILLを送る（colabtoolsの`_system_commands.py`）。torchrunはworkerを`start_new_session=True`で起動する（pytorchの`subprocess_handler.py`、2.14.0では未確認）。版3の作り（切り離し）は、これが正しくても誤りでも成り立つようにする。
- Google DriveのFUSEでのrenameとfsyncの挙動、ColabのユニットのUIの更新の遅れ。開始の記録の読み戻しは、DriveFSのローカルの写しを確かめるだけで、アップロードが済んだことは保証しない【推測】。
- 切り離したプロセスが、Colabのカーネルの再起動（Restart session）の後も残るか、Colabのidleの判定に数えられるか（11節のセル2bで一度確かめる）。
- ColabのLD_LIBRARY_PATHの値（`/usr/lib64-nvidia`を含む可能性）。gitの版（`GIT_CONFIG_COUNT`は2.31以上）。fine-grained tokenを`x-access-token`のBasic認証でGitHubが受け付けるか。

## 2. 変えてはいけないもの【決定】
- `track3_36_muon.py`のバイト列、起動の仕方（`torchrun --standalone --nproc_per_node=1`、作業ディレクトリ、引数なし）。
- 判定の式と定数（exp03の`todo1_check.py`のものを使う。書き直さない）。
- todo1.mdの数値（`exp04_common.py`の定数、テストで固定）：39,936 MiB、100 MiB、step 250、窓300秒、記録の間隔の上限15秒、heartbeat 300秒、切断と見なす古さ600秒、nvidia-smiの間隔5秒（memcheck）・30秒（r1〜r3）、Driveへの同期300秒、試行の上限3回、費用の上限95ユニット、見込みの式の残りのセッション数2と準備1ユニット、memcheckの見込み3ユニット、r1の見込み20ユニット、1回の時間の上限6時間、`start`が監督プロセスの起動を待つ時間120秒、revision、manifestとコードのSHA-256。memcheck 3・r1 20の見込みは、ユニットの確認（7節）にだけ使う道具の側の値【提案】で、結果には関わらない。
- ノートブックのカーネルでtorchをimportしない。実行中にval lossの値を表示しない（todo1.md改定5）。

## 3. 共通（`exp04_common.py`、標準ライブラリだけ）
- パス：repoは`/content/optim-cbs`。データは`--data`（既定`/content/track3data/fineweb10B`）、manifestはその親の`manifest.json`。作業ディレクトリは`/content/exp04_runs/<run_id>/`。Driveは`--drive`（既定`/content/drive/MyDrive/optim-cbs/exp04/todo1`）、その下に`<run_id>/`と`sessions/`。`WANDB_DIR=/content/wandb`。一時ファイルは`/content/exp04_tmp/`。どれもrepoの外。
- run_id：`exp04-colab-todo1_muon36_r<回>_a<試行>`、memcheckは`exp04-colab-todo1_memcheck_a<試行>`。
- ランタイムID（todo1.md改定6）：`session.py begin`が、`/content/exp04_tmp/runtime_id`がなければ乱数（`secrets.token_hex(8)`）で作り、`/proc/sys/kernel/random/boot_id`と一緒に記録する。セッションの記録とledgerに書く。今のランタイムIDは、このファイルから読む。
- テストのための差し替え：ルート（`/content/...`）と時間の定数は、環境変数`EXP04_TEST=1`のときだけ差し替えられる。`EXP04_TEST=1`で作った記録には`test_mode: true`を書き、`start`は`--dry-run`でない限り、`EXP04_TEST`があれば拒否する。verdictは`test_mode`の記録を拒否する。
- Driveの確認：`os.path.ismount("/content/drive")`が真でなければ、Driveを使う操作はすべて拒否（exit 1）。
- Driveの記録の読み：Driveの`<run_id>/ledger.json`をすべて読み、roleごとの試行の一覧を返す。logは、ledgerに書いたSHA-256で、Driveの`<run_id>/`の下から探す（ローカルのパスは使わない）。
- Driveへの書き込み：
  - 試行の開始の記録：一時ファイルに書いてfsyncし、名前を変え、読み戻して一致を確かめる。3回試して失敗したら、torchrunを起動せずexit 1。
  - 監督プロセスの主ループ（監視・停止の判断）は、ローカルのファイルだけを読み書きする。Driveの読み書きは、すべてdaemon threadで、1回60秒の時間切れを付けて行う。失敗は数えてledgerに書き、runも監視・停止も止めない。
  - 終わりの記録：まずローカルに書いて閉じ、それからDriveに写す（daemon thread、3回まで）。写せなかったら、ローカルのledgerに`drive_pending: true`を残す。どのコマンドも、始めにローカルの閉じたledgerのうち`drive_pending`のものをDriveへ写し直す。
- 環境変数の扱い（記録と子プロセス）：
  - 記録する値は許可リストだけ：名前が`TORCH`・`PYTORCH`・`CUDA`・`NCCL`・`TRITON`で始まるもの、`LD_LIBRARY_PATH`、道具が足す`TORCHINDUCTOR_CACHE_DIR`・`TRITON_CACHE_DIR`・`WANDB_DIR`。それ以外は名前の一覧だけを記録し、値は残さない。
  - 記録の許可リストには、数値に効きうる`NVIDIA_TF32_OVERRIDE`・`CUBLAS_WORKSPACE_CONFIG`・`OMP_NUM_THREADS`・`PYTHONPATH`・`PATH`・`PYTHON_EXEC`も含める。
  - 子プロセス（torchrunなど）に渡す環境からは、名前を`_`で区切った語のどれかが`TOKEN`・`KEY`・`SECRET`・`PASSWORD`・`PASS`・`AUTH`・`CREDENTIAL`・`CREDENTIALS`・`PAT`と一致するもの（大文字小文字を問わない。正規表現`(^|_)(PAT|TOKEN|KEY|SECRET|PASSWORD|PASS|AUTH|CREDENTIALS?)(_|$)`）を除く。**部分一致にしない**（`PATH`・`LD_LIBRARY_PATH`・`PYTHONPATH`・`CUDA_PATH`は除かない。3回目のレビューの重大1）。
  - env_probeがtorchを調べる子プロセスにも、runと同じ除外後の環境を渡す（確認した環境と走らせる環境を同じにする）。
- プロセスの木の後始末：`ps -eo pid,ppid,pgid`（LinuxとMacの両方で動く形）で、torchrunの子孫をすべてたどり、それぞれのプロセスグループにSIGTERMを送る。120秒後も残っていればSIGKILL。workerが別のセッションにいても届くようにする。

## 4. `fetch_data.py`（標準ライブラリ＋huggingface_hub）
- `python fetch_data.py [--data <dir>]`：`--data`がrepoの中なら拒否。21ファイルを`hf_hub_download(repo_id="kjj0/fineweb10B-gpt2", filename=…, repo_type="dataset", revision=REVISION, local_dir=<data>)`で取得（あれば飛ばす）。`scripts/track3_data_manifest.py <data> --hf-revision REVISION`を実行し、`manifest.json`のSHA-256を期待値と比べる。一致すればexit 0。違えば違いを出し、「途中で切れたファイルの可能性。該当ファイルを消してやり直す」と案内してexit 1。

## 5. `env_probe.py`（標準ライブラリ。torchは`subprocess`で調べる）
- `python -u env_probe.py --out <json> [--expect-a100] [--torchrun <path>]`
- 出力は一時ディレクトリ（`/content/exp04_tmp/`）に書く。呼び出し側が、確認がすべて通ってから作業ディレクトリかセッションのディレクトリへ移す。
- 項目：python、torch、cuda、cudnn、nccl、triton（exp03の`VERSIONS_PY`と同じ取り方）、`torch.cuda.is_available()`、torchrunのパス（`--torchrun`、なければ環境変数`EXP04_TORCHRUN`、なければ`shutil.which("torchrun")`）とそのshebang、GPUの名前・`memory.total`・ドライバ・`memory.used`、GPUを使っているプロセスの数（`nvidia-smi --query-compute-apps=pid --format=csv,noheader`）、`pip freeze`のSHA-256（本文は`pip_freeze.txt`）、環境変数（3節の許可リストの値と、その他の名前の一覧）。
- 順序：torchを調べる子プロセスが終わった後に、GPUの`memory.used`とプロセスの数を調べる。
- `--expect-a100`：GPUが`NVIDIA A100-SXM4-40GB`・40,960 MiB、torchが`2.14.0+cu130`、プロセスの数が0、`memory.used`≦100 MiB、`PYTORCH_CUDA_ALLOC_CONF`が設定されていない、torchrunのshebangが`sys.executable`と同じ（`os.path.realpath`で比べる）、のどれかが満たされなければexit 1と理由。CUDA `13.0`とshebangの確認は、道具の側の確認【提案】。
- テストのために、`nvidia-smi`とtorchを調べるコマンドは、環境変数（`EXP04_NVIDIA_SMI`、`EXP04_PYTHON_FOR_PROBE`）で差し替えられるようにする。

## 6. `session.py`（標準ライブラリ）
- `begin --units <残り> --read-at <残りを読んだ時刻（ISO 8601、空白なし）>`：Driveの`sessions/<開始時刻>.json`を作り、ランタイムIDを書く（3節）。閉じていないセッションがあれば拒否。ノートブックの最初のセルで残りと時刻を控え、ここで渡す（todo1.md：残りはセッションの最初に記録）。
- `probe --file <env_probeのjson>`：今のセッションにenv_probeの結果を足す。
- `units --units <残り>`：途中の残りの記録（試行の直前と直後）。
- `purchase --units-added <量>`：買い足した量の記録（todo1.md改定5）。
- `end --units <残り>`：今のセッションを閉じる。
- `end --units <残り> --session <id> --from-other-runtime`：ランタイムが失われて閉じられなかった古いセッションを、新しいランタイムから閉じる（そのことを記録する）。古いセッションの最後の読みの後、失われるまでの消費は、この終わりの読みに含める。
- セッションの記録には、始めた試行のrun_idを追記していく（消さない）。verdictで、記録にあるrun_idのフォルダがDriveにすべてあることを照合する。
- 試行の消費：直前と直後の`units`の差に、その間の`purchase`を足したもの。
- ユニットの残りは、人がColabの画面を見て入力する（APIがない）。

## 7. `todo1_run.py`（標準ライブラリ）
- コマンド：
  - `start --role memcheck|r1|r2|r3 --units-before <残り> [--data …] [--drive …] [--torchrun …] [--dry-run]`：確認をして、監督プロセスを切り離して起動し、run_idを出してすぐ終わる。試行の番号と`retry_of`は道具が決める。
  - `supervise --run-id <id>`：監督プロセスの本体（`start`だけが呼ぶ。人は呼ばない）。
  - `watch --run-id <id>`：60秒ごとに、stepと経過時間と状態だけを出す（val lossの値は出さない）。セルの停止ボタンで止まるのはこの表示だけ。
  - `stop --run-id <id>`：停止の要求を出す（作業ディレクトリに`stop_request.json`を書き、記録のためにDriveにも写す）。今のランタイムで監督プロセスが生きていなければ拒否。
- `start`の確認（どれかが満たされなければ、何も作らずexit 1と理由）：
  1. Driveがmountされている。repoの`git status --porcelain`が空。`SHA256SUMS`の照合（hashlib）がすべてOK。
  2. `manifest.json`のSHA-256が期待値。
  3. `env_probe.py --expect-a100`がexit 0。
  4. 開いているセッションがあり、そのランタイムIDが今のランタイムIDと同じ。（`--units-before`の記録は、すべての確認が通った後に行う。）
  5. 試行の番号（Driveにある同じroleの試行から決める）：
     - `running`の試行があれば拒否（先に8節の`classify`）。
     - **どのroleの**試行にも`oom`・`nonfinite`・`exception`・`tool_error`・`stopped_by_user`・`stopped_cap`があれば拒否（todo1.md改定6：以後の試行を始めない）。どのroleでも試行が3回を超えていれば拒否。`ledger.late_finish.json`がどこかにあれば拒否（止めて諮る）。
     - `complete`・`memcheck_stopped`の試行が既にあれば拒否。
     - 前の試行がすべて`interrupted`なら、番号＝前の数＋1、`retry_of`＝直前の試行。3回を超えるなら拒否（「判定なし」）。
     - Driveに`<run_id>/`が既にあれば拒否。
  6. roleごとの条件：
     - r1：memcheckの試行が`memcheck_stopped`で、9節の`memcheck`が「続ける」。
     - r2：9節の`gate`がexit 0。`cost_decision.json`（9節）があり、見込みが95以下。
     - r3：r2に`complete`の試行がある（r2の試行がすべて`interrupted`なら、まずr2をやり直す）。費用では止めない。
     - r2・r3：protocol_revision（commit）とコードのSHA-256がr1の完了した試行と同じ。env_probeの版（torch、cuda、cudnn、nccl、triton、python、ドライバ）がr1と同じ。違えば「止めて諮る」で拒否。環境変数の値の違いは記録だけ。
  7. `--units-before`が見込み（memcheck 3、r1 20、r2・r3はr1の消費）より大きい。小さければ「買い足してから（`session.py purchase`も）」と出してexit 1。
  8. すべての確認が通ったら、次の順に行い、どれかに失敗したら監督プロセスを起動せずにexit 1：
     1. ローカルのロック`/content/exp04_tmp/start.lock`を`O_CREAT|O_EXCL`で作る（同時の`start`を防ぐ。終わったら消す）。
     2. 作業ディレクトリ、`data/fineweb10B`のsymlink、空の`cache/inductor`・`cache/triton`、Driveの`<run_id>/`を作る（既にあれば拒否）。
     3. ledgerを`running`で作り（8節）、ローカルとDriveに書いて、Driveを読み戻して一致を確かめる（3節）。`--units-before`を`session.py units`として記録する。
     4. 監督プロセスを起動し、監督プロセスがtorchrunを起動して書く印`<作業ディレクトリ>/started.json`（監督プロセスとtorchrunのpid、起動時刻）を、最大120秒待つ。現れなければ、監督プロセスの木を止め、ledgerを`tool_error`で閉じてexit 1。
     5. run_idと、`started.json`の内容を出して終わる。
- 監督プロセス（`supervise`）の動作：
  1. `start`が（8の4）、`subprocess.Popen([sys.executable, "-u", <このファイル>, "supervise", …], start_new_session=True, stdin=DEVNULL, stdout/stderr=<作業ディレクトリ>/supervisor.out)`で起動する。作業ディレクトリとledgerは`start`が作ってある。
  2. 監督プロセスは、自分のpidを`supervisor.pid`に書く。SIGINTは無視する。SIGTERMとSIGHUPを受けたら、torchrunの木を3節の方法で止め、status＝`tool_error`（外から止められた）で閉じる（todo1.md改定6）。
  3. nvidia-smiの記録：別のthreadで、間隔（memcheck 5秒、r1〜r3 30秒）ごとに`nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits`を1回呼び、`gpu_memory.csv`に追記して、flushとfsyncをする。
  4. torchrunを起動し、`started.json`を書く：`[<torchrun>, "--standalone", "--nproc_per_node=1", "/content/optim-cbs/third_party/modded_nanogpt/track3_36_muon.py"]`、作業ディレクトリで、`start_new_session=True`。環境は3節の除外を通したものに`TORCHINDUCTOR_CACHE_DIR`・`TRITON_CACHE_DIR`を足す。標準出力と標準エラーは`torchrun.out`へ。
  5. 監視（5秒ごと、ローカルのファイルだけ）：Track 3のlogを`VAL_LINE`で読む（書きかけの最後の行は使わない）。300秒ごとにheartbeat（UTCの時刻とepoch、最後のval lossのstep、ランタイムID）をローカルのledgerに書き、Driveへの同期をdaemon threadに頼む。
     - 「学習がまだ動いている」（todo1.md改定6）＝torchrunが生きていて、かつlogに最後の評価の行（memcheckは`step:250/3250 val_loss:`、r1〜r3は`step:3250/3250 val_loss:`）がまだない。
  6. memcheck：`step:250/3250 val_loss:`の完全な行を見つけたら、その時刻と、3節の方法でSIGTERMを送った時刻（＝止めた時刻）を記録する。SIGTERMの時点でtorchrunが既に0以外で終わっていたかも記録する。
  7. 1回の時間の上限：torchrunの起動から6時間を超え、かつ学習がまだ動いているなら、3節の方法で止め、`stopped_cap`にする。最後の評価の行が出た後は止めない（todo1.md改定6）。
  8. 停止の要求（ローカルの`stop_request.json`）を5秒ごとに見る。学習がまだ動いていて、道具自身がまだ止め始めていない（6・7の停止を始めていない）ときに見つけたら、受け付けた要求として時刻を記録し、3節の方法で止め、status＝`stopped_by_user`にする。それ以外のときに見つけたら、無視した要求として時刻を記録するだけで、statusは変えない（todo1.md改定5・6）。
  9. 監督プロセス自身の例外：`try/finally`で、torchrunの木を3節の方法で必ず止め、status＝`tool_error`にする（扱いは「コードの例外」と同じ：やり直さず止めて諮る、TODO1は「判定なし」）。
  10. 終わったら（どの終わり方でも`finally`で）：nvidia-smiのthreadを止める。ledgerをローカルで閉じ（8節の`finish`）、Driveへ写す（3節）。GPUを使っているプロセスの数と`memory.used`、コンパイルのキャッシュの大きさ、torchrunの報告にあるworkerのexit codeと信号を記録する。
- 監督プロセスはSIGINTを無視する（セルの停止の影響を受けないため）。
- `--dry-run`：確認と、作るもの・起動するコマンドを出すだけ。何も作らず、何も起動しない。`platform.system()`がLinuxでないとき（Macなど）は、GPU・Drive・manifestの確認を飛ばし、飛ばしたものを一覧で出す。

## 8. `todo1_ledger.py`（標準ライブラリ。strict JSON、NaNはnull、必須の項目は書き換えない）
- 必須の19項目（todo1.md改定4、exp03 TODO1と同じ考え方）：run_id、protocol_revision（commit）、role（`memcheck`または`colab_repro`）、method（`muon_track3_36`）、horizon_ot（`track3_fixed`）、global_sequences（512）、tokens_per_update（524288）、seed_role（`repro`。memcheckを含む：todo1.mdが変えるとする項目に含まれないため）、seed（`torch_default`）、model_parameters（162354816）、planned_tokens（1703936000）、gpu_model、gpu_count（1）、estimated_gpu_hours（3.0）、hard_gpu_hour_cap（6.0）、data_manifest_hash、optimizer_config_hash・lr_schedule_hash（コードのSHA-256）、experiment（`exp04`）。
- そのほか：rep（memcheck 0、r1〜r3は1〜3）、attempt、retry_of、session id、ランタイムIDとboot_id、`test_mode`、env_probeのJSON、`pip freeze`のSHA-256、start_time（UTCとepoch）、units_before、作業ディレクトリ、Driveのパス、nvidia-smiの間隔、torchrunのパス、環境変数（3節）、heartbeatの列、停止の要求の時刻の列（受け付けたものと無視したものを分ける）。
- `finish`：end_time、exit code、止めた時刻（memcheck・上限・停止の要求）、logのSHA-256、`code_in_log_matches`、`Running PyTorch`の行のtorch・CUDA・GPU名、val lossの列、最後のstep、final_train_time_s、`memory.used`の最大と初めて達した時刻、Driveの同期の失敗の回数、status。Driveのledgerが`running`でなければ上書きせず、`ledger.late_finish.json`として別に書く。
- statusの決め方（上から順に、最初に当たったもの）：
  1. `tool_error`：監督プロセス自身の例外。
  2. `stopped_by_user`：7節の8の条件で止めた。
  3. `stopped_cap`：1回の時間の上限で止めた。
  4. `nonfinite`：val lossにNaN・Infがある（memcheckを含む。todo1.md改定5）。
  5. `memcheck_stopped`：memcheckで、step 250の行を見て止めた。
  6. `complete`：exit 0、logが1つ、logの中の試行が1つ、すべてのval lineの`total`が3250、malformedな行がない、step 3,250のval lossがある、`code_in_log_matches`が真。
  7. `oom`：exit 0でなく、`torchrun.out`に`CUDA out of memory`または`OutOfMemoryError`がある（当たった行を記録）。
  8. `exception`：上のどれでもない。
- `classify --run-id <id> [--evidence <path>]`：Driveのledgerが`running`のままの試行を分類する（todo1.md改定4・6）。
  - 今のランタイムIDがledgerのランタイムIDと**同じ**なら：監督プロセス（`supervisor.pid`）かtorchrunが生きていれば拒否。どちらも死んでいれば`tool_error`にする（`interrupted`にはしない）。
  - **違う**なら：最後のheartbeat（なければ`start_time`）がepochで600秒より古ければ`interrupted`にし、最後のheartbeat、Driveにあるlog・`gpu_memory.csv`・`torchrun.out`の最後の行とファイルの更新時刻、`--evidence`を書く。受け付けた停止の要求がledgerにあれば`interrupted`にせず`stopped_by_user`にする。600秒以内なら拒否。

## 9. `exp04_todo1_check.py`（標準ライブラリ。図だけmatplotlib）
- exp03の`todo1_check.py`は、`importlib.util.spec_from_file_location("exp03_todo1_check", <path>)`で読み、`gate_value`・`verdict`・定数を使う（式を書き直さない）。読み込みで変わった`sys.path`は元に戻す。
- `memcheck --run-id <id>`：todo1.md手順0.5の判定。使う記録は、止めた時刻（SIGTERMを送った時刻）以前のnvidia-smiの行だけ。
  1. statusが`memcheck_stopped`（`oom`・`nonfinite`などでない）。
  2. `memory.used`の最大≦39,936 MiB。
  3. 最大に初めて達した時刻≦止めた時刻−300秒。
  4. 記録の欠け：窓[止めた時刻−300秒, 止めた時刻]について、窓の始めの直前の行から窓の中の最初の行まで、窓の中の隣り合う行の間、窓の中の最後の行から止めた時刻まで、のどの間隔も15秒以下。満たさなければ「判定できない」。
  - nvidia-smiの`timestamp`（`YYYY/MM/DD HH:MM:SS.mmm`、タイムゾーンなし）と止めた時刻（ledgerに同じ形でも書く）は、同じ時計の現地時刻としてタイムゾーンなしで比べる。
  - 出力は各条件の値と「続ける」「止めて諮る」「判定できない（止めて諮る）」。exit 0は「続ける」だけ。
- `gate`：r1の完了した試行について、status＝`complete`、`code_in_log_matches`、`Running PyTorch`の行がtorch `2.14.0+cu130`・CUDA `13.0`・GPU `NVIDIA A100-SXM4-40GB`、`gate_value`が成り立つ。続けて費用の見込み（todo1.md改定5の式：使った分＋r1の消費×2＋1×2）を計算する。r1の消費の「直後」の読みは、r1のend_timeの後の最初の`units`の読みとし、なければ拒否する。入力の値・式・結果を`cost_decision.json`としてDriveに書く。既に`cost_decision.json`があれば、再計算せずそれを使う（todo1.md：判断は一度だけ）。exit 0は、続行の条件が成り立ち、かつ見込み≦95のときだけ。
- `curves --run-id <id> --out <dir>`：r1の後の図（exp03 spec 10-1 R9に当たる）。公開の10回の帯とexp03の3回とその試行を重ねる。判定には使わない。
- `verdict --drive <dir> --out <exp04のフォルダ>`（Mac）：
  - 回ごとに`complete`の試行を1つ選ぶ。使う3つのrunのcommitとコードの一致、`Running PyTorch`の行（`2.14.0+cu130`、`NVIDIA A100-SXM4-40GB`）を、すべてのrunについて確かめる。セッションの記録にあるrun_idのフォルダがDriveにすべてあることも照合する。
  - `ledger.late_finish.json`があれば「止めて諮る（判定なし）」とし、その内容を表に出す。`test_mode`の記録は拒否する。
  - 「判定なし」の理由を分けて出す：memcheckの条件を満たさない・判定できない、ソフトウェアの版が変わった、r1の続行の条件を満たさない、費用の見込みが95を超えた（`cost_decision.json`）、`oom`・`nonfinite`・`exception`・`tool_error`・`stopped_by_user`・`stopped_cap`がある、試行が3回を超えた、完了した回が3つそろわない、フォルダが欠けている。
  - 3つそろえば`verdict`で判定。exp03の3回の平均（`figures/todo1_curves.csv`のstep 3250の行から計算し、3.278980になることをDecimalで6桁に丸めて確かめる）との差、`original_mean`が3.278659であること（同じく丸めて）、step 125・250の値を記録だけする。95を超えて使った分があれば、その量を記録する。
  - すべての試行（途中で終わったものを含む）の表（止まった原因、ランタイムID、時刻を含む）を出し、図にも途中までの曲線を重ねる（todo1.md改定6の透明性）。
  - 出力：`results/todo1_runs.csv`、`results/todo1_verdict.json`、`figures/todo1_curves.png`、`figures/todo1_curves.csv`（既存のファイルは置き換えない）。図は、軸と凡例だけで比べているものが分かるように書く。
- `collect --drive <dir> --out <exp04のフォルダ>/results/todo1_records/`（Mac）：各試行のledger、Track 3のlog、`gpu_memory.csv`、`torchrun.out`、`cost_decision.json`、セッションの記録をrepoに写す（どれも小さいファイル。既存のファイルは置き換えない）。

## 10. `todo1_upload_wandb.py`
- `python todo1_upload_wandb.py <ledger>`：1つの試行を1つのrunとして登録（entity `hasegawa01-allegheny-college`、project `soap-cbs`、group `exp04-colab-todo1`、`job_type`＝ledgerのrole、id・名前はrun_id、`resume="allow"`、`WANDB_DIR=/content/wandb`）。configは、ledgerのうち次の項目だけ：必須の19項目、rep、attempt、retry_of、status、session id、ランタイムID、env_probeの版の項目（python、torch、cuda、cudnn、nccl、triton、ドライバ、GPU名）、3節の許可リストを通った環境変数。history：step・val_loss・train_time。summary：status、最後のval loss、train_time、`memory.used`の最大。artifact：Track 3のlog、`pip_freeze.txt`、`gpu_memory.csv`。ledgerに`wandb_status`・`wandb_url`。`ok`なら再登録しない。
- すべての試行（memcheck、interruptedを含む）を、Driveのledgerから、runが動いていないときに登録する。
- wandbは、セッションの最初のpipのセルで入れる（`wandb==0.30.0`。試行の間に`pip freeze`を変えないため）。

## 11. ノートブック`notebooks/todo1_colab.ipynb`
- 原則：torchはカーネルでimportしない。`%env`を使わない。秘密を出力・ファイルに書かない。コマンドを実行するセルは「`!python -u <絶対パス> …`の1つの単純なコマンド」だけにする（`&&`・`;`・`cd`・パイプを使わない）。各セルは何度実行しても安全にする。r1〜r3は自動で続けない。
- セル：
  1. 説明：todo1.mdへのリンク。A100を選ぶ。セルの停止ボタンはrunを止めない（表示が止まるだけ）。runを止めるのは`stop`のセルだけで、使うとその試行は「判定なし」になる。runの間はブラウザを開いたままにする。終わったら14のあとに「Disconnect and delete runtime」。
  2. 入力：画面のユニットの残り（`UNITS_AT_START`）と、それを読んだ時刻（`READ_AT`、ISO 8601で空白なし）。使うcommit（`COMMIT`）。
  2b. 一度だけの確認（GPUを使わない）：切り離した無害なプロセス（`sleep`）を起動し、カーネルを再起動しても残るかを確かめて結果を記録する（1.2節）。残らなければ、runの間はカーネルを再起動しない、とセル1の説明に足して使う。
  3. Driveのmount。
  4. clone（Pythonのセル）：`GITHUB_TOKEN_OPTIMCBS`を`google.colab.userdata`から読み、`subprocess.run(["git", "clone", "https://github.com/IsseiHasegawa/optim-cbs.git", "/content/optim-cbs"], env=…)`で取得する。トークンは`GIT_CONFIG_COUNT=1`・`GIT_CONFIG_KEY_0=http.https://github.com/.extraheader`・`GIT_CONFIG_VALUE_0=Authorization: Basic <base64("x-access-token:"+TOKEN)>`・`GIT_TERMINAL_PROMPT=0`として、この子プロセスの環境にだけ渡す（コマンドラインにも`.git/config`にも`os.environ`にも置かない）。出力は、生のトークンとbase64の形の両方を伏せてから表示する。終わったらトークンの変数を`del`で消す。`COMMIT`をcheckoutしてHEADを出す。
  5. パッケージ：`!python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130`、`!python -m pip install wandb==0.30.0`。
  6. セッションの開始：`!python -u …/session.py begin --units {UNITS_AT_START} --read-at {READ_AT}`。
  7. `!python -u …/env_probe.py --expect-a100 --out …`、`session.py probe`。
  8. `!python -u …/fetch_data.py`。
  9. memcheck：残りを入れ直し、`start --role memcheck`、`watch`、`exp04_todo1_check.py memcheck`、`session.py units`。
  10. r1：`start --role r1`、`watch`、`session.py units`、`exp04_todo1_check.py gate`、`curves`。
  11. r2、12. r3：それぞれ`start`、`watch`、`session.py units`。
  13. 必要なときだけ：`stop`（止めると「判定なし」になることを、セルの説明に大きく書く）、`classify`、`session.py purchase`。
  13b. ランタイムが失われたとき：新しいランタイムで1〜8を行う前に、`session.py end --from-other-runtime`で古いセッションを閉じ、`classify`で古い試行を分類する（todo1.md改定6：別のランタイムからだけ`interrupted`にできる）。
  - `watch`は、runが終わるまで動かし続ける（止めたらすぐに再実行する）。`watch`は監督プロセスの生死（`supervisor.pid`と`/proc`）も表示する。
  14. W&B（Pythonのセル）：`WANDB_API_KEY`を`userdata`から読み、子プロセスの環境にだけ渡して`todo1_upload_wandb.py`を呼ぶ。
  15. 終わり：`session.py end --units …`、`drive.flush_and_unmount()`（カーネルから）。そのあと人がランタイムを切る。

## 12. CLAUDE.md 5節への追記【決定 2026-12-09】
- exp04の名前の例外を1段落足す：W&Bのgroup `exp04-colab-todo1`、run名、`job_type`とledgerのrole（`memcheck`・`colab_repro`）、`experiment=exp04`、ledgerの置き場所（ColabのローカルとDrive、最後にrepoの`results/todo1_records/`）、branchは`feat/17-<n>-<short-name>`。ほかの行は変えない。

## 13. テスト：`tests/test_exp04_todo1.py`（CPU、ネットワークなし）
- 定数：2節の数値すべて。
- `fetch_data.py`：repoの中の`--data`を拒否。`sys.modules`に偽の`huggingface_hub`を入れ、revisionと21ファイルを確かめる。manifestのSHA-256が違えばexit 1と案内。
- `env_probe.py`：`--expect-a100`の各条件（`EXP04_NVIDIA_SMI`・`EXP04_PYTHON_FOR_PROBE`の偽物で）、調べる順序、出力が一時ディレクトリに書かれること、秘密らしい環境変数の値が出ないこと。
- `session.py`：begin・probe・units・purchase・end、閉じていないセッションの拒否、消費の計算（買い足しの補正を含む）、run_idの追記。
- `todo1_run.py`（PATHと`--torchrun`に偽の`torchrun`、`EXP04_NVIDIA_SMI`に偽の`nvidia-smi`）：
  - statusの表の各行、`complete`なのにOOMの文字列がある場合、malformedな行、logが2つの場合。
  - `start`がすぐ終わり、監督プロセスが切り離されて動き続けること。監督プロセスがSIGINTを無視すること。
  - 停止：SIGTERMを無視する子と、別のセッションにいる孫（SIGTERMを転送するものと無視するもの）に対して、木全体が片付くこと（SIGKILLへの切り替えを含む）。
  - 停止の要求：学習中なら`stopped_by_user`。終了後、memcheckの停止を始めた後、上限の停止を始めた後なら、時刻を記録するだけでstatusが変わらないこと。
  - 監督プロセス自身の例外で、torchrunが止まり`tool_error`になること。
  - memcheckが`step:250/3250 val_loss:`の完全な行だけに反応すること。
  - 試行の番号の自動決定、`retry_of`、Driveに`<run_id>`があれば拒否、`running`があれば拒否、`oom`・`tool_error`などの後の拒否、試行の上限、r1の前のmemcheckの条件、r2の前のgateと`cost_decision.json`、r2・r3のcommitと版の一致、ユニットの確認。
  - Driveがmountされていない場合と、開始の記録の書き込み・読み戻しに失敗した場合に、torchrunを起動しないこと。実行中の同期の失敗や時間切れで、runも監視も止まらないこと。
  - nvidia-smiの記録が行ごとにflushされること。
  - `watch`がval lossの値を出さないこと。
  - `--dry-run`が何も作らず、何も起動しないこと。
- `todo1_ledger.py`：必須の19項目（seed_roleがmemcheckでも`repro`）、NaNがnull、`finish`が`running`でないledgerを上書きしないこと、`classify`（600秒の境界、heartbeatがない場合、停止の要求の時刻がある場合）。
- `exp04_todo1_check.py`：
  - memcheckの4つの条件と境界（39,936は可・39,937は不可、ちょうど300秒前は可、間隔15秒は可・15.001秒は不可、窓の前後の端の間隔）、止めた後の行を除くこと、時刻の解釈。
  - exp03のモジュールをパスで読み、名前が衝突せず`sys.path`が元に戻ること。gate・verdictがexp03の関数と同じ値（3.27927、3.27869、3.27898で統計量0.00049・合格）。費用の見込みの計算と`cost_decision.json`、95ちょうどは可・95を超えると拒否。`Running PyTorch`の行の読み取りと、r1〜r3すべての確認。「判定なし」の各理由。`original_mean`と3.278980の丸めの比較。
  - 秘密らしい値（許可リストの外の変数）が、ledgerにもW&Bのconfigにも出ないこと。
- 3回目のレビューで足したもの：
  - 子プロセスの環境に`PATH`・`LD_LIBRARY_PATH`・`PYTHONPATH`・`CUDA_PATH`が残り、`GITHUB_PAT`・`MY_TOKEN`・`WANDB_API_KEY`が除かれること。env_probeとrunの環境が同じこと。
  - Colabのセルの停止と同じ信号（`watch`・`start`のpidとそのプロセスグループに、SIGINT、続けてSIGTERM、0.5秒後にSIGKILL）を送っても、監督プロセスと偽のtorchrunが残ること。監督プロセスが自分のプロセスグループに信号を送らないこと。
  - 監督プロセスにSIGTERMを送ると、torchrunの木が止まり`tool_error`になること。
  - 2つの`start`の競合（ロック）。`started.json`が現れないときの`tool_error`。
  - `classify`：同じランタイムで監督プロセスが生きている→拒否、死んでいる→`tool_error`、別のランタイム→`interrupted`。
  - role をまたいだ拒否（r2が`stopped_cap`ならr3を拒否、など）。r3はr2の`complete`が要ること。
  - 最後の評価の行の後の停止の要求・時間の上限は、statusを変えないこと。
  - `late_finish`があるときのverdict。`drive_pending`の写し直し。`test_mode`の拒否。
- ノートブック：JSONとして読み、`%env`がない、`import torch`がない、コマンドのセルが単純なコマンドだけ（`&&`・`;`・`cd`・`|`がない）、`clone -c`・`--config`がない、トークンの値やキーの文字列がないこと。

## 14. 作業の順序と受け入れ条件
1. branchを作り、3〜12節を実装し、13節のテストを書く。
2. 既存のテストと新しいテストをすべて走らせ、結果をチャットに報告する。
3. `todo1_run.py start --role memcheck --units-before 100 --dry-run`をMacで実行した出力を報告する。
4. 1.2節の未確認で、確かめられたことを報告する。
5. チャットのClaudeのレビュー（CLAUDE.md 2節の4）が通るまでmergeしない。
- 受け入れ条件：テストがすべて通る。既存のファイルの差分がCLAUDE.md 5節の追記だけ。トークンやキーがどのファイルにもない。

## 15. ユーザーが決めたこと（2026-12-09）
- cloneは読み取り専用のfine-grained tokenをColabのシークレットに置いて行う。Driveの保存先は`MyDrive/optim-cbs/exp04/todo1/`。データはDriveに置かない。W&Bへの登録はrunの後。specの番号は17-1。
- todo1.md改定4（22:01 EST）・改定5（22:45 EST）・改定6（23:04 EST）：7・8・9節の停止、費用、表示、memcheck、ランタイムID、以後の試行を始めない条件、「止めて諮る」は判定なし、限界と透明性。

## 16. 独立レビューの記録
- 1回目（2026-12-09）：重大6件、中11件、軽微13件。版2に反映。
- 3回目（2026-12-09、版3の変更点）：重大2件（子プロセスの環境の`PAT`の部分一致で`PATH`などが消える、同じランタイムの中で`interrupted`にできる）、中9件、軽微多数。ユーザーの方針（23:01 EST）で、重大の2件と安く直せる中程度の指摘を版4に反映し、残る経路はtodo1.md改定6の限界と透明性で扱う。specのレビューはここで終える。
- 2回目（2026-12-09）：重大5件（セルの停止の記録、終了後の停止、費用の判断、Driveの開始の記録、秘密の除外）、中13件、軽微多数。版3に反映（runの切り離し、決まった費用の規則、Driveのmountと開始の記録の確認、環境変数の許可リスト、memcheckの窓の端、r2・r3の版とcommitの確認、nvidia-smiの記録の方式、Driveの書き込みの別thread、torchrunの探し方、env_probeの一時ディレクトリ、セッションの順序、finishの上書きの防止、seed_role、表示、tool_error、成果物の取り込み、軽微な点）。

## 17. 実装中の決定（2026-12-10）
- Q1（ユーザー、00:47 EST）：todo1.md改定7。r1のledgerがDriveに1つでもある後に、r2・r3の版がr1と違う、またはenv_probeでGPUの名前・memory.total・torchの版が満たされないときは、Driveの`stop_and_ask/<時刻>_<role>.json`に記録し、以後のstartをすべて拒否し、verdictは「判定なし」。それより前は拒否だけ。GPUが空いていない、PYTORCH_CUDA_ALLOC_CONF、torchrunのshebangは、どの時点でも拒否だけ。
- Q2（00:47 EST）：r3のstartで、r2の完了した試行のRunning PyTorchの行とcode_in_log_matchesを確かめ、違えばQ1の扱い。「r2を始めたらr3まで」は費用の規則で、この確認より優先しない。
- Q3（00:48 EST）：ランタイムが失われたときの順序は「セル1〜5 → end --from-other-runtime → セル6（begin）→ classify」。end --from-other-runtimeは、boot_idが古いセッションと同じとき、またはruntime_idのファイルが古いセッションのIDと同じとき、boot_idが読めないときに拒否する。
- Q4：テスト用の設定は start(args, *, _test_overrides=None) からだけ渡す。CLIのstartはEXP04_TESTで拒否（--dry-runを除く）。test_modeの記録はverdictがいつも拒否する。
- Claude Codeが自分で決めたこと（実装の報告の1〜13）のうち、2は修正1で変更（ledgerのないDriveのフォルダはstart_failedとして拒否しない）。ほかの1・3〜13は承認（2026-12-10）。
- 修正1（2026-12-10）：監督プロセスのコマンド行は、Linuxでは/proc/<pid>/cmdlineから読む（psの80文字の切り詰めを避ける）。start.lockはDriveの試行の読み取りより前に取る。
