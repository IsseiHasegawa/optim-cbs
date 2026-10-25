# spec 10-2：TODO2（改）batchと学習の長さを変えられる#36の写し、#36と同じ計算であることの確認、データの追加

- 作成：2026-10-25（チャットのClaude）。改定1：2026-10-25 13:05 EDT、改定2：16:40 EDT（下の節）。事前登録：`experiments/exp03_track3_baseline/todo/todo2.md`
- 決定の根拠：`claude/todo2rev_decisions_2026-10-25.md`（このTODOの決めること1〜7、2026-10-25 10:43〜11:02 EDT承認）、`claude/step4_decisions_2026-10-25.md`（v3の4・7・8、10:14 EDT承認）。どちらもclaude.aiのProjectの資料で、リポジトリにはない。必要な内容はこのspecに書いた
- ラベル：【決定】ユーザー承認済み、【照合済】一次資料で確認、【未確認】、【推測】
- ブランチ：`feat/10-2-todo2rev-sweep36`（`main`の`b3b69d6`から）

## 改定2（2026-10-25 16:40 EDT、ユーザー承認、detの再投入の前）：観測でseedを固定し、無効にしたjobを扱えるようにする。この節は改定1と0〜14節より優先する
- 理由：det job 49822575（commit `5dac767`）で、`compare_orig_new.json`と`compare_new_e25.json`がともに`fail`だった。step 0（学習の前）で、乱数で初期化する49個のtensor（embeddingと、12層のq・k・v・fcの重み）だけが違い、0や1で初期化するtensorはすべて一致した。同じ新しいコードどうし（new対e25）でも同じように違った。したがって、seedを設定しない#36では別々のプロセスの初期値が違い（todo2_decisions G3の答え）、「同じ初期値から始まる」という確認の前提が成り立っていなかった。このjobは、改造の判定に使えないrunとして記録を残す（CLAUDE.md 3節）。決定論モードそのものは、3本ともエラーなく動いた。

### R9. 観測スクリプトでseedを固定する（7節の変更）
- `PROBE_SEED`（0以上の整数）を足す。`PROBE_DETERMINISTIC=1`のときは必須（ないと止める）、0のときは任意。
- 手順1（決定論モードの設定）の後、手順6（`runpy.run_path`）の前に`torch.manual_seed(PROBE_SEED)`を呼ぶ。
- `probe_meta.json`に`seed`を書く。
- #36（`third_party/`）と新しいコード（`track3_sweep36.py`、`track3_sweep_common.py`）は変えない。本番のrun（B_full、TODO3以降）は観測スクリプトを使わず、seedも与えない（決めること3のまま）。

### R10. ジョブ（9.1・9.2節の変更）
- `todo2_det.sbatch`の`det`・`diag`のすべてのrun（orig、new、e25、origrep、new0）に、同じ`PROBE_SEED=1`を渡す。
- 観測のrunのledgerは、`seed_role=verify`、`seed=probe:1`にする。fullは変えない（`torch_default`）。

### R11. 無効にしたjobの扱い（6.2・9.5節の変更）
- `track3_sweep_ledger.py invalidate --job <jobid> --reason <文> --ledger-dir <dir>`：そのjobのすべてのledgerに、`invalid=true`、`invalid_reason`、`invalidated_at`を書き足す。ほかの項目は変えず、ファイルも消さない。既に`invalid`なら止める。
- 同じコマンドで、そのjobのW&Bのrunにtag `invalid`を足す（失敗してもledgerは書き、警告を出す）。runの中身は変えない。
- `latest`と`todo2_check.py --gate-full`は、`invalid`のjobを無視する。
- `todo2_submit.sh det`（と`diag`）は、そのstageの既存のledgerがすべて`invalid`なら、新しいjobとして投入できる（`retry`ではない）。`invalid`でないledgerがあれば、今までどおり拒む。
- job 49822575は、ユーザーがBridges-2で次のreasonで無効にする：`probe without a fixed seed: the initial weights differ across processes, so the comparison could not test the code (spec 10-2 revision 2)`。

### R12. テスト（10節に追加）
16. 観測スクリプト：CPUの小さな対象スクリプト（乱数で初期化するtensorを作り、AdamWで数step進める）を、同じ`PROBE_SEED`で2回走らせると`s000000.pt`がビット単位で一致し、違う`PROBE_SEED`では一致しないこと。`PROBE_DETERMINISTIC=1`で`PROBE_SEED`がないと止まること。`probe_meta.json`に`seed`があること。
17. ジョブ：`DRY_RUN=1`で、det・diagの5つのrunすべてに`PROBE_SEED=1`が渡り、fullには渡らないこと。
18. 無効化：`invalidate`が3項目だけを書き足し、ほかの項目とファイルを変えないこと。2回目は止まること。W&Bはモックで、tagの追加が呼ばれること（失敗してもledgerが書かれること）。`latest`と`--gate-full`が`invalid`のjobを無視すること。`todo2_submit.sh det`が、既存のdetのledgerがすべて`invalid`なら投入し、そうでなければ拒むこと。

### R13. 費用
- detの再投入の上限は12節のまま（2時間、4 SU）。実際の時間は、job 49822575のsacctの値で見積もる。保存の容量は1回あたり約1.2〜1.3 GB（job 49822575の実測：観測1本9.6 GB、ckpt 1本2.6 GB）で、再投入でさらに約34 GB。

## 改定1（2026-10-25 13:05 EDT、ユーザー承認、ジョブの前）：途中経過の保存の追加と、事前登録との食い違いの修正。この節は0〜14節より優先する
- 理由：メンターの返信（2026-10-25 11:44〜11:45 EDT）で、CBSの推定を各手法の1×の公開設定のrunだけで学習中に8回くらい取ることになった（checkpointから分岐させる方法。こちらの理解をメンターが承認、2026-10-25 13:09 EDTまでに）。MuonWの親のrunをB_fullにするため、保存の機能をこのTODOに入れる（12:59 EDT承認）。保存点は全体の8等分（13:04 EDT承認）。読み込んで分岐させる機能は作らない（後のTODO）。あわせて、実装のレビュー（2026-10-25 12:01 EDT）で見つかったtodo2.mdとの食い違い3点を直す。todo2.mdは改定1の内容に合わせて直した。

### R1. 保存の設定（4.1節に追加）
| 変数 | 意味 | 既定 | 確認 |
|---|---|---|---|
| `SWEEP_SAVE_STEPS` | 保存するstepの一覧（カンマ区切り） | なし（保存しない） | 1以上K以下の整数、重複なし、昇順 |
| `SWEEP_SAVE_DIR` | 保存先 | なし | `SWEEP_SAVE_STEPS`があるときは必須、既にあれば止める。`SWEEP_SAVE_STEPS`がないときに指定されたら止める |
- `track3_sweep_common.save_steps_equal(K, n)`：ceil_div(K×j, n)（j＝1〜n、整数）の一覧を返す。K＝3,250・n＝8で[407, 813, 1219, 1625, 2032, 2438, 2844, 3250]。ジョブはこの関数で一覧を作って`SWEEP_SAVE_STEPS`に渡す。

### R2. `track3_sweep36.py`への追加（3節の表に1行足す）
| 種類 | #36の行 | 変更後 |
|---|---|---|
| 後に追加 | 349 | 8字下げ（評価のifブロックの外、`if step == train_steps:`の前）で`if step in save_steps: rec.save(step, model)` |
- 310行の後の追加に`save_steps = sweep.save_steps(cfg, train_steps)`を1行足す（設定がなければ空の集合）。
- 保存はstep sの評価の後、学習の前に行う（＝s回の更新の後の状態）。step Kの保存は`break`の前に行う。
- 10節のテスト1の許す場所に「349の後」を足す。ほかの場所は変えない。

### R3. `Recorder.save(step, model)`（4.4節に追加）
- rank 0だけ。中身：`model.state_dict()`、各optimizerの`state_dict()`（作った順のリスト）、step、データの読み込み位置（shardの計画を、step回のbatchまで数えた位置：shardの番号・ファイル名・shardの中の位置`pos`）、設定（`asdict(cfg)`）、batch tokens、K、2つのコードのSHA-256、torchの版、保存した時刻。
- `<SWEEP_SAVE_DIR>/step%06d.pt`に、一時ファイルに書いてから`os.replace`で名前を変える（書きかけを残さない）。既にあれば止める。
- `metrics.jsonl`に`{"kind":"save","step","path","bytes","sha256","seconds"}`を書く。`summary.json`に保存の一覧を足す。
- 読むだけにする（tensorを書き換えない、乱数を使わない、backendの設定を変えない）。train_timeには保存の時間が入る（時計を止める処理は足さない）。時間の比べ方はsacctの経過時間で行う（決めること2）。
- 読み込む関数は作らない（テストの中で`torch.load`と`load_state_dict`を使って確かめるだけ）。

### R4. 比較スクリプトの判定（8節の変更）
- `--check-records`のとき、`<dirB>/sweep/metrics.jsonl`に`eval`・`lr`・`grad`がそれぞれ1行以上なければ、判定を`fail`にする（理由に書く）。`SWEEP_SAVE_STEPS`が設定されたrunでは、指定したstepすべての`save`の行と、そのファイルがあることも確かめ、なければ`fail`にする。
- 9.1節の比較は、`orig`対`new`と、`new`対`e25`の両方に`--check-records`を付ける。9.2節の`orig`対`new0`にも付ける（`new0`は`grad`の行がない＝`SWEEP_RECORD=0`なので、`new0`では`grad`を求めない。記録がオフのrunでは`eval`・`lr`・`save`だけを確かめる）。

### R5. ジョブ（9節の変更）
- 9.1・9.2：`new`・`e25`・`new0`に`SWEEP_SAVE_STEPS=125,250`、`SWEEP_SAVE_DIR=$RUN/ckpt`を渡す（3本とも同じにして、比べる2本の違いを1つにする）。`orig`・`origrep`には渡さない（元の#36には保存の機能がない）。
- 9.3：B_fullに`SWEEP_SAVE_STEPS`＝`save_steps_equal(3250, 8)`、`SWEEP_SAVE_DIR=$PROJECT/checkpoints/<run_id>/`を渡す。投入の前に、保存先が既にあれば止める。
- 9.4 `track3_sweep_check.py`：`SWEEP_SAVE_STEPS`が設定されたrunでは、指定したstepすべてに`save`の行とファイルがあり、ファイルのSHA-256が行の値と一致することを確かめる。
- 6.2 ledger：`save_steps`、`save_dir`、保存した各ファイルのパス・バイト数・SHA-256（`finish`で`metrics.jsonl`から読む）を足す。

### R6. テスト（10節に追加）
12. 保存点：`save_steps_equal(3250, 8)`が上の8つ、`save_steps_equal(K, n)`が整数だけで計算されること。設定の誤り（K超え、重複、昇順でない、`SWEEP_SAVE_DIR`なし・既にある、`SWEEP_SAVE_STEPS`なしで`SWEEP_SAVE_DIR`だけ）で止まること。
13. 保存：CPUの小さなmodel（`nn.Module.compile`はしなくてよい）とAdamW＋小さなoptimizerのsubclassで、何stepか進めて`Recorder.save`し、(a) 保存の前後で重み・勾配・optimizerの状態のバイト列が変わらない、(b) 新しく作ったmodelとoptimizerに`load_state_dict`すると、重みとoptimizerの状態がビット単位で一致する、(c) データの読み込み位置が、shardの計画をstep回まで数えた値と一致する、(d) 書きかけのファイルが残らない（`os.replace`の前に例外を起こしても、`step%06d.pt`ができない）。
14. 比較スクリプト：`--check-records`で、`grad`の行がない（記録オン）、指定した`save`の行がない、のどちらでも`fail`になること。`new0`（記録オフ）では`grad`を求めないこと。
15. ジョブ：`DRY_RUN=1`で、`new`・`e25`に同じ`SWEEP_SAVE_STEPS=125,250`が渡り、`orig`には渡らないこと。`full`に`407,813,1219,1625,2032,2438,2844,3250`と`$PROJECT/checkpoints/<run_id>/`が渡ること。

### R7. 費用と容量（12節に追加）
- 容量【推測：todo2_decisions F7】：1回約1.4 GB。det（3本×2回）約8 GB、B_full（8回）約11 GB。Oceanの残り370 GB（2026-10-25 10:40 EDT）。
- SUの上限は12節のまま（保存の時間は数分以内と見込む【推測】。B_fullの上限2時間に収まる）。

### R8. 14節の表の変更
| 項目 | 決めた内容 | 他の候補 |
|---|---|---|
| 4 途中経過の保存 | 保存の機能を入れる（読み込みと分岐は後のTODO）。B_fullで8点 | 今は入れない（旧）、保存も読み込みも今作る |
| 保存点 | 全体の8等分ceil(K×j÷8)、最後のstepを含む | 16点を保存して後で選ぶ、学習率が一定の区間に寄せる |

## 0. 目的と範囲
- 目的：Track 3の#36（`third_party/modded_nanogpt/track3_36_muon.py`）の写し`scripts/track3_sweep36.py`を作り、batchと学習の長さK（train_steps）、評価の間隔、記録だけを変えられるようにする。batch 1×・K＝3,250で元の#36と同じ計算になることを確かめる仕組み（観測スクリプト、比較スクリプト、ジョブ）を作る。データを103 shardまで取得するジョブを作る。
- 範囲外（作らない）：seedの設定、途中経過の保存と再開、#37・#19の写し（TODO4・5）、到達step数K*の計算（TODO3）、LR・WD・初期化・data loader・lossの和・optimizerの変更。
- specにないことが必要になったら、実装せずにチャットに報告する（CLAUDE.md 3節）。

## 1. 前提とする事実
### 1.1 #36のコード【照合済】（`track3_36_muon.py`、372行、SHA-256 `d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec`）
- 10〜11行：`sys.argv[0]`のファイルを読み、logに書く。257行：`num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1`。
- 27〜52行：data loader。shardをファイル名順に読み、46行`if pos + batch_size + 1 >= len(tokens)`で次のshardに移る（残りは捨てる）。shardがなくなると`next(file_iter)`のStopIterationがgeneratorの中でRuntimeErrorになる。
- 156行：lossは`reduction="sum"`。358〜359行：64系列のmicrobatchごとに`backward()`し、勾配は和になる。
- 182〜188行：`muon_update`は`@torch.compile`で、`grad.lerp_`で`p.grad`をその場で書き換える（勾配のノルムはoptimizerのstepの前に計算する）。
- 248〜250行：`val_tokens = 20 * 524288`、`batch_size = 8 * 64 * 1024`、`mbs = 64`。267行：`train_steps = 3250`。
- 270〜284行：初期化。`proj`を含むweight（各blockの`attn.proj`・`mlp.proj`と出力層`proj`）とbiasは0。
- 287〜293行：optimizer1＝AdamW（group 0：embed lr .7、group 1：出力層 lr .004、group 2：1次元のparameter lr .015、betas (0.8, 0.95)、eps 1e-10、wd .001、fused）、optimizer2＝Muon（blocksの2次元以上、lr .025、wd .05）。294〜298行：`initial_lr`。
- 301〜310行：`set_hparams`。`progress = step / train_steps`、30%一定→残り70%で0へ線形、warmupなし。
- 328〜329行：評価は125 stepごと、`step / train_steps >= 0.9`からは25 stepごと、と最後のstep。評価は`no_grad`で、251行で1回だけ読んだval_inputsを使う。乱数を使う処理はない。

### 1.2 TODO1の結果と仕組み【照合済】
- r1〜r3（元の#36、通常のモード）のval loss：step 125で4.58985/4.57952/4.59680、step 250で4.09567/4.09832/4.10806、step 3,250で3.27927/3.27869/3.27898（todo1.md）。通常のモードでは同じコードでも早くからずれる。
- step 0のval lossは初期化に依らずln(50,304)（出力層が0）。
- r1：sacct経過1:10:27（2.35 SU）、train_time 3,577.0秒、nvidia-smiの`memory.used`の最大36,025 MiB。
- 使い回す仕組み：`todo1_train.sbatch`（作業ディレクトリ、dataのsymlink、版とpip freezeの記録、ledger、USR1の時間切れ、nvidia-smiの記録、W&B）、`scripts/track3_ledger.py`（strict JSON、必須19項目）、`scripts/track3_log.py`（Track 3のlogの読み取り）、`scripts/track3_data_manifest.py`、`todo1_submit.sh`（投入前の表示と確認）。

### 1.3 未確認のこと
- 決定論モード（`torch.use_deterministic_algorithms(True)`）で#36が動くか（compile、bf16、SDPAのbackward）。前例は旧`scripts/train.py`だけ【参考値：2026-10-15・10-22】。
- 決定論モードで、同じコードの2回がビット単位で一致するか（Inductorの生成するkernelを含めて）。
- 観測の保存1回の大きさ（約1.4 GB【推測】）と、記録を足したことによる時間の増え方。
- trainの各shardのtoken数（約1億【推測】）。shardの計画はヘッダの実際の値から計算する。

## 2. 変えてはいけないもの【決定】
- `third_party/modded_nanogpt/`のファイル（SHA256SUMSで照合。すべてのジョブの入口で確かめる）。
- 既存の結果、ledger、W&Bのrun、`$PROJECT/data/track3/`の既存のファイル（`manifest.json`と`manifest_meta.json`を含む）。
- TODO1のスクリプトの動作（`track3_data_manifest.py`を変える場合も、引数を渡さないときの動作はTODO1と同じにする。`tests/test_todo1_track3.py`がそのまま通ること）。
- `track3_sweep36.py`の中の、3節で許した場所以外の#36の行。

## 3. `scripts/track3_sweep36.py`（#36の写し＋最小の差分）
`track3_36_muon.py`をそのまま写し、次の変更だけを加える。行番号は#36の行番号。ほかの行は1文字も変えない（10節のテスト1で確かめる）。

| 種類 | #36の行 | 変更後 |
|---|---|---|
| 後に追加 | 20 | `sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))`と`import track3_sweep_common as sweep` |
| 後に追加 | 246 | `cfg = sweep.load_config()`（4節）と`print0(sweep.config_line(cfg))`（logに`sweep_config: {json}`の1行） |
| 置き換え | 249 | `batch_size = cfg.batch_tokens` |
| 後に追加 | 250 | `plan = sweep.shard_plan("data/fineweb10B/fineweb_train_*.bin", batch_size, cfg.train_steps)`（足りなければここで止まる） |
| 置き換え | 267 | `train_steps = cfg.train_steps` |
| 後に追加 | 310 | `eval_steps = sweep.eval_steps(batch_size, train_steps, cfg.eval_tokens)`、`record_steps = sweep.record_steps(batch_size, train_steps, cfg.record_tokens)`、`rec = sweep.Recorder(cfg, optimizers, batch_size, train_steps, plan, eval_steps, record_steps, print0)` |
| 置き換え | 328〜329 | `if step in eval_steps:` |
| 後に追加 | 345 | `rec.eval(step, val_loss, training_time)` |
| 後に追加 | 357 | `log_this = step in record_steps` |
| 置き換え | 359 | `loss = model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs])`、`loss.backward()`、`if log_this: rec.microbatch(i, loss)` |
| 後に追加 | 362 | `if log_this: rec.full_batch(step)` |
| 後に追加 | 364 | `rec.lr(step)` |
| 後に追加 | 366 | `if log_this: rec.after_step(step)` |
| 後に追加 | 370 | `rec.finish()`（trialのループの中、stepのループの後） |

- インデントは#36の周りの行に合わせる。行の追加は表の場所だけ。表と違う場所に変更が必要になったら、実装せずに報告する。
- 引数は渡さない（257行の`num_trials`は1のまま）。`load_config`は`len(sys.argv) != 1`なら止める。
- 決定論モードの設定はこのファイルではしない（7節の観測スクリプトが行う）。TF32などbackendの設定もしない。

## 4. `scripts/track3_sweep_common.py`（3手法で共通の部品）
### 4.1 設定（環境変数）
| 変数 | 意味 | 既定 | 確認 |
|---|---|---|---|
| `SWEEP_BATCH_TOKENS` | batchのtoken数 | なし（必須） | 正の整数、65,536の倍数 |
| `SWEEP_TRAIN_STEPS` | K | なし（必須） | 正の整数 |
| `SWEEP_EVAL_TOKENS` | 評価の間隔（token） | 65,536,000 | 正の整数 |
| `SWEEP_RECORD_TOKENS` | 勾配などの記録の間隔（token） | 13,107,200 | 正の整数 |
| `SWEEP_RECORD` | 勾配・更新・train lossの記録（1/0） | 1 | 0か1 |
| `SWEEP_OUT` | 記録の出力先 | `<cwd>/sweep` | 既にあれば止める |
- `SWEEP_`で始まる未知の変数があれば止める（綴りの誤りを防ぐ）。
- `config_line(cfg)`：設定、このファイルと`sys.argv[0]`のファイルのSHA-256、torchの版、backendの設定（`torch.backends.cuda.matmul.allow_tf32`、`torch.backends.cudnn.allow_tf32`、`torch.get_float32_matmul_precision()`、`torch.are_deterministic_algorithms_enabled()`、`torch.backends.cudnn.benchmark`、`torch.backends.cudnn.deterministic`、環境変数`CUBLAS_WORKSPACE_CONFIG`）を1行のJSONにする。

### 4.2 評価点と記録点【決定：7-2(i)、5】
- `ceil_div(a, b)`は整数で計算する（浮動小数点を使わない）。
- `eval_steps(B, K, I)`：{0} ∪ {ceil_div(m×I, B) : m＝1、2、…、ceil_div(m×I, B)＜K} ∪ {K}。重複なし。1×（B＝524,288）・K＝3,250・I＝65,536,000では0、125、…、3,250の27点。
- `record_steps(B, K, I)`：{0} ∪ {ceil_div(m×I, B) : ＜K}。Kは含まない（step Kでは学習しない）。1×・I＝13,107,200では0、25、…、3,225。

### 4.3 shardの計画
- `shard_plan(pattern, B, K)`：`sorted(Path.cwd().glob(pattern))`（#36の40行と同じ）の各ファイルのヘッダだけを読み（magic 20240520、version 1を確かめ、token数＝header[2]）、data loaderの規則（46行）をPythonで真似てK回のbatchを数える。
  - 返す値：使うshardの数、各shardで捨てるtoken数（次のshardに移るときの`len−pos`）、捨てたtokenの合計、消費token（K×B）。
  - 足りなければ、必要なshard数と手元の数を書いて`SystemExit`で止める（学習の前）。
  - torchもCUDAも使わない（乱数の状態を変えないため）。

### 4.4 記録（`Recorder`）【決定：8、5】
- rank 0だけが書く。`SWEEP_OUT`に`metrics.jsonl`（1行1つのJSON、floatはPythonの`json`のまま＝`repr`で往復できる）と、終わりに`summary.json`を書く。`atexit`でも書きかけを書き出す（観測スクリプトが途中で止めるため）。
- `eval(step, val_loss, training_time)`：`{"kind":"eval","step","tokens":step×B,"val_loss":float(val_loss),"train_time_s"}`。
- `lr(step)`：毎step。`{"kind":"lr","step","lr":[[optimizer1の各groupのlr],[optimizer2の各groupのlr]]}`。`group["lr"]`の値をそのまま書く（式から計算しない）。
- `microbatch(i, loss)`（`SWEEP_RECORD=1`かつ記録点のstepだけ）：i＝0のとき、各param_groupについて`p.grad`の二乗和（fp32で計算）を求める（＝最初のmicrobatch、65,536 tokensの和の勾配）。すべてのiでlossの和を足す（`loss.detach()`）。
- `full_batch(step)`：各param_groupについて`p.grad`の二乗和（all_reduceの後、optimizerのstepの前）。各parameterの写し（`detach().clone()`）を取る。
- `after_step(step)`：各param_groupについて、重みの変化（今の重み−写し、fp32）のノルム。写しを捨てる。次の1行を書く：`{"kind":"grad","step","tokens":step×B,"batch_tokens":B,"first_mb_tokens":65536,"first_mb_sqsum":{group名:値},"batch_sqsum":{…},"update_norm":{…},"train_loss_first_mb":最初のmicrobatchのloss÷65,536,"train_loss_batch":lossの和÷B}`。group名は`adamw_g0`（embed）、`adamw_g1`（出力層）、`adamw_g2`（1次元）、`muon_g0`の形（optimizerの番号とgroupの番号から作る）。和の勾配の値をそのまま書き、token数で割るのは解析の側で行う（両方の量が残るように）。
- `SWEEP_RECORD=0`のとき：`microbatch`・`full_batch`・`after_step`は何もしない。`eval`・`lr`・`finish`は書く。
- `finish()`：`summary.json`に、設定、b（B÷524,288を分数の文字列で）、K、評価点と記録点の一覧、shardの計画、最終val loss（全桁）、評価点の数、val lossがすべて有限か、2つのコードのSHA-256、backendの設定、torchの版、hostname、開始・終了の時刻を書く。
- 記録は読むだけにする：modelのforwardを変えない、`muon_update`を二度呼ばない、backendの設定を変えない、乱数を使わない。
- `loss.backward()`の前後で`loss`を変数に持つのは、#36の`model(...).backward()`と同じ計算である（グラフは同じ）。

## 5. データの追加
### 5.1 `scripts/track3_data_manifest.py`の変更
- 引数を2つ足す：`--train-files N`（既定20）、`--out <path>`（既定は今と同じ`<dir>/../manifest.json`）。期待するファイルは`fineweb_val_000000.bin`と`fineweb_train_000001.bin`〜`fineweb_train_%06d.bin`（N）。
- 既定の動作（引数なし）はTODO1と同じ。既にある出力が違う内容なら上書きせずに止める動作もそのまま。`--out`のmetaは`<out>`の`.json`を`_meta.json`にした名前。

### 5.2 `experiments/exp03_track3_baseline/todo2_fetch_data.sbatch`
- `todo1_fetch_data.sbatch`と同じ形（V100、`--time=01:00:00`、上限1 SU）。違いは次だけ：`cached_fineweb10B.py 103`、manifestは`track3_data_manifest.py $DATA/fineweb10B --hf-revision <rev> --train-files 103 --out $DATA/manifest_103.json`。
- 既存の20 shardは`cached_fineweb10B.py`が飛ばす（8行目）。`manifest.json`には触れない。
- 受け入れ条件：104ファイル（val＋train 103）、ヘッダとバイト数の条件（TODO1と同じ）。Hugging Faceの版がTODO1のmanifestの版（`889765ea1f903759787add96995d81171b632d0c`）と違えば、警告をSlurmのlogに出す（止めない。既存の20 shardのSHA-256がTODO1のmanifestと一致するかも確かめて出す）。

## 6. W&Bの名前とledger
### 6.1 名前【決定：6】
- group `exp03-step4-todo2`。run_id＝`exp03-step4-todo2_muon36_<確認>_<モード>_B<batch tokens>_K<K>_j<jobid>`。
- 確認：`orig`（元の#36）、`new`（新しいコード、記録オン）、`e25`（新しいコード、評価の間隔13,107,200 tokens）、`origrep`（元の#36の2本目）、`new0`（新しいコード、`SWEEP_RECORD=0`）、`full`。モード：`det`、`prod`。64文字以内を確かめる。

### 6.2 `scripts/track3_sweep_ledger.py`（標準ライブラリだけ）
- `track3_ledger.py`の`write_ledger`・`read_ledger`・`finite_or_null`・`sha256_file`・`check_required`・`REQUIRED_AT_START`を使う（importする。`track3_ledger.py`は変えない）。
- `start`：1つのrunのledgerを`status=running`で作る（既にあれば止める）。必須19項目：

| 項目 | 値 |
|---|---|
| run_id | 6.1 |
| protocol_revision | 実行したcommit |
| role | `step4_verify` |
| method | `muon_track3_36`（TODO1と同じ） |
| horizon_ot | `sweep_K<K>` |
| global_sequences／tokens_per_update | B÷1,024／B |
| seed_role／seed | `verify`／`torch_default` |
| model_parameters | 162,354,816 |
| planned_tokens | K×B（観測のrunも同じ。止めるstepは別の項目`probe_stop_step`） |
| gpu_model／gpu_count | nvidia-smi／1 |
| estimated_gpu_hours | 決定論モードの1本0.25、B_full 1.2 |
| hard_gpu_hour_cap | `CAP_H` |
| data_manifest_hash | `manifest_103.json`のSHA-256 |
| optimizer_config_hash／lr_schedule_hash | 実行したコードのSHA-256（新しいコードは`track3_sweep36.py`と`track3_sweep_common.py`をこの順につないだバイト列のSHA-256） |
| experiment | `exp03` |
- 追加の項目：check（orig、new…）、mode（det、prod）、batch_tokens、train_steps、eval_tokens、record_tokens、record_enabled、probe_stop_step（観測のrunだけ）、code_file、code_sha256、common_sha256、job_id、retry_of、status、host、GPU、software、pip freeze、work_dir、`TORCHINDUCTOR_CACHE_DIR`、時刻、Track 3のlogのパスとSHA-256、`code_in_log_matches`（logのコード部分＝実行したファイル＋改行1つ）、最終val loss、GPUメモリの最大値（B_fullだけ）、W&Bの項目。
- `finish`：`complete`（B_fullは最後のstepのval lossがあり全て有限。観測のrunは止めるstepまでの保存がすべてそろい、`probe_meta.json`の`stopped_at`が`probe_stop_step`）、`diverged`、`stopped_cap`、`failed`。

### 6.3 `scripts/upload_track3_sweep_wandb.py <ledger>`
- `upload_track3_wandb.py`と同じ規則（run id＝run_id、`resume="allow"`、`wandb_status=ok`なら登録しない、失敗は学習の失敗にしない）。group・job_type（`step4_verify`）はledgerから。
- history：評価（x軸step、tokensも）、各groupのlr（毎step）、記録点の量。summary：最終val loss、消費token、捨てたtoken、状態。artifact：Track 3のlog、`metrics.jsonl`、`summary.json`（観測のrunは`probe_meta.json`）、`pip_freeze.txt`、比較の結果（8節、newとe25のrunに添付）。

## 7. `scripts/track3_probe.py`（観測スクリプト）【決定：2】
- 起動：`torchrun --standalone --nproc_per_node=1 <repo>/scripts/track3_probe.py`。設定は環境変数：`PROBE_TARGET`（実行するコードの絶対パス）、`PROBE_STEPS`（既定`0,1,2,3,10,50,125,250`）、`PROBE_STOP`（既定250、`PROBE_STEPS`の最大と一致すること）、`PROBE_OUT`（既にあれば止める）、`PROBE_DETERMINISTIC`（1/0）。
- 手順：
  1. `PROBE_DETERMINISTIC=1`なら、`CUBLAS_WORKSPACE_CONFIG`が`:4096:8`であることを確かめ（sbatchがプロセスの前に設定する。違えば止める）、`torch.use_deterministic_algorithms(True, warn_only=False)`を呼ぶ。TF32・cudnnの設定は変えない。
  2. `torch.optim.Optimizer.__init__`を包み（元の`__init__`を先に呼ぶ）、作られたoptimizerを作られた順に記録する。
  3. `torch.optim.optimizer.register_optimizer_step_pre_hook`でglobalなstep前のhookを登録する。hookは、1 stepの中で記録した順（#36ではAdamW→Muon）にちょうど1回ずつ呼ばれることをassertし、最初のoptimizerの呼び出しの回数をs（それまでの更新の回数）として数える。
  4. sが`PROBE_STEPS`に入っていれば、最初のoptimizerのstepの直前に保存する：全optimizerの全param_groupの全parameter（optimizerの順、groupの順、parameterの順）と、その状態（`state[p]`のすべての項目。tensorも数値も）、各groupの設定（`params`以外のすべての項目）。`detach().cpu().clone()`して`torch.save`で`PROBE_OUT/s%06d.pt`に書く。形・dtypeも保存する。
  5. sが`PROBE_STOP`になったら、保存の後、`probe_meta.json`（対象のパスとSHA-256、保存したs、決定論モード、backendの設定、torchの版、hostname、`stopped_at`）を書き、`dist`が初期化されていれば`dist.destroy_process_group()`を呼んでから`SystemExit(0)`で止める。
  6. `sys.argv = [PROBE_TARGET]`にしてから`runpy.run_path(PROBE_TARGET, run_name="__main__")`で実行する（#36は`sys.argv[0]`を読み、257行は`sys.argv[-1]`を読むため、ほかの引数を残さない）。
- 保存は読むだけ（tensorを書き換えない、乱数を使わない）。

## 8. `scripts/track3_probe_compare.py <dirA> <dirB> --out <json>`
- 両方の`s*.pt`の集合が同じであること。各sで、tensorの数・形・dtypeが同じで、バイト列が同じ（`view(torch.uint8)`して`torch.equal`。NaNも区別できる）であること。数値の項目は`==`。s＝0で全groupの設定（`params`以外）が同じであること。
- 両方の作業ディレクトリのTrack 3のlogから、共通のstepのval lossの行（5桁の文字列）が同じであること。
- 出力JSON：判定（`pass`／`fail`）、最初に違ったsとtensorの位置（optimizer・group・parameterの番号と形）、違ったtensorの数、そのtensorの最大の絶対差、val lossの比較、入力のSHA-256。exit 0は一致、1は不一致。
- 新しいコードのrunについて、`metrics.jsonl`に`eval`・`lr`・`grad`の各種類が1回以上あること（記録の処理が窓の中で動いたこと）も確かめて出力する（`--check-records`のとき）。

## 9. ジョブ
共通（`todo1_train.sbatch`と同じ）：GPU-shared、`--gpus=h100-80:1`、`--no-requeue`、`--signal=B:USR1@300`、`--output=logs/%x-%j.out`。作業ツリーがきれい、SHA256SUMS、`manifest_103.json`の存在、`CAP_H`の一致を確かめる。版とpip freezeを記録する。runごとに作業ディレクトリ`$PROJECT/runs/exp03/<ジョブ名>_j<jobid>/<check>_<mode>/`を作り、`data/fineweb10B`を`$PROJECT/data/track3/fineweb10B`へのsymlinkにする。runごとに`TORCHINDUCTOR_CACHE_DIR`と`TRITON_CACHE_DIR`をその作業ディレクトリの中の新しい場所にする。`DRY_RUN=1`では確認とコマンドの表示だけ。

### 9.1 `todo2_det.sbatch det`（決定論モード、`CAP_H=2`）
- `export CUBLAS_WORKSPACE_CONFIG=:4096:8`（プロセスの前）。順に3本：
  1. `orig`：`PROBE_TARGET=<repo>/third_party/modded_nanogpt/track3_36_muon.py`
  2. `new`：`PROBE_TARGET=<repo>/scripts/track3_sweep36.py`、`SWEEP_BATCH_TOKENS=524288`、`SWEEP_TRAIN_STEPS=3250`、`SWEEP_RECORD=1`
  3. `e25`：2と同じで`SWEEP_EVAL_TOKENS=13107200`
- どれも`PROBE_DETERMINISTIC=1`、`PROBE_STEPS`・`PROBE_STOP`は既定。1本が`complete`でなければ、残りを始めずに止める（作らなかったrunのledgerは作らない）。
- 3本の後：`track3_probe_compare.py orig new --check-records`と`new e25`を実行し、`$WORK/compare_orig_new.json`、`$WORK/compare_new_e25.json`に書く。各runのledgerの`finish`とW&Bの登録。

### 9.2 `todo2_det.sbatch diag`（合わなかったとき、`CAP_H=2`）
- 9.1と同じ設定で、`origrep`（元の#36の2本目）と`new0`（新しいコード、`SWEEP_RECORD=0`）。比較：`orig`（9.1のジョブのもの。`--ref-job <jobid>`で指定）対`origrep`、`orig`対`new0`。

### 9.3 `todo2_full.sbatch`（通常のモード、`CAP_H=2`）
- 観測スクリプトを使わず、TODO1と同じ起動：`torchrun --standalone --nproc_per_node=1 <repo>/scripts/track3_sweep36.py`、`SWEEP_BATCH_TOKENS=524288`、`SWEEP_TRAIN_STEPS=3250`、`SWEEP_RECORD=1`。`CUBLAS_WORKSPACE_CONFIG`は設定しない。
- nvidia-smiの30秒ごとの記録（TODO1と同じ）、USR1の時間切れ、ledger、W&B。終わったら`scripts/track3_sweep_check.py <SWEEP_OUT>`（9.4）を実行し、結果を`$WORK/sweep_check.json`に書く。

### 9.4 `scripts/track3_sweep_check.py <sweepの出力> [--ref-lr 36]`（標準ライブラリだけ。TODO3以降の全runでも使う）
- lr：毎stepの記録が、#36の式（`progress = step / K`、`if progress < 1 - 0.7: eta = 1.0 else: eta = (1 - progress) / 0.7`、`lr = initial_lr * eta`、#36の計算の順のまま）と全stepで`==`。`initial_lr`は#36の値（.7、.004、.015、.025）。
- 評価点が4.2の規則どおり、step 0〜K−1のlrの記録がちょうどK個、val lossがすべて有限、消費token＝K×B。
- exit 0は合格、1は不合格（理由を出力）。

### 9.5 `todo2_submit.sh <stage>`（ログインノード、`todo1_submit.sh`と同じ表示と確認）
- `data`：5.2。`det`：9.1。`diag --ref-job <jobid>`：9.2。`full`：9.3。`full`は、`det`の最新のジョブの`compare_orig_new.json`と`compare_new_e25.json`がどちらも`pass`のときだけ投入する（`todo2_check.py --gate-full`、標準ライブラリだけ）。`retry <stage>`：ジョブが最後まで終わらなかったときだけ（値を見て再投入しない）。
- 表示：`git status`、`squeue -u $USER`、`exp03-todo2-`で始まるジョブのsacctの使用済みSU、投入するジョブの上限、費用の表。「すべてのTODO2のジョブが終わるまでBridges-2でpullしない」の注意。

## 10. テスト：`tests/test_todo2_sweep.py`（CPU、ネットワークなし）
1. 差分：`difflib`で`track3_36_muon.py`と`track3_sweep36.py`を行ごとに比べ、消えた・置き換わった#36の行が3節の表（249、267、328、329、359）とちょうど一致し、追加が表の場所（20、246、250、310、345、357、359、362、364、366、370の後）にしかないこと。data loader（27〜52行）、model（55〜156行）、optimizer（159〜213行）、`val_tokens`・`mbs`（248、250行）、初期化（269〜298行）、`set_hparams`（300〜310行）が同じであること。全体のunified diffを`experiments/exp03_track3_baseline/results/todo2_diff_36.txt`に書き出す（レビュー用、テストのたびに同じ内容）。
2. 評価点・記録点：1×・K＝3,250で評価27点（0、125、…、3,250）、記録130点（0、25、…、3,225）。2×（B＝1,048,576）・K＝1,600で評価点が63、125、188、250、…。4×・K＝800で32、63、94、125、…。1/4×・K＝12,900で500ごと＋12,900。重複なし、昇順、Kを含む（評価）・含まない（記録）。整数だけで計算していること（大きなmでも誤差がない）。
3. shardの計画：合成したヘッダのファイルで、#36の46〜47行のgeneratorをそのまま写したPythonの数え上げと、使うshard数・捨てたtokenが一致すること。1億tokensのshardで、B＝524,288のとき1 shardで捨てるtokenが385,280、B＝262,144で123,136。足りないときに学習の前に止まること。
4. 設定：必須の変数がない、65,536の倍数でない、未知の`SWEEP_`の変数がある、`sys.argv`に余分な引数がある、`SWEEP_OUT`が既にある、のどれでも止まること。
5. lrの確認：`track3_sweep_check.py`が、#36の式どおりの記録で合格、1つの値を1 ulpずらすと不合格になること。K＝3,250、800、12,900で。
6. 記録：CPUの小さなmodelで`Recorder`を動かし、`SWEEP_RECORD=0`で`grad`の行が出ないこと、`microbatch`のi＝0の二乗和が最初のmicrobatchだけの勾配の値と一致すること、記録の前後で重み・勾配・optimizerの状態が1ビットも変わらないこと。
7. 観測スクリプト：CPUの小さな対象スクリプト（AdamWと`torch.optim.Optimizer`の小さなsubclassの2つ、`dist`なし）で、指定したsで保存され、`PROBE_STOP`で止まり、`sys.argv`が`[対象]`になっていること。1 stepの中の呼び出しの順が違うとassertで止まること。
8. 比較スクリプト：同じ保存で`pass`、1ビット変えたtensorで`fail`と位置が出ること、groupの設定が違うと`fail`、val lossの行が違うと`fail`。
9. ledger：必須項目、run_idの形と64文字以内、strict JSON、既にあれば止まる。
10. manifest：`--train-files 103`で104ファイルを期待すること、引数なしでTODO1と同じ動作（`tests/test_todo1_track3.py`も通ること）。
11. ジョブ：`bash -n`。偽の`nvidia-smi`・`squeue`・`sbatch`・`torchrun`で`DRY_RUN=1`を走らせ、`det`で`CUBLAS_WORKSPACE_CONFIG=:4096:8`がプロセスの前に設定され、runごとに`TORCHINDUCTOR_CACHE_DIR`が違い、`new`・`e25`の`SWEEP_`の値が正しいこと。`full`で観測スクリプトを使わず`CUBLAS_WORKSPACE_CONFIG`を設定しないこと。`todo2_submit.sh full`が、比較の結果が`pass`でなければ投入しないこと。

## 11. 記録の文書（このブランチに含める）
- `experiments/exp03_track3_baseline/todo/todo2.md`：チャットのClaudeの下書き（`logs/drafts_2026-10-25/todo2rev_1110/todo2.md`）をそのまま写す。
- `specs/exp03/10-2_todo2rev_sweep36.md`：このspecをそのまま写す。
- `experiments/exp03_track3_baseline/README.md`：TODOの節の項目2〜8を次に置き換え、節の最後に改定の注記を足す。「目的」「決定事項」の節の先頭に注記を1行足す（本文は消さない）。

```
- [ ] 2. （改）#36の写しでbatchと学習の長さKを変えられるコードを作り、batch 1×・K＝3,250で元の#36と同じ計算になることを確かめる。データを103 shardまで取得する。事前登録：[todo/todo2.md](todo/todo2.md)
- [ ] 3. #36（MuonW）のbatch別の到達step数K*を測る（固定レシピ、batch 524,288 tokensの1/4〜4倍、目標val loss 3.28）
- [ ] 4. #37（MuonH）を1×で再現し、batch別の到達step数K*を測る
- [ ] 5. #19（KL-SOAP-H）を1×で再現し、batch別の到達step数K*を測る
- [ ] 6. 図A（横軸batch、縦軸3.28に達するstep数）と数表を作り、長沼さんに報告する

2026-10-25改定：旧TODO2〜8（記録・途中経過の保存・seedの追加、SOAP-WとKL-SOAP-Wの組み込み、Dangらの再現、LR・WD・scheduleの調整、3 seedでの確定）は、長沼さんの指示（2026-10-24夜：#36を基準に固定し、KL-SOAPやMuonHを1つずつ比べ、共通のval lossに達するstep数をbatch別に測る。独自にLR・WDの探索を広げない）と、手順4の計画（2026-10-25 10:14 EDT承認）で置き換えた。
```
  - 「目的」と「決定事項」の節の先頭に置く注記：`（2026-10-25注記：この節のLR・WDの調整と、SOAP-W・KL-SOAP-Wを主に調べる方針は、長沼さんの指示（2026-10-24夜）で置き換えた。現在の計画はTODOの節を参照。）`
  - 「名前」の節のW&Bの行に足す：`、手順4（TODO2以降）はgroup exp03-step4-todo<N>（CLAUDE.md 5節）`
- `CLAUDE.md` 5節：TODO1の例外の段落の後に、次の段落を足す。

```
Exception for exp03 step 4 (batch sweep from TODO2 on, decided 2026-10-25, spec 10-2): the W&B group is `exp03-step4-todo<N>`; TODO2 runs are named `exp03-step4-todo2_muon36_<check>_<mode>_B<batch tokens>_K<steps>_j<jobid>` (`<check>`: orig, new, e25, origrep, new0, full; `<mode>`: det, prod). TODO3 onward keep `<method>`, `B<batch tokens>` and `K<steps>` and state the rest in their spec.
```
- notebookのsetup節（CLAUDE.md 4.1）は、チャットのClaudeが下書きし、ユーザーが同じcommitに入れる。

## 12. 費用【決定】
| ジョブ | 上限（時間） | 上限（SU） | 見込み（SU） |
|---|---|---|---|
| データ取得（V100） | 1 | 1 | 0.1未満【推測】 |
| det（H100、3本） | 2 | 4 | 約1.6【推測】 |
| full（H100） | 2 | 4 | 約2.4【推測】 |
| diag（合わなかったときだけ） | 2 | 4 | 約1【推測】 |
| 合計 | | 13 | 約4〜5 |

## 13. 作業の順序と受け入れ条件
1. Claude Code（Mac）：ブランチ`feat/10-2-todo2rev-sweep36`を`main`（`b3b69d6`）から作り、3〜11節を実装する。
2. Claude Code：`pytest tests/test_todo2_sweep.py tests/test_todo1_track3.py -q`を走らせ、出力全体と`results/todo2_diff_36.txt`の全文をチャットに報告する。commitはしない（ユーザーがレビューの後に行う）。
3. チャットのClaude：レビュー（CLAUDE.md 2節の手順4）。specとtodo2.mdに合っているか、`todo2_diff_36.txt`に表の外の変更がないか。
4. ユーザー：commit、`git merge --no-ff`、push。notebookのsetup節も同じcommitに入れる。
5. ユーザー（Bridges-2）：実行中のジョブがないことを確かめてpull。ジョブを投入する前に、メンターの指示からずれていないかを確かめる（ユーザーの依頼。チャットのClaudeが知らせる）。
6. ユーザー：`todo2_submit.sh data`→（manifestを確かめる）→`det`→（比較が`pass`なら）`full`。合わなければ`diag`の前にチャットで原因を切り分ける。
7. すべて終わったら、結果をtodo2.mdの結果の節に書く（チャットのClaudeが下書きする）。ここまでBridges-2ではpullしない。

受け入れ条件（手順3で確かめる）：
- 2節が守られている。3節の表の外に#36の変更がない（テスト1）。
- 10節のテストと`tests/test_todo1_track3.py`がすべて通る。
- 判定がtodo2.mdの合格基準と一致し、それ以外の判定を足していない。

## 14. 決めたこと（2026-10-25、詳細は`claude/todo2rev_decisions_2026-10-25.md`）
| 項目 | 決めた内容 | 他の候補 |
|---|---|---|
| 1 ファイルの形 | 記録ごとの最小の差分の写し＋共通の部品 | presetで選ぶ1ファイル、今3手法とも作る |
| 2 確かめ方 | 決定論モードで8時点のビット一致＋lrの毎stepの記録と自動check＋B_full | B_fullなし、決定論モードで3,250 stepまで、通常のモードの統計だけ |
| 3 seed | 足さない（`torch_default`） | 指定できるが既定では呼ばない |
| 4 途中経過の保存 | 今は入れない | 保存だけ入れる |
| 5 記録の間隔 | 13,107,200 tokensごと | 毎step、125 stepごと |
| 6 名前 | 6.1 | — |
| 7 評価点 | 65,536,000 tokensの倍数に初めて達したstep＋最後 | 67,108,864 tokensに変える |
| B_fullの使い道 | TODO3の1×・K＝3,250の4本目の点 | 使わない |
