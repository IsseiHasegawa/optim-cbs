# spec 16-3：TODO14（Figure C）Anvilの本番のjob・記録の道具・状態の道具（2026-12-06）

- 状態：承認（ユーザー、2026-12-06 14:40 EST）。改め1（17節。`ramp`のstep数の扱い）はユーザーが2026-12-06 18:20 ESTに承認した。改め2（17節。状態の道具のsacctの範囲）はユーザーが2026-12-06 20:12 ESTに承認した。決めることの記録は`experiments/exp03_track3_baseline/todo/todo14_design/spec16-3_decisions_2026-12-06.md`（D1〜D11。2026-12-06 14:08〜14:32 ESTにユーザーが承認）。15節の項目（E1〜E13）は、このspecを書くときにチャットのClaudeが決め、specの承認とともにユーザーが承認した【決定】。E3はD4の4の最後の条件を改める。改め3（17節。`row_1x`の2つの鍵を写さない、`run-finish --recover`）はユーザーが2026-12-07 17:30 ESTに承認した。
- 背景：TODO14（Figure C）の事前登録（`experiments/exp03_track3_baseline/todo/todo14.md`、commit `1d6c1c2`）の20節は、本番の道具をspec 16-xで作るとした。起動の道具（spec 16-1）とDeltaAIの確かめのjob（spec 16-2。job 3734929で確かめ1〜6がすべて合格）はmainにある。このspecは、spec 16-1の10節が16-3に回したもの（jobごとの短い確かめのstep数、記録の道具、状態の道具、Anvilのjob、lossを閉じる方法）を作る。
- 前提：main `61130ed`（または、その後のnotebookだけのcommitを足したmain）から枝を切る。
- 読者：Claude Code（実装）、チャットのClaude（コードのレビュー、CLAUDE.md 2節の手順4）、ユーザー（投入と記録）。
- 使われる場面：Anvilの保守が終わり、16-4の投入の道具ができた後、Figure Cの本番のrunを1本ずつjobにして走らせる。jobは、Anvilのnodeで短い確かめをしてから本番を走らせ、lossを閉じたまま記録を残す。状態の道具で、lossを開かずに、計画したrunがすべて終わるまで進み具合と費用を見る。
- 避けたい失敗：
  1. lossの値（最終・途中・train loss）、Aの推定値、計画の値と計画のファイルのSHA-256が、開いてよいファイル・画面・Slurmの標準出力・W&Bに出ること（todo14.md 10節）。
  2. 本番のrunが、短い確かめに通らないまま始まること（todo14.md 11節）。
  3. 状態（完了・失敗・発散・時間切れ）を決めるためにlossを開くこと。
  4. 起動の道具・plainの道具（DeltaAIで確かめた版）を変えて、確かめた物と本番で使う物が食い違うこと。
  5. 段階2・3の道具やledgerと混ざること（同じ`$PROJECT/ledger/runs`を使う）。
- ラベル：【決定】事前登録・決めることの記録・spec 16-1・16-2で決まっている、【確認】コード・記録で確かめた事実、【計算】、【推論】、【推測】、【未確認】。

## 0. 作るもの（D1）
1. `scripts/track3_figc_ledger.py`：記録の道具（7節）。状態の道具はこの道具の`status`（7-9）。
2. `experiments/exp03_track3_baseline/todo14_anvil_run.sbatch`：Anvilの本番のjob（11節）。
3. `tests/test_figc_ledger.py`：CPUだけのテスト（12節）。
4. このspec（`specs/exp03/16-3_figc_anvil.md`）。
5. 決めることの記録`experiments/exp03_track3_baseline/todo/todo14_design/spec16-3_decisions_2026-12-06.md`（チャットのClaudeが渡すファイルをそのまま入れる）。
6. 既存のファイルで変えるのは、CLAUDE.md 5節のTODO14の行だけ（2-4の文に置き換える）。
- 既存のファイルはほかに1つも変えない。特に`scripts/track3_figc_launch.py`・`scripts/track3_figc_common.py`・`scripts/track3_figc_plain.py`・`scripts/track3_figc_dcheck.py`は、DeltaAIの確かめのjob 3734929で走った版（main `352c12d`。`61130ed`でも同じ）のまま使う。新しい関数が要れば新しいファイル（1）に置き、既存の関数は読み込んで使う（写さない）。
- 作業の場所：Macの`/Users/issei/Documents/soap-cbs-figc`。枝は`feat/16-3-figc-anvil`。mainへの`--no-ff`のmergeは、手順4が通った後に行う。
- GPUでは走らせない。jobを出さない。jobファイルを書く道具・`sbatch`を呼ぶ道具は作らない（16-4）。

## 1. 前提（確かめた事実。main `61130ed`）
- 起動の道具（spec 16-1、`track3_figc_launch.py`）：
  - run file（`figc-run/1`）1つで1本のrunを起動する。欄は`schema`・`purpose`・`run_id`・`cond`・`level`・`mult`・`seed`・`tokens`・`steps`・`batch_tokens`・`plan_path`・`plan_key`・`replay_points`・`start_shard`・`run_dir`・`check`（`track3_figc_common.RUN_FIELDS`、54〜55行）。`run_dir`は起動の時点であるフォルダで、`sweep`などをまだ含まないこと（`load_run`、449行〜）。
  - `figc_launch.json`は始め（`status: "running"`）と終わりにだけ書く（spec 16-1 6-1の5・11、`_rewrite_record` 166〜173・241行）。終わり方は`finished`（0）、`stopped_at`（0）、`nonfinite`（3、`nonfinite_step`を記録）、`mismatch`（4）、`copy_exit`（写しの`SystemExit`のコード）、`error`（1）。run fileか環境の拒みは終了コード2で何も作らない（`outcome`、255〜266行）。
  - 記録する欄に`init_weights_sha256`（188行）、`state_sha256`（`{model, optimizers, all}`、216行。`state_hash`のとき）がある。`figc_evals.json`は`{eval_steps, n}`。
  - 評価の差し替えは、元の点に加えて125の倍数のstepを評価の点にする（`wrap_eval_due`、`EVAL_EVERY`＝125）。
  - 環境に`MUONH_*`・`SWEEP_*`・`TORCHINDUCTOR_CACHE_DIR`・`TRITON_CACHE_DIR`があれば拒む。`check.deterministic`なら`CUBLAS_WORKSPACE_CONFIG`が`:4096:8`、そうでなければ（本番を含む）`CUBLAS_WORKSPACE_CONFIG`がないこと（spec 16-1 6-1の3）。
- 共通の道具（`track3_figc_common.py`）：torchを読み込むのは関数の中だけ（243・267行）。`load_run`、`copy_env(run)`（297行）、`bbar`・`bbar_int`・`bbar_values`（87〜128行）、`sha256_file`、`dumps_guarded`（名前に`loss`を含む鍵と`plan_sha256`を、入れ子まで拒む）、`dumps_closed`（名前に`loss`を含む鍵を拒む）（347〜371行）。`STAGE3_CONDS`＝`adapt`・`ramp`・`bbar`・`replay`（34行）、`COPIES`（37行）。
- plainの道具（spec 16-2、`track3_figc_plain.py`）：ファイル`figc-plain/1`の欄は`schema`・`stage`・`env`・`seed`・`run_dir`・`stop_at`・`state_hash`・`save_at`・`deterministic`・`made_from`（34行）。`made_from`はnullか`{run_file, sha256}`（129〜136行）。`load_plain`（139行）。記録`figc_plain.json`は`status`・`stop_step`・`state_sha256`・`exit_code`などを持ち、初期重みのハッシュを持たない。
- DeltaAIの確かめのjob 3734929（main `352c12d`）：確かめ1（起動の道具とplainの状態のハッシュの一致を含む。`track3_figc_dcheck.py` 662行）・4・5・6が合格した。状態のハッシュは、別のprocessで走った2本のrunの間で比べられる【確認：Slurmの標準出力、`results/todo14_dcheck.json`】。
- 段階3の写し（`track3_sweep37_adapt.py`）：`driver.after_step(step, read, …)`の`read`は、そのstepのbatchを読む前のtoken数（466〜470行）。よって`s3_steps.jsonl`のstep sの行の`read`は、step sの境目の`read`（評価の点を決める値）と同じ。元の評価の点は`TokenPoints`で、`read`が0か、65,536,000の倍数以上になった最初の境目（`track3_muonh_s3.py` 434〜450行、`EVAL_TOKENS` 58行）。
- 段階2の写しの`summary.json`（`track3_sweep_common.Recorder.summary`、398〜408行）：`train_steps`は計画のK（実際のstep数ではない）、`last_eval_step`、`finished`、`val_loss_all_finite`、`final_val_loss`など。`track3_sweep_common`はtorchを最上段で読み込む（37行）ので、記録の道具はこれを読み込まない。
- 段階3の写しの閉じるファイルは`CLOSED_FILES_S3`（`track3_muonh_s3.py` 89行）、開いてよい欄は`OPEN_KEYS_S3`（94〜109行。`final_val_loss`を含む）。`S3.T_STEP`（68行）はjob 50010779の表。
- 既存のledgerの読み込み（`track3_sweep_ledger.load_all`・`load_all3`、`track3_muonh_ledger.load_all`、`track3_muonh_s3_ledger.load_all`・`load_runs`）は、どれも自分のW&B groupの接頭辞のファイルだけを読む。既存の状態は`running`・`complete`・`diverged`・`stopped_cap`・`failed`（`track3_ledger.STATUSES`）、protocol 13.2の必要な欄は`track3_ledger.REQUIRED_AT_START`の19欄と`check_required`、無効の印は`invalid: true`。`MODEL_PARAMETERS`は`track3_sweep_ledger`にある。
- 段階3のAnvilのjob（`todo9_s3_anvil.sbatch` 1〜140行）：sbatchの行と期待値の区画、環境の確かめ、USR1の扱い（10節で写す）。DeltaAIの確かめのjob（`todo14_deltaai_check.sbatch`）：`third_party`とデータの確かめ、時間の上限の確かめ（172〜200行）、run dirの`data/fineweb10B`のlink（`track3_figc_dcheck.py` 200〜201行）。
- DeltaAIでの実測（job 3734929、Slurmの標準出力の時刻。計算 run `run_3v9w6ve7k054zar3a9ng7gnesp`・`run_yh52vdeyeeqg9jk4qctafrwpta`）：決定論のモードで300 stepのsub-runは1/4×で214〜265秒、4×で1,875〜1,904秒。直線を当てると起動など約126秒＋1 stepあたり2.80×10⁻⁶秒×batch（H100の決定論でない表の約1.37倍）。AnvilのH100の決定論のモードの速さは【未確認】。

## 2. 名前（D2）
### 2-1. 規則
- `<level>`はrun fileの`level`（例：`0929`）、`<seed>`は`seed`、`<shift>`は`start_shard`（0でないときだけ付ける）。
- `<B>`：`q`・`x1`・`big2`・`big4`はrun fileの`batch_tokens`。`bbar`は`bbar_int(tokens, steps)`（spec 16-1 4-2）。`adapt`・`ramp`・`replay`は131072。
- `<K>`：`steps`（S_A）。`adapt`には付けない。
- `unit`＝`<cond>-mu<level>-s<seed>[-k<shift>][-r<rerun>]`（`-r<rerun>`は`rerun`が1以上のとき）。
- job名＝`exp03-todo14-<unit>`。
- run名の幹＝`exp03-step8-figc_<cond>_mu<level>_s<seed>[_k<shift>]_B<B>[_K<K>]`。`run_id`＝幹＋`_j<jobid>`。走らせ直しでもrun名に`-r`は付けない（job idで分かれる）。
- 例：`exp03-todo14-adapt-mu0929-s211`、`exp03-step8-figc_adapt_mu0929_s211_B131072_j<jobid>`、`exp03-step8-figc_x1_mu0975_s307_B524288_K<S_A>_j<jobid>`、`exp03-todo14-bbar-mu0929-s809-k25-r1`。

### 2-2. 関数
- 記録の道具に`names(run, rerun, job_id=None)`を置く。`run`はjobファイルの`run`（dict）。戻り値は`unit`・`job_name`・`run_stem`・`run_id`（`job_id`がNoneなら`run_id`はNone）。16-4もこの関数を読み込んで使う。

### 2-3. ほかの名前
- W&B group `exp03-step8-figc`、W&B run名＝`run_id`、`job_type`＝ledgerの`role`（10節。送るのは16-5）。
- ledgerの`role`は`step8_figc_<cond>`、`start_shard`が0でなければ`step8_figc_<cond>_shift`。

### 2-4. CLAUDE.md 5節の書き換え
- 5節のTODO14の行の最後の文「The ledger `method`, `<unit>` and the remaining details are fixed in spec 16-x.」を、次の文に置き換える（ほかの文は変えない）：
  - 「Spec 16-3 (decided 2026-12-06) fixes the rest: the ledger `method` is `muonh_figc`; `<unit>` is `<cond>-mu<level>-s<seed>[-k<shift>][-r<n>]` (`-r<n>` for the n-th rerun); `<batch tokens>` is the batch of q, x1, big2 and big4, b̄_int for bbar, and 131072 for adapt, ramp and replay; adapt runs have no `_K<steps>` (S_A is their result); Figure C's job files are `$PROJECT/runs/exp03/figc/jobs/<unit>.json`, its job directories `$PROJECT/runs/exp03/figc/<job name>_j<jobid>/`, and its closed records `$PROJECT/ledger/figc_closed/<run_id>.json`.」

## 3. jobファイル（D3）
- 置き場所：`$PROJECT/runs/exp03/figc/jobs/<unit>.json`。書くのは16-4の投入の道具で、新しいファイルにだけ書く。開いてよいファイル（loss・計画の値・計画のファイルのSHA-256を含まない）。
- 欄（`schema`は`"figc-job/1"`。ほかの欄があれば拒む。欠けても拒む）：

| 欄 | 型 | 規則 |
|---|---|---|
| `schema` | 文字列 | `"figc-job/1"` |
| `unit` | 文字列 | `names(run, rerun)["unit"]`と同じ |
| `rerun` | 整数 | 0以上（boolは拒む） |
| `retry_of` | 文字列か`null` | `rerun`が0ならnull。1以上なら、`exp03-step8-figc_`で始まり`_j<数字>`で終わる文字列 |
| `retry_reason` | 文字列か`null` | `rerun`が0ならnull。1以上なら`"infrastructure"`か`"our_setting"` |
| `run` | object | spec 16-1のrun fileの中身。`purpose`は`"production"`、`check`はnull、`run_id`と`run_dir`はnull。ほかはspec 16-1 3節の規則（7-2で確かめる） |
| `short_check` | object | `{"steps": 整数, "partner": "plain"か"eval_off"}`。5-1の規則と同じ |
| `time` | object | `{"e_run_s": 整数, "cap_run_s": 整数, "e_chk_s": 整数, "cap_chk_s": 整数, "limit_s": 整数}`。6節の式と同じ |
| `submission` | object | `commit`（40桁の小文字の16進）を含む。ほかの欄は16-4が決め、16-3の道具はledgerにそのまま写す（`dumps_guarded`を通ること） |

- sbatchには`--export=ALL,FIGC_JOB_FILE,FIGC_JOB_SHA256,SUBMIT_COMMIT`で渡す。jobは、jobファイルのSHA-256が`FIGC_JOB_SHA256`と同じこと、`submission.commit`が`SUBMIT_COMMIT`と同じことを確かめてから使う。

## 4. run fileを作る（`make-runs`、D3・D4）
- job dir（11-6）の中に、新しいファイルにだけ書く（どれかがあれば何も作らずに止まる）：
  1. `run.json`（本番）：`run`に`run_id`（`names(…, job_id)["run_id"]`）と`run_dir`（`<job dir>/run`）を入れたもの。`purpose`は`"production"`、`check`はnull。
  2. `check_launch.json`（短い確かめの、起動の道具の側）：`run`に`run_id`はnull、`run_dir`は`<job dir>/check_launch`、`purpose`は`"check"`、`check`は`{"stop_at": N, "state_hash": true, "save_at": [], "patches_off": [], "deterministic": true}`（Nは`short_check.steps`）。
  3. `check_partner.json`（相手）：
     - `partner`が`plain`：plainの道具のファイル。`schema` `"figc-plain/1"`、`stage`（`run.cond`が`STAGE3_CONDS`なら3、ほかは2）、`env`＝`copy_env`の値（`check_launch.json`と同じ中身で`run_dir`だけを`<job dir>/check_partner`にしたrunを`load_run`に通して渡す。plainの`check_env_field`の規則どおり、`SWEEP_OUT`・`TORCHINDUCTOR_CACHE_DIR`・`TRITON_CACHE_DIR`は`<job dir>/check_partner`の下になる）、`seed`＝`run.seed`、`run_dir`＝`<job dir>/check_partner`、`stop_at` N、`state_hash` true、`save_at` []、`deterministic` true、`made_from`＝`{"run_file": <check_launch.jsonの絶対path>, "sha256": <そのSHA-256>}`。
     - `partner`が`eval_off`：`check_launch.json`と同じで、`run_dir`は`<job dir>/check_partner`、`check.patches_off`は`["eval"]`。
- 3つのrun dir（`run/`・`check_launch/`・`check_partner/`）を作り、それぞれに`data/fineweb10B`（`--data`で渡したフォルダへのsymlink。spec 16-2と同じ作り方）を置く。
- 書いた後、`run.json`と`check_launch.json`を`load_run`、plainのファイルを`load_plain`、`eval_off`のファイルを`load_run`に通す。通らなければ止まる（jobはGPUを使う前に終わる）。
- 画面には、3つのファイルのpathとSHA-256、N、相手だけを出す。

## 5. 短い確かめ（D4）
### 5-1. Nと相手
| cond | `start_shard` | N | 相手 |
|---|---|---|---|
| `q`・`adapt`・`ramp` | 0 | 150 | `plain` |
| `x1`・`big2`・`big4` | 0 | 25 | `plain` |
| `bbar`・`replay` | 0 | 150 | `eval_off` |
| `adapt`・`bbar`・`replay` | 0でない | 150 | `eval_off` |
- 25にする理由：段階2の写しの1×・2×・4×では、元の評価の点がすでに125 stepごとの点をすべて含み、起動の道具が足す評価は0個【計算】。
- ずらしの組を`eval_off`にする理由：変えていない写しはshard kから読めない。決定7-3aの目的（評価を足しても学習の計算が変わらないこと）は、評価の差し替えだけを外した起動で満たせる。ずらしの差し替えそのものはDeltaAIの確かめ6で確かめた（D4、事前登録の文が決めていない場合を埋める）。
- どのcondでもN＜S_A（S_Aは最小でもT÷2,097,152で、T＝1.70Bなら812）【計算】。

### 5-2. 走らせ方
- 本番と同じjob・同じnodeで、`check_launch`→`check_partner`の順に、それぞれ`CUBLAS_WORKSPACE_CONFIG=:4096:8`をそのコマンドにだけ置いて走らせる（11-7）。`check_launch`のtorchrunの終了コードが0でなければ、`check_partner`は走らせない。

### 5-3. 合否（`check-compare`）
- 読むもの（どれも開いてよいファイル）：`check_launch/figc_launch.json`・`check_launch/figc_evals.json`、相手の`figc_plain.json`か`figc_launch.json`・`figc_evals.json`、`plain`で段階3の写しのときだけ`check_launch/sweep/s3_steps.jsonl`、jobが渡す2つのtorchrunの終了コード。
- `short_check_error`（runが予定どおりに終わらなかった）：記録がない、torchrunの終了コードが0でない、`status`が`stopped_at`でない、`stop_step`がNでない、`state_sha256`がない、のどれか（`check_partner`を走らせなかったときを含む）。
- `short_check_mismatch`（runは予定どおりに終わったが、比べが合わない）：
  1. 2本の`state_sha256.all`が違う。
  2. 相手が`eval_off`で、2本の`init_weights_sha256`が違う。
  3. Nが150のとき、`check_launch`の`figc_evals.json`にstep 125がない（評価の差し替えが効いていない）。
  4. 相手が`eval_off`のとき、相手の評価のstep（Nより前）が、`check_launch`の評価のstep（Nより前）に含まれない。
- どれにも当たらなければ`pass`。
- 足した評価だったかの記録（Nが150のとき。合否には使わない。E3）：step 125が「足した」評価（元の評価の点ではない）なら`added_eval_125: true`、元の評価の点と重なったなら`false`。見分け方：
  - 相手が`eval_off`：相手の`figc_evals.json`にstep 125がなければ足した評価。
  - 相手が`plain`で段階3の写し（`adapt`・`ramp`）：`check_launch`の`s3_steps.jsonl`のstep 124と125の行の`read`で、floor(read₁₂₅÷65,536,000)＝floor(read₁₂₄÷65,536,000)なら足した評価（`TokenPoints.due`の規則、`track3_muonh_s3.py` 441〜449行）。行がなければ`short_check_error`。
  - `q`：元の評価の点はstep 500・1,000…なので足した評価【計算】。
  - `false`のとき（b̄がおよそ524,288〜528,516の`bbar`などで起こりうる【計算：65,536,000÷125と÷124】）、この確かめは足した評価を通っていない。状態の道具とledgerにそのまま出す。
- 出すもの：`<job dir>/short_check.json`（新しいファイル、`dumps_guarded`。`verdict`、`reasons`〔上の番号に当たる短い文〕、N、相手、2本の`status`・`stop_step`・torchrunの終了コード・`state_sha256.all`・`init_weights_sha256`〔あれば〕、2本のNより前の評価のstep、`added_eval_125`、`read_124`・`read_125`〔あれば〕、2本の始めと終わりの時刻）。同じ中身をledgerの`short_check`に書く。画面には1行（`short check <verdict> N <N> partner <partner> reasons …`）。
- 終了コード：`pass`は0、`short_check_mismatch`は1、`short_check_error`は2。

### 5-4. 落ちたとき
- jobは本番を始めず、`run-finish`でledgerを`failed`にする（`failure_reason`は`short_check_mismatch`か`short_check_error`）。
- `short_check_mismatch`：CLAUDE.md 8節の止める条件（実装の食い違い）。そのcondの投入を止め、原因を切り分ける。自動で走らせ直さない。
- `short_check_error`：todo14.md 9節の区別（基盤か、こちらの設定か）を、そのrun自身の記録で切り分けてから決める（`run-mark`、7-8）。

## 6. 時間（D5）
- 定数（このspecで固定）：1 tokenあたりの時間 0.297÷131,072秒、`S3.T_STEP`の表（job 50010779）、余裕1.2、probe 1.22、起動600秒、足した評価1回15秒、短い確かめの起動180秒と決定論の倍率2、上限の倍率1.3と足し900秒、`--time`の単位900秒。
- 計算は`fractions.Fraction`で行う（表の値は`Fraction(repr(x))`）。
- t(b)：表の点はその値。表の点の間は、両隣の点を直線でつなぐ（bは131,072以上2,097,152以下）。
- 足す評価の数n：
  - `adapt`：floor((floor(T÷131,072)−1)÷125)。
  - `ramp`・`bbar`・`replay`：floor((S_A−1)÷125)。
  - 段階2の4つ：125の倍数s（0＜s＜S_A）のうち、元の評価の点{0, S_A}∪{ceil(m×65,536,000÷B)＜S_A : m＝1, 2, …}にないものの数。この式は`track3_sweep_common.eval_steps`と同じ点を作ること（テストで照らす。記録の道具は`track3_sweep_common`を読み込まない）。
- 本番の見込みe_run：
  - `adapt`：T×(0.297÷131,072)×1.2×1.22＋600＋15n。
  - `ramp`・`bbar`・`replay`：T×(0.297÷131,072)×1.2＋600＋15n。
  - 段階2の4つ：S_A×t(B)×1.2＋600＋15n。
- 本番の上限cap_run＝ceil(1.3×e_run＋900)。
- 短い確かめの見込みe_chk＝2×(180＋N×t(b₀)×2)、上限cap_chk＝ceil(1.3×e_chk)。b₀は`adapt`・`ramp`・`replay`・`q`は131,072、`x1`・`big2`・`big4`はそのbatch、`bbar`は`bbar(T, S_A)`のb_hi（n_hiが0ならb_lo）。
- `--time`（`limit_s`）＝ceil((cap_run＋cap_chk)÷900)×900。
- jobファイルの`time`：`e_run_s`＝ceil(e_run)、`cap_run_s`、`e_chk_s`＝ceil(e_chk)、`cap_chk_s`、`limit_s`。記録の道具が式で計算し直し、5つとも同じことを確かめる。
- 例【計算：run `run_5e6fhdbjw6z25ks6r21amn5kd6`、T＝1,703,936,000】：S_A＝4,450で、`adapt`の`--time`は3:30、`q`は1:30、`x1`は2:45、`big4`は9:00。S_A＝9,025で`big2`は9:15。T＝5.44B・S_A＝18,050の`x1`も9:15。
- 本番の前の残り時間：短い確かめの後、残り（`limit_s`−jobの始めからの経過秒）がcap_run_s以上のときだけ本番を始める。足りなければ`run-finish --reason time_left`。
- USR1：`--signal=B:USR1@300`。受けたら、走っているtorchrunにSIGTERMを送って終わりを待ち、`run-finish --usr1`（`stopped_cap`、`time_limit`）。
- 16-4の13節の予算の確かめでは、runの上限としてこの`limit_s`を数える。
- 定数を変えるのは、jobが時間切れになったときに、specの改めとしてだけ。

## 7. 記録の道具（`scripts/track3_figc_ledger.py`）
### 7-1. 共通
- 標準ライブラリと、`track3_figc_common`（F）・`track3_figc_plain`（`load_plain`・`check_env_field`のため）・`track3_muonh_s3`（`T_STEP`・`OPEN_KEYS_S3`・`B_MIN`のため）・`track3_ledger`（`REQUIRED_AT_START`・`check_required`・`STATUSES`）・`track3_sweep_ledger`（`MODEL_PARAMETERS`・`is_invalid`）だけを読み込む。torchと`track3_sweep_common`を読み込まない（テストで確かめる）。
- pathはどれも引数で受け取る。道具の中に`$PROJECT`などの既定のpathを持たない。
- ledgerは新しく作るとき`"x"`で、書き直すときは同じフォルダの一時ファイルに書いて`os.replace`。どちらも`F.dumps_guarded`を通す。ledgerを消さない。
- 画面と開いてよいファイルには、開いてよいもの（todo14.md 10節）だけを出す。
- 終了コード（`check-compare`と`run-finish`のほか）：0 成功、1 規則に外れて止まった（何も変えない）。

### 7-2. `job-check --job-file F --sha256 S --commit C [--job-name NAME] [--limit-s L]`
- jobファイルのSHA-256がS、`submission.commit`がC、3節の欄の規則、`unit`が`names`と同じ、`short_check`が5-1と同じ、`time`が6節と同じことを確かめる。
- `run`は、一時フォルダを`run_dir`にした写しを一時ファイルに書いて`F.load_run`に通す（`purpose` production、`check` null、`run_id` nullのまま）。一時フォルダは最後に消す。
- `--job-name`があればjob名が`names`と同じこと、`--limit-s`があれば`time.limit_s`と同じことも確かめる。
- 画面には、`unit`・job名・run名の幹・N・相手・`time`の5つの値を出す。16-4の投入の道具もこの関数を呼ぶ。

### 7-3. `make-runs --job-file F --job-dir D --job-id J --data DATA`
- 4節のとおり。`--job-dir`は既にあるフォルダで、名前が`<job名>_j<J>`であること。

### 7-4. `run-start --job-file F --job-dir D --job-id J --ledger-dir L --closed-dir CD --manifest M --pip-freeze P --gpu NAME --gpu-driver DRV --gpu-memory-total MIB --versions JSON --host H --job-start-epoch E`
- `<L>/<run_id>.json`がまだないこと、`<CD>/<run_id>.json`がまだないことを確かめる。
- 8節の欄でledgerを作る（`status: "running"`、`phase: "short_check"`）。`check_required`を通す（19欄にnullがあれば止まる）。

### 7-5. `check-compare --job-dir D --ledger-dir L --run-id R --launch-exit N1 [--partner-exit N2]`
- 5-3のとおり。`--partner-exit`がないのは、`check_partner`を走らせなかったとき。

### 7-6. `run-phase --ledger-dir L --run-id R --phase production --remaining-s X`
- ledgerの`phase`を`production`にし、本番の前の残り秒を`remaining_before_production_s`に書く。

### 7-7. `run-finish --ledger-dir L --run-id R --job-dir D --closed-dir CD [--torchrun-exit N] [--usr1] [--reason short_check|time_left|job_error] | --lost | --recover --slurm-log P [--dry-run]`
- 状態の決め方（8-3）でledgerの`status`・`failure_reason`と本番の結果の欄を書く。
- `--reason short_check`は`short_check.json`の`verdict`で`failure_reason`を決める（`short_check.json`がなければ`short_check_error`）。
- 本番が始まったとき（`phase`が`production`）は、9-1の閉じた記録を書く。
- 同じledgerに2回目の`run-finish`が来たら（`status`が`running`でない）、何も変えずに止まる。
- `--lost`：ledgerが`running`で、そのjob idが`squeue -h -j <id>`に出ないことを確かめてから、`failed`・`lost`にする（job dirは読まない）。
- `--recover`（改め3、事前登録todo14.mdの改定2）：本番が終わった後の`run-finish`が、改め3の前の`copy_open`の確かめ（`row_1x`の2つの鍵）で何も書かずに止まったrunの記録だけを書き直す。人がAnvilのログインノードで、jobのclone `~/soap-cbs-figc`から走らせる。
  - 条件（どれかが外れたら何も書かずに終了コード1。理由の文に値を入れない）：
    1. ledgerの`status`が`running`、`phase`が`production`、`production_start_epoch`が整数。
    2. `--job-dir`がledgerの`job_dir`と同じ。閉じた記録（`<CD>/<run_id>.json`）がない。
    3. そのjob idが`squeue -h -j <id>`に出ない（`--lost`と同じ関数）。
    4. `sacct -X -n -P -j <job id> -o JobID,State,ExitCode,End`がちょうど1行で、`State`が`FAILED`、`ExitCode`が`1:0`、`End`が読める時刻。
    5. `--slurm-log`のファイル名が`<job名>-<job id>.out`（job名は、ledgerの`job_file`が指すjobファイルの`run`・`rerun`から、`job-check`と同じ関数`names`で作る名前。2節）。中に次の4行が、この順にちょうど1つずつある：`<時刻> stage production end exit 0`、`<時刻> stage run-finish start (--torchrun-exit 0)`、`figc_ledger: stopped: a key holding 'loss' was about to be written: ['$.copy_open.hparams.row_1x.ref_val_loss', '$.copy_open.hparams.row_1x.ref_val_loss_alt']`、`<時刻> stage run-finish end exit 1`。`run-finish end`の行の後に`stage`の行がない。
    6. job dirの中のすべての普通のファイル（linkは追わない。9-1の`closed_files`と同じ歩き方）の更新時刻が、sacctの`End`＋1秒より前。jobの後にファイルが変わっていないことの確かめ。
    7. 道具のrepo（このファイルのあるclone）がcleanで、HEADを読める。
  - 書くもの：普通の`run-finish`で本番の後（`--torchrun-exit 0`）に書くものと同じ。8-3の判定、本番の結果の欄、9-1の閉じた記録、ledger。違いは次のとおり。
    - `end_time`は、ログの`production end`の行の時刻を、道具の時刻の形（秒まで、時差つき）にしたもの。
    - `production_seconds`は、その時刻のepochから`production_start_epoch`を引いた値。
    - ledgerに`finish_recovered`を足す：`commit`（道具のrepoのHEAD）、`time`（書き直した時刻）、`user`、`host`、`slurm_log`（pathとSHA-256）、`sacct`（`State`・`ExitCode`・`End`）、`production_end`（ログの時刻）、`reason`（「改め3の前の`copy_open`の確かめ（`row_1x.ref_val_loss`・`ref_val_loss_alt`）で止まった。spec 16-3 改め3、todo14.md 改定2」）。
    - 判定が`failed`（`record_mismatch`など）になれば、そのまま`failed`と書く（事前登録9節の普通の規則で扱う）。
  - `--dry-run`：条件をすべて確かめ、判定・閉じた記録のファイルの一覧・`dumps_guarded`の確かめまでを行い、何も書かずに「would write」の1行を出す（`run_id`、`status`、`failure_reason`、閉じた記録のファイルの数）。lossの値は出さない。
  - `--recover`は、`--torchrun-exit`・`--usr1`・`--reason`・`--lost`と一緒には使えない。
- 終了コード：ledgerが`complete`か`diverged`なら0、ほかは1（jobの終了コードにそのまま使う）。

### 7-8. `run-mark --ledger-dir L --run-id R [--failure-class infrastructure|our_setting] [--invalid --invalid-reason TEXT]`
- 印を足すだけで、ほかの欄は変えない。`failure_class`は`status`が`failed`か`stopped_cap`のときだけ。印を付けた時刻を`marks`（並び）に足す。

### 7-9. `status --ledger-dir L --jobs-dir JD [--queue-file Q] [--sacct-file S] [--json OUT]`（D8）
- 読むもの：`<L>/exp03-step8-figc_*.json`のうち`experiment`・`todo`・`stage`が`exp03`・`todo14`・`step8`のもの、`<JD>/*.json`（jobファイル）、`squeue -h -u $USER -o "%i %j %T %M %l"`、`sacct -X -n -P -S 2026-12-06T00:00:00 -o JobID,JobName%100,State,ExitCode,Elapsed,Start,End`（job名が`exp03-todo14-`で始まるものだけ。改め2）。`--queue-file`・`--sacct-file`があれば、コマンドの代わりにそのファイルを読む（テスト用）。
- 読まないもの：閉じた記録のフォルダと、job dirの中のファイル。
- runごとに1行：`unit`、`run_id`、cond・水準・seed・ずらし、job idとSlurmの状態、`status`・`phase`・`failure_reason`・`failure_class`・`invalid`、短い確かめの合否、S_A、b̄_int、t0、`nonfinite_step`、経過とGPU時間（sacct）、`retry_of`。
- まとめ：状態ごとの本数、Figure CのjobのGPU時間の合計（sacctの経過×1）、走っている・待っているjobの`--time`の合計、`stale`（ledgerが`running`で、そのjobがqueueにない）の一覧、jobファイルはあるのにledgerがない投入の一覧。
- `--json OUT`：同じ中身を新しいファイルに`F.dumps_guarded`で書く。同じ処理を関数`status_rows(...)`としても出す（16-4が読み込む）。

## 8. ledger（D6）
### 8-1. 置き場所
- `$PROJECT/ledger/runs/<run_id>.json`（CLAUDE.md 6節）。書くのは記録の道具だけ。開いてよいファイル。

### 8-2. 欄
- protocol 13.2の必要な欄（19欄、nullを許さない）：

| 欄 | 値 |
|---|---|
| `run_id` | 2節の名前 |
| `protocol_revision` | `SUBMIT_COMMIT`（jobのHEADと同じこと） |
| `role` | `step8_figc_<cond>`（ずらしの組は`step8_figc_<cond>_shift`） |
| `method` | `muonh_figc` |
| `horizon_ot` | 段階3の写しは`figc_T<T>`、段階2の写しは`figc_K<S_A>` |
| `global_sequences` | 2節の`<B>`÷1,024 |
| `tokens_per_update` | 2節の`<B>` |
| `seed_role` | 211・307・419は`main`、503・607・701は`added`、809・907・1009は`shift`（ほかのseedは拒む） |
| `seed` | run fileのseed |
| `model_parameters` | `track3_sweep_ledger.MODEL_PARAMETERS` |
| `planned_tokens` | 段階3の写しはT、段階2の写しはS_A×B |
| `gpu_model`・`gpu_count` | `--gpu`・1 |
| `estimated_gpu_hours` | (e_chk_s＋e_run_s)÷3,600を小数3桁に丸めた値 |
| `hard_gpu_hour_cap` | `limit_s`÷3,600を小数3桁に丸めた値 |
| `data_manifest_hash` | `--manifest`のSHA-256 |
| `optimizer_config_hash`・`lr_schedule_hash` | 8-2の`code_sha256`の「名前 SHA-256」の行を名前の順に並べ、改行でつないだ文字列のSHA-256 |
| `experiment` | `exp03` |

- ほかの欄：
  - 識別：`todo` `todo14`、`stage` `step8`、`cond`・`level`・`mult`・`start_shard`・`tokens`・`steps`・`batch_tokens`、b̄の値（`bbar`・`replay`：`F.bbar_values`）、`plan_path`・`plan_key`（`adapt`・`ramp`。計画の値もSHA-256も書かない）、`unit`・`job_name`・`job_id`、`wandb_group` `exp03-step8-figc`・`wandb_run_name`（＝`run_id`）・`job_type`（＝`role`）・`wandb_status` `"deferred"`。
  - ファイル：jobファイルのpathとSHA-256、`submission`（そのまま）、`rerun`・`retry_of`・`retry_reason`、`run.json`・`check_launch.json`・`check_partner.json`のpathとSHA-256、`job_dir`。
  - 時間：`time`（jobファイルの5つ）、`job_start_epoch`、`remaining_before_production_s`、始めと終わりの時刻、本番の経過秒。
  - 環境：`host`、GPU（名前・driver・メモリ）、`software`（`--versions`）、`pip_freeze_path`・`pip_freeze_sha256`、manifestのpath。
  - コード：`code_sha256`（`track3_figc_ledger.py`・`track3_figc_launch.py`・`track3_figc_common.py`・`track3_figc_plain.py`・2つの写し・`track3_muonh_s3.py`・`track3_sweep_common.py`・`track3_sweep37_cbs.py`・`track3_muonh_hparams.py`・`track3_muonh_composite.py`・`todo14_anvil_run.sbatch`。todo14.md 20節）。
  - 短い確かめ：`short_check`（5-3の中身）。
  - 状態：`status`・`phase`・`failure_reason`・`failure_class`（null）・`invalid`（false）・`invalid_reason`（null）・`marks`（[]）。
  - 本番の結果（`run-finish`）：起動の道具の`status`・`exit_code`・`stop_step`・`nonfinite_step`・`mismatch`・`copy_exit`・`error`、torchrunの終了コード、`init_weights_sha256`、`n_evals`（`figc_evals.json`の`n`）、`steps_done`、`tokens_read`、`copy_open`（9-3の欄）、`closed_path`・`closed_written`。
- どの鍵の名前にも`loss`を含めない（`dumps_guarded`が拒む）。

### 8-3. 状態の決め方（lossを読まない）
| `status` | 条件 | `failure_reason` |
|---|---|---|
| `running` | `run-start`の後、`run-finish`の前。`phase`は`short_check`か`production` | null |
| `complete` | 起動の道具が`finished`・終了コード0、torchrunの終了コード0、写しの`finished`がtrue、`steps_done`が決まった値（下）と同じ | null |
| `diverged` | 起動の道具が`nonfinite`（終了コード3） | null（`nonfinite_step`を書く） |
| `stopped_cap` | `--usr1` | `time_limit` |
| `failed` | `--reason short_check`（5-3の結果に合わせて） | `short_check_mismatch`・`short_check_error` |
| `failed` | `--reason time_left` | `time_left` |
| `failed` | 起動の道具が`mismatch`（4） | `mismatch` |
| `failed` | 起動の道具が`copy_exit`・`error` | `copy_exit`・`error` |
| `failed` | `figc_launch.json`がなく、torchrunの終了コードが2 | `refused` |
| `failed` | `figc_launch.json`がなく、ほかの終了コード | `no_record` |
| `failed` | 起動の道具が`finished`だが、`steps_done`が決まった値と違う | `steps_differ` |
| `failed` | `adapt`か`ramp`で、`s3_steps.jsonl`の行の数と`summary.json`の`train_steps`が違う（改め1） | `record_mismatch` |
| `failed` | `--reason job_error`（jobのscriptが、11節の段の外で止まった） | `job_error` |
| `failed` | `--lost` | `lost` |
- `steps_done`：段階3の写しは`s3_steps.jsonl`の行の数（最後の行の`step`＋1と同じこと）。段階2の写しは、`summary.json`の`finished`がtrueのとき`last_eval_step`。決まった値は、`bbar`・`replay`・段階2の4つは`steps`（S_A）。`adapt`と`ramp`は、写しがstep数を決める（spec 16-1 2節の表、`ramp`は「写しが決める」）ので、`summary.json`の`train_steps`と同じこと（`record_mismatch`の行）。`ramp`では、run fileの`steps`（S_A）との差`steps_minus_target`（`steps_done`−`steps`）も書く。差は失敗にしない（todo14.md 5節・決定の記録C3：単純な増加はS_Aに最も近いstep数で、残った差は表に出す）。（改め1）
- `tokens_read`：段階3の写しは最後の行の`read`＋`B_actual`、段階2の写しは`steps_done`×B。
- 発散の判定は、起動の道具がval lossのNaN・Infで止めたこと（spec 16-1のB3）だけによる。記録の道具はlossの値を見て状態を決めない。

## 9. 閉じるもの（D7）
### 9-1. 閉じた記録
- `$PROJECT/ledger/figc_closed/<run_id>.json`（フォルダは700、ファイルは600、`"x"`で新しく作る）。本番が始まったrunの`run-finish`で書く。
- 中身：`schema` `"figc-closed-record/1"`、`run_id`、`final_val_loss`（写しの`summary.json`の`final_val_loss`をそのまま。なければnull）、閉じるファイル（9-2）のうち、あるもののpathとSHA-256。
- `F.dumps_closed`は`loss`を含む鍵を拒むので使わない。記録の道具の専用の関数`_write_closed_record`で書く。道具の中で`loss`を含む鍵を書くのはこの関数だけ。
- 開いてよいledgerには`closed_path`と`closed_written`（true/false）だけを書き、閉じた記録のSHA-256は書かない。

### 9-2. 人が開いてよいもの・閉じるもの
- 開いてよいもの（これだけ）：ledger、jobファイル、`run.json`・`check_launch.json`・`check_partner.json`、`short_check.json`、各run dirの`figc_launch.json`・`figc_evals.json`・`figc_lr.jsonl`・`figc_plain.json`、写しの`sweep/s3_steps.jsonl`、Slurmの標準出力、`gpu_memory.csv`、`pip_freeze.txt`。
- job dirのほかのファイルはすべて閉じる（写しの`sweep/`のほかのファイル、`console.txt`、`logs/`、`figc_closed.json`、inductorとtritonのcache）。写しの`summary.json`・`hparams.json`・`s3_summary.json`は、記録の道具だけが読む。

### 9-3. ledgerに写す写しの欄（`copy_open`）
- 段階3の写し：`hparams.json`・`summary.json`・`s3_summary.json`のうち`OPEN_KEYS_S3`にある欄から`final_val_loss`を除いたもの。`val_loss_all_finite`は`evals_all_finite`という名前で写す。`hparams.json`の`row_1x`は、`ref_val_loss`と`ref_val_loss_alt`を除いて写す（改め3。どちらも`track3_muonh_hparams.py`の定数で、元の記録#37の値。Figure Cの結果ではない）。ほかの欄に`loss`の鍵があれば、これまでどおり止まる。
- 段階2の写し：`summary.json`の`finished`・`b`・`batch_tokens`・`train_steps`・`last_eval_step`・`n_eval_points`・`torch`・`hostname`・`start_time`・`end_time`と、`val_loss_all_finite`を`evals_all_finite`という名前で。
- 写す値の中に、名前に`loss`を含む鍵があれば（入れ子を含む）止まる（`dumps_guarded`）。

### 9-4. 出力の行き先
- 3本のrunとも、torchrunの標準出力と標準エラーを、そのrunの`<run_dir>/console.txt`へ流す。cwdはそのrun dir（Track 3のlogは`<run_dir>/logs/`）。
- Slurmの標準出力には、jobのscriptの行と、記録の道具の行だけを出す。

### 9-5. 例外と消さないこと
- 失敗・発散したrunの原因の切り分けでは、そのrun自身の記録（`console.txt`など）だけを見てよい。誰が・いつ・何を見たかをnotebookに書く（todo14.md 10節）。
- job dirのファイルはAnvilにそのまま残す。写しのファイルの権限は変えない。

## 10. W&B（D9）
- 記録の道具とjobのscriptは、W&Bに何も送らない（`wandb`を読み込まず、呼ばない）。
- ledgerに`wandb_group`・`wandb_run_name`・`job_type`・`wandb_status: "deferred"`を書く（8-2）。送る道具は16-5。

## 11. jobのscript（`experiments/exp03_track3_baseline/todo14_anvil_run.sbatch`、D10）
1. sbatchの行：`--partition=ai`、`--account=cis261753-ai`、`--gpus-per-node=1`、`--cpus-per-task=12`、`--output=logs/%x-%j.out`、`--no-requeue`、`--signal=B:USR1@300`。`--time`・`--job-name`・`--export`は投入の道具（16-4）が渡す。引数は取らない。
2. 期待値の区画（段階3のAnvilのjobと同じ値。テストが書き換えるのはこの区画だけ）：`ANVIL_PROJECT=/anvil/projects/x-cis261753`、torch `2.14.0+cu130`、CUDA `13.0`、cuDNN `92400`、NCCL `2.30.7`、triton `3.8.0`、pip freezeのSHA-256 `d14a0a46c1925978853a76c5d94a21e2b48553232c816b0fc0e52ca80f7899b0`、manifestのSHA-256 `a9c63e452b31436a6b98056e737645a12f02ca43932728e2c0364b9fa442cd28`、GPU `NVIDIA H100 80GB HBM3`、CPU 12、空きディスクの下限 20 GB。
3. 入力：`FIGC_JOB_FILE`（あるファイル）、`FIGC_JOB_SHA256`（64桁）、`SUBMIT_COMMIT`（40桁）。
4. 作業ツリー：`git rev-parse --show-toplevel`の実のpathが`$HOME/soap-cbs-figc`の実のpathと同じ。`git status --porcelain`が空。HEADが`SUBMIT_COMMIT`。
5. 環境：`SWEEP_*`・`MUONH_*`・`PROBE_*`・`CMP_*`・`CUBLAS_WORKSPACE_CONFIG`・`TORCHINDUCTOR_CACHE_DIR`・`TRITON_CACHE_DIR`は消す（消した名前を1行出す）。`TORCHDYNAMO_*`・`TORCH_COMPILE_*`・ほかの`TORCHINDUCTOR_*`・`NVIDIA_TF32_OVERRIDE`・`PYTHONPATH`があれば止まる。`PROJECT`が`ANVIL_PROJECT`。`SLURM_CPUS_ON_NODE`が12（`DRY_RUN`でjobの外なら確かめない）。
6. 始めの確かめ（GPUを使う前。外れたら何も作らずに止まる）：
   1. `job-check --job-file … --sha256 $FIGC_JOB_SHA256 --commit $SUBMIT_COMMIT --job-name $SLURM_JOB_NAME --limit-s <squeue -h -j $SLURM_JOB_ID -o %lを秒にした値>`。
   2. Pythonの版（torch・CUDA・cuDNN・NCCL・triton）、`pip freeze`（`<job dir>/pip_freeze.txt`に書き、SHA-256を照らす）、`nvidia-smi`のGPUの名前とdriverとメモリ、`third_party/modded_nanogpt/SHA256SUMS`、manifest（`$PROJECT/data/track3/manifest_103.json`）のSHA-256、データ（`$PROJECT/data/track3/fineweb10B`）、`$PROJECT/envs/soap/bin/torchrun`、`pkill`があること、空きディスク。
   3. job dir `$PROJECT/runs/exp03/figc/<job名>_j<jobid>/`がまだないこと（あれば止まる）。作る。jobの始めの時刻（epoch秒）を控える。
7. 順：
   1. `make-runs --job-file … --job-dir <job dir> --job-id $SLURM_JOB_ID --data $PROJECT/data/track3/fineweb10B`
   2. `run-start …`（ledgerを作る）。ここから後は、jobのscriptが段の外で止まったとき（`set -e`による停止など）に、`EXIT`の`trap`が`run-finish --reason job_error`を呼ぶ（`run-finish`をまだ呼んでいないときだけ）。
   3. `gpu_memory.csv`の記録を始める（`nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 60`、jobの終わりに止める）。
   4. `check_launch`：`cd <job dir>/check_launch && CUBLAS_WORKSPACE_CONFIG=:4096:8 $TORCHRUN --standalone --nproc_per_node=1 <repo>/scripts/track3_figc_launch.py --run-file <job dir>/check_launch.json > console.txt 2>&1`。
   5. `check_partner`（`check_launch`の終了コードが0のときだけ）：`plain`なら`<repo>/scripts/track3_figc_plain.py --run-file <job dir>/check_partner.json`、`eval_off`なら起動の道具で`check_partner.json`。どちらも`CUBLAS_WORKSPACE_CONFIG=:4096:8`と`console.txt`への出力。
   6. `check-compare`。0でなければ`run-finish --reason short_check`で終わる。
   7. 残り時間（6節）。足りなければ`run-finish --reason time_left`で終わる。
   8. `run-phase --phase production --remaining-s <残り>`。
   9. 本番：`cd <job dir>/run && $TORCHRUN --standalone --nproc_per_node=1 <repo>/scripts/track3_figc_launch.py --run-file <job dir>/run.json > console.txt 2>&1`（`CUBLAS_WORKSPACE_CONFIG`を置かない）。
   - torchrunは3本とも後ろで走らせて`wait`する。USR1をどの段で受けても、段階3のjobと同じやり方で走っているtorchrunにSIGTERMを送り、終わりを待ってから`run-finish --usr1`で終わる。
   10. `run-finish --torchrun-exit <コード> [--usr1]`。jobの終了コードは`run-finish`の終了コード（`complete`・`diverged`で0、ほかは1）。
8. Slurmの標準出力：各段の始めと終わりの1行（時刻、段の名前、終了コード）と、記録の道具の画面の行だけ。torchrunの出力は出さない。
9. `DRY_RUN=1`：`SLURM_JOB_ID`がなくても動く。5・6のうちGPUとSlurmの要らない確かめ（`job-check`は`--job-name`・`--limit-s`なし）を行い、一時フォルダをjob dirにして`make-runs`を走らせ、7の各段のコマンドを出す。ledgerと閉じた記録は作らない。torchrunを呼ばない。一時フォルダは最後に消す。

## 12. CPUのテスト（`tests/test_figc_ledger.py`、D11）
- GPUを使わない。作り物のファイルと偽のコマンドを使う（偽のコマンドとjobのscriptの`DRY_RUN`は`tests/test_figc_dcheck.py`と同じ作り方にならう）。
1. jobファイル（3節）：condごとの正しい例が通る。欠けた欄・余計な欄・型の誤り（boolの整数を含む）・`unit`の食い違い・`rerun`と`retry_of`・`retry_reason`の組の誤り・`run`の`purpose`が`check`・`check`がnullでない・`short_check`や`time`の食い違い・`submission.commit`の食い違い・SHA-256の食い違い、を拒む。
2. 名前（2節）：8つのcond、`adapt`の`K`なし、ずらしの`_k`と`-k`、`-r<n>`で、`unit`・job名・run名の幹・`run_id`が規則どおり。
3. `make-runs`（4節・5-1）：3つのファイルが`load_run`・`load_plain`を通る。Nと相手が5-1の表のとおり（ずらしの組は`eval_off`）。plainのファイルの`env`が`copy_env`と、pathの違いを除いて同じ。既にあるファイル・既にあるrun dirで止まり、何も作らない。`data/fineweb10B`のlink。
4. 時間（6節）：e_run・cap_run・e_chk・cap_chk・`limit_s`が、手で計算した例（6節の例を含む）と同じ。段階2の足す評価の数の式が`track3_sweep_common.eval_steps`と同じ点を作る（いくつかのB・Kで照らす。テストはtorchを読み込んでよい）。
5. `check-compare`（5-3）：合格の例（`plain`と`eval_off`）。`state_sha256.all`の違い・`init_weights_sha256`の違い（`eval_off`）・step 125の評価がない・相手の評価の点が含まれない→`short_check_mismatch`（終了コード1）。記録がない・終了コードが0でない・`stop_step`がNでない・相手を走らせなかった・`plain`の段階3で`s3_steps.jsonl`のstep 124か125の行がない→`short_check_error`（終了コード2）。`added_eval_125`が、足した評価のとき（`eval_off`・`plain`の段階3・`q`）true、元の点と重なったとき（作り物の`read`の例と、相手の評価の点にstep 125がある`eval_off`の例）falseで、どちらも合格。
6. ledger（8節）：`run-start`の後、19の必要な欄がどれもnullでない。8-3の表のすべての行（作り物の`figc_launch.json`・`summary.json`・`s3_steps.jsonl`と、`--usr1`・`--reason`・`--lost`）で、表のとおりの`status`と`failure_reason`。`ramp`で`steps_done`が`steps`と違っても`complete`になり、`steps_minus_target`が書かれる（改め1）。`run-mark`。`retry_of`。既にあるledgerで`run-start`が止まる。
7. 閉じる（9節）：作り物の閉じるファイル（`summary.json`・`metrics.jsonl`・`console.txt`・`figc_closed.json`・`s3_alg1.jsonl`）に目印の値（`final_val_loss`と`val_loss`に3.14159265、`train_loss_batch`に2.71828182、偽の計画のSHA-256）を入れる。ledger・`short_check.json`・`--json`の出力・すべての命令の画面の出力・jobのscriptの標準出力のどこにも、目印の値が出ない。閉じた記録には`final_val_loss`の目印があり、権限600、2回目は上書きせずに止まる。ledgerのどの鍵にも`loss`がない。
8. 状態の道具（7-9）：作り物のledger・jobファイル・`--queue-file`・`--sacct-file`から、行・合計・`stale`・ledgerのない投入。`--sacct-file`がないとき、偽の`sacct`が受け取る引数が7-9の命令と同じ（改め2）。job dirと閉じた記録のフォルダの中のファイルを開かない（`open`と`Path.read_text`・`read_bytes`を包み、開いたpathを集めて確かめる）。
9. W&B（10節）：記録の道具とjobのscriptの中に`wandb`の語がない。記録の道具がtorchと`track3_sweep_common`を読み込まない（別のprocessで読み込み、`sys.modules`を見る）。
10. jobのscript（11節）：偽のコマンドで`DRY_RUN`が通る。jobファイルのSHA-256・`SUBMIT_COMMIT`・作業ツリー・環境変数（消すもの・止まるもの）・`PROJECT`・期待値・job名・時間の上限の食い違いで止まる。短い確かめの2本のコマンドにだけ`CUBLAS_WORKSPACE_CONFIG`がある。偽の`torchrun`で7の順に進み、`check_launch`が失敗すれば`check_partner`を走らせず、`check-compare`が落ちれば本番を走らせない。jobの終了コードが`run-finish`の終了コードと同じ。Slurmの標準出力にtorchrunの出力が出ない。
11. 既存のledgerの読み込み（1節の5つの関数）が、作り物のFigure Cのledgerを読まない。
12. 改め3：
   1. `copy_open`：段階3の写しを使う4つのcond（`adapt`・`ramp`・`bbar`・`replay`）の`hparams.json`を、写しと同じ関数`S3.hparams_record`で作る（`row_1x`は`S3.ROW_1X._asdict()`から。作り物のdictを使わない）。`run-finish`がledgerを書き、ledgerの`copy_open.hparams.row_1x`に`ref_val_loss`と`ref_val_loss_alt`がなく、残りの欄が`S3.ROW_1X._asdict()`と同じ。ledgerのどの鍵にも`loss`がない。12の6・7の作り物の`hparams.json`も、この関数で作るものに替える。
   2. 守りが残る：`row_1x`かほかの写す欄に別の`loss`の鍵を足した`hparams.json`では、`run-finish`が止まり、何も書かない。
   3. `--recover`の合格：偽の`squeue`（出ない）と偽の`sacct`（`FAILED|1:0|End`）、4行のあるSlurmの標準出力、更新時刻が`End`より前のjob dirで、`complete`（終了コード0）、`diverged`（起動の道具が`nonfinite`、終了コード0）、`failed`・`record_mismatch`（終了コード1、書く）の3つ。`end_time`と`production_seconds`がログの時刻から計算され、`finish_recovered`の欄がそろい、閉じた記録が権限600で書かれる。
   4. `--recover`の拒み（終了コード1、閉じた記録がなく、ledgerのファイルのバイト列が変わらない）：`status`が`running`でない、`phase`が`production`でない、jobがsqueueに出る、sacctの`State`・`ExitCode`が違う・行が2つ、ログのファイル名が違う、4行のどれかがない・2つある・順が違う・止まった文が違う（別の鍵）、`run-finish end`の後に`stage`の行がある、job dirのファイルの更新時刻が`End`＋1秒より後、閉じた記録がある、repoがcleanでない、ほかの選択肢と一緒に使った。
   5. `--dry-run`は何も書かない。`--recover`のすべての出力に、12の7の目印の値が出ない。
   6. わざと入れる誤り（Claude Codeが1つずつ入れて落ちることを確かめ、元に戻して報告）：`row_1x`の2つの鍵を外さない、更新時刻の確かめを飛ばす、止まった文の照らしを「`loss`を含む」だけにする、`end_time`を今の時刻にする、sacctの`State`を照らさない。
- 既存のテスト`tests/test_figc_launch.py`・`tests/test_figc_dcheck.py`・`tests/test_muonh_s3.py`・`tests/test_sweep37_adapt.py`・`tests/test_sweep37.py`がすべて通ること。

## 13. 受け入れの条件と報告
- Claude Codeが報告し、チャットのClaudeが手順4で確かめる：
  1. 12節のテストの出力（件数・通った数・所要時間）と、既存のテストの出力。改め3では、12の12の出力と、わざと入れた誤りのそれぞれで落ちたテスト。
  2. `git diff --stat main`：変わったのが0節の新しいファイルとCLAUDE.mdだけ。CLAUDE.mdの差分は2-4の1文だけ。`scripts/track3_figc_launch.py`・`track3_figc_common.py`・`track3_figc_plain.py`・`track3_figc_dcheck.py`のSHA-256が`61130ed`と同じ。
  3. specの節（2〜11節）ごとに、実装の場所（関数名か行）の表。
  4. 実装のときに決めた細部の一覧（specが決めていないこと）。
  5. 枝のcommitの一覧。pushは枝まで。mainへのmergeは、手順4の後の別の依頼で行う。
- Anvilでの`DRY_RUN`（本物の環境での確かめ）は、16-4の投入の道具ができた後、最初の投入の前に行う（16-4で決める）。

## 14. 限界
- AnvilのH100で決定論のモードの速さは未確認。短い確かめの上限（6節）は、DeltaAIの実測より大きい側の推測で、時間切れになれば改めで変える。
- 短い確かめは最初のN stepだけを見る。Aのbatchが変わった後（最初のprobeは1/4×でstep 1,000）や、本番の決定論でないモードでの一致は見ない。これらはDeltaAIの確かめ（確かめ1〜6）と設計による。
- 相手が`plain`のときは、plainが初期重みのハッシュを記録しないので、初期重みの一致は状態のハッシュの一致を通してだけ見る。
- step 125が元の評価の点と重なるrun（`added_eval_125: false`）では、短い確かめは足した評価を通っていない（E3）。
- 閉じる守りは、決めた一覧と道具の守り（鍵の名前の検査と目印のテスト）による。ファイルの暗号化や権限での守りではない（閉じた記録だけは600）。
- 状態は起動の道具の記録と終了コードから決める。起動の道具の記録が壊れたときは`no_record`か`record_mismatch`になり、切り分けにはそのrun自身の記録を見る（9-5の例外）。

## 15. このspecを書くときに決めたこと【決定】（2026-12-06 14:40 EST、specの承認とともにユーザーが承認）
- E1：job dirの中の短い確かめの記録を`short_check.json`（開いてよい）とし、同じ中身をledgerの`short_check`に書く。
- E2：`check-compare`の終了コードを0・1・2（`pass`・`short_check_mismatch`・`short_check_error`）にする。`check_launch`が失敗したら`check_partner`を走らせない。
- E3：D4の4の最後の条件（step 125が「足した」評価であること）を、合否から記録に移す（5-3の`added_eval_125`）。理由：b̄がおよそ524,288〜528,516の`bbar`などでは、元の評価の点がちょうどstep 125に来るので、起動の道具が正しく動いても合格の条件を満たせず、本番を止めてしまう。合否には、step 125が評価の点であること（差し替えが効いていること、5-3の3）と、相手の評価の点が起動の道具の側に含まれること（5-3の4）を使う。見分け方は5-3のとおり（`TokenPoints.due`の規則）。D4から変える（ユーザーがspecの承認とともに承認）。
- E4：jobファイルの`time`を5つの整数（e_run_s・cap_run_s・e_chk_s・cap_chk_s・limit_s）にする。見込みは切り上げた秒。
- E5：段階2の足す評価の数を、記録の道具が自分の式で数え、テストで`track3_sweep_common.eval_steps`と照らす（記録の道具がtorchを読み込まないため）。
- E6：`optimizer_config_hash`・`lr_schedule_hash`を、記録したコードのSHA-256の一覧から作る（段階3と同じ考え）。
- E7：8-3の表に`steps_differ`・`record_mismatch`・`refused`・`no_record`・`job_error`・`lost`の行を足す（D6の「記録がない」などを、見分けられる理由の種類に分けた）。`job_error`は、jobのscriptが段の外で止まったとき（`EXIT`の`trap`）。
- E8：`seed_role`に当たらないseedは`run-start`で拒む。
- E9：段階2の写しの`copy_open`の欄を9-3のとおりにする（`config`・`eval_steps`・`shard_plan`など大きな欄は写さない）。
- E10：空きディスクの下限を20 GBにする【推測：本番は保存しない。compileのcacheとlogの分】。
- E11：`run-finish --lost`は、そのjob idがsqueueに出ないことを確かめてから書く。
- E12：`status`の`--queue-file`・`--sacct-file`はテスト用で、ふだんは道具がsqueueとsacctを呼ぶ。
- E13：ledgerの書き直しは一時ファイルと`os.replace`。ledgerを消さない。

## 16. このspecで決めないこと
- 16-4：jobファイルの書き手、`sbatch`を呼ぶ道具、13節の予算の確かめ（最初の1回と出すたび）、12節の順、「大」の規則、t0の解き方、再生の点の列の取り出し、ずらしkの計算、`plan_path`の確かめ、走らせ直しの回数の確かめ、Anvilでの`DRY_RUN`の手順、Anvilのclone `~/soap-cbs-figc`の作り方。
- 16-5：開く手順、閉じた記録とledgerの照らし合わせ、GPUを使わない照らし合わせ（初期重みのハッシュ、batchの並び、LR・β）、W&Bへの送信、判定の表、図。

## 17. 改め
- 改め1（ユーザーの承認 2026-12-06 18:20 EST）：8-3の「決まった値」で、`ramp`を`adapt`と同じ扱い（写しの`summary.json`の`train_steps`と同じこと）にし、S_Aとの差を`steps_minus_target`として書く。12節の6に`ramp`の場合を足す。理由：spec 16-4の決めごとD7（t0の解き方）を考える中で、単純な増加は事前登録どおり「S_Aに最も近いstep数」で終わり、S_Aと同じとは限らないと分かった（todo14.md 5節、決定の記録C3「残ったstepの差を表に出す」、spec 16-1 2節の表「写しが決める」）。改め1の前の規則では、S_Aと1 stepでも違う`ramp`が`failed`・`steps_differ`になり、誤りのないrunを失敗と記録してしまう。
- 改め2（ユーザーの承認 2026-12-06 20:12 EST）：7-9の状態の道具の`sacct`に`-S 2026-12-06T00:00:00`を足し、`JobName`を`JobName%100`にする。12節の8に、命令の引数の確かめを足す。理由：`-S`がないと、sacctはその日の0時から後のjobしか返さない（Slurmの説明。`-s`・`-j`がないとき）。日をまたぐと、状態の道具のGPU時間の合計と、終わったjobのSlurmの状態が、前の日の分を落とす。始めの時刻は、Figure CのAnvilのjobがこの日より前にありえないことによる（問い合わせる範囲で、日時の門ではない。CLAUDE.md 4.6）。`%100`は、`-P`で名前が切られるかがSlurmの説明に書かれていないための用心【未確認】。16-4の予算の確かめは、自分の`-S`つきのsacctを使うので、この改めの影響を受けない。実装の確かめ（手順4）の中でチャットのClaudeが見つけた。
- 改め3（ユーザーの承認 2026-12-07 17:30 EST）：9-3で、`hparams.json`の`row_1x`から`ref_val_loss`と`ref_val_loss_alt`を除いて写す。7-7に`run-finish --recover`を足す。12節に12を足す。理由：最初の4本のA（job 22587451〜22587454）で、本番は終了コード0で終わったが、`run-finish`が`row_1x`のこの2つの鍵（repoの定数で、Figure Cの結果ではない）で`dumps_guarded`に止められ、何も書かなかった。12の6・7のテストは作り物の`hparams.json`を使い、その`row_1x`にこの2つの鍵がなかったため、見つからなかった。4本の扱いは事前登録todo14.mdの改定2（記録だけを書き直す）による。チャットのClaudeが、Slurmの標準出力（9-2で開いてよいもの）と道具のコードから原因を切り分けた。
