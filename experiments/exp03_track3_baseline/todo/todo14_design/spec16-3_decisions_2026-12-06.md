# spec 16-3（Anvilの本番のjob・記録の道具・状態の道具）の決めることの記録（2026-12-06、Figure Cのチャット）

- 状態：記録（確定）。D1〜D11はユーザーが2026-12-06 14:08〜14:32 ESTに承認した（各項に時刻）。spec 16-3（`specs/exp03/16-3_figc_anvil.md`）は14:40 ESTに、本文を書くときに決めたE1〜E13とともに承認された。D4の4の最後の条件は、spec 16-3のE3で改めた（4節）。
- 読み方：この記録は、決めた順と理由を残すためのもの。最終の形はspec 16-3の本文。
- 背景：TODO14（Figure C）の事前登録（`experiments/exp03_track3_baseline/todo/todo14.md`、commit `1d6c1c2`）の20節は、起動の道具・投入の道具・記録と状態の道具・確かめの道具をspec 16-xで作るとした。起動の道具（spec 16-1）とDeltaAIの確かめのjob（spec 16-2）はmainにある。このspecは、spec 16-1の10節が16-3に回した「jobごとの短い確かめのstep数N、記録の道具、状態の道具、Anvilのjob、lossを閉じる方法」を決める。
- 読者：ユーザー（承認）、Claude Code（実装）、チャットのClaude（コードのレビュー、CLAUDE.md 2節の手順4）。
- 使われる場面：Anvilの保守（`Dec04Outage`）が終わり、DeltaAIの確かめ（job 3734929）に合格した後、Figure Cの本番のrunを1本ずつAnvilで走らせ、lossを閉じたまま状態だけを見ながら、計画したrunがすべて終わるまで進める。
- 避けたい失敗：
  1. lossの値（最終・途中・train loss）、Aの推定値、計画のファイルのSHA-256が、開いてよいファイル・画面・Slurmの標準出力・W&Bに出ること（todo14.md 10節）。
  2. 本番のrunが、短い確かめに通らないまま始まること（todo14.md 11節）。
  3. 状態（完了・失敗・発散・時間切れ）を決めるためにlossを開くこと。
  4. 起動の道具・plainの道具（DeltaAIで確かめた版）を変えて、確かめた物と本番で使う物が食い違うこと。
  5. 段階2・3の道具やledgerと混ざること（同じ`$PROJECT/ledger/runs`を使う）。
- ラベル：【決定】事前登録・決定の記録・spec 16-1・16-2で決まっている、【提案】チャットのClaudeの案（ユーザーの承認待ち）、【確認】コード・記録で確かめた事実、【計算】、【推論】、【推測】、【未確認】。
- 根拠のコード：main `61130ed`（2026-12-06 02:02:10 EST）。SHA-256：`todo14.md` `ce37dab1…`、spec 16-1 `cf09459e…`、spec 16-2 `b81dd7ba…`、`track3_figc_launch.py` `958335eb…`、`track3_figc_common.py` `9b3597fc…`、`track3_figc_plain.py` `2d869ad9…`、`track3_figc_dcheck.py` `7dee8d15…`。

## 0. 決まっていること【決定】
- Anvilのjobごとの短い確かめ（todo14.md 11節、決定7-3aの2、R2-S6）：決定論のモードで短いrunを2本走らせ、最後の重みとoptimizerの状態のSHA-256を比べる。相手は、A・単純な増加・Constantでは「変えていない写し＋seedだけを置く起動」、b̄と再生では「評価の差し替えだけを外した起動」。通らなければ本番を始めずに止まる。step数はspecで決める。目的は「評価を足しても学習の計算が変わらないこと」（決定7-3aの2）。
- 閉じるもの（todo14.md 10節、S4）：val loss（最終と途中）、train loss、図、Aの推定値（probeの値）、これらを含むファイル（Slurmの標準出力、ledgerのlossの欄、評価の記録、W&Bのlossの欄）。W&Bへの送信は開く時点まで後回し。開く時点は、計画したrunがすべて終わったとき。
- 見てよいもの：status、job id、条件・seed・水準、exit code、batch、Aのbatchの並び、step数、読んだtoken数、S_A、b̄、t0、経過時間、SU（sacct）、発散の印（NaN・Infかどうか）、確かめの合否、SHA-256、再生とb̄のstepごとのLRとβ。
- 道具（todo14.md 10節）：状態の道具は見てよいものだけを出す。確かめの道具は合否と一致しなかった数だけを出す。記録の道具はlossの欄を閉じたファイルに書く（段階3のledgerは`final_val_loss`を開く欄に書くので、そのまま使わない）。
- 例外：失敗・発散したrunの原因の切り分けでは、そのrun自身の記録だけを見てよい（誰が・いつ・何を見たかをnotebookに書く）。
- 失敗の扱い（todo14.md 9節、S5、決定7-4）：基盤の理由の失敗は同じ設定・同じseedで1回だけ走らせ直す。こちらの設定が原因の失敗は直して走らせ直す（数に入れない）。発散（val lossがNaN・Inf）は記録に残し、走らせ直さない。記録は消さず、印をつけて残す。protocol 13.2：再試行は新しいrun_idを与えて失敗runと紐付ける。
- 名前（todo14.md 19節【提案、spec 16-xで確定】、CLAUDE.md 5節の行）：W&B group `exp03-step8-figc`。run `exp03-step8-figc_<cond>_mu<level>_s<seed>[_k<shift>]_B<batch tokens>_K<steps>_j<jobid>`。job名 `exp03-todo14-<unit>`。ledgerのroleと`job_type` `step8_figc_<cond>`、別のデータの順の組は`step8_figc_<cond>_shift`と欄`start_shard`。ledgerの`method`・`<unit>`・残りの細部はspec 16-xで決める。
- 作業ツリー（CLAUDE.md 10節）：AnvilのFigure Cのjobは`~/soap-cbs-figc`（別のclone、pullだけ。Figure Cのjobが走っている・待っている間はpullしない）。段階3のclone `~/soap-cbs-s3`は使わない。Macの作業ツリーは`/Users/issei/Documents/soap-cbs-figc`（spec 16-1のB7）。
- 道具のSHA-256をledgerに記録する（todo14.md 20節）。
- 起動の道具（spec 16-1）：run file 1つで1本のrunを起動する。`check`（`stop_at`・`state_hash`・`save_at`・`patches_off`・`deterministic`）は`purpose: "check"`のrunだけ。終了コード：0 最後まで・`stop_at`、2 run fileか環境の拒み（何も作らない）、3 有限でないval loss、4 食い違い、写しの`SystemExit`はそのコード、1 ほかの例外。記録は`run_dir`の`figc_launch.json`（開く）・`figc_evals.json`（開く）・`figc_lr.jsonl`（開く）・`figc_closed.json`（閉じる、600、`adapt`・`ramp`だけ）。`run_dir`は起動の時点であるフォルダで、`sweep`などがまだないこと。
- plainの道具（spec 16-2）：`scripts/track3_figc_plain.py`。写しを変えずに、写しの変数・seed・決定論のモードだけを置いて走らせ、stepで止める・状態のハッシュ・保存だけを行う。記録は`figc_plain.json`。

## 1. 確かめた事実【確認】
- 段階3のAnvilのjob（`experiments/exp03_track3_baseline/todo9_s3_anvil.sbatch`、spec 11-4c 6節）：1つのjobで、jobファイルのrunを順に走らせる（runごとに別のtorchrun・`SWEEP_OUT`・ledger）。jobのフォルダ`$PROJECT/runs/exp03/<job名>_j<jobid>/`が全runのcwd。Anvilの行（`--partition=ai`、`--account=cis261753-ai`、`--gpus-per-node=1`、`--cpus-per-task=12`、`--no-requeue`、`--signal=B:USR1@300`）、期待値の区画（torch 2.14.0+cu130、CUDA 13.0、cuDNN 92400、NCCL 2.30.7、triton 3.8.0、pip freezeのSHA-256 `d14a0a46…`、manifestのSHA-256 `a9c63e45…`、GPU `NVIDIA H100 80GB HBM3`、CPU 12）、USR1でtorchrunの子にSIGTERMを送り次のrunを始めない。
- 段階3のledgerの道具（`scripts/track3_muonh_s3_ledger.py`）：`run-start`がprotocol 13.2の必要な欄を埋めて（`check_required`）ledgerを`running`で作る。`run-finish`は`final_val_loss`を開く欄に書き、`run-status`が最終val lossを出す。`run-close`は閉じるファイルを`closed.tgz`に写すだけで、元のファイルは残す。`run-upload`はW&Bへ送る。
- 写しの記録のうちlossを含むもの：`sweep/metrics.jsonl`（評価の`val_loss`、`kind: "grad"`の行の`train_loss_first_mb`・`train_loss_batch`。`track3_muonh_s3.py` 555〜576行）、`sweep/summary.json`の`final_val_loss`、写しの標準出力（`print0`）とTrack 3のlog（cwdの`logs/`）。`sweep/s3_steps.jsonl`の欄は`step`・`read`・`B_sched`・`B_actual`・`eta`・`betas`・`grad_scale`・`bias_ratio`・`clock_s`・`wall`（traceを入れないとき。914〜933行）で、lossを含まない。
- 元の評価の点：段階2・3の写しとも65,536,000 tokensごと（`track3_sweep_common.py` 42行、`track3_muonh_s3.py` 58行）。段階2の写しでは、1×（524,288）・2×・4×の元の評価の点が、すでに125 stepごとの点をすべて含む【計算：ceil(m×65,536,000÷B)】。起動の道具がこの3つのcondで足す評価は0個。1/4×（`q`）では125・250・375…を足す。段階3の写し（A・単純な増加・再生は1/4×で始まる、b̄はb̄）では、最初の足す点はstep 125。
- 1 stepの時間（Bridges-2のH100、job 50010779、`S3.T_STEP`）：1/4× 0.297秒、1/2× 0.561、1× 1.096、2× 2.159、4× 4.274。
- 費用の前提（S11）：Anvilの短い確かめはrunごとに300秒【推測、控えめ】、runの時間の式はspec 11-4c 109行、runの上限は1.3倍＋900秒。
- Anvilのqueue（project doc `claude/todo12_s33_anvil_queue_decision_2026-11-18.md`のF6・F9、2026-11-18のユーザーの出力から）：保守の後の約22時間に出された1 GPUのjobで、6時間以下は91本中28本が始まり平均7.6時間待ち、6〜24時間は14本中6本・9.8時間、24時間超は12本中0本。`MaxJobsAccruePA=4`（アカウントごとに、待った時間の優先度が上がるjobは4本まで）。1人12 GPUまで。

## 2. 決めること（一覧）
- D1：16-3で作るもの・作らないもの
- D2：jobの形（1つのjobに何本のrunを入れるか）と名前（`<unit>`、Aのrun名、出し直し）
- D3：jobに渡すもの（jobファイル：16-4が書き、jobがrun fileを作る）
- D4：短い確かめ（N、相手、ずらしの組の相手、比べるもの、合格、落ちたとき）
- D5：時間（短い確かめと本番の上限の式、`--time`、USR1、本番の前の残り時間）
- D6：開くledger（欄、`method`、lossを読まずに状態を決める方法、出し直しのつなぎ）
- D7：lossを閉じる方法（閉じたファイル、写しの出力の行き先、閉じるファイルの一覧、権限）
- D8：状態の道具
- D9：W&B（開くまで送らない）
- D10：Anvilの環境の確かめと場所
- D11：テストと受け入れの条件

## 3. 決めること（一つずつ）
### D1：16-3で作るもの・作らないもの【決定】
- 決めた人と時刻：ユーザー、2026-12-06 14:08 EST（推薦を承諾）。
- 案：
  1. 作るもの（新しいファイルだけ）：
     - `scripts/track3_figc_ledger.py`：記録の道具。jobファイルの確かめ、run fileを作る、ledgerを始める・閉じる、短い確かめの比べ、lossを閉じたファイルに移す、状態の表示（状態の道具はこの道具の`status`）。標準ライブラリと`track3_figc_common.py`だけを読み込む（torchを読み込まない。ログインnodeで動く）。
     - `experiments/exp03_track3_baseline/todo14_anvil_run.sbatch`：Anvilの本番のjob。`DRY_RUN=1`で確かめとコマンドだけを出す。
     - `tests/test_figc_ledger.py`：CPUのテスト。
     - CLAUDE.md 5節のTODO14の行を、16-3で決めた名前（`method`・`<unit>`・Aのrun名）に書き直す。
  2. 既存のファイルは変えない。特に`track3_figc_launch.py`・`track3_figc_common.py`・`track3_figc_plain.py`・`track3_figc_dcheck.py`は、DeltaAIの確かめ（job 3734929）で走った版のまま使う。新しい関数が要れば新しいファイルに置き、既存の関数は読み込んで使う（写さない）。
  3. 作らないもの：投入の道具（jobファイルの書き手、13節の予算の確かめ、12節の順、「大」の規則、t0の解き方、再生の点の列の取り出し、ずらしkの計算、`plan_path`の確かめ、`sbatch`を呼ぶscript）は16-4。照らし合わせ（初期重みのハッシュ、batchの並び、LR・β）、開く手順、W&Bへの送信、判定の表、図は16-5。
  4. 作業の場所：Macのclone `/Users/issei/Documents/soap-cbs-figc`、枝`feat/16-3-figc-anvil`、mainへの`--no-ff`のmergeは手順4の後（16-1・16-2と同じ）。
- 理由：
  1. 起動の道具とplainの道具を変えると、DeltaAIの確かめは古い版の確かめになる（避けたい失敗4）。16-2も既存のファイルを変えなかった（spec 16-2 0節）。
  2. 状態の道具を記録の道具の一部にするのは段階3と同じ形（`run-status`）。ledgerの欄の名前を1か所で持てる。
  3. jobと記録の道具をjobファイルで切り離せば、16-4を待たずに、手で書いたjobファイルでテストと`DRY_RUN`ができる。
- ほかの案：(b) 状態の道具を別のファイル（`track3_figc_status.py`）にする（閉じたファイルを読む道具と読まない道具を、ファイルで分けられる）。(c) 16-3と16-4を1つのspecにする（jobファイルの書き手と読み手を同時に決められるが、specが大きくなり、承認と実装が遅れる）。

### D2：jobの形と名前【決定】
- 決めた人と時刻：ユーザー、2026-12-06 14:18 EST（推薦を承諾）。
- 案：
  1. 1つのjobに、本番のrunを1本だけ入れる。同じjobの中で、そのrunの短い確かめ（D4）を先に走らせ、通ったら本番を始める（同じnode）。
  2. job名：`exp03-todo14-<unit>`。`<unit>`＝`<cond>-mu<level>-s<seed>[-k<shift>][-r<n>]`。`-k<shift>`は別のデータの順の組だけ（`start_shard`の値）。`-r<n>`は9節の走らせ直し（1回目の走らせ直しが`-r1`）。
  3. run名（＝ledgerの`run_id`＝W&Bの名前）：`exp03-step8-figc_<cond>_mu<level>_s<seed>[_k<shift>]_B<batch tokens>_K<steps>_j<jobid>`。
     - `<cond>`：`adapt`・`q`・`x1`・`big4`・`big2`・`bbar`・`ramp`・`replay`（spec 16-1のcondと同じ）。
     - `B`：段階2の4つ（`q`・`x1`・`big2`・`big4`）はそのbatch。`bbar`はb̄_int（spec 16-1 4-2）。`adapt`・`ramp`・`replay`は始めのbatch 131,072（写しの`B_MIN`、`track3_muonh_s3.py` 56・664行。`replay`はAの並びの最初）。
     - `K`：S_A（A以外のrunは、起動の前にrun fileで決まっている）。
     - 例外：`adapt`は`K`を書かない（S_AはAの結果で、起動の前に決まらない）。`exp03-step8-figc_adapt_mu<level>_s<seed>[_k<shift>]_B131072_j<jobid>`。
  4. 走らせ直しは新しいjob（新しいjob idなので`run_id`も新しい）。前の`run_id`をledgerの`retry_of`に書く（D6）。短い確かめに落ちたjob・本番が始まらなかったjobも記録を残す（D6）。
- 理由：
  1. 始まりやすさ：保守の後のAnvilでは、1 GPUで6時間以下のjobは91本中28本が始まり、24時間超は12本中0本（1節、F6）。1本のjobの長さは、上限がいちばん大きいrunでも約8.9〜9.4 GPU時間（設計の記録 662行）に短い確かめを足した程度。相手をまとめると15時間を超える。
  2. 12節の順と13節の確かめ：Aが終わるたびにそのseedの相手を出し、出すたびに予算を確かめる。1 job＝1 runなら、投入の単位と確かめの単位が同じになる。
  3. 9節の走らせ直しはrun単位。1 job＝1 runなら、nodeの故障などが他のrunを巻き込まない。
  4. 並べて走らせられる（1人12 GPUまで、1節）。
  5. `adapt`の名前から`K`を外すのは、起動の時点で値がないため。Tは同じ水準のどのrunでも同じなので、名前に入れても区別の役に立たない。
- 代償：短い確かめがrunの数だけ要る（費用はD4・D5で計算する）。`MaxJobsAccruePA=4`なので、待っているjobのうち待った時間で優先度が上がるのは4本までで、ほかはbackfill頼み【推論】。
- ほかの案：
  - (b) Aが終わった（水準, seed）ごとに、相手の5〜6本を1つのjobにまとめる。短い確かめはjobに1組か、相手の種類ごとに1組で済み、jobの数も減る。ただしjobが15〜25時間ほどになり、F6では始まりにくい。1つの失敗が同じjobのrunを巻き込む。
  - (c) 6時間以下に収まるように2〜3本をまとめる（(a)と(b)の間）。まとめ方の規則が16-4に要る。

### D3：jobに渡すもの（jobファイル）とrun fileの作り方【決定】
- 決めた人と時刻：ユーザー、2026-12-06 14:20 EST（推薦を承認）。
- 案：
  1. 投入の道具（16-4）が、jobごとにjobファイルを1つ書く：`$PROJECT/runs/exp03/figc/jobs/<unit>.json`（新しいファイルにだけ書き、上書きしない）。lossも計画の値も計画のファイルのSHA-256も入らないので、開いてよいファイル（段階3のjobファイルはθを含むので600だった）。sbatchには`--export=ALL,FIGC_JOB_FILE,FIGC_JOB_SHA256,SUBMIT_COMMIT`で渡す。jobはSHA-256を照らしてから使う。
  2. jobファイルの欄（schema `"figc-job/1"`、ほかの欄は拒む）：
     - `unit`：D2の`<unit>`。
     - `rerun`：0以上の整数。0は初回、nは`-r<n>`。
     - `retry_of`：`rerun`が0ならnull、それ以外は前のrunの`run_id`。
     - `retry_reason`：`rerun`が0ならnull、それ以外は`"infrastructure"`（基盤の理由。1回だけ）か`"our_setting"`（こちらの設定が原因。数に入れない）。todo14.md 9節の区別。回数の確かめは16-4。
     - `run`：spec 16-1のrun fileの中身。`purpose`は`"production"`、`check`はnull、`run_id`と`run_dir`はnull（jobが埋める）。
     - `short_check`：`{"steps": N, "partner": "plain"か"eval_off"}`。D4の規則と同じこと。
     - `time`：D5で決める欄（上限の秒と`--time`）。
     - `submission`：16-4が書くobject（中身は16-4で決める）。16-3の道具が見るのは`commit`だけ（`SUBMIT_COMMIT`と同じこと）で、ほかはledgerにそのまま写す。
  3. jobの始めに、記録の道具の`make-runs`が、jobファイルから3つのrun fileをjob dirに書く（新しいファイルにだけ）：
     - `run.json`（本番）：`run`に`run_id`（D2の名前＋`_j<jobid>`）と`run_dir`（`<job dir>/run`）を入れたもの。
     - `check_launch.json`（短い確かめの、起動の道具の側）：`purpose: "check"`、`run_id`はnull、`run_dir`は`<job dir>/check_launch`、`check`は`{stop_at: N, state_hash: true, save_at: [], patches_off: [], deterministic: true}`。ほかの欄は`run`と同じ。
     - `check_partner.json`（相手）：`partner`が`plain`なら、plainの道具のファイル（`figc-plain/1`。`env`はspec 16-1の`copy_env`で`run`から作る。seed、`stop_at` N、`state_hash` true、`save_at` []、`deterministic` true、`made_from`は`check_launch.json`のpathとSHA-256）。`eval_off`なら、`check_launch.json`と同じで`patches_off: ["eval"]`、`run_dir`は`<job dir>/check_partner`。
     - 3つとも、spec 16-1の`load_run`（plainはplainの道具の`load_plain`）を通す。通らなければ、jobはGPUを使う前に止まる。
  4. run名・`unit`・job名は、記録の道具の1つの関数が`run`の欄（と`rerun`）から作る。16-4もこの関数を読み込んで使う。jobの始めに、jobファイルの`unit`とSlurmのjob名がこの関数の結果と同じことを確かめる。
- 理由：
  1. 16-4との境目が、1つのファイルの形だけになる。手で書いたjobファイルで、16-3のテストと`DRY_RUN`ができる（D1の理由3）。
  2. job idは投入の後にしか決まらないので、`run_id`と`run_dir`はjobが埋めるしかない。
  3. 段階3の前例（jobファイル＋SHA-256＋`SUBMIT_COMMIT`、spec 11-4c 6・7節）と同じ守り方。
  4. 名前を1か所で作れば、16-3と16-4で食い違わない。
- ほかの案：
  - (b) 投入の道具がrun fileそのものを書き、`run_id`・`run_dir`には置き換え用の印を入れ、jobが置き換える。ファイルの形が1つ減るが、印の置き換えと、印が残っていないことの確かめが要る。
  - (c) jobファイルを600にする（段階3と同じ）。Figure Cのjobファイルは閉じる値を含まないので、開いてよいほうが状態の確かめに使える。

### D4：短い確かめ（N・相手・合格・落ちたとき）【決定】
- 決めた人と時刻：ユーザー、2026-12-06 14:22 EST（推薦を承認。別のデータの順の組の相手を`eval_off`にすることを含む）。
- 材料【計算：run `run_yh52vdeyeeqg9jk4qctafrwpta`】：
  - DeltaAIの確かめのjob 3734929の、決定論のモードの300 stepのsub-runの時間（1/4×で214〜265秒、1×で537〜556秒、2×で982〜1,017秒、4×で1,875〜1,904秒）に直線を当てると、起動など約126秒＋1 stepあたり2.80×10⁻⁶秒×batch。H100の決定論でない表（4×で1 tokenあたり2.04×10⁻⁶秒）の約1.37倍。AnvilのH100の決定論のモードの速さは【未確認】。
  - 短い確かめ（2本）の合計の見込み（AnvilのH100で、決定論の倍率fと起動S秒を仮定。b̄は645,000で上の側）：
    | 仮定 | N＝150をすべてに（案a） | N＝150と、評価を足さない3つ（x1・big2・big4）は25（案b） | S11の仮定（runごとに300秒） |
    |---|---|---|---|
    | f＝1.0、S＝180 | 段3の42本で8.1時間、78本で13.7時間 | 5.9時間、11.4時間 | 3.5時間、6.5時間 |
    | f＝1.37、S＝144 | 8.8時間、14.3時間 | 5.7時間、11.2時間 | 同上 |
    | f＝2.0、S＝180 | 12.1時間、19.6時間 | 7.6時間、15.1時間 | 同上 |
  - jobあたり（f＝1.37の行）：4×の組は案aで約2,045秒、案bで約581秒。1/4×で始まるcondは約410秒。
- 案：
  1. N（短い確かめのstep数）：`q`・`adapt`・`ramp`・`bbar`・`replay`は150。`x1`・`big2`・`big4`は25（案b）。
     - 150の理由：起動の道具が足す最初の評価はstep 125。150なら、その評価の後に25回の更新が入り、評価が学習の状態を変えれば、step 150の状態のハッシュに出る。
     - 25の理由：段階2の写しの1×・2×・4×では、元の評価の点（65,536,000 tokensごと）が125 stepごとの点をすべて含むので、起動の道具が足す評価は0個【計算：ceil(m×65,536,000÷B)】。この3つの確かめで見られるのは、評価以外の包み（初期重みのハッシュ、有限でないval lossで止める包み）とAnvilのnodeでの決定論の一致だけで、長く走らせても見るものが増えない。
     - どのcondでも、N＜S_A（S_Aは最小でもT÷2,097,152で、T＝1.70Bなら812）【計算】。
  2. 相手（spec 16-1の`check`、D3の`partner`）：
     - `start_shard`が0の`adapt`・`ramp`・`q`・`x1`・`big2`・`big4`：`plain`（変えていない写し＋seedだけを置く起動。todo14.md 11節のとおり）。
     - `bbar`・`replay`：`eval_off`（評価の差し替えだけを外した起動。todo14.md 11節のとおり）。
     - 別のデータの順の組（`start_shard`が0でない`adapt`・`bbar`・`replay`）：`eval_off`。事前登録はAの相手を`plain`としているが、変えていない写しはshard kから読めない（DeltaAIの確かめ6では、名前を回したデータの組を別に作った）。決定7-3aの目的は「評価を足しても学習の計算が変わらないこと」なので、評価の差し替えだけを外した起動で目的を満たす。ずらしの差し替えそのものは、DeltaAIの確かめ6で確かめた。【事前登録の文が決めていない場合を埋める。ユーザーの判断】
  3. 走らせ方：本番と同じnode・同じjobで、`check_launch`→`check_partner`→比べ、の順。どちらも決定論のモード（`CUBLAS_WORKSPACE_CONFIG=:4096:8`をこの2本の環境にだけ置く）。本番の環境には置かない（D10）。
  4. 合格（すべて満たす）：
     - 2本とも終了コード0で、`status`が`stopped_at`、止まったstepがN。
     - 2本の状態のハッシュ（重みとoptimizerの状態のSHA-256）が等しい。
     - 2本の初期重みのハッシュが等しい（相手が`eval_off`のとき。`plain`は記録しないので比べない）。
     - 評価を足すcond（Nが150の5つ）では、起動の道具の側の`figc_evals.json`にstep 125があり、それが足した評価であること：`eval_off`なら相手の`figc_evals.json`にstep 125がない。`plain`なら、step 125の前までに読んだtoken数が65,536,000未満（段階3の写しは`check_launch`の`s3_steps.jsonl`の`read`から、段階2の`q`は125×131,072）で、元の点ではない。
  5. 落ちたとき：本番を始めずにjobを終える（終了コードは0でない）。ledgerに`failed`と理由の種類（`short_check_mismatch`か`short_check_error`）を書く（D6）。
     - 一致しなかった（`short_check_mismatch`）：CLAUDE.md 8節の止める条件（実装の食い違い）。そのcondの投入を止め、原因を切り分ける。自動で走らせ直さない。
     - 短い確かめのrunが途中で止まった（`short_check_error`）：todo14.md 9節の区別（基盤かこちらの設定か）を、そのrun自身の記録で切り分けてから決める。
  6. 記録：短い確かめの2本にはledgerを作らない（spec 16-2のR1-S7と同じ）。合否・N・相手・2つのハッシュ・評価のstep・時間は、本番のrunのledgerの`short_check`の欄に書く（D6）。2本の`sweep/`・`console.txt`・`logs/`はlossを含むので閉じる（D7）。
- 理由：
  1. 事前登録（11節）の比べる相手と、決定7-3aの目的（評価を足しても学習が変わらないこと）に合わせた。
  2. 費用：案bは案aより、78本の合計で約2.3〜4.5 GPU時間少ない。4×のjobでは、1本あたり約24分（f＝1.37）短くなる。
  3. 評価を足したことを合格の条件に入れれば、評価が足されないまま一致する（何も確かめていない）合格を防げる。
- 代償：S11の仮定（78本で6.5時間）より、案bでも約5〜9 GPU時間多い。13節の予算の確かめ（16-4）は、D5で決める上限の式で数える。使える量（約585 SU）と段0の上限（約553）の差は約32なので、収まる見込み【推論。投入の前の確かめで数える】。
- ほかの案：
  - (a) 8つのcondすべてでN＝150。形が1つで済むが、4×のjobが約24分長くなり、見るものは増えない。
  - (c) N＝300（DeltaAIと同じ）。足した評価を2回（125・250）通るが、費用は案aの2倍近く（起動の時間は変わらないので2倍よりは少ない）。

### D5：時間（上限の式・`--time`・USR1・本番の前の残り時間）【決定】
- 決めた人と時刻：ユーザー、2026-12-06 14:24 EST（推薦を承認）。
- 決まっていること【決定：todo14.md 13節】：runの時間の式はspec 11-4c 109行（段階3の写し：T×(0.297÷131,072)×1.2×p＋600秒、p＝1.22〔probeあり〕か1.0。固定batch：K×t(b)×1.2＋600秒）、runの上限は1.3倍＋900秒。足した評価1回15秒・短い確かめ300秒は【推測】で、specで決めてよい。
- 案：
  1. 本番のrunの見込みe_run（秒）：
     - `adapt`：T×(0.297÷131,072)×1.2×1.22＋600＋15×n。nは足す評価の数の上限で、floor((floor(T÷131,072)−1)÷125)（S_AはT÷131,072以下）。
     - `ramp`・`bbar`・`replay`：T×(0.297÷131,072)×1.2＋600＋15×floor((S_A−1)÷125)。
     - `q`・`x1`・`big2`・`big4`：S_A×t(B)×1.2＋600＋15×n。nは起動の道具が実際に足す評価の数（125の倍数のstepのうち、写しの元の評価の点〔`sweep.eval_steps(B, S_A, 65,536,000)`〕にないもの）。t(B)はjob 50010779の表。
  2. 本番の上限cap_run＝ceil(1.3×e_run＋900)秒（事前登録のとおり）。
  3. 短い確かめの見込みe_chk＝2×(180＋N×t(b₀)×2)秒、上限cap_chk＝ceil(1.3×e_chk)秒。
     - b₀は始めのbatch（`adapt`・`ramp`・`replay`・`q`は131,072、`x1`・`big2`・`big4`はそのbatch、`bbar`はb_hi〔n_hiが0ならb_lo〕）。t(b₀)は表の点の間を直線でつなぐ。
     - 決定論のモードの倍率2と起動180秒は【推測】（spec 16-2の見込みの前提と同じ）。DeltaAIの実測（GH200で約1.37倍、起動など約126秒、D4の材料）より大きい側。
  4. jobの`--time`＝cap_run＋cap_chkを15分単位に切り上げた値。jobファイルの`time`に、e_run・cap_run・e_chk・cap_chk・`--time`（秒）を書き、jobの始めに、記録の道具が式で計算し直して同じことと、Slurmのjobの時間の上限が同じことを確かめる。違えばGPUを使う前に止まる。
  5. 本番の前の残り時間：短い確かめの後、残り（時間の上限−jobの経過）がcap_run以上のときだけ本番を始める。足りなければ本番を始めず、ledgerに`failed`、理由の種類`time_left`（9節の「こちらの設定が原因」）。
  6. USR1：`--signal=B:USR1@300`（段階3と同じ）。受けたら、走っているtorchrunにSIGTERMを送り、ledgerの理由の種類を`time_limit`にする（9節の「こちらの設定が原因」。直して走らせ直し、1回の数に入れない）。
  7. 式の定数（1.2、1.22、600、15、180、2、1.3、900）は、このspecで固定する。jobが時間切れになったときだけ、specの改めで変える（値を見ずに決められる）。
  8. 16-4の13節の予算の確かめでは、runの上限として、このjobの`--time`を数える（Slurmが取っておく時間で、費用の上限）。
- 例【計算：run `run_5e6fhdbjw6z25ks6r21amn5kd6`。T＝1,703,936,000】：
  | cond | S_A＝4,450 | S_A＝9,025 |
  |---|---|---|
  | `adapt` | 本番3.07時間・確かめ11.7分・`--time` 3:30 | 同じ（S_Aに依らない） |
  | `ramp`・`replay` | 2.33時間・11.7分・2:45 | 2.53時間・11.7分・2:45 |
  | `bbar` | 2.33時間・18.6分・2:45 | 2.53時間・13.4分・3:00 |
  | `q` | 1.19時間・11.7分・1:30 | 1.92時間・11.7分・2:15 |
  | `x1` | 2.58時間・10.2分・2:45 | 4.75時間・10.2分・5:00 |
  | `big2` | 4.63時間・12.5分・5:00 | 8.91時間・12.5分・9:15 |
  | `big4` | 8.71時間・17.1分・9:00 | （走らせない：「大」の規則） |
  - いちばん長いjobは`--time`で約9:15（T＝5.44Bの`x1`でS_A＝18,050、`big2`でS_A＝9,025も同じ）。
- 理由：
  1. 本番の式は事前登録のまま。短い確かめの分だけを、S11の「runごとに300秒」から、N・batchで決まる式に置き換える（D4で費用が300秒を超えると分かったため）。
  2. 15分単位の`--time`は、1時間単位（段階3）より取っておく時間が少なく、backfillで入りやすい（F8：backfillは正確な時間の上限を要る）【推論】。
  3. 残り時間の確かめとUSR1は、段階3と同じ守り方で、途中で切れるrunを作らない。
- ほかの案：
  - (b) 短い確かめにも1.3倍＋900秒を使う（上限が約15分ずつ長くなる）。
  - (c) `--time`を1時間単位に切り上げる（段階3と同じ。jobあたり平均で約22分多く取っておく【推論】）。

### D6：開いてよいledger（置き場所・欄・`method`・lossを読まない状態の決め方）【決定】
- 決めた人と時刻：ユーザー、2026-12-06 14:26 EST（推薦を承認）。
- 確かめた事実【確認：コード】：既存のledgerの読み込み（`track3_sweep_ledger.load_all`・`load_all3`、`track3_muonh_ledger.load_all`、`track3_muonh_s3_ledger.load_all`・`load_runs`）は、どれも自分のW&B groupの接頭辞のファイル（例：`exp03-step5-muonh-s3_*.json`）だけを読む。`exp03-step8-figc_*.json`は読まない。既存のledgerの状態は`running`・`complete`・`diverged`・`stopped_cap`・`failed`（`track3_ledger.STATUSES`）、無効の印は`invalid: true`（`track3_sweep_ledger.is_invalid`）。
- 案：
  1. 置き場所と作る時：本番のrun 1本につきledger 1つ、`$PROJECT/ledger/runs/<run_id>.json`（CLAUDE.md 6節のとおり）。jobの始め（run fileを作り、環境を確かめた後、短い確かめの前）に記録の道具の`run-start`が作る。書くのは記録の道具だけ。開いてよいファイル（lossも、Aの推定値も、計画のファイルのSHA-256も入れない）。Figure Cの道具が読むのは`exp03-step8-figc_*.json`のうち`experiment`・`todo`・`stage`が`exp03`・`todo14`・`step8`のものだけ。
  2. protocol 13.2の必要な欄（`check_required`と同じ19欄、nullを許さない）：
     | 欄 | 値 |
     |---|---|
     | `run_id` | D2の名前 |
     | `protocol_revision` | 投入のcommit（`SUBMIT_COMMIT`、jobのHEADと同じこと） |
     | `role` | `step8_figc_<cond>`、別のデータの順の組は`step8_figc_<cond>_shift` |
     | `method` | `muonh_figc`（8つのcondで同じ。condは`cond`の欄に書く） |
     | `horizon_ot` | 段階3の写し（`adapt`・`ramp`・`bbar`・`replay`）は`figc_T<T>`、段階2の写しは`figc_K<S_A>` |
     | `global_sequences`・`tokens_per_update` | 名前のBを1,024で割った値・名前のB |
     | `seed_role` | `main`（211・307・419）、`added`（503・607・701）、`shift`（809・907・1009） |
     | `seed` | run fileのseed |
     | `model_parameters` | 段階3のledgerと同じ定数 |
     | `planned_tokens` | 段階3の写しはT、段階2の写しはS_A×B |
     | `gpu_model`・`gpu_count` | `nvidia-smi`の名前・1 |
     | `estimated_gpu_hours`・`hard_gpu_hour_cap` | (e_chk＋e_run)÷3,600・`--time`÷3,600（D5） |
     | `data_manifest_hash` | 学習のmanifestのSHA-256 |
     | `optimizer_config_hash`・`lr_schedule_hash` | 記録したコードのSHA-256の一覧から作るSHA-256（段階3と同じ作り方） |
     | `experiment` | `exp03` |
  3. ほかの欄（specの本文で全部を並べる）：`todo`・`stage`・`cond`・`level`・`mult`・`start_shard`・`tokens`・`steps`・`batch_tokens`・b̄の値、`plan_path`・`plan_key`（値もSHA-256も書かない）、jobファイル・3つのrun fileのpathとSHA-256、`submission`、`retry_of`・`retry_reason`、`time`（D5）、job id・job名・host・GPUとdriver・版・pip freezeのSHA-256、道具とコードのSHA-256（todo14.md 20節）、`short_check`（D4）、本番の結果（起動の道具の`status`・終了コード・止まったstep・`nonfinite_step`・`mismatch`の中身、初期重みのハッシュ、評価の数、S_A〔`adapt`は写しの`s3_steps.jsonl`の行の数と`summary.json`の`train_steps`が同じこと〕、読んだtoken数、batchが変わったstep）、始めと終わりの時刻・経過、閉じたファイルのpath（D7）、`wandb_status: "deferred"`（D9）。
  4. 状態（lossを読まずに、起動の道具の`figc_launch.json`・torchrunの終了コード・jobの出来事から決める）：
     | `status` | いつ | `failure_reason` |
     |---|---|---|
     | `running` | 走っている間。`phase`は`short_check`か`production` | null |
     | `complete` | 起動の道具が`finished`・終了コード0、写しの`summary.json`の`finished`がtrue、`adapt`以外はstep数がS_Aと同じ | null |
     | `diverged` | 起動の道具が`nonfinite`（終了コード3。val lossがNaN・Infで止まった、spec 16-1のB3） | null（`nonfinite_step`を書く） |
     | `stopped_cap` | USR1を受けた | `time_limit` |
     | `failed` | 短い確かめに落ちた・残り時間が足りない・起動の道具が`mismatch`（4）・写しの`SystemExit`・ほかの例外・起動の拒み（2）・記録がない | `short_check_mismatch`・`short_check_error`・`time_left`・`mismatch`・`copy_exit`・`error`・`refused`・`no_record` |
  5. 後から書く印（ユーザーの指示で、記録の道具の`run-mark`が書く。消さない）：
     - `failure_class`：`infrastructure`か`our_setting`（9節の区別。そのrun自身の記録で切り分けた後に決める）。
     - `invalid: true`と`invalid_reason`（例：`our_setting`の失敗は数に入れない）。
     - jobがqueueから消えたのに`running`のままのledgerは、状態の道具が`stale`と出す（D8）。ユーザーの指示で`run-finish --lost`が`failed`・`lost`にする。
  6. 走らせ直しのつなぎ：新しいledgerの`retry_of`に前の`run_id`を書く（jobファイルから）。前のledgerは変えない（CLAUDE.md 3節：既存の記録を変えない）。
- 理由：
  1. 置き場所はCLAUDE.md 6節のとおりで、既存の道具の読み込みと混ざらない【確認】。
  2. `method`を1つにすると、段階2・3のledger（`muonh_s2`・`muonh_s3`など）と取り違えない。condの区別は`cond`と`role`で足りる。
  3. 状態を開いてよい記録（起動の道具の記録と終了コード）だけで決められるので、状態を知るためにlossを開かなくてよい（避けたい失敗3）。
  4. 失敗の分類（基盤かこちらの設定か）は、切り分けの後でしか決まらないので、後から書く印にする。
- ほかの案：
  - (b) `method`をcondごとに分ける（例：`muonh_figc_adapt`）。`role`と同じ情報を2つの欄に持つことになる。
  - (c) Figure Cのledgerを別のフォルダ（`$PROJECT/ledger/figc/`）に置く。混ざる心配はさらに減るが、CLAUDE.md 6節の置き場所と違う。

### D7：lossを閉じる方法【決定】
- 決めた人と時刻：ユーザー、2026-12-06 14:28 EST（推薦を承認）。
- 確かめた事実【確認：コード】：
  - 段階3の写しの閉じるファイルは`cbs_probe.jsonl`・`s3_alg1.jsonl`・`metrics.jsonl`・`s3_trace.jsonl`・`s3_plan_ref.json`（`track3_muonh_s3.CLOSED_FILES_S3`）。段階3の開いてよい欄`OPEN_KEYS_S3`には`final_val_loss`が入っている（段階3ではlossを閉じなかった）。ほかの欄（`train_steps`、`batch_change_steps`、`bias_ratio_max`、`dn`〔stepの時間の比べ〕など）はlossでも推定値でもない。
  - spec 16-1の`track3_figc_common`には、開くファイル用の`dumps_guarded`（名前に`loss`を含む鍵と`plan_sha256`を、入れ子の中まで拒む）と、`figc_closed.json`用の`dumps_closed`（名前に`loss`を含む鍵を拒む）がある（347〜371行）。spec 16-2は、sub-runの標準出力と標準エラーを`console.txt`（閉じる）に流し、Slurmの標準出力にはjobの行と合否だけを出した（R1-M3）。
- 案：
  1. 閉じた記録：本番のrun 1本につき1つ、`$PROJECT/ledger/figc_closed/<run_id>.json`（権限600、フォルダは700、新しいファイルにだけ書く）。本番が始まったrunの終わりに、記録の道具の`run-finish`が書く。`dumps_closed`は`loss`を含む鍵を拒む作りなので、この記録だけは記録の道具の専用の書き手で書く（lossの鍵を書くのは、道具の中でこの1か所だけ）。中身：`run_id`、`final_val_loss`（写しの`summary.json`の値をそのまま）、そのrunの閉じるファイルのpathとSHA-256。開いてよいledgerには、閉じた記録のpathと「書いた」だけを書き、閉じた記録のSHA-256は書かない（N1と同じ考え）。
  2. 出力の行き先：3本のrun（`check_launch`・`check_partner`・本番）とも、torchrunの標準出力と標準エラーをそのrunの`<run_dir>/console.txt`（閉じる）へ流す。cwdを`run_dir`にするので、Track 3のlogは`<run_dir>/logs/`に入る。Slurmの標準出力には、jobのscriptの行と記録の道具の行（開いてよいものだけ）しか出さない。
  3. 人が開いてよいもの（決めた一覧。job dirのほかのファイルはすべて閉じる）：ledger、jobファイル、3つのrun file、`figc_launch.json`・`figc_evals.json`・`figc_lr.jsonl`・`figc_plain.json`、写しの`sweep/s3_steps.jsonl`、Slurmの標準出力、`gpu_memory.csv`・`pip_freeze.txt`。写しの`summary.json`・`hparams.json`・`s3_summary.json`（段階2の写しでは対応するファイル）は、人は開かない。記録の道具だけが読み、決めた欄だけをledgerに写す。
  4. ledgerに写してよい欄：段階3の写しは`OPEN_KEYS_S3`から`final_val_loss`を除いたもの。段階2の写しは同じ考えで作る一覧（specの本文で並べる）。ledgerは`dumps_guarded`で書くので、名前に`loss`を含む鍵は1つも置けない。発散の印（写しの`val_loss_all_finite`）は、ledgerでは`evals_all_finite`という名前で写す。
  5. 道具の守り：記録の道具は、ledgerとほかの開くファイルを`dumps_guarded`で書き、閉じた記録だけを専用の書き手で書き、画面には開いてよいものだけを出す。CPUのテストで、作り物の閉じるファイルに目印の値（例：`val_loss` 3.14159265、計画のSHA-256の偽の値）を入れ、ledger・Slurmの標準出力にあたる出力・状態の道具の出力のどこにも出ないことを確かめる（spec 16-2の9節の8と同じ形）。
  6. 例外（todo14.md 10節）：失敗・発散したrunの原因の切り分けでは、そのrun自身の記録（`console.txt`など）だけを見てよい。誰が・いつ・何を見たかをnotebookに書く。
  7. 消さない・移さない：job dirのファイルはAnvilにそのまま残す。写しのファイルの権限は変えない（閉じるのは決めた一覧と道具の守りによる。spec 16-2と同じ）。
- 理由：
  1. 状態に要る値は開いてよい記録とledgerにあり（D6）、人がlossの入るファイルを開く必要がない。
  2. 開いてよいものを一覧で決めれば、新しいファイルが増えても、一覧にないものは閉じたままになる（閉じるものを並べるより漏れにくい）。
  3. 閉じた記録を1か所（`figc_closed/`）にまとめると、開く時点（16-5）で読むものがはっきりする。
- ほかの案：
  - (b) 段階3のように、閉じるファイルを`closed.tgz`（600）に写す。写しが増えるだけで、閉じる守りは変わらない。
  - (c) 本番の終わりに、写しのlossを含むファイルの権限を600にする。同じグループのほかの人が読めなくなるが、私たちが開かないための守りは変わらない。

### D8：状態の道具【決定】
- 決めた人と時刻：ユーザー、2026-12-06 14:29 EST（推薦を承認）。
- 案：
  1. 呼び方：`python scripts/track3_figc_ledger.py status --ledger-dir $PROJECT/ledger/runs --jobs-dir $PROJECT/runs/exp03/figc/jobs`（ログインnodeで動く。torchを読み込まない）。pathはどれも引数で渡す（既定のpathを道具の中に持たない）。
  2. 読むもの：Figure Cの開いてよいledger（D6の選び方）、jobファイル、`squeue -h -u $USER -o "%i %j %T %M %l"`、`sacct -X -n -P -o JobID,JobName,State,ExitCode,Elapsed,Start,End`（job名が`exp03-todo14-`で始まるものだけ）。squeueとsacctは道具が自分で呼ぶ（読むだけ）。テストでは、その出力を書いたファイルを`--queue-file`・`--sacct-file`で渡す。
  3. 読まないもの：閉じた記録のフォルダ（`$PROJECT/ledger/figc_closed/`）とjob dirの中のファイル。道具はjob dirの中を開かない（要るものは、jobの間に記録の道具がledgerに写してある）。
  4. 出すもの（runごとに1行）：`unit`、`run_id`、cond・水準・seed・ずらし、job idとSlurmの状態、ledgerの`status`・`phase`・`failure_reason`・`failure_class`・`invalid`、短い確かめの合否、S_A（`adapt`は終わった後の値）、b̄、t0（`ramp`。ledgerの欄から）、発散の印（`nonfinite_step`）、経過時間とGPU時間（sacct）、`retry_of`。
  5. まとめの行：状態ごとの本数、Figure CのjobのGPU時間の合計（sacctの経過×1 GPU。13節の「使った量」の数え方）、走っている・待っているjobの`--time`の合計、`stale`の一覧（ledgerが`running`なのに、そのjobがqueueにもない）、jobファイルはあるのにledgerがない投入（待っているか、jobが始まる前に止まった）。
  6. `--json <path>`で、同じ中身を新しいファイルに書ける（`dumps_guarded`。16-4の投入の道具が読み込んで使えるよう、関数としても出す）。
  7. 出さないもの：lossの値（最終・途中・train）、Aの推定値、計画の値と計画のファイルのSHA-256、閉じた記録のpath以外の中身。CPUのテストで、D7の目印の値が出力に出ないことを確かめる。
- 理由：
  1. 13節の予算の確かめ（使った量、走っている・待っているjobの上限）と、12節の順（Aが終わったか、S_A）に要る値を、lossを開かずに1つのコマンドで見られる。
  2. job dirの中を開かないので、閉じるファイルを誤って読むことがない（読むのはledger・jobファイル・squeue・sacctだけ）。
  3. 状態の行の作り方を、段階3の`run-status`（ledgerとsqueueから作る）にそろえた。
- ほかの案：
  - (b) 状態の道具がjob dirの`figc_launch.json`も読む（走っている間のstepの進み具合が見えるが、`figc_launch.json`は終わりにしか書き直されないので、走っている間の進み具合は分からない【確認：spec 16-1 6-1の5・11、`track3_figc_launch.py` 166〜173・241行】）。
  - (c) squeue・sacctの出力を毎回ファイルで渡す（段階3の`--queue`と同じ。道具が外のコマンドを呼ばないが、手順が1つ増える）。

### D9：W&B（開く時点まで送らない）【決定】
- 決めた人と時刻：ユーザー、2026-12-06 14:30 EST（推薦を承認）。
- 決まっていること【決定：todo14.md 10節】：W&Bへの送信は開く時点（計画したrunがすべて終わったとき）まで後回し。W&B group `exp03-step8-figc`、run名＝`run_id`（CLAUDE.md 5節）。
- 確かめた事実【確認：`grep`】：写し（`track3_sweep37_adapt.py`・`track3_sweep37_tuned.py`）、写しが読み込む`track3_muonh_s3.py`・`track3_sweep_common.py`・`track3_sweep37_cbs.py`、Figure Cの道具（`track3_figc_*.py`）、DeltaAIのjobのscriptには、`wandb`という語が1つもない。
- 案：
  1. 16-3のjobと記録の道具は、W&Bに何も送らない（`wandb`を読み込まない）。CPUのテストで、記録の道具とjobのscriptに`wandb`の読み込みと呼び出しがないことを確かめる。
  2. ledgerには`wandb_group`（`exp03-step8-figc`）、`wandb_run_name`（`run_id`）、`job_type`（`role`と同じ）、`wandb_status: "deferred"`を書く。名前は今決めておき、送るのは後。
  3. 送る道具と、送る中身（開いてよい欄と、開いた後のlossの曲線）は16-5で決める。開く時点の前に送ることはしない。
- 理由：
  1. 事前登録のとおり。W&Bのrunの画面にはlossの欄が出るので、走っている間に送ると、閉じるものが開く（todo14.md 10節）。
  2. 名前と`job_type`をledgerに今書いておけば、16-5の送る道具はledgerから名前を作り直さずに済む。
- ほかの案：(b) 開いてよい欄（状態・時間・batchの並び）だけを今送り、lossは後で同じrunに足す。W&Bの側でlossの欄を確実に隠す方法を確かめる手間があり、誤って送る恐れが残る【推論】。

### D10：Anvilの環境の確かめと場所、jobの中の順【決定】
- 決めた人と時刻：ユーザー、2026-12-06 14:31 EST（推薦を承認）。
- 前例【確認：コード】：段階3のAnvilのjob（`todo9_s3_anvil.sbatch` 1〜140行）とDeltaAIの確かめのjob（`todo14_deltaai_check.sbatch` 172〜200行、spec 16-2 6節）。
- 案：
  1. sbatchの行：`--partition=ai`、`--account=cis261753-ai`、`--gpus-per-node=1`、`--cpus-per-task=12`、`--output=logs/%x-%j.out`、`--no-requeue`、`--signal=B:USR1@300`（段階3と同じ）。`--time`と`--job-name`は投入の道具（16-4）が渡す。入力は`--export=ALL,FIGC_JOB_FILE,FIGC_JOB_SHA256,SUBMIT_COMMIT`（D3）。
  2. 期待値の区画：段階3のAnvilのjobと同じ値（`$PROJECT`＝`/anvil/projects/x-cis261753`、torch 2.14.0+cu130、CUDA 13.0、cuDNN 92400、NCCL 2.30.7、triton 3.8.0、pip freezeのSHA-256 `d14a0a46…`、manifestのSHA-256 `a9c63e45…`、GPU `NVIDIA H100 80GB HBM3`、CPU 12）。テストが書き換えるのはこの区画だけ。
  3. 作業ツリー：`~/soap-cbs-figc`からだけ走る（CLAUDE.md 10節）。cleanで、HEADが`SUBMIT_COMMIT`、jobファイルの`submission.commit`とも同じ。
  4. 環境：`SWEEP_*`・`MUONH_*`・`PROBE_*`・`CMP_*`・`CUBLAS_WORKSPACE_CONFIG`・`TORCHINDUCTOR_CACHE_DIR`・`TRITON_CACHE_DIR`は消す（起動の道具が拒む変数。spec 16-2の改め1の教訓）。`TORCHDYNAMO_*`・`TORCH_COMPILE_*`・ほかの`TORCHINDUCTOR_*`・`NVIDIA_TF32_OVERRIDE`・`PYTHONPATH`があれば止まる（段階3と同じ）。`CUBLAS_WORKSPACE_CONFIG=:4096:8`は、短い確かめの2本のコマンドにだけ置く。
  5. 始めの確かめ（GPUを使う前。どれかが外れたら、何も作らずに止まる）：版・pip freeze・manifest・GPUの名前・CPUの数、`third_party/modded_nanogpt/SHA256SUMS`、データのフォルダ、Slurmの時間の上限がjobファイルの`--time`と同じ（D5）、job名がD2の名前と同じ、空きディスク。
  6. 場所：job dirは`$PROJECT/runs/exp03/figc/<job名>_j<jobid>/`（新しく作る。あれば止まる）。中に`run.json`・`check_launch.json`・`check_partner.json`（D3）と、3つのrun dir（`run/`・`check_launch/`・`check_partner/`）。各run dirに`data/fineweb10B`のlink（`$PROJECT/data/track3/fineweb10B`へ。spec 16-2と同じ作り方）を置き、cwdをそのrun dirにして起動する。`gpu_memory.csv`（`nvidia-smi`を60秒ごと。開いてよい）をjob dirに書く。
  7. jobの中の順：
     1. 始めの確かめ（5）
     2. `make-runs`（D3）
     3. `run-start`（ledgerを作る。`phase: short_check`）
     4. `check_launch`→`check_partner`（決定論）
     5. `check-compare`（D4の合格。結果をledgerへ。落ちたら`run-finish`で`failed`にして終わる）
     6. 残り時間の確かめ（D5の5）
     7. `run-phase production`→本番のtorchrun（決定論でない）
     8. `run-finish`（ledgerの状態、閉じた記録。D6・D7）
     - jobの終了コード：ledgerが`complete`か`diverged`なら0、ほかは1（発散は設計どおりの終わり方で、走らせ直さない）。
  8. `DRY_RUN=1`：GPUとSlurmの要らない確かめ（ファイルのSHA-256、jobファイルの規則、名前、時間の式）を行い、一時フォルダに`make-runs`して3つのrun fileを確かめ、走らせるコマンドを出す。ledgerは作らない。一時フォルダは最後に消す（spec 16-2・11-4cと同じ）。
- 理由：環境と版は、段階3がAnvilで実際に走らせた値と同じなので、写しの動きが段階3と同じ条件になる。確かめと場所の作り方は、DeltaAIで通ったjobと同じ形なので、作り直す部分が少ない。
- ほかの案：(b) jobの終了コードを起動の道具のコードのまま返す（sacctで発散が見えるが、状態はledgerにあるので要らない）。

### D11：テストと受け入れの条件【決定】
- 決めた人と時刻：ユーザー、2026-12-06 14:32 EST（推薦を承認）。
- 案：
  1. CPUのテスト`tests/test_figc_ledger.py`（GPUを使わない。作り物のファイルと偽のコマンドで。spec 16-2の9節と同じ作り方）：
     1. jobファイル（D3）：condごとの正しい例が通る。欠けた欄・余計な欄・型の誤り・`unit`の食い違い・`rerun`と`retry_of`・`retry_reason`の組の誤り・`run`の`purpose`が`check`、を拒む。
     2. 名前（D2）：8つのcond、`adapt`の`K`なし、ずらし`_k`、`-r<n>`で、run名・`unit`・job名が規則どおり。
     3. `make-runs`（D3・D4）：3つのrun fileが`load_run`・`load_plain`を通る。Nと相手がcondとずらしで決まる表のとおり（ずらしの組は`eval_off`）。既にあるファイルは上書きしない。
     4. 時間（D5）：e_run・cap_run・e_chk・cap_chk・`--time`が、手で計算した例（D5の表、run `run_5e6fhdbjw6z25ks6r21amn5kd6`）と同じ。jobファイルの`time`と違えば拒む。
     5. `check-compare`（D4）：合格の例。ハッシュの不一致→`short_check_mismatch`。止まったstepの違い・終了コードの違い→`short_check_error`。足した評価の条件（`eval_off`の相手にstep 125がある、`plain`でstep 125の前の`read`が65,536,000以上）→不合格。
     6. ledger（D6）：`run-start`の後、19の必要な欄がどれもnullでない。作り物の`figc_launch.json`の各終わり方（`finished`・`nonfinite`・`mismatch`・`copy_exit`・`error`、拒み、記録なし）とUSR1・残り時間不足から、表のとおりの`status`と`failure_reason`。`run-mark`・`run-finish --lost`・`retry_of`。
     7. 閉じる（D7）：作り物の閉じるファイル（`summary.json`・`metrics.jsonl`・`console.txt`・`figc_closed.json`）に目印の値（例：`val_loss` 3.14159265、偽の計画のSHA-256）を入れ、ledger・`--json`・状態の道具の出力・jobの標準出力のどこにも出ない。閉じた記録には`final_val_loss`があり、権限600、上書きしない。ledgerの鍵に`loss`を含むものがない。
     8. 状態の道具（D8）：作り物のledger・jobファイル・squeue・sacctの出力から、行・合計・`stale`・ledgerのない投入を出す。job dirと閉じた記録のフォルダの中のファイルを開かない（ファイルを開く関数を包んで確かめる）。
     9. W&B（D9）：記録の道具とjobのscriptに`wandb`の読み込みと呼び出しがない。
     10. jobのscript（D10）：偽のコマンドで`DRY_RUN`が通る。SHA-256・commit・環境変数・job名・時間の上限の食い違いで止まる。短い確かめの2本のコマンドにだけ`CUBLAS_WORKSPACE_CONFIG`がある。D10の7の順。ledgerの状態からjobの終了コード（`complete`・`diverged`で0、ほかは1）。
     11. 既存のledgerの読み込み（段階2・3の道具）が、Figure Cのledgerを読まない。
  2. 既存のテスト（`tests/test_figc_launch.py`・`tests/test_figc_dcheck.py`・`tests/test_muonh_s3.py`・`tests/test_sweep37_adapt.py`・`tests/test_sweep37.py`）がすべて通る。
  3. 受け入れ（Claude Codeが報告し、チャットのClaudeが手順4で確かめる）：
     - 1と2のテストの出力（件数・通った数）。
     - `git diff --stat main`で、変わったのが新しいファイル（記録の道具・jobのscript・テスト・specと決めの記録）とCLAUDE.md 5節の行だけ。16-1・16-2のファイルのSHA-256が`61130ed`と同じ。
     - specの節ごとに、実装の場所（関数名か行）を対応させた表。
  4. Anvilでの`DRY_RUN`（本物の環境での確かめ）は、16-4の投入の道具ができた後、最初の投入の前に行う（16-4で決める）。
- 理由：D1〜D10の決めごとを、それぞれ少なくとも1つのテストで確かめる。閉じる守り（目印の値）とjobのscriptの偽のコマンドのテストは、spec 16-2で通った作り方をそのまま使える。
- ほかの案：(b) jobのscriptのテストを省き、Anvilでの`DRY_RUN`だけで確かめる（Anvilの保守の後まで確かめられず、直しが投入の直前に集まる）。

## 4. specを書くときに見つけたこと
- D4の4の最後の条件（step 125が「足した」評価であること）は、b̄がおよそ524,288〜528,516の`bbar`などで、元の評価の点がちょうどstep 125に来るとき、起動の道具が正しく動いても満たせない【計算：65,536,000÷125＝524,288、÷124≈528,516】。このままだと、誤りのないrunで本番を止めてしまう。spec 16-3のE3で、合否の条件を「step 125が評価の点であること」と「相手の評価の点が起動の道具の側に含まれること」に置き換え、足した評価だったかは記録（`added_eval_125`）に移した。ユーザーが2026-12-06 14:40 ESTに、specの承認とともに承認した【決定】。
