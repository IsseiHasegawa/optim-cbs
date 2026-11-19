# spec 11-4c：流れMの段階3のledger・計画・投入・Anvil用のjob（todo9の段階3）【実装に渡す版（下書き3）、2026-11-18 02:2x EST、流れMのチャットのClaude。独立レビュー（確認役AH・AI）を3回経た（3回目：AH「spec下書き3はそのまま採用してよい」、AI「下書き3はそのまま実装に進めてよい」）。決めごとC1〜C17とレビューの扱いは`claude/streamM_spec11-4c_decisions_2026-11-18.md`。5.4のC8はユーザーの決定〔2026-11-18 01:19 EST〕。todo9の2節（「Anvilの固定batchの足し方」・「段階3：判定の『行えなかった』の境目」）はmain `e7885d3`に入った（todo9.md 870・877行）】

## 0. 背景・読者・場面・避けたい失敗
- 背景：段階3（RQ3）のrunは、すべてAnvil AI（`cis261753-ai`）で走らせる（todo9 822〜859行）。11-4aで学習の写し・合成・確かめのjob（Bridges-2）、11-4bでθ・t0の較正の道具ができた。この仕様は、段階3のrun（適応・単純な増加・較正しないθ・繰り返し・Anvilの固定batch）を、todo9の規則どおりに計画し、Anvilに投入し、記録するための道具を定める。
- 規則の出所：todo9 段階2 commit 2の0〜10（524〜619行）、commit 3の3.1〜3.5（679〜710行）、「段階3の準備を今から始める」（802〜820行、以下R1）、「段階3のクラスタ・最後の投入の日・優先順位・SUの上限」（822〜859行、以下R2）、B13（861〜868行）、決定65・95（`claude/streamM_s3_decisions_2026-10-30.md`）。この仕様は規則を変えない。規則の読みが要るところは【推論】と書き、12節に並べる。
- 読者：Claude Code（実装、Mac）、独立レビューの確認役、ユーザー（承認・commit・Anvilでの投入）。
- 使う場面：(1) θ・t0の較正（11-4b `calib`）の後、R1の(0)・(i)〜(iii)が満たされた時点で第1波を出す。(2) runが終わるたびに計画を見て、次のrunを出す（11/29 23:59 ESTまで）。(3) 11-4d（Dの計算）が、この仕様のledgerと記録を読む。
- 避けたい失敗：
  - θ・点ごとのn・m・計画のJSONのSHA-256が、開いてよい出力（console、jobのlog、jobファイル、投入の記録、ledger、W&B）に出ること（決定91・94・96・108）。
  - todo9の規則（Tの規則、関門、優先順位、6枚の枠、SUの上限180、最後の投入の日、構成の中でクラスタを混ぜない）から外れたrunを出すこと。
  - 比較実験の3-3のjobの積み上げ（`AccrueTime`）を妨げること（R1の(i)〜(iii)）。
  - 較正のrun（決定65）と繰り返し（3.5）をTの当てはめに混ぜること。
  - 確かめたコード（確かめのjob 50088227）と違うコードで段階3を走らせること。

## 1. 範囲
- 作る：
  - `scripts/track3_muonh_s3_plan.py`（計画、5節。numpyと標準ライブラリ。`track3_sweep_plan.py`の関数を読み込み、変えない）
  - `scripts/track3_muonh_s3_ledger.py`に段階3のrunのroleを足す（4節。11-4aの10節Kの予告どおり。checkの部分は変えない）
  - `experiments/exp03_track3_baseline/todo9_s3_anvil.sbatch`（6節）と`todo9_s3_anvil_submit.sh`（7節）
  - `scripts/track3_muonh_s3_calib.py`の改定1（8節、`recheck --latest-plan`）
  - テスト：`tests/test_muonh_s3_plan.py`、`tests/test_muonh_s3_anvil.py`（sbatchと投入の`DRY_RUN`、作り物の`squeue`・`sacct`・`scontrol`・`mybalance`）、`tests/test_muonh_s3_calib.py`への追加、`tests/test_muonh_s3.py`への追加（ledgerのrole）
  - CLAUDE.mdの2行（11節）、この仕様`specs/exp03/11-4c_muonh_s3_anvil.md`
- しない：Dの計算・環境の確かめ（18組の対）・σ̂・判定・図（11-4d）、基準の水準の区間のbatchを決めること（11-4dの出力を受け取るだけ、5.4）、θ・t0の較正（11-4b）、11-3c、`CODE_FILES_S2`・`CODE_FILES_S3`のファイルとtodo9.mdの変更、Bridges-2での作業、jobの投入（ユーザー）。

## 2. Anvilの置き場所と前提
- `$PROJECT=/anvil/projects/x-cis261753`、Python `$PROJECT/envs/soap/bin/python`、データ`$PROJECT/data/track3/fineweb10B`（manifest `a9c63e45…`。学習とK_maxに使うのは名前の順で最初の95 shard〔0〜94〕、決定8）、ledger `$PROJECT/ledger/runs`（比較実験と同じフォルダ。run_idの頭`exp03-step5-muonh-s3_`で分ける）。partition `ai`、account `cis261753-ai`、1 SU＝GPU1枚の1時間、1 job 48時間（notebook 2026-11-07）。
- 作業ツリー（C1）：jobのclone `~/soap-cbs-s3`（pull only。段階3のjobが走っているか待っているあいだはpullしない）、道具のclone `~/soap-cbs-s3tools`（`calib`・`recheck`・11-4dを走らせる。いつpullしてもよい）。計画（5節）と投入（7節）はjobのcloneの根で走らせる。jobのcloneの道具に直しが要るとき、待っている・走っている段階3のjobがあれば、直したcommitの新しいclone `~/soap-cbs-s3-<HEADの7桁>`（pull only）を作り、以後はそこから出す。学習のコードが同じことは7節の2の(1)・(4)が確かめる。jobは自分を出したcloneのHEADを`SUBMIT_COMMIT`と照らす（6節）。
- 読むだけの写し：`$PROJECT/bridges2_backup_2026-11/`（書き込まない）。run 1と段階2のledgerは`…/ledger/runs/`、確かめのjob 50088227のledgerは12個（`exp03-step5-muonh-s3_check_<sub-run>_j50088227.json`）。
- 計画のJSON（θ・t0）：`calib`の`--out/closed/s3_plan_v1.json`と、`recheck`の較正し直しの`--out/closed/s3_plan_v<k>.json`（どれも閉じる、600）。道具はこのファイルの中身を読まない（ファイル名の版kと、`recheck_open.json`だけを使う。C5）。例外：8節の`recheck`と、写し（11-4a）。
- 較正しないθ（C10）：`$PROJECT/runs/exp03/s3_nocal_plan.json`＝`{"theta_nocal": "0.4983766898"}`（開いてよい。4.0261^(−1/2)の有効数字10桁【計算】）。

## 3. runの種類と設定
| role | 写し | 水準 | 設定（環境変数。パスを除く） | 順位（R2の4） | 関門（5.5） |
|---|---|---|---|---|---|
| `adapt_up` | 段階3 | 0950・0929・0975 | `MUONH_S3_MODE=adapt`、`MUONH_S3_ESTIMATOR=muonh_up`、`MUONH_S3_PROBE=on`、`MUONH_S3_PLAN_KEY=theta_muonh_up` | 基準の1本目：1、主の2水準：2、基準の2本目以降：3 | 基準の1本目と主の2水準の1本目はなし。2本目以降は`muonh_up`の関門 |
| `adapt_s1` | 段階3 | 3水準 | `MUONH_S3_ESTIMATOR=s1_d0`、`MUONH_S3_PLAN_KEY=theta_s1_d0`、ほかは上と同じ | 4 | 基準の1本目はなし。主の2水準の1本目と2本目以降はS1の関門 |
| `simple` | 段階3 | 3水準 | `MUONH_S3_MODE=simple`、`MUONH_S3_PLAN_KEY=t0`（`MUONH_S3_PROBE`は渡さない、既定off） | 基準：3、主の2水準：5 | 1本目はなし。2本目以降は`muonh_up`の確かめが済んだ後（通った・外れたによらない、決定95の「その後」） |
| `rep_up` | 段階3 | 3水準 | `adapt_up`の1本目と同じ（T＝1,703,936,000） | 2 | `muonh_up`の関門 |
| `nocal_up`・`nocal_s1` | 段階3 | 0950 | `adapt`、推定量ごと、計画`s3_nocal_plan.json`、`MUONH_S3_PLAN_KEY=theta_nocal`、T＝1,703,936,000 | 6 | なし |
| `fixed` | 段階2（`track3_sweep37_tuned.py`） | 0929・0975（最初の10本と足し）、0950（区間、5.4） | `SWEEP_BATCH_TOKENS`・`SWEEP_TRAIN_STEPS`・`SWEEP_RECORD=1`・`MUONH_SETTING=<段階2のsetting>`・`MUONH_PROBE=off`・`MUONH_TRAIN_CBS=off`・`MUONH_NS=off`・`MUONH_CBS_DETERMINISM=keep`（段階2のKの規則のrunと同じ、`track3_muonh_s2_ledger.expected_env`の`records="none"`） | 主の2水準：2、基準の区間：3 | なし |
- 段階3の写しのrunはすべて`MUONH_S3_LEVEL=<水準>`・`MUONH_S3_MULT=<段階2で選んだ倍率>`（0950・0929は`1000`、0975は`0707`。`results/todo9_s2_plan_20261101T1354.json`〔SHA-256 `b0d2f913…`〕の`levels[].lr.selected`）・`MUONH_S3_TOKENS=<T>`・`SWEEP_RECORD=1`・`MUONH_CBS_DETERMINISM`は渡さない（11-4aの確かめのjobの`alg1_*`・`simple_*`と同じ通常のモード）。
- 主の2水準の固定batchの最初の10本（todo9 835行、`results/todo9_s2_plan_20261101T1354.json`のbatchとK、setting）：
  - 0929（`s2_mu0929_x1000`）：1/4× 13000・11800、1/2× 6500・6000、1× 3250・3400、2× 1625・2050、4× 813・1550。
  - 0975（`s2_mu0975_x0707`）：1/4× 13000・11525、1/2× 6500・5925、1× 3250・3400、2× 1625・2125、4× 813・1625。
  - 順はbatchの小さい方から、各batchの中は上の順（Bridges-2で先に走らせたK）。道具はこの20本を計画のJSONから読み、上の値と一致することを確かめる（一致しなければexit 1）。読む欄：1×のK＝3250は`levels[].lr.selected_run_id`（`_K3250_`）と`levels[].points`、ほかは`levels[].batches[].runs[].K`（1×の`batches`の`runs`は3400の1本だけ）、settingと倍率は`levels[].batches[].setting`・`mult`。lossの欄は読まない。
- run_id（CLAUDE.md 5節の11-4aの行とC14）：段階3の写しは`exp03-step5-muonh-s3_<role>_mu<level>_T<tokens>_j<jobid>`、固定batchは`exp03-step5-muonh-s3_fixed_mu<level>_B<batch tokens>_K<steps>_j<jobid>`。runのラベル＝run_idから頭の`exp03-step5-muonh-s3_`と末尾の`_j<jobid>`を除いたもの。1つのjobの中でラベルは重ならない（重なれば投入しない）。

## 4. ledger（`track3_muonh_s3_ledger.py`に足す）
- roleを足す：`adapt_up`・`adapt_s1`・`simple`・`rep_up`・`nocal_up`・`nocal_s1`・`fixed`。`job_type`とledgerのroleは`step5_muonh_s3_<role>`、`method`は段階3の写しのrunが`muonh_s3`、`fixed`は段階2の同じsettingの`method`（`dang`→`muonh_dang_tuned`、`dang_interp`→`muonh_dang_interp`、`s2_*`→`muonh_s2`。段階2のledgerと同じ規則）。W&Bのgroupは`exp03-step5-muonh-s3`。
- 欄（11-4aの`start_record`の欄に加えて）：`job_file`（path）・`job_file_sha256`・`job_index`（jobの中の順、0から）・`priority`・`run_label`・`config`（`<role>_mu<level>`。`rep_up`は`adapt_up_mu<level>`の繰り返しとして`repeat_of_config`）・`plan_version`（計画のファイル名のk。`simple`・`nocal_*`・`fixed`はnull）・`retry_of`（出し直しなら前のrun_id）・`cluster`＝`anvil`・`submit_commit`・`calibration_run`（初めはnull。`record --calibration-run`で、5.2の規則に当たるrunにだけ`recheck_open.json`のpathとSHA-256を書く）。`fixed`はさらに、`track3_muonh_s2_check.py`（と`track3_muonh_check.py`）が読む欄を段階2のledgerと同じ名前と形で持つ：`setting`、`batch_tokens`、`train_steps`、`save_steps`（保存なしなので空）、`code_sha256`に`track3_muonh_hparams.py`（`TABLE_FILE`）と`track3_sweep37_cbs.py`（`CBS_FILE`）を含む。θ・n・m・計画のJSONのSHA-256・中身は書かない（11-4aと同じく`CLOSED_KEYS`のキーを拒む）。終わりの時刻は11-4aと同じ欄`end_time`（時差つきのISOの文字列、`finish`のときの時刻）。
- `start`の確かめ（外れたらLedgerError、何も書かない）：jobファイルのSHA-256、run の設定が3節の表とjobファイルのとおり（`check_env`の形）、`MUONH_S3_PLAN`が、`adapt_*`・`rep_up`では名前が`s3_plan_v<k>.json`で、kがjobファイルの`plan_version`と同じで、持ち主だけが読める（600）ファイル、`simple`では同じ形（kは記録だけ）、`nocal_*`では`s3_nocal_plan.json`で中身が2節の値と同じ。T：13,107,200の倍数で、13,107,200以上5,439,488,000以下。`fixed`：batchが65,536の倍数、KがKの規則の値（jobファイルと同じ）。
- 止まったまま残ったledger：ledgerが`running`のまま、そのjobが`squeue`にも`sacct`の走っている状態にもないrunは`stale`とし、計画の道具は`stop`に出して投入を止める。ユーザーが11-4aの形の`finish --run-id <id> --stopped`で閉じてから、出し直しの候補になる（11-4aの`precheck`と同じ扱い）。
- `finish`・`record`・`close`・`upload`：11-4aの`check`と同じ形（段階3の写しは`summary.json`の`finished`が真で`last_eval_tokens`がTのときcomplete、`OPEN_KEYS_S3`の欄だけ、閉じるファイルは`<runのフォルダ>/closed.tgz`）。`fixed`の`finish`は段階2のKの規則のrunと同じ形で状態と最終val lossを決める（`summary.json`と、Track 3のlogの5桁との照らし：段階2の`LOG_MATCH`＝5e-6）。
- `status`：段階3のledgerを1行ずつ（run_id、状態、job、role、水準、T（またはB・K）、最終val loss、経過、`calibration_run`の有無）。

## 5. 計画の道具（`scripts/track3_muonh_s3_plan.py`）
### 5.1 入力
- `plan`：`--ledger-dir`（Anvilの`$PROJECT/ledger/runs`）、`--submissions`（`$PROJECT/runs/exp03/s3_submissions.jsonl`、7節）、`--queue`（`squeue -h -u $USER -o "%i %j %T"`の出力のファイル）、`--sacct`（7節の5の`sacct`の出力のファイル。stale〔4節〕の判定に使う）、`--inputs`（下の`s3_inputs.json`）、`--s2-plan`（`results/todo9_s2_plan_20261101T1354.json`、SHA-256 `b0d2f913…`を照らす）、`--data-dir`（K_max、C8）、`--now`（試験用。既定は今の時刻）、`--out <json>`。走らせるたびに、`--out`と同じ中身を`$PROJECT/runs/exp03/s3_plans/<UTCの時刻>.json`（開いてよい）にも書く（何を見て次のrunを決めたかの時刻つきの記録。11-3cの一覧のC11の(10)の記録にも使う）。
- `inputs-add --inputs $PROJECT/runs/exp03/s3_inputs.json (--calib-open <calib_open.json> --plan <s3_plan_v1.json> | --recheck <recheck_open.json> | --base-interval <11-4dの出力>)`：`s3_inputs.json`（開いてよい、追記だけ）に1行足す。
  - `calib_open.json`・`recheck_open.json`・`--base-interval`（開いてよいファイル）は、pathとSHA-256を書く。`plan`と投入は読むたびにSHA-256を照らす。
  - 閉じた計画のJSON（`s3_plan_v<k>.json`）は、pathとファイル名の版kだけを書く（SHA-256は書かない、決定108）。`calib_open.json`の`plan_path`が`--plan`と同じこと、ファイル名が`s3_plan_v1.json`であることを確かめる。
  - `recheck_open.json`は次を確かめて足す（外れたら拒む）：`run_id`が基準の水準の`adapt_up`か`adapt_s1`の1本目（`rep_up`・較正のrun・ほかの水準なら拒む）。同じ推定量の`recheck`は1つだけ（走らせ直しの後の確かめはない、決定65）。`passed: false`なら、`latest_version`と`latest_plan_path`（8節）が今の最新の版とそのpathと同じで、新しい計画のファイル名の版がその＋1、その版がまだ`s3_inputs.json`にない（版の重なりを拒む）。
- 段階3の写しのrunが使う計画は、その時点の最新の版（`s3_inputs.json`の版のうち最も大きいもの）。
- 推定値・θ・計画のJSONの中身は読まない。`calib_open.json`と`recheck_open.json`の欄は、日時・`passed`・`estimator`・`run_id`・`calibration_run`・`plan_path`・`latest_version`・`closed_tgz_sha256`だけを使う（比は表示もしない）。

### 5.2 runの状態と有効
- 段階3のledger（role 3節の7つ、`invalid`でないもの）を読む。同じラベルのrunが複数あれば、job idの最も新しいものが数える（出し直しが前を置き換える）。
- 点になるrun：complete、最終val lossが有限、（段階3の写し）`summary.json`の`finished`が真で`last_eval_tokens`がT、（`fixed`）`s2_check`が合格で最終val lossがTrack 3のlogの5桁と5e-6以内。
- 較正のrun（C5）：推定量eの`recheck_open.json`が`passed: false`で新しい計画`s3_plan_v<k>.json`を作ったとき、`plan_version` < kのeの`adapt_*`・`rep_up`のrun（基準・主の2水準）。Tの当てはめにも繰り返しにも使わない。`record --calibration-run`の対象として一覧に出す（書き込みはユーザーが`record`で行う）。
- 待っているrun：`--submissions`の`submitted`の行のjob idが`--queue`にあるjobのrun（runの一覧は投入の記録から）、と`running`のledgerのrun（staleを除く）。
- 終わっていないrun：ledgerがfailed・stoppedのrun、またはjobが`--queue`にも`--sacct`の走っている状態にもないのにledgerがないrun（取り消し・時間切れ・jobの中で時間が足りず始めなかった）。出し直しの候補（`retry_of`を付ける。新しいrunとして数えない）。
- stale（4節）：`stop`に出す。
- 発散（val lossがNaN・Inf）したrunのある構成は、それ以上計画しない（段階2の決定46の9と同じ）。止める条件として表示する（CLAUDE.md 8節）。

### 5.3 構成ごとの次のrun（Tの規則、C9）
- 構成＝(role, 水準)：`adapt_up`・`adapt_s1`・`simple`の3水準＝9構成。点は5.2の点のうち、その構成の較正のrunでも繰り返しでもないもの。
- 待つ（`wait`）：その構成に待っているrun・終わっていないrunがある（較正のrunは数えない。出し直しの候補はそのrunだけを出す）、関門（5.5）の前、計画のJSONがない。待つ構成には新しいTを出さない（段階2の計画の道具の`wait`と同じ、`track3_muonh_s2_plan.py` 282〜305行）。
- 点がなければ1本目T＝1,703,936,000（`decide`を呼ばない。点のない`decide(BASE, [])`は3,000を返すため）。あれば、`track3_sweep_plan.decide(BASE, points, 10375, dict(value=BETA1_TODO8))`をK_eq＝T/524,288の点（`new`はすべて真）に当て、`next`ならT＝`next_k`×524,288。状態（identified・censored_above・unidentified・unfittable・censored_below・cannot_plan）はそのまま出す（censored_aboveはtodo9 3.2の6の「届かず」）。`cannot_plan`は`stop`に出す。
- 繰り返し（3.5・決定62）：`rep_up`を3水準に1本ずつ（T＝1,703,936,000、その時点の`muonh_up`の計画）。`muonh_up`の関門の後。
- 較正しないθ：`nocal_up`・`nocal_s1`を1本ずつ（関門なし、決定95の第1波）。

### 5.4 固定batch（C8・C17）
- 主の2水準：最初の10本（3節）を水準ごとに1 job。その水準のjobが待っているか、10本に終わっていないrunがあるあいだは、その水準の足しは`wait`。10本の後、batchごとに次の規則で足す（`new`はすべて真、最初の2本を`MAX_NEW`に数える、β₁＝`BETA1_TODO8`）。
  - 足す規則（C8、ユーザーの決定2026-11-18 01:19 EST、todo9の改定「Anvilの固定batchの足し方」）：`decide(batch, points, k_max(b), dict(value=BETA1_TODO8))`の状態が`next`のbatchはすべて足す（流れW 5.2の2・3のとおり。3.28をはさんだがFiellerの区間が閉じないbatchも1本足す）。`identified`・`censored_above`・`unidentified`・`unfittable`・`censored_below`・`cannot_plan`はそのまま表示する（`cannot_plan`は`stop`）。
  - K_max(b)：`track3_sweep_plan.k_max`を`--data-dir`の名前の順で最初の95 shard（0〜94）に当てる。段階2の計画のJSONの`constants.k_max`と違えばexit 1。
- 基準の水準の区間（順位3）：`s3_inputs.json`の`--base-interval`の各batchで、点がなければ段階2の計画のJSONのそのbatchの`k_first`（表のref_steps：13000・6500・3250・1625・813。段階2の計画の道具と同じく25に丸めない）、あれば`decide`（足す規則は主の2水準と同じ）。settingは段階2の基準の水準のもの（`dang`・`dang_interp`、倍率1000）。

### 5.5 関門と順位（C6、R2の3・4、決定95）
- `muonh_up`の関門：基準の`adapt_up`の1本目（較正のrunでないもの）の`recheck_open.json`が`s3_inputs.json`にある。`recheck_open.json`が入った時点（通った・外れたによらない）で、`simple`の各構成の2本目以降を出せる（決定95の「その後：各構成の2本目以降」を、第2波を出す時点〔確かめが済んだ時点、todo9 839行〕の後と読む【推論】。t0は較正し直しで変わらないので、捨てるrunを減らすという決定95の理由は単純な増加には当たらない）。`passed: true`なら、繰り返し3本と`adapt_up`の各構成の2本目以降も出せる。`passed: false`なら、新しい計画の版で、基準と主の2水準の`adapt_up`の1本目の走らせ直し（順位は基準1、主2）と繰り返し3本を、走らせ直しの結果を待たずに出せ（todo9 839行）、`adapt_up`の各構成の2本目以降は、その構成の有効な1本目（走らせ直し）の点ができた後にTの規則で出る。2回目の較正し直しはない（決定65）。
- S1の関門：基準の`adapt_s1`の1本目の`recheck_open.json`。通れば主の2水準のS1の1本目、外れれば新しい版で基準のS1の1本目の走らせ直しと主の2水準のS1の1本目。S1の各構成の2本目以降は、S1の関門（`recheck_open.json`が入った時点）の後に、有効な1本目の点からTの規則で出る（`muonh_up`の関門は要らない【推論】：S1のθはS1の確かめだけで決まる、決定65の「推定量ごと」）。
- 関門の前に出せるもの（第1波、決定95とR2の3）：基準の`adapt_up`・`adapt_s1`の1本目、主の2水準の`adapt_up`の1本目、`simple`の3構成の1本目、`nocal_*`、主の2水準の固定batchの最初の10本。
- 計画のJSONがない（`calib`の前）ときは、何も出さない（固定batchも出さない。積み上げの枠を、順位1〜2のjob Mより先に固定batchのjobが取らないようにする、確認役AH）。第1波の前に`calib`を済ませる。
- 順位（R2の4）：1 基準の`adapt_up`の1本目（走らせ直しを含む）、2 主の2水準の固定batch（最初の10本と足し）・主の2水準の`adapt_up`（全部）・`rep_up`の3本、3 基準の`adapt_up`の2本目以降・基準の`simple`・基準の区間の固定batch、4 `adapt_s1`（3水準）、5 主の2水準の`simple`、6 `nocal_*`。同じ順位の中は、水準0950→0929→0975、role、Tの順。

### 5.6 出力（`--out`のJSONとconsole。開いてよい）
- 構成ごと：点（T、step数、最終val loss、job、ラベル）、状態（`wait`を含む）、次のT、規則の文（`decide`の`rule`）、β・K_eq_ref・L_ref・L_aim、Fiellerの区間（K_eq）。
- 固定batch：水準×batchごとに点（K、最終val loss）、状態、次のK。
- 関門：推定量ごとに未・通った・外れた（外れたときの新しい版の番号と較正のrunの一覧）。比・θ・V/目標は出さない。
- `submittable`：今出せるrunの一覧（ラベル、role、水準、T・B・K、写し、計画の版、順位、出し直しなら`retry_of`、見込みと上限の秒〔6節〕）。順位の順。主の2水準の固定batchの最初の10本は、水準ごとに1つの項目（10本の一覧）として出す。
- `waiting`（待っているjobのrun）、`not_finished`（出し直しの候補）、`stop`（発散・cannot_plan・stale・規則にない状態。あればconsoleの最後に「ユーザーに諮る」と出す）。
- 時刻：今の時刻（EST）、最後の投入まで（11/29 23:59:59 EST）と判定の期限まで（11/30 23:59:59 EST）の時間。

## 6. job（`todo9_s3_anvil.sbatch`）
- 形：比較実験の`todo12_anvil_train.sbatch`のAnvilの行（`--partition=ai`、`--account=cis261753-ai`、`--gpus-per-node=1`、`--cpus-per-task=12`、`--output=logs/%x-%j.out`、`--no-requeue`、`--signal=B:USR1@300`、jobの中で`SLURM_CPUS_ON_NODE`が12、`LD_LIBRARY_PATH`・`CC`・`CXX`をlogに書いてから外し`LD_PRELOAD`は残して書く、`$PROJECT`がAnvilの値、版〔torch 2.14.0+cu130、CUDA 13.0、cuDNN 92400、NCCL 2.30.7、triton 3.8.0〕・pip freezeのSHA-256 `d14a0a46…`・GPUの名前`NVIDIA H100 80GB HBM3`を学習の前に比べて違えば止まる）と、11-4aの`todo9_s3_check.sbatch`の流れ（jobのフォルダを共通のcwdにする、runごとに別のtorchrun・`SWEEP_OUT`・ledger、USR1でtorchrunの子にSIGTERMを送り次のrunを始めない、終わりに作業ツリーがcleanか）を合わせる。
- 入力（`--export=ALL,S3_JOB_FILE,S3_JOB_SHA256,SUBMIT_COMMIT,CAP_H`）：jobファイル（7節が作る）のSHA-256と欄の許可リスト（7節の8）を照らし、`git rev-parse HEAD`＝`SUBMIT_COMMIT`、作業ツリーが`$HOME/soap-cbs-s3`か`$HOME/soap-cbs-s3-<SUBMIT_COMMITの7桁>`でclean、`sha256sum -c third_party/modded_nanogpt/SHA256SUMS`、`CODE_FILES_S3`と`RUN1_SAME`のSHA-256がjobファイルに写した値（7節の確かめの値）と同じ。どれか外れたら何も作らずに止まる。
- jobのフォルダ（C12）：`$PROJECT/runs/exp03/<job名>_j<jobid>/`（`data/fineweb10B`→`$PROJECT/data/track3/fineweb10B`、`logs/`、jobファイルの写し）。runごとに`<jobのフォルダ>/<ラベル>/`（`sweep/`、`closed.tgz`、`console.txt`、`stderr.txt`、`gpu_memory.csv`〔30秒ごと〕、`gpu_clock.csv`〔1秒ごと〕、`inductor_cache/`、`triton_cache/`）。
- runの順：jobファイルの順。各runの前に、残り時間（`CAP_H`と経過から）がそのrunの上限（下の式）より短ければ、そのrunと後のrunを始めず、`finish --not-started`も作らない（ledgerを作らない。計画の道具が「終わっていないrun」として拾う）。
- 各run：ledgerの`start`→写し（`fixed`は段階2の写しを段階2と同じ形で、段階3は段階3の写し）→`finish`→（`fixed`は段階2のsweepのrunと同じ確かめ：`todo9_s2_run.sbatch`の`s2_check.json`〔`track3_muonh_s2_check.py`〕・`blind_check.json`）→（段階3の写しは）`close`→`upload`。1つのrunが失敗しても次のrunへ進む（失敗の理由はledgerに）。`fixed`の点の条件に`s2_check`の合格を入れる（段階2の計画の道具と同じ）。
- 時間の見込み（C11）：段階3の写しのrun e＝T×(0.297÷131,072)×1.2×p＋600秒（p＝1.22：probeあり、1.0：`simple`）、`fixed`のrun e＝K×t(b)×1.2＋600秒（t(b)は`S3.T_STEP`）。600秒（起動・compile・評価）は【推測】で、確かめのjobのledgerの`start_seconds`・`eval_seconds_total`と最初のjobの実測で見直す。runの上限＝1.3e＋900秒。jobの`--time`＝ceil(Σ上限÷3,600)時間（`CAP_H`）。
- exit code：すべてのrunがcompleteで0、それ以外は1。
- `DRY_RUN=1 CAP_H=<h> S3_JOB_FILE=… S3_JOB_SHA256=… SUBMIT_COMMIT=… SLURM_SUBMIT_DIR=$PWD bash …`：確かめを行い、runごとのコマンドと設定を出す。ledger・フォルダを作らず、何も走らせない。

## 7. 投入（`todo9_s3_anvil_submit.sh`）
- 使い方：`[DRY_RUN=1] bash experiments/exp03_track3_baseline/todo9_s3_anvil_submit.sh`（jobのclone〔2節〕の根、Anvilのログインnode）。その場で`squeue`・`sacct`を取り、計画の道具を`--inputs $PROJECT/runs/exp03/s3_inputs.json`で走らせ、`submittable`から下の規則でjobを作って出す。`--record-cancel <jobid>`は取り消しの記録だけを書く（`scancel`はユーザー）。
- runの選び方（R2の4「下から削る」、run単位）：`submittable`のrunを順位の順に1本ずつ見て、そのrunを入れても(a) R1の(ii)の6枚の枠（効くあいだ、新しく要るjobの枚数で数える）と(b) 6のSUの上限・7の残高に収まるなら選ぶ。(a)だけで収まらないrunは選ばず（`deferred`、理由`window`）、下の順位のrunで収まるものは選ぶ（枠は使い切ると減らない量ではないため）。(b)で収まらないrunが出たら、そのrunと、その回のそれより下の順位のrunはすべて選ばない（`deferred`、理由`su`・`balance`、下のrunは`su_below`。R2の4・5の「上限に届いたら下から削る」：使った量が積み上がるSUを下のrunに先に使わせない）。主の2水準の固定batchの最初の10本は、1つのjob（10本）として選ぶか選ばないかを決める。
- 束ね方（C3）：選んだ段階3の写しのrunとKの規則の足しのrunを順位の順に並べ、順位1〜2をjob M、3〜6をjob Rにまとめる。jobの`--time`が24時間を超えるなら、超えない所で次のjobに分ける。job名は`exp03-todo9-s3-b<NN>`（NNは投入の記録の通し番号、2桁以上）。主の2水準の固定batchの最初の10本は水準ごとに1 job（`exp03-todo9-s3-fixed-mu<level>`、出し直しは`-r<n>`で終わっていないrunだけ同じ順）。jobの順位はjobの中で最も高い順位。
- 出す順（積み上げの枠、確認役AH・AI）：M→固定batchの0929→0975→R（同じ種類が複数ならその中の順位の順）。`MaxJobsAccruePA=4`のもとで、w3・h3が積み上げ中なら流れMのjobは2本しか積み上げられない見込みで【推論】、順位1〜2の鎖を先にする。積み上げの順がjob idの順かは【未確認】。投入の後に、流れMの待っているjobの`AccrueTime`を表示する。
- 拒む（`DRY_RUN`でも。理由を出して何も出さない）：
  1. clusterが`anvil`でない（`scontrol show config`の`ClusterName`）、作業ツリーが`$HOME/soap-cbs-s3`か`$HOME/soap-cbs-s3-<HEADの7桁>`でない・cleanでない、`logs/`がない、`SWEEP_*`・`PROBE_*`・`MUONH_*`・`S3_*`・`CUBLAS_WORKSPACE_CONFIG`・`TORCH*`・`WANDB_MODE`・`PYTHONPATH`・`SUBMIT_COMMIT`・`CAP_H`がshellにある。
  2. 投入の前の確かめ（R2の1、C15）：(1) `RUN1_SAME`の6ファイルのSHA-256が、写しのjob 49993242・50033738のledgerの記録と同じ、(2) `sha256sum -c third_party/modded_nanogpt/SHA256SUMS`、(3) pip freezeのSHA-256が`d14a0a46…`、(4) `CODE_FILES_S3`の11ファイルのSHA-256が、確かめのjob 50088227の12個のledgerの記録と同じ。ledgerが見つからない・欄がないときも拒む。`RUN1_SAME`以外の`CODE_FILES_S2`の違いは表示して記録する。
  3. todo9.mdに見出し`## 段階3：判定の「行えなかった」の境目`で始まる行と、見出し`## Anvilの固定batchの足し方`で始まる行（C8の改定）が、それぞれちょうど1つない。または、投入の記録の最初の`submitted`の行のcommitのtodo9.mdと比べて、この2つの節（見出しの行から次の`## `の行の前まで）が1バイトでも違う（新しいclone〔2節〕から出すときに、規則の節が書き換わっていないこと。確認役AH）（R1の4、todo9 816行の「11-4dで機械的に定め、その部分を段階3の最初の投入の前にcommitする」を、境目をtodo9の節としてcommitする形で読む。C17）。
  4. 時刻が2026-11-30 00:00:00 EST以降（R2の2：最後の投入は11/29 23:59 EST）。
  5. R1の(0)〜(iii)（C4）。命令と読み方：`sacct -X -P -n -S 2026-11-16 -u $USER --format=JobID,JobName%40,State,Start`で`t12s33-w1`・`h1`・`w2`・`h2`・`w3`・`h3`と出し直し`t12s33-<label>r<n>`を探し（名前ごとに最も新しいjob。w1〜h2の名前が1つでも見つからなければ拒む）、「取り消された」＝Stateが`CANCELLED`で始まりStartが`Unknown`か`None`、「始まった」＝Stateが`PENDING`でなく、取り消されたでない。待っているjobは`squeue -h -u $USER -t PENDING -o "%i %j"`、その`AccrueTime`は`scontrol show job <id>`の`AccrueTime=`の値（`Unknown`か時刻）、GPUの枚数は`squeue -h -u $USER -p ai -t PENDING,RUNNING,COMPLETING,CONFIGURING -O "JobID:20,Name:80,tres-alloc:300"`の`gres/gpu=N`（Nの和。走っていないjobでは要求した量。欄の大きさを書かないと20文字で切られうる、確認役AI）。`gres/gpu=`がないjobの行があれば拒む（推測で0と読まない）。`sacct`の`AllocTRES`が空のjob（走らずに取り消された）は0と読む。w3・h3の名前が見つからないときも拒む（見つからないjobを「始まったか取り消された」と読まない）。判定：(0) w1・h1・w2・h2がすべて始まったか取り消された、w3・h3のどちらかが待っているあいだは、(i) 待っているw3・h3の`AccrueTime`が`Unknown`でない、(ii) `t12s33-`で始まらないjobのGPUの和＋今回のjobの枚数が6以下、(iii) 待っている`t12s33-`のjobに`AccrueTime`が`Unknown`のものがない。w3・h3がどちらも始まったか取り消された後は(i)〜(iii)を見ない（(iv)）。見たjobと値を表示する。出力の形：`AccrueTime=Unknown`と`AccrueTime=<時刻>`は比較実験の記録（2026-11-10、`claude/todo12_s31_anvil_submission_2026-11-10.md`のユーザーの`scontrol`の出力）の形でテストを作る。`tres-alloc`はAnvilの実際の出力がまだない（2026-11-18 01:27 ESTに待っているjobがなかった）ので、形が合わなければ拒み、最初の`DRY_RUN`で読んだ値を表示して照らす。
  6. SU（R2の5）：使った量＝`sacct -X -P -n -S 2026-11-17 -u $USER --format=JobID,JobName%40,State,Elapsed,AllocTRES`のうちJobNameが`exp03-todo9-s3-`で始まり、`squeue`にない（終わった）jobの経過×GPUの枚数、＋`squeue`にある（走っている・待っている）そのjobの`--time`（`%l`）×枚数、＋今回のjobの`--time`×枚数が180を超える（走っているjobは`--time`だけで数え、経過は足さない）。
  7. 残高（C16）：`mybalance`の`cis261753-ai`の行のBalanceが、180−（6の使った量）より少ない（理由コード`7_low`）、または行が読めない（理由コード`7_unreadable`。境目の節では道具の理由で「期限」に数える。先頭の語が`cis261753-ai`の行がちょうど1つ、空白で分けて6語、2語目`AI`、3〜6語目が数〔SU Limit・SU Usage（account）・SU Usage（user）・SU Balance〕でなければ止める。ユーザーの2026-11-18 00:41 ESTの出力の形、テストにもその行を使う）。
  8. 計画の道具が`stop`を出した、`squeue`に`exp03-todo9-s3-`で始まるjobで投入の記録にないものがある（記録の書き損じ・手での投入）、選んだrunがない、jobの中でラベルが重なる、jobファイルが欄と型の許可リスト（ラベル、role、水準、倍率、T・B・K、setting、計画のpathと`plan_key`と版、順位、`retry_of`、上限の秒、確かめのSHA-256の値〔コードのファイルのもの〕）に合わない。
- 投入の前に表示する：HEAD、確かめの結果、R1の見たjob、SUの内訳と残高、出すjobごとのrunの一覧と`--time`、選ばなかったrunと理由、計画の道具の要約（構成ごとの状態と次のT、関門）。そのあと`yes`を求める（`echo yes |`で答えられる）。答えの後に時刻・queue・SUをもう一度読み、変わっていれば止める。
- 出したら：NNは投入の記録と`s3_jobs/`の両方の番号の最大＋1。jobファイル（`$PROJECT/runs/exp03/s3_jobs/<NN>.json`、600、θも計画のJSONのSHA-256も含まない。すでにあれば上書きせず止まる〔`O_EXCL`〕）を投入の前に書き、`sbatch --job-name=<名前> --time=<CAP_H>:00:00 --comment="<HEAD> s3 <NN>" --export=ALL,S3_JOB_FILE=…,S3_JOB_SHA256=…,SUBMIT_COMMIT=<HEAD>,CAP_H=<h> experiments/exp03_track3_baseline/todo9_s3_anvil.sbatch`。
- 投入の記録（C13）：`$PROJECT/runs/exp03/s3_submissions.jsonl`に1行ずつ足す（追記だけ、開いてよい）。`submitted`（時刻〔ESTとUTC〕、job id、job名、jobファイルのpathとSHA-256、runのラベル、`--time`、確かめの結果、計画の出力のpath）、`deferred`（`submittable`にあったが出さなかったrunのラベル・構成〔またはbatch〕と理由コード：`window`・`su`・`su_below`・`balance`）、`refused`（拒んだ試みの理由コード：1〜8の番号と、そのとき`submittable`にあったrunのラベル・構成）、`cancelled`（`--record-cancel`、job id、時刻）、`recovered`（`--record-recover <jobid>`：`squeue`か`sacct`にある`exp03-todo9-s3-`のjobで記録にないものについて、そのjobの`--comment`〔`<HEAD> s3 <NN>`〕と`s3_jobs/<NN>.json`〔SHA-256を照らす〕から`submitted`の行を作り直す。8の「記録にないjob」で止まった後の戻し方。jobファイルがなければ作らずに止まり、ユーザーに諮る）。`deferred`と`refused`は、`DRY_RUN`でない走らせ方では`yes`の答えによらず毎回書く（答えも書く）。11-4dの境目（期限かSUの上限か）はこの記録を構成・batchの単位で読む。
- `DRY_RUN=1`：拒む確かめと表示を行い、sbatchのコマンドと、jobファイルの中身を表示し、jobファイルを一時ファイル（`mktemp`）に書いて最初のjobの`todo9_s3_anvil.sbatch`を`DRY_RUN`で走らせ、終わりに一時ファイルを消す。`s3_jobs/`・投入の記録は書かない（`refused`も書かない）。
- 取り消しの表示（R2の4の枠の使い方）：6枚の枠（5の(ii)が効くあいだ）で選べなかったrunが、待っている流れMのjob（jobの順位）より高い順位なら、「順位の最も低い待っているjob」のjob idと順位を表示する（取り消しはユーザー。走っているjobは出さない）。

## 8. 11-4bの改定1（`track3_muonh_s3_calib.py`の`recheck`、C7）
- `--latest-plan <path>`を足す（省けば`--plan`と同じ）。照合（runの`s3_plan_ref.json`の`plan_sha256`と`--plan`）は今のまま。
- 較正し直しのとき：`--latest-plan`を読み、eが`--latest-plan`の`recalibrated`にあればexit 2（2回目）。`--plan`と`--latest-plan`のeのθの文字列が違えばexit 1（「eはrunの計画の後に変わった」。値は出さない）。新しい計画＝`--latest-plan`の中身でeのθだけを替え、`version`＝`--latest-plan`の`version`＋1、`recalibrated`＝`--latest-plan`のものにeを足したもの。`recheck_open.json`に`latest_plan_path`（path）と`latest_version`を足す（中身とSHA-256は書かない）。
- テスト：v1で走った2つのrun（`muonh_up`とS1）が順に外れたとき、2回目の`recheck`（`--plan v1 --latest-plan v2`）がv3を作り、v3に両方の新しいθ、`recalibrated`に両方。`--latest-plan`でeが変わっていたらexit 1、eが`recalibrated`にあればexit 2。値は開いてよい出力に出ない。

## 9. 漏れの決まりとW&B（決定96の「11-4cのテスト」）
- ledgerとW&Bは11-4aの`OPEN_KEYS_S3`の欄と状態だけ。`fixed`は段階2のKの規則のrunと同じ開いてよい欄。
- テスト：目印のθ（例0.123456789）を作り物の閉じた計画のJSONに、目印のn・m（例1234.5678）を作り物の`s3_alg1.jsonl`に入れ、作り物の計画のJSONのSHA-256の16進の文字列もあわせて、計画の道具の出力（`--out`と`s3_plans/`）とconsole、`s3_inputs.json`、jobファイル（`s3_jobs/`）、投入の記録、投入の表示、sbatchの`DRY_RUN`の出力、誤りの経路のstderr（計画のJSONが読めない・形が違うなど）、ledger（start〜upload）、W&Bに送る辞書、`status`の出力を、その文字列で検索して現れないことを確かめる（値で。決定107・108と同じ考え方）。

## 10. CPUのテスト（作り物のデータだけ。Anvilのコマンドは作り物の出力を返す関数に差し替える）
1. Tの規則：作り物のlossの列で、1本目1,703,936,000、2本目以降が`track3_sweep_plan.decide`をK_eqに当てた値と同じ、Tが13,107,200の倍数・既存から13,107,200以上離れる・5,439,488,000以下、4本の後に上限、censored_above。
2. 有効・無効・待つ：較正のrun（版の番号）、繰り返し、`nocal_*`がTの当てはめに入らない。同じラベルの出し直しで新しいjobが数える。発散・stale・`cannot_plan`で`stop`。待っている・走っている・終わっていないrunのある構成とbatchは`wait`で、第1波を出した直後（ledgerがまだない）に同じrunが`submittable`に出ない。点のない構成で`decide`を呼ばない。
3. 関門：`recheck_open.json`の通った・外れた・なしで、`submittable`が5.5のとおり（第1波：基準の`adapt_up`・`adapt_s1`の1本目、主の`adapt_up`の1本目、`simple`3本、`nocal`2本、固定batchの2 job。関門の後：繰り返し3本、主のS1の1本目、2本目以降。外れた後：走らせ直しと新しい版）。計画のJSONがなければ段階3の写しのrunは出ない。
4. 固定batch：最初の20本が3節の表と一致（計画のJSONの3節の欄と照らす）、はさんで閉じないbatchにも足す（C8）、`MAX_NEW`に最初の2本を数える、K_maxが段階2の値と違えばexit 1、基準の区間の最初のKが計画のJSONの`k_first`。
5. 選び方と束ね方：run単位で下から削る（順位3のrunが入り順位6のrunだけが落ちる例）、順位1〜2と3〜6が別のjob、24時間を超えると分かれる、出す順M→固定0929→0975→R。jobの`--time`の式の値（主の2水準の最初の固定batchのjobは22・23時間【計算】、1本目の予算の適応runの上限は約2.5時間）。
6. 投入の拒む条件（7節の1〜8）をそれぞれ作り物の状態で起こして止まる。R1の(0)〜(iii)とその解除（w3・h3が始まった後）、名前が見つからないとき、`sacct`に`-S`を付けていること。SUの計算（終わったjobは経過、`squeue`にあるjobは`--time`だけ、今回）と180。時刻の境（11/29 23:59:59 ESTは出せる、11/30 00:00:00 ESTは拒む）。`mybalance`・`scontrol show job`・`squeue -O tres-alloc`はAnvilの実際の出力の行で試す。投入の記録の`submitted`・`deferred`・`refused`・`cancelled`の行と、答えが`yes`でないときも`deferred`・`refused`が書かれること。SUで止まったrunより下の順位が選ばれない（`su_below`）こと、枠で止まったrunより下は選ばれうること。NNの重なりとjobファイルの上書きを拒むこと、記録にない`exp03-todo9-s3-`のjobで止まることと`--record-recover`で戻せること、`7_low`と`7_unreadable`の区別。`squeue -O`の幅と状態、w3・h3が見つからないとき。todo9の2つの節が最初の投入のcommitと違うとき。`calib`の前は何も出さないこと。`fixed`のledgerで作り物のrunの`s2_check`が通ること。
7. jobファイル→sbatchの`DRY_RUN`→ledgerの`start`（作り物の写しの代わりに作り物の出力を書く関数）→`finish`→`close`で、runのフォルダが`<jobのフォルダ>/<ラベル>/sweep/`と`closed.tgz`の形になり、11-4bの`recheck`がそのフォルダとledgerを読んで通る（AFの引き継ぎ）。`rep_up`のrunを`recheck`の対象にしようとすると計画の道具が拒む（`recheck_open.json`の`run_id`のroleが`adapt_*`でなければ関門として数えない）。
8. 8節の改定のテストと、`inputs-add`の版の確かめ（古い`--latest-plan`で作った版の重なりを拒む）。
9. 9節の漏れのテスト。
10. 3節のenvが、`fixed`では`track3_muonh_s2_ledger.expected_env`（`records="none"`）と同じ（テストの中でだけ段階2の関数を読み込む）。段階3の写しのenvが11-4aの`load_config`に通る。
11. 既存のテストを変えずに全部通る（11-4bの`test_muonh_s3_calib.py`は8節の分だけ足す）。CLAUDE.mdの流れMの確かめ（11-3a・11-3b・11-4aの改定3の形）が通る。

## 11. 守ること・CLAUDE.md
- 変えない：`CODE_FILES_S2`・`RUN1_SAME`・`CODE_FILES_S3`のファイル、11-4aのsbatch・投入、段階2・段階0の道具と記録、todo9.md、写しのフォルダ（`bridges2_backup_2026-11`）、ほかの流れのファイル。受け入れで`git diff <基準のcommit> -- <各ファイル>`が空であることを示す。
- ブランチ`feat/11-4c-muonh-s3-anvil`（origin/mainから。11-4bのmainへのmergeの後）。commit・merge・pushはユーザー。
- CLAUDE.md（流れMの今の行の後ろに1行ずつ。11-4aの改定2の5の決まり）：
  - 5節（11-4aの行の次）：「Stream M's stage 3 on Anvil (decided 2026-11-18, spec 11-4c) replaces the job names of the line above: the fixed-batch runs are named `exp03-step5-muonh-s3_fixed_mu<level>_B<batch tokens>_K<steps>_j<jobid>` (role `fixed`, `job_type` `step5_muonh_s3_fixed`, ledger `method` that of the stage 2 setting); one job runs several runs, each with its own ledger, and is named `exp03-todo9-s3-b<NN>` (`<NN>` the number in `s3_submissions.jsonl`) or `exp03-todo9-s3-fixed-mu<level>[-r<n>]`.」
  - 10節（11-4aの10節の行の次）：「- On Anvil, stream M's stage 3 jobs run from `~/soap-cbs-s3` (a separate clone, pull only; do not pull while a stage 3 job is running or waiting) and its tools (calib, recheck, spec 11-4d) from `~/soap-cbs-s3tools` (pull only, any time); when the job clone's tools need a fix while a stage 3 job is waiting or running, a new clone `~/soap-cbs-s3-<first 7 digits of its HEAD>` (pull only) is made and used instead (decided 2026-11-18, spec 11-4c).」

## 12. 決めごとと未確認
- 決めごと（推薦で決めた。根拠は`claude/streamM_spec11-4c_decisions_2026-11-18.md`）：C1 作業ツリー2つ、C2 1 jobで複数のrun、C3 束ね方、C4 R1の確かめ、C5 較正のrun、C6 推定量ごとの関門【推論】、C7 `recheck --latest-plan`、C8 固定batchの足し（W12をそのまま当てる。ユーザーの決定、todo9の改定）、C9 Tの規則、C10 較正しないθの計画、C11 時間の上限、C12 runのフォルダ、C13 投入の記録、C14 名前、C15 4つ目の確かめ、C16 残高、C17 11-4dとの境（境目の見出しを投入の条件に）。
- 未確認：Anvilの段階3の写しの速さと600秒（最初のjobの後に見直す）。`MaxJobsAccruePA=4`の今の値と、積み上げがjob idの順か（C3・7節の出す順の根拠の一部。`sacctmgr -n -P show qos ai format=Name,MaxWall,MaxJobsAccruePA`で確かめる）。`scontrol show job`の`AccrueTime`と`squeue -O tres-alloc`のAnvilでの出力の形（実装の前にユーザーの出力をもらう）。job 50033738のledgerがAnvilの写しにあるかと、その`code_sha256`の欄の形。24時間の区切りには数値の根拠がない（48時間の上限の半分。1 jobに入るrunの数を、待ちの回数と後のrunの遅れの釣り合いで決めたもので、模擬はない）。

## 13. 報告に書くこと
- 作ったファイルと行数・SHA-256、テストの数と結果、全体のpytestの前後の数とfailedの集合の差、gitleaks。
- 計算で確かめた値（3節の20本、T・Kの例、jobの`--time`の例、θ_nocalの文字列）。
- 仕様に書いていない点と食い違い（11-4aの報告と同じ形）。θ・n・m・計画のJSONの値とSHA-256は報告に書かない（作り物の値も書かない）。

## 改定1（コードのレビューの後、2026-11-18 04:xx EST、流れMのチャットのClaude。確認役AH・AIのコードのレビューの指摘による。todo9の規則は変えない）
1. R1の(0)〜(iv)の読み方（7節の5を改める）：ラベルL（w1・h1・w2・h2・w3・h3）ごとに、元の名前`t12s33-L`のjobのうちjob idの最も新しいもの（以下「元のjob」）で判定する。出し直し`t12s33-L r<n>`（`t12s33-Lr<n>`）は(0)・(i)・(iv)の判定に使わない。
   - (0)：w1・h1・w2・h2の元のjobがすべて、始まった（StateがPENDINGでなく、始まる前の取り消しでない）か、始まる前に取り消された。
   - (iv)：w3・h3の元のjobがどちらも、始まったか、始まる前に取り消された。(iv)が成り立てば(i)〜(iii)と6枚の枠を見ない。
   - (iv)の前だけ：(i) 待っている元のw3・h3の`AccrueTime`が`Unknown`でない、(ii) 6枚の枠、(iii) 待っている`t12s33-`のjob（出し直しを含む）に`AccrueTime`が`Unknown`のものがない。
   - 元の名前のjobが`sacct`に1つもないラベルがあれば拒む（今と同じ）。表示はjobの実際の名前で出す。
   - 理由：todo9 805〜809行は、(0)を第1波の4本が「始まるか取り消された」、出し直しを(iii)の`AccrueTime`だけで縛り、(iv)の後は(i)〜(iii)がなくなる、としている。下書き3の「名前ごとに最も新しいjob」を出し直しを含めて読むと、出し直しが待つあいだ（平均38〜61時間）段階3を出せず、文より厳しい（確認役AH・AI）。
2. 止める条件（`stop`）の解き方（5.2・7節の8を改める）：`stop`があるあいだは、今と同じく段階3のどの投入もしない（CLAUDE.md 8節の「止めてユーザーに諮る」）。ユーザーが次のどれかで解く。解いたものは`stop`から外れる。
   - stale：今と同じく`run-finish --run-id <id> --stopped`で閉じる（出し直しの候補になる）。
   - 点にならない完了のrun（`s2_check`の不合格、5桁の照らしの外れ、tokensが計画と違う）：`run-record --run-rid <id> --invalid "<理由>"`でledgerに`invalid`（理由と時刻）を書く。計画の道具は`invalid`のrunをないものとして扱い、同じrunを出し直しの候補にする（段階2の決定14の4・43の9〜11と同じ扱い）。
   - 発散（val lossがNaN・Inf）と`cannot_plan`：`todo9_s3_anvil_submit.sh --record-ack <単位> "<理由>"`で、投入の記録に`ack`の行（時刻〔ESTとUTC〕、単位〔`<role>_mu<level>`か`fixed_mu<level>_B<batch>`〕、そのときの状態、理由）を書く。認めた単位はそれ以上計画せず、状態を表示だけする（境目の節の2の(b)と同じく、規則を最後まで当てた結果として扱う）。`ack`は発散と`cannot_plan`の単位にだけ書ける（ほかの状態では拒む）。
   - 同じラベルのrunが、ledgerのないまま2回続けて終わった（jobの中で`start`ができずに飛ばされた、時間が足りず始めなかった）ときも`stop`に出す（原因が残ったまま出し直しを繰り返さないため。確認役AI）。解き方はユーザーに諮る。
   - 理由：下書き3では`stop`を解く手順がなく、1つの構成の発散や1本の`s2_check`の不合格で、主の判定の鎖まで止まり続ける（確認役AH）。すべてを止めて諮る形はCLAUDE.md 8節に合い、解く手順をあらかじめ決めておけば、値を見た後にその場で手順を決めずに済む。
3. 拒む番号（7節の拒む条件、投入の記録）：`sacct`・`squeue`の失敗や読めない行は`6_unreadable`（今の`6`から分ける）。`6`はSUの上限を超えるときだけ。`refused`の行には、その回に当たったすべての番号と、その回の`submittable`のrunごとのラベル・単位・番号を書く。11-4dの境目の5は、`refused`の行の番号がすべて`6`か`7_low`のときだけを「SUの上限」とし、ほかの番号を含む行は「期限」とする（11-4dの仕様に書く）。
4. `sbatch --parsable`で出し、出力がjob idの1行（数字、`;`の後にcluster名がつくならその前）でなければ、出たかどうかが分からないとして止め、`--record-recover`の手順を表示する。
5. テストを足す：1の場合分け（w1が始まった後の出し直しが待っている、元のh1が始まる前に取り消され出し直しが待っている、w3が始まった後の出し直しが`AccrueTime=Unknown`で待っている、元のw3が待っていて`Unknown`）、2の3つの解き方と2回続けて始まらないrun、3の番号の分け方、4の`sbatch`の出力の形、推定量ごとの較正のrun（一方の推定量の較正し直しで、もう一方のrunを較正のrunと数えない）。わざと入れた誤りに、1の厳しい読み、`6_unreadable`を`6`にする、較正のrunを推定量で分けない、を足して落ちることを確かめる。
6. 11-4dに渡すこと（11-4dの仕様に書く）：`--base-interval`は`batches`の欄をもつJSON（batchは時間の表の5つ）。`refused`の番号の読み方（3）。

## 改定2（直し1の後、2026-11-18 04:xx EST、流れMのチャットのClaude。比較実験の知らせ〔Anvilのbackfill〕とClaude Codeの食い違い3による。D-bはユーザーの決定〔04:49 EST〕でtodo9に足す）
1. D-a：束ねたjob（M・R）の`--time`の上限を、7節の24時間から12時間に改める（12時間を超えるなら、超えない所で次のjobに分ける）。どのrunの上限（6節の式。Tの上限のrunで約7時間、固定batchの1/4×のK_maxで約9.8時間）も12時間に入る。根拠：保守の後のAnvil AIで、上限6〜12時間の1 GPUのjobは24時間以内に4/4、24時間超は0/13が始まった（比較実験のF17）。12時間は集計の区切りで、12〜24時間のjobのデータはなく、測って決めた境目ではない【推測】。
2. D-b：主の2水準の固定batchの最初の10本を、水準ごとに2 jobにする（todo9の改定「主の2水準の固定batchの最初の10本のjobの分け方」）。前のjob（1/4×の2本、1/2×の2本、1×のK＝3250）は`exp03-todo9-s3-fixed-mu<level>-a`、後のjob（1×のK＝3400、2×の2本、4×の2本）は`exp03-todo9-s3-fixed-mu<level>-b`。出し直しは`-a-r<n>`・`-b-r<n>`で、そのjobの終わっていないrunだけを同じ順で。計画の道具の`submittable`では、水準ごとに2つの項目（各5本）として出し、7節のrunの選び方ではそれぞれ1つのjobとして選ぶか選ばないかを決める。出す順は、M→0929の前→0929の後→0975の前→0975の後→R。上限は0929の前11時間（上限の和36,389秒）・後12時間（42,349秒）、0975の前11時間（36,196秒）・後12時間（43,102秒。12時間まで98秒しかなく、6節の式の定数を変えると13時間になる）【計算：確認役AI】。第1波（w3・h3が待っていて6枚の枠が効き、ほかのGPUが0枚のとき）は、job M（適応runの1本目3本、8時間）1枚＋固定batch 4枚＋job R（基準の単純な増加・基準のS1の1本目・主の2水準の単純な増加2本・`nocal_up`、12時間）1枚で6枚になり、12時間で分かれた`nocal_s1`のjob（3時間）は`window`で次の回に回る【計算：確認役AI】。CLAUDE.md 5節の11-4cの行のjob名を`exp03-todo9-s3-fixed-mu<level>-(a|b)[-r<n>]`に改める（流れMの行の中の変更）。
3. 投入の拒む条件の3に、todo9の見出し`## 主の2水準の固定batchの最初の10本のjobの分け方`で始まる行がちょうど1つあることを足す（3つの節が最初の投入のcommitから変わっていないことも同じく確かめる）。
4. D-c：「同じラベルのrunがledgerなしで2回続けて終わった」`stop`の解き方：`todo9_s3_anvil_submit.sh --record-retry <ラベル> "<理由>"`で、投入の記録に`retry_ok`の行（時刻〔ESTとUTC〕、ラベル、理由）を書く。その行より後の試みだけを数え直す（`retry_ok`の後にまた2回続けば、また`stop`）。`stop`が`lost_twice`でないラベルには書けない。あわせて、`--record-cancel`で取り消しを記録したjobの試みは「ledgerなしで終わった」に数えない（R2の4の取り消しは決まった操作で、同じrunのjobを2回取り消すと`lost_twice`で全体が止まるため。確認役AI）。
5. テスト：12時間で分かれること、固定batchの2 jobの中身と`--time`（0929・0975とも11・12時間）と名前と出す順、出し直しの名前、todo9の3つ目の見出しの確かめ、`--record-retry`の経路（書ける・書けない・数え直し）。取り消しを記録したjobの試みを`lost`に数えないこと。わざと入れた誤り：24時間のまま、固定batchを1 jobのまま、3つ目の見出しの確かめを外す、`retry_ok`を無視する、取り消しを記録したjobの試みを`lost`に数える。

## 改定3（直し2の後、2026-11-18 11:2x EST、流れMのチャットのClaude。Claude Codeの直し2の報告の食い違い1による。todo9の規則は変えない）
1. D-d：7節の3（改定2の3を含む）で、todo9.mdの3つの節を最初の投入のcommitのものと比べる前に、各節の文字列（見出しの行から、次の`## `で始まる行の前まで、なければファイルの終わりまで）の末尾の空白文字（Pythonの`str.rstrip()`が除くもの。空行と改行を含む）を除く。それ以外は今と同じくバイトで比べる。
   - 理由：直し2の形では、最初の投入の後にtodo9.mdの末尾へ`## `の節を1つ足すと、最後の節（「主の2水準の固定batchの最初の10本のjobの分け方」）の範囲の末尾に、間の空行が1つ入る。そのcommitを含むcloneから出すと、以後の投入はすべて番号3で拒まれる（Claude Code）。11-4bのB7はcalibの記録をtodo9.mdへ足すことを求めており、11-4dの記録も足しうる。末尾の空白文字は規則の中身ではないので、除いても「規則の節が書き換わっていないこと」の確かめは弱まらない。節の中の文字（空白を含む）の違いと、最後の節の末尾に足した空でない行は、今と同じく拒む。
   - 足す記録の置き方：最初の投入の後にtodo9.mdへ足す記録は、3つの節の中ではなく、新しい`## `の節として足す（末尾に足すのが既定）。番号3で拒むときの表示に、この置き方を書く。
2. テスト：(a) 最後の節の後に`## `の節を足しても拒まない、(b) 3つの節のあいだに空行をはさんで`## `の節を足しても拒まない、(c) 最後の節の末尾に空行・空白だけを足しても拒まない、(d) 最後の節の末尾に見出しのない空でない行を足すと、その節を拒む、(e) 節の中の空白1つの違いを拒む、(f) `e7885d3`と比べると、3つ目の節がないことだけを拒む（1つ目の節は末尾の空行を除くと同じになる）。`0d3bcb8`と比べると3つとも拒む。わざと入れた誤り：末尾の空白文字を除かない（直し2の形）、節の中のすべての空白文字を無視して比べる、最後の節を見出しの行だけで比べる。

## 改定4（直し3の後、2026-11-18 23:5x EST、流れMのチャットのClaude。確認役AH・AIによる直し2・3のコードの確かめ〔どちらも「commitに進んでよい」、条件付きの点あり〕による。todo9の規則は変えない）
1. 12時間の確かめの範囲（改定2の1のD-aの文のとおりに直す）：jobファイルの確かめ（ledgerの`job_problems`）の12時間の上限は、束ねたjob（M・R）だけに当てる。主の2水準の固定batchの最初の10本のjob（`-a`・`-b`とその出し直し）は、中身がtodo9の節「主の2水準の固定batchの最初の10本のjobの分け方」で決まっていて分けられず、`--time`は時間の式による（同じ節）ので、上限の確かめには改定2の前の7節の値（24時間）を当てる。
   - 理由：今のコードは固定batchのjobにも12時間を当てる。0975の後のjobは12時間まで98秒しか余らない。6節の600秒を最初のjobの実測で見直して、約15秒（98秒÷（1.3×5本））より多く上げると13時間になり、そのjobを出せなくなる（確認役AH・AI）。
2. 固定batchの足しの時期（直し2の「仕様に書いていない点」の1のうち「水準の足しは10本すべてが点になるまで待つ」を改める。確認役AHの推奨）：5.4のKの規則の足しは、batchごとに決める。batchの最初のrun（1/4×・1/2×・2×・4×は同じjobの2本、1×は前のjobと後のjobに1本ずつ）がすべて点になり、待っている・終わっていないものがなければ、そのbatchの状態を出す。同じ水準のほかのbatchのrunは待たない。発散・`stop`のときに水準全体を止める今の扱いは変えない。
   - 理由：todo9の節「Anvilの固定batchの足し方」の足しの規則はbatchごと。10本すべてを待つと、前のjobのbatch（1/4×・1/2×）の足しが後のjobの終わりまで遅れる。境目の節の4では、t*までに足しが済まないbatchは期限で欠けた点になる。1×は、どちらの形でも両方のjobを待つ。
3. 記録の見出しと番号3の表示（改定3の1の「足す記録の置き方」に足す。確認役AI）：todo9.mdに足す記録の見出しは、3つの見出しのどれかで始めない。始めると「見出しで始まる行がちょうど1つ」でなくなり、番号3で拒まれる。置き方の表示は、節が違うときに加えて、見出しで始まる行がちょうど1つでないときにも付け、この見出しの決まりも書く。最初の投入のcommitのtodo9.mdが読めないとき（gitの側の原因）には付けない。
4. `lost_twice`の数え方（改定2の4を改める。確認役AH）：`--record-cancel`で取り消しを記録したjobの試みは、数えるときに飛ばす（`lost`にも、続きを切る試みにも数えない）。「ledgerなしで終わった→取り消した→ledgerなしで終わった」は、2回続いたとして`stop`に出す。
   - 理由：取り消しはユーザーの操作で、ledgerなしで終わった原因を直さない。
5. 投入のスクリプトの注（38〜39行）を、動きのとおりに直す：`DRY_RUN=1`でも、`--record-cancel`・`--record-recover`・`--record-ack`・`--record-retry`は投入の記録に書く（動きは変えない。確認役AI）。
6. テスト：
   - sbatchを`DRY_RUN`で、job名`exp03-todo9-s3-fixed-mu0929-a`と`exp03-todo9-s3-fixed-mu0975-b-r1`で走らせて通る。
   - jobファイルの確かめで、`--time`が13時間の固定batchのjob（時間の式の定数を作り物で上げる）は通り、13時間の束ねたjobは拒む。
   - 前のjobだけが終わったとき、1/4×・1/2×の状態が出て、1×・2×・4×は待つ。後のjobだけが終わったとき、2×・4×の状態が出て、1/4×・1/2×・1×は待つ。
   - 見出しの頭が3つの見出しと同じ記録の節を足すと拒み、その表示に置き方と見出しの決まりが付く。
   - 「ledgerなしで終わった→取り消した→ledgerなしで終わった」で`stop`になる。
   - わざと入れた誤り：sbatchのjob名の正規表現を古い形（`fixed-mu<level>[-r<n>]`）に戻す、固定batchのjobにも12時間を当てる（直し2の形）、足しを水準の10本すべてを待つ形に戻す（直し2の形）、見出しがちょうど1つでないときの表示から置き方を外す、取り消しの試みで続きを切る（直し2の形）。
7. 11-4dに渡すこと（11-4dの仕様に書く。確認役AH）：`cancelled`の行はjob idだけをもつ。11-4dは、同じjob idの`submitted`・`recovered`の行のrunと突き合わせて、構成・batchの単位を出す。

## 改定5（直し5の後、2026-11-19 02:4x EST、流れMのチャットのClaude。確認役AIが見つけた`batch_rows`の誤り〔直し5で直した〕と、直し5の行の網羅の一覧による。todo9の規則は変えない）
1. 投入の判定（計画の道具の`decide`）で、計画を作る途中（`evaluate`・`write_plan`）に例外が出たときは、例外の型によらず（`Exception`のすべて）番号8で拒み、型と文を表示し、`refused`の行に書く。今は決まった型（`PlanError`・`LedgerError`・`OSError`・`ValueError`・`KeyError`・`TypeError`）だけを番号8にしており、直し5の誤り（`UnboundLocalError`）では判定そのものが落ちた。
   - 理由：どちらの形でもjobは出ないが、拒みとして記録に残せば、何が起きたかが投入の記録から分かり、ユーザーが同じ表示の形で扱える。
2. テストの網羅（9節のテストに足す受け入れの条件）：
   - 計画の道具（`scripts/track3_muonh_s3_plan.py`）の実行できる行は、段階3のテスト4ファイルですべて実行されること。どこからも呼ばれていない関数`finite`は消す。
   - ledger（`scripts/track3_muonh_s3_ledger.py`）とcalib（`scripts/track3_muonh_s3_calib.py`）は、11-4cで足した・変えた関数（`git diff e7885d3`で分かるもの）の実行できる行が、すべて実行されること。ledgerのこれらの関数は、Anvilのjobの中でも走る。
   - テストから届かない行があれば、行番号と理由を一覧にし、行を変えずに残す。
   - 測り方は直し5の手順5と同じ（`.venv`に`coverage`がなければ標準の`trace`、子のpythonも測る。パッケージは入れない）。
   - 理由：直し5の誤りは、最初の実装から、テストが一度も通らない分かれ道に残り、2回のコードのレビューを越えた。直し5の一覧では、計画の道具の52行が一度も実行されていない。その中には、本番で毎回通る行（`su_used`・`r1_check`が、`sacct`のほかのjobの行を飛ばす所）、コードの確かめの主な拒み（`RUN1_SAME`がBridges-2のledgerと違うときの番号2）、ユーザーがコマンドラインで走らせる`inputs-add`が含まれる。
3. わざと入れた誤り：1を前の決まった型だけの形に戻す（作り物で`evaluate`から`NameError`を出すテストで落ちる）。
