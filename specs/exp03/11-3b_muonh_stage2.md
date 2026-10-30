# spec 11-3b：流れM（MuonH）段階2の学習のrun一式（commit 1）

- 作成：2026-10-29（流れMの11-3bのチャットのClaude）。下書き1（15:1x EDT）→独立レビュー（agentId af6c5d8ccf9686e9e、must 6・should 9・minor 5）→下書き2（この版、15:4x EDT）：ユーザーの決定44〜46（15:27 EDT「推薦どおりでいい」）で直した。
- 決めたことの記録（claude.aiのプロジェクトの資料）：`claude/streamM_11-3b_decisions_2026-10-29.md`（決定28〜38）、`claude/streamM_11-3b_decisions2_2026-10-29.md`（決定39〜46とレビュー）、`claude/streamM_decisions_2026-10-28.md`（決定1〜27）。
- 事前登録：`experiments/exp03_track3_baseline/todo/todo9.md`の末尾に足す2つの節（時間の専用jobの「結果」と「段階2」）と、`experiments/exp03_track3_baseline/todo/todo9_s2_streamW_sec5.md`（流れW 5節の写し）。このspecと同じcommitに入る。specと食い違ったら事前登録が正。食い違いに気づいたら止めて報告する。
- ブランチ：`feat/11-3b-muonh-stage2`（main `150ece2`から）。
- ラベル：CLAUDE.md 4.3。

## 0. 目的と範囲
- 目的：段階2の学習のrun（1×のLRのrun、Kの規則のrun、A7の再現、走らせ直し）を、事前登録・ledger・W&B・Kの計画つきで走らせる仕組みを作る。決定28のcommitの順序（commit 2・3）を、submitとKの計画の道具が`origin/main`のtodo9.mdで確かめる（決定44）。commit 3の前に、Kの規則のrunと1×以外のrunのlossが人の目やW&Bに出ないようにする（決定46の6）。
- 作るもの・変えるもの：
  1. `scripts/track3_muonh_hparams.py`の変更（3節：`STAGE2`）。
  2. `scripts/track3_muonh_s2_ledger.py`（5節：段階2のledger。新しいmodule）。
  3. `scripts/track3_muonh_s2_plan.py`（6節：LRの選択、決定31、Kの規則、範囲の外の追加、A7。新しいmodule）。
  4. `scripts/track3_muonh_s2_check.py`（7節：runの確かめ。新しいmodule）。
  5. `experiments/exp03_track3_baseline/todo9_s2_run.sbatch`・`todo9_s2_submit.sh`（8節）。
  6. `tests/test_todo9_s2.py`（9節）。
  7. `tests/test_todo9_s0.py`の1か所（3節の最後）と、`tests/test_todo9_time.py`の1関数（5節の最後）。
  8. CLAUDE.md 5節の流れMの例外の段落に1行（5節）。
  9. 事前登録の3つ（チャットのClaudeが書いて作業ツリーに置いた。Claude Codeは中身を変えない）：`experiments/exp03_track3_baseline/todo/todo9.md`の末尾への追加、`experiments/exp03_track3_baseline/todo/todo9_s2_streamW_sec5.md`（新しいファイル）、`notebook/2026-10-29.md`（repoの直下）の末尾への追加。
- 変わるファイルの基準はmain `150ece2`。11-1・11-2・11-3aのファイルで変わるのは、表（3節）、`tests/test_todo9_s0.py`の1か所、`tests/test_todo9_time.py`の1関数、CLAUDE.md（1行の追加だけ）、todo9.md（末尾への追加だけ）、notebook（末尾への追加だけ）の6つだけ。
- 範囲に入らないもの：
  - 保存点からの65,536系列のprobeのjob、保存点のval loss、開いた後のW&B（spec 11-3c）。
  - b*・区間・H1・H2の計算（流れWの`paper/experiments/v3/streamW_bstar.py`の形で、別に行う）。この specの計画の道具が出すのは、Kの規則に要る当てはめと、範囲の外の追加とA7に要る組の判定だけ。
  - commit 2・3の中身（チャットが書く）。段階3（11-4）。
  - 写し`scripts/track3_sweep37_tuned.py`、Hooks`scripts/track3_sweep37_cbs.py`、共有コード（`scripts/track3_cbs_probe.py`・`scripts/track3_cbs_estimators.py`・`scripts/track3_sweep_common.py`）、#37、`scripts/track3_sweep_plan.py`、`scripts/track3_muonh_check.py`、11-2・11-3aのscripts・sbatch・submit（表を除く）の変更。
  - ジョブの投入。

## 1. 前提とする事実【照合済：main `150ece2`、2026-10-29】
- 写し（`scripts/track3_sweep37_tuned.py`）は`track3_muonh_hparams.hparams(ccfg.setting, cfg.batch_tokens)`で行を引く（279行）。Hooks（`scripts/track3_sweep37_cbs.py`）は`MUONH_SETTING`が空でないことだけを確かめ（87〜89行）、名前の確かめは`hparams()`に任せる。`MUONH_TRAIN_CBS`と`MUONH_NS`を両方`off`以外にすると止まる（98〜100行）。よって、表に行を足せば、写しとHooksを変えずに段階2の設定で走る。
- 写しのmicrobatchは64系列（`mbs = 64`、285行）。batchは65,536 tokensの倍数でなければならない。1/8×（65,536）は1つ分、1/16×は走れない。
- 写しは評価のたびにval lossをconsoleに出す（418〜419行）。11-2のuploaderは最終val lossをW&Bのsummaryに入れる（`upload_track3_muonh_wandb.py` 83〜89行）。
- 表（`scripts/track3_muonh_hparams.py`、SHA-256 `0da478cd…7732`）：`TABLE`（`dang`の131072・524288・1048576・2097152、`rec37`の524288）、`INTERP`（`dang_interp`の262144）、`hparams()`（`TABLE`、次に`INTERP`。ないときのSystemExitの文に`(dang, rec37, dang_interp)`）、`save_steps(K)`（ceil(K×j/8)、j＝1〜8）。
- 表を引くテスト：`tests/test_todo9_s0.py`の1512〜1513行が表のSHA-256を固定（11-3aで変えた1か所）。`tests/test_todo9_time.py`の82行がSystemExitの文に`\(dang, rec37, dang_interp\)`が含まれることを確かめる。`tests/test_todo9_time.py`の1555〜1559行（`test_8_claude_md_only_gains_one_line`）が、CLAUDE.mdが`29361ea`より1行だけ多いことを確かめる。
- 11-2のledger（`scripts/track3_muonh_ledger.py`）は段階0専用（B・K・role・run_idの正規表現・globが固定）。11-3aの時間のledger（`scripts/track3_muonh_time_ledger.py`）が、11-2の部品をimportして段階0の外のledgerを作る前例。段階0のledgerの最終val lossの欄は`final_val_loss_full`（583行）。
- `scripts/track3_sweep_plan.py`（TODO3・TODO8のKの計画）：`round25`、`shard_tokens`、`k_max(sizes, batch)`（渡したshardすべてで、#36の規則で収まる最大のKを25に切り捨て）、`Fit`（Lのln Kへの最小二乗、`kstar`、`fieller`）、`beta_rule`、`next_k`、`decide`・`aim`・`one_side`・`both_sides`（流れW 5.2の2・3の規則）。`decide`は点がないとTODO3の長さ（`k_first`）を返し、1×で点が1つのKだけのときTODO3のK＝3,000を返す（106〜109・344〜356行）。`BETA1_TODO8 = -0.151338259857905`。
- 11-3aの時間のsbatch（`todo9_time.sbatch` 140〜170行）は、jobの初めにnvidia-smiの2つの問い合わせ（`MEM_QUERY`の4欄、`CLOCK_QUERY`＝`timestamp,clocks.sm,temperature.gpu,power.draw`）を1回ずつ走らせ、timestampの後の欄がすべて数でなければ止める（`smi_check`）。
- 11-2のuploaderは、groupを`wandb_group`、`job_type`を`role`から取り、段階0に固定した確かめを持たない。blind_checkはprobeのないrunでも動く。
- 段階0のrun 1：run_id `exp03-step5-muonh-s0_dang_B524288_K3250_j49993242`、complete、`check_exit` 0、最終val loss 3.277372（全桁は`final_val_loss_full`）、8点の保存（11 GB）、blind_checkのexit 0、ledgerの表のSHA-256は`b050e4a8…681d`（11-3aの前）。
- 時間の表（`$PROJECT/runs/exp03/exp03-todo9-time_j50010779/time_table.json`、SHA-256 `90207c4a…2bcc`）：t(B)＝0.297／0.561／1.096／2.159／4.274秒（1/4×〜4×）。
- trainのshardは103個。流れMは名前の順の95〜102番を予約し（決定8）、学習は0〜94番だけを使う。

## 2. 変えてはいけないもの【決定】
- 写し、Hooks、共有コード（`track3_cbs_probe.py`・`track3_cbs_estimators.py`・`track3_sweep_common.py`）、#37（設計レビューのshould 8）。
- 11-1・11-2・11-3aのscripts・sbatch・submit・tests（0節の例外を除く）。`scripts/track3_sweep_plan.py`、`scripts/track3_muonh_check.py`（段階0のledgerの`RECORDED_FILES`に入っている）。
- 既存のledger・保存・W&Bのrun・結果のファイル。段階0のledgerは読むだけ。既存のテストは、0節の2か所を除き、変えずに全部通る。0節の2か所のほかに、この変更で落ちる既存のテストがあれば、テストを直さずに止めて報告する。

## 3. 段階2の設定の行：`scripts/track3_muonh_hparams.py`【決定42の1、43の15、45、46の2】
- `TABLE`・`INTERP`の行は1文字も変えない。`hparams()`は`TABLE`、次に`INTERP`、次に`STAGE2`から引く。
- どれにもないときのSystemExitの文は、今の文（`not in the table (dang, rec37, dang_interp)`）をそのまま残し、その後ろに`STAGE2`のことを足す（例：`… (dang, rec37, dang_interp) or STAGE2 (s2_mu<level>_x<mult>, N settings)`）。`tests/test_todo9_time.py`の82行が変えずに通ること。
- `STAGE2`は関数で作る辞書（`STAGE2 = _stage2_rows()`）。値は手で書かない。
  - 水準：`LEVELS = {"0929": 0.929, "0950": 0.95, "0975": 0.975}`。
  - 倍率：`MULTS = {"0500": 0.5, "0707": math.sqrt(0.5), "1000": 1.0, "1414": math.sqrt(2.0), "2000": 2.0}`。
  - setting名：`s2_mu<水準>_x<倍率>`。
  - 元の行と範囲の外：
    | batch | 元の行 | 元のmuon_lrに掛けるもの | ref_steps |
    |---|---|---|---|
    | 65536（1/8×） | `TABLE["dang"][131072]` | math.sqrt(0.5) | 26000 |
    | 131072・524288・1048576・2097152 | `TABLE["dang"][B]` | 1 | 元の行のまま |
    | 262144 | `INTERP["dang_interp"][262144]` | 1 | 元の行のまま |
    | 4194304（8×） | `TABLE["dang"][2097152]` | math.sqrt(2.0) | 407 |
    | 8388608（16×） | `TABLE["dang"][2097152]` | 2.0 | 204 |
  - 行：元の行の`_replace(muon_lr=元のmuon_lr×上の数×倍率, muon_mu=水準, ref_val_loss=None, ref_val_loss_alt=None)`（範囲の外はref_stepsも置き換え。ref_stepsはceil(1,703,936,000/B)）。ほかの値は元の行のまま。
  - 作らない行：`s2_mu0950_x1000`の範囲の中の5つ（131072〜2097152）。基準の水準の×1は既存の`dang`・`dang_interp`を使う。`s2_mu0950_x1000`は65536・4194304・8388608の3行だけを持つ。ほかの組（3水準×5倍率×8つのbatch）はすべて作る。
- docstringに`STAGE2`の説明（出所は決定42の1・43の15・45、Dangらの値ではない行、`ref_val_loss`がNoneで再現の照合をしない、範囲の外は【外挿】）を足す。
- このファイルのSHA-256は変わる。写し・Hooksが`hparams.json`に書く`table_sha256`も新しい値になる。`dang`・`rec37`・`dang_interp`の行の中身が変わらないことはテストで確かめる（9節の1）。
- `tests/test_todo9_s0.py`の`SHA_11_1`の`"scripts/track3_muonh_hparams.py"`の値を新しいSHA-256に変え、上のコメントに「spec 11-3bで表を変えた（元は`0da478cd…7732`、merge `150ece2`）」と書く（11-3aの前例）。ほかの関数は変えない。

## 4. runの表【決定29・30・40・43の8・11、46】
| role | 何か | batch | K | setting | `MUONH_*` | 保存 |
|---|---|---|---|---|---|---|
| `lr`（基準の水準） | 1×のLR（×1/√2・×√2、決定31の×1/2・×2） | 524288 | 3250 | `s2_mu0950_x<倍率>` | `PROBE=grid`、`TRAIN_CBS=grid`、`NS=off` | 8点（`save_steps(3250)`） |
| `lr`（他の水準） | 1×のLR（×1/√2・×1・×√2、決定31の外側） | 524288 | 3250 | `s2_mu<0929|0975>_x<倍率>` | `PROBE=off`、`TRAIN_CBS=off`、`NS=grid` | 8点 |
| `lr`（走らせ直し） | 決定14の4・43の9：基準の水準の選ばれたLRのrunの走らせ直し | 524288 | 3250 | 元のrunのsetting（run 1なら`dang`） | 元のrunと同じ | なし |
| `sweep` | Kの規則のrun（1×以外のbatch、1×の2本目以降、範囲の外） | 各batch | 計画の道具の出力 | 選んだ倍率の行（基準の水準の×1は`dang`・`dang_interp`、範囲の外は`s2_mu0950_x1000`） | すべて`off` | なし |
| `repro` | A7（基準の水準、4本） | 計画の道具の出力 | 計画の道具の出力 | 再現する元のrunと同じ | すべて`off` | なし |
- 共通：`SWEEP_RECORD=1`（決定16の1）、`MUONH_CBS_DETERMINISM=keep`、通常のモード、評価は65,536,000 tokensごと（`SWEEP_EVAL_TOKENS`は既定）。`SWEEP_SAVE_STEPS`は保存のあるrunだけ、`save_steps(K)`をカンマでつないだ値。保存先`$PROJECT/checkpoints/<run_id>/`は投入の前にないこと。
- 1つのjobに1つのrun（TODO8と同じ）。

## 5. 名前とledger：`scripts/track3_muonh_s2_ledger.py`【決定42の2・3・6、46の1・2・6】
- 名前：
  - W&Bのgroup `exp03-step5-muonh-s2`。
  - run_id：`exp03-step5-muonh-s2_lr_mu<水準>_x<倍率>_B<batch>_K<steps>_j<jobid>`、`exp03-step5-muonh-s2_<sweep|repro>_mu<水準>_B<batch>_K<steps>_j<jobid>`（64文字以内を確かめる）。
  - `job_type`とledgerのroleは`step5_muonh_s2_<lr|sweep|repro>`、`role_name`は`lr`・`sweep`・`repro`。
  - method：settingが`dang`なら`muonh_dang_tuned`、`dang_interp`なら`muonh_dang_interp`、`STAGE2`の行なら`muonh_s2`。ledgerに`level`（0.929・0.95・0.975）と`lr_mult`（値と名前）を書く。
  - job名：`exp03-todo9-s2-<role>-mu<水準>[-x<倍率>]-B<batch>-K<steps>`（倍率は`lr`だけ）。run 1の走らせ直しだけ`exp03-todo9-s2-rerun1`。
  - 作業ディレクトリ：`$PROJECT/runs/exp03/<job名>_j<jobid>/<role>/`。
- CLAUDE.md 5節の流れMの例外の段落（11-3aで足した116行の次）に、英語で1行足す。中身：stage 2のgroupは`exp03-step5-muonh-s2`、run名の形（上）、`job_type`とledgerのroleは`step5_muonh_s2_<lr|sweep|repro>`、methodに`muonh_s2`（the `STAGE2` rows of spec 11-3b, not Dang et al.'s values）がある、job名の形。ほかの行は変えない。
- `tests/test_todo9_time.py`の`test_8_claude_md_only_gains_one_line`だけを、11-3bの1行を許す形に直す：`29361ea`との差が、11-3aの1行（116行）と11-3bの1行（117行）の追加だけで、削除の行がないこと（11-3aが11-2のテストを直した前例、決定46の2）。ほかの関数は変えない。
- ledger：11-3aの時間のledgerと同じ作り。11-2の`track3_muonh_ledger.py`・`track3_sweep_ledger.py`・`track3_ledger.py`はimportして使い、変えない。11-2のmoduleの定数を書き換えない（monkeypatchもしない）。
  - 1 runに1つ、`$PROJECT/ledger/runs/<run_id>.json`。run_idの正規表現は段階0の`RUN_ID`と`load_all`のglob、時間のledgerの正規表現に合わないこと（テスト）。
  - 欄：11-2のledgerと同じ欄（protocol 13.2の欄、コードのSHA-256、記録だけのSHA-256、`hparams`、`muonh_config`、`sweep_config`、版、GPU、パス）と、`experiment`＝`exp03`、`todo`＝`todo9`、`stage`＝`s2`、`wandb_group`、`role`、`role_name`、`level`、`lr_mult`、`setting`、`method`、`batch_tokens`、`train_steps`、`save_steps`、`plan_path`・`plan_sha256`（このrunを決めた計画の道具の出力。`lr`はnull）、`repro_of`（A7の元のrun_id）、`rerun_of`・`rerun_reason`、`retry_of`、`wandb_deferred`（8節）、`gpu_extra_fields`（8節）、`estimated_gpu_hours`、`hard_gpu_hour_cap`。
  - protocol 13.2の値：`horizon_ot`＝`sweep_K<K>`、`seed_role`＝`repro`（A7）か`dev`、`seed`＝`torch_default`。
  - コードのSHA-256（precheckが比べる`CODE_FILES_S2`）：写し、`track3_sweep_common.py`、表、Hooks、`track3_cbs_probe.py`、`track3_cbs_estimators.py`、#37、`track3_muonh_blind_check.py`、`track3_muonh_s2_check.py`。記録だけ（`RECORDED_FILES_S2`）：このledger、計画の道具、11-2のuploader、sbatch、submit。
  - 閉じた欄（11-2の`CLOSED_KEYS`）を、どの深さにも書かない（11-2の`closed_keys`で確かめ、あれば何も書かない）。
- run 1を段階2の点に含める（決定17の3・42の6）：段階0のledger（`exp03-step5-muonh-s0_dang_B524288_K3250_j49993242`）を読むだけで、書き換えない。条件は、status complete、invalidでない、`check_exit` 0、`hparams.json`の`row`が今の`hparams("dang", 524288)`と全欄で等しい、写し・`track3_sweep_common.py`・Hooks・`track3_cbs_probe.py`・`track3_cbs_estimators.py`・#37のSHA-256が段階2のledgerと等しい（表のSHA-256は比べない）。満たさなければ計画の道具が止まる（exit 1）。
- 道（11-2・11-3aの同名の道と同じ決まり）：`run-id`、`job-name`、`cap-h --role … --level … --batch … --K …`（8節の式）、`precheck`、`start`、`finish`、`record`、`close`、`latest`、`invalidate`、`add-note`、`status`、`upload-deferred`。
  - `precheck`：段階2のinvalidでないledgerの`CODE_FILES_S2`のSHA-256がすべて一致。同じrun（role・水準・倍率・batch・K）のcompleteがない（`repro`と走らせ直しは元のrunと別に数える）。runningのものがない。failed・stoppedの回があれば`--retry-of`がその最新の回を指す（11-2の改定2の4）。val lossがNaN・Infで失敗したrun（発散）のretryは断る（決定46の9）。
  - `start`：4節の表の設定であることを確かめ、違えば何も書かない。`sweep`・`repro`は、`--plan <json>`で渡した計画の道具の出力の`submit`の一覧に、そのrun（role・水準・batch・K・setting）があることと、出力のSHA-256を確かめる。
  - `finish`：`finish_path`でcomplete・failed・stopped。`hparams_match`（そのrunのBと表の行）を書く。`consumed_tokens`は11-2の改定2の決まり。val lossがNaN・Infなら`diverged`を真にする。
  - `status [--stage s2]`：段階2の各runについて、run_id・status・job・水準・倍率・batch・K・exit code・経過・`wandb_deferred`・`diverged`だけを出す（val lossも推定値も出さない）。commit 3の前に人が見るのはこれだけ（決定46の6）。
  - `upload-deferred`：`git fetch origin`の後の`origin/main`のtodo9.mdにcommit 3の見出しの行があるときだけ、`wandb_deferred`が真のledgerを11-2のuploaderで送る（attachは各runの7節の出力）。送ったら`wandb_deferred`を偽にし、時刻を書く。

## 6. 計画の道具：`scripts/track3_muonh_s2_plan.py`【決定28・29・31・33・39・40・42の4・5、43の15・16、44、45、46】
- `python scripts/track3_muonh_s2_plan.py --ledger-dir $PROJECT/ledger/runs --data-dir $PROJECT/data/track3/fineweb10B [--queue <squeue -h -o "%i %j %T %M %l">] --out <json>`。numpyと標準ライブラリだけ（torchは使わない）。
- `track3_sweep_plan.py`の関数（`round25`、`shard_tokens`、`k_max`、`Fit`、`beta_rule`、`next_k`、`aim`・`one_side`・`both_sides`）はimportして使い、変えない。規則がTODO3・TODO8と違う所（下）は、このmoduleで書く。違いを1つずつdocstringに書く。
- commitの印（決定28・44）：道具の初めに`git fetch origin`（失敗したらexit 1）を走らせ、`git show origin/main:experiments/exp03_track3_baseline/todo/todo9.md`の行に、行頭が`### 段階2 commit 2：`の行があればcommit 2の後、`### 段階2 commit 3：`の行があればcommit 3の後とみなす。作業ツリーのtodo9.mdは見ない。出力に`origin/main`のcommitのhashと印の状態を書く。
- 入力：段階2のinvalidでないledgerと、run 1（5節の条件）。同じrun（role・水準・倍率・batch・K）は最新のjobを使う（retryが元を置き換える）。runが点になる条件（todo9の段階2の「点になるrun」）：status complete、`s2_check`の結果がpass、`hparams_match`がtrue、最終val lossが有限で、logの5桁と5×10⁻⁶以内。run 1は段階0の`check_exit` 0をpassの代わりにする。点にならないrunか、queueにあるjob（job名が同じ）があるbatchは待つ。
- 前提の確かめ：invalidでない段階2のledgerの`CODE_FILES_S2`・manifest・pip freezeのSHA-256がすべて同じ（違えばexit 1、何も計画しない）。
- commit 3の前に読まないもの（決定46の3・4・6）：role `sweep`・`repro`のrunの最終val loss（1×を含む）と、batchが1×でないrunの最終val loss。ledgerのその欄を読まず、statusと数だけを使う（読むと失敗する作り物のledgerでテストする）。
- 出力の段階：
  1. LRの選択（いつでも）：各水準の1×の`lr`のrun（基準の水準はrun 1を×1として含める）の最終val loss（全桁）で、決定14の2と決定31の規則を当てる。状態は`wait`（3本がそろっていない）、`selected`（選んだ倍率）、`expand`（決定31で外側の1本を足す。倍率の名前）、`edge_flag`（端だが差が0.002以下：印）、`all_diverged`（3本とも発散：止めてユーザーに聞く）。発散した候補は選ばない。外側の1本は一度だけ（4本目が端でも、さらに広げない）。あわせて、選んだLRと2番目のLRの差ΔL_LRとΔL_LR/|β₁|（決定41）を出す。
  2. 1本目の一覧（commit 2の後）：LRが選ばれた水準の、1×以外の4つのbatchの1本目（K＝表の`ref_steps`：13,000／6,500／1,625／813）と、1×の2本目（Kの規則。点は選んだLRのrunの1つだけなので当てはめず、`next_k`とβ₁で出す）。
  3. Kの規則（commit 3の後だけ）：流れW 5.2の2・3の規則（W12）で、各batchの次のKと状態。
  4. 範囲の外の追加（commit 3の後だけ）。
  5. A7（commit 3の後だけ）。
  6. 表示（commit 3の後だけ。判定に使わない）：再現の照合（基準の水準の×1の1/4×・2×・4×の1本目とDangらの`ref_val_loss`、TODO8の`repro_check`の形）、決定39の1/2×の記録（基準の水準の1/2×の1本目が3.2629と3.2772のあいだか）と頑健性の記録（K*(1)/K*(1/4)と0.36、本来の判定との食い違いの印）、各batchのK*÷1本目の長さと1.3を超えた印。
- TODO3・TODO8との違い（Kの規則）：
  - batchは各水準で1/4×〜4×の5つと、追加の1/8×・8×・16×。
  - 点がないbatchでは`decide()`を呼ばない。1本目のKは表の`ref_steps`（25に丸めない）。
  - 1×の1本目は選んだLRのrun（K＝3,250）で、新しいrun（`new`）として数える。選ばれなかったLRのrunは点に入れない。TODO3の既存の点とK＝3,000の決まりは使わない。
  - β₁＝`BETA1_TODO8`（決定33）。
  - K_max(b)：`--data-dir`のtrainのshardを名前の順に並べた最初の95個（0〜94番）だけで`k_max`を計算する（決定8。予約した95〜102番を入れない）。shardが103個でなければexit 1。出力に値を書く（見込みは72,375／36,175／18,050／9,025／4,450、1/8× 144,875、8× 2,175、16× 1,025【計算】）。
  - 発散したrun（ledgerの`diverged`）のあるbatchは`diverged`の状態にし、それ以上計画しない（決定46の9。最終の判定では「未同定」）。
  - 費用・日程では止めない（submitが止める）。締切までにはさめなかったbatchは、最終の判定で点が足りないので「未同定」になる（決定46の10）。
- 範囲の外の追加（決定43の15・45）：水準ごとに、1/4×〜2×の4組の判定（流れW 5.3の1）がすべて「超える」か「超えない」に決まった後、
  - どの組も「超えない」なら8×を足す（1本目K＝407）。8×を入れた組（4×→8×）も「超えない」なら16×を足す（K＝204）。上は最大2つ。
  - 最初の組（1/4×）が「超える」なら1/8×を足す（K＝26,000）。下はこれだけ。
  - 範囲の内側に「決まらない」組があれば足さない。
  - setting：その水準の選んだ倍率の行（基準の水準の×1は`s2_mu0950_x1000`）。
  - 組の判定（超える・超えない・決まらない、界の扱い）は流れW 5.3の1のとおり、点の値（K*とFiellerの区間）から決める。
- A7（決定40）：基準の水準で、流れW 5.3の2・3の折れ曲がりの組が決まった後、
  - 2つのbatch：前の組の座標b_k/2と折れ曲がりの組の座標b_k。b*が下に界なら1/4×と1/2×、上に界なら2×と4×。「決まらない」なら最初に「決まらない」になった組の2つ。
  - 各batchで、3.28より上と以下のrunのうち、それぞれ3.28に最も近い1本（|L−3.28|が最小、同じなら小さいjob id）。その2本を同じKとsettingで1回ずつ（`repro`、4本）。
  - 主の点の一覧に`repro`を入れない（出力で印を分ける）。
- bootstrapのrunの順（決定43の16）：出力の各水準の点の一覧は、ledgerのjob idの昇順。
- 出力（`--out`、JSON）：定数（β₁、K_max、閾値0.002、0.36）、`origin/main`のhashと印の状態、水準ごとのLRの状態、batchごとの状態・点（commit 3の前は読まない欄を書かない）・規則・β・K_ref・L_ref・L_aim・次のK・CAP_H、範囲の外とA7の状態、表示、`submit`の一覧（role・水準・倍率・batch・K・setting・CAP_H・`wandb_deferred`）。consoleにはbatchごとに1行（commit 3の前は1×以外とKの規則のrunのlossを出さない）。
- b*・区間・H1・H2は出さない（範囲の外）。

## 7. runの確かめ：`scripts/track3_muonh_s2_check.py <SWEEP_OUT> --ledger <ledger>`
- 11-2の`track3_muonh_check.py`と同じ確かめ（評価のstep、tokens＝step×B、val lossが有限、消費token＝K×B、lrの行が毎stepちょうど1行でgroupごとに`initial_lr`×#37の式の倍率、保存の行・ファイル・SHA-256、gradの行は数と欄の有無だけ）を、ledgerのsetting・B・K・保存のstepで行う。settingは`hparams()`が引けるものすべて（`STAGE2`を含む）。`hparams.json`のsettingと行が`hparams(setting, B)`と一致し、表とHooksのSHA-256がledgerと一致する。
- `track3_muonh_check.py`は変えない。共通の関数はimportして使ってよい。
- exit：0（合格）か1（不合格）。出力はjson。値（val loss、推定値、gradの2乗和）を出さない（合否と理由の種類だけ）。

## 8. sbatchとsubmit【決定34・35・43・44・46】
- `todo9_s2_run.sbatch`：`todo9_s0_train.sbatch`（11-2）の形。環境変数`TODO9_S2_ROLE`・`TODO9_S2_LEVEL`・`TODO9_S2_MULT`（`lr`だけ）・`TODO9_S2_BATCH`・`TODO9_S2_K`・`TODO9_S2_PLAN`（`sweep`・`repro`は必須）・`TODO9_S2_DEFER_WANDB`（`1`か空）・`CAP_H`・`RETRY_OF`・`TODO9_S2_RERUN_OF`。
  - 作業ツリーのパス（`$HOME/soap-cbs-muonh`）、clean、`sha256sum -c third_party/modded_nanogpt/SHA256SUMS`、squeueの時間の上限が`cap-h`と同じか、ledgerと作業ディレクトリと保存先がまだないか、ledgerの`precheck`。`SWEEP_*`・`PROBE_*`・`MUONH_*`をunset。
  - `SLURM_JOB_NAME`が5節のjob名と同じこと（DRY_RUNでは確かめない）。`command -v pkill`がなければ止める（11-3aの改定1の7）。
  - 保存のあるrunは、走る前にdfの空きが8×1.5 GBより多いこと（決定16の6）。
  - 写しの起こし方：11-3aの改定1と同じ（`> console.txt 2> stderr.txt &`、USR1でworkerへ、いなければtorchrunへSIGTERM、runの前とPIDの直後に止める印を確かめる）。torchrunの後に両方をSlurmのlogへ写すのは、`TODO9_S2_DEFER_WANDB`が空のときだけ。`1`のときは写さず、「consoleはrun dirにある（commit 3まで開かない）」の1行だけを書く（決定46の6）。
  - GPUの記録【決定43の12・46の7】：`gpu_memory.csv`は11-2と同じ4欄（30秒ごと）。`gpu_clock.csv`は1秒ごと。jobの初めに、11-3aと同じ2つの問い合わせ（`MEM_QUERY`の4欄、`CLOCK_QUERY`の4欄）を`smi_check`の形で確かめ、読めなければ何も作らずにexit 1。次に、`CLOCK_QUERY`に`power.limit`と理由の欄（`clocks_event_reasons.active`、受け付けられなければ`clocks_throttle_reasons.active`）を足した問い合わせを1回試し、欄の数が合い、`power.limit`が数、理由の欄が`0x`で始まる16進なら、その問い合わせで記録する。だめなら`CLOCK_QUERY`の4欄だけで記録し、jobは止めない。どちらだったかと使った欄の名前をledgerの`gpu_extra_fields`に書く。
  - 順：ledgerのstart→写し→finish→7節（`s2_check.json`）→blind_check（`--todo7`は既定、`--expect-steps`なし）→`close`→W&B（`TODO9_S2_DEFER_WANDB`が空なら11-2のuploaderで`--attach`に7節の出力。`1`なら送らず、ledgerの`wandb_deferred`を真に）→作業ツリーがcleanかをledgerに。exitは、complete・torchrunの0・7節の0がそろったときだけ0。
- `todo9_s2_submit.sh`（`[DRY_RUN=1] bash experiments/exp03_track3_baseline/todo9_s2_submit.sh <sub>`）：
  - 共通：作業ツリーのパスの強制、clean、`SHA256SUMS`、HEADのtodo9.mdに段階2の節（`## 段階2：推定量の検証`で始まる行）があること（commit 1）、queueに同じjob名がないこと、ledgerの`precheck`、`git fetch origin`（失敗したら何も投入しない）。
  - `lr <水準> <倍率>`：1×のLRのrunを1本投入する（8本はこのサブコマンドを8回）。断るもの（決定46の8）：`lr 0950 1000`（run 1と重なる）、`0500`・`2000`で、計画の道具の最新の出力がその水準に`expand`とその倍率を出していないとき。
  - `plan <計画の道具の出力>`：出力の`submit`の一覧を投入する。出力のSHA-256をledgerに渡す。断るもの：一覧に`sweep`か1×以外のrunがあるのに、`origin/main`のtodo9.mdにcommit 2の見出しの行（`### 段階2 commit 2：`）がないとき（決定28・42の5・44）。出力を作った後に段階2のledgerが増えた・変わったとき（作り直しを案内する）。出力の`origin/main`のhashが今の`origin/main`と違うとき。
    - W&Bの後回し（決定46の6）：`origin/main`にcommit 3の見出しの行（`### 段階2 commit 3：`）がなければ、`sweep`と`repro`と1×以外のjobに`TODO9_S2_DEFER_WANDB=1`をつける。
  - `rerun <元のrun_id>`：決定14の4・43の9の走らせ直し。元が基準の水準の選ばれたLRのrun（計画の道具の最新の出力で`selected`）で、元のledgerのblind_checkの出力（statusの数）で、LRの倍率0.1以上の23点のうちinvalidが2点を超えるときだけ。run 1なら、費用を段階0の使用量（sacctのJobName `^exp03-todo9-s0-`と`^exp03-todo9-s2-rerun1$`）と合わせて20 SUで止める（決定17の3）。
  - `retry <jobid>`：nodeの故障などで失敗・止まったrunを同じ設定でもう1回（precheckの`--retry-of`）。発散したrunは断る。
  - `upload-deferred`：ledgerの道の`upload-deferred`を呼ぶ（commit 3の後だけ送る）。
  - 費用【決定34・46の5】：jobごとの`--time`は`cap-h`（ceil((1.3T＋900)/3,600)時間）、SUの上限はその2倍。段階2全体：sacctで使ったSU（JobName `^exp03-todo9-s2-`、`rerun1`を除く）＋queueにある段階2のjobの上限＋今回のjobの上限が300 SUを超えるなら投入しない。表示にCLAUDE.md 4.4の3の文（残りのSUと比べるのはユーザー）を出す。
    - T（秒）＝K×t(B)＋410×(K×B／1,703,936,000)＋（基準の水準の`lr`なら25×(57.5＋20.4)、他の水準の`lr`なら25×10）＋（保存があれば8×4）。t(B)は時間の表の値（0.297／0.561／1.096／2.159／4.274）と、範囲の外は両対数の外挿（1/8×：0.297²/0.561、8×：4.274²/2.159、16×：t(8×)²/4.274）。値と出所はledgerのmoduleの定数に書く。
  - 日程【決定35】：`TZ=America/New_York`で2026-11-07 23:59を過ぎたら、何も投入しない（表示に理由）。
  - Ocean【決定43の13】：保存のあるjobを投入するとき、dfの空き（`$PROJECT`）が「今回のjobとqueueにある保存つきの段階2のjobの数×12 GB」より多くなければ、投入しない。
  - 投入は「yes」の入力で決まる。DRY_RUNはsbatchのコマンド、cap、費用、日程、df、commitの印の状態を表示するだけ。

## 9. テスト：`tests/test_todo9_s2.py`（CPU、GPUなし、ネットワークなし、W&Bなし。gitは一時のrepoで作る）
1. 表：`TABLE`・`INTERP`の行が11-1・11-3aの値のまま。`STAGE2`の全行が3節の式と`==`で一致（muon_lr、muon_mu、ほかの欄は元の行と同じ、ref_val_lossとaltはNone、範囲の外のref_steps）。`s2_mu0950_x1000`は65536・4194304・8388608だけ。settingの名前が`TABLE`・`INTERP`と重ならない。`hparams()`が3つの辞書を順に引き、ないものはSystemExitで、文に`(dang, rec37, dang_interp)`が残る。
2. 写しが`STAGE2`の行（3水準、範囲の外の3つを含む）で組み立てられる（`tests/test_sweep37.py`の作り物のmodelで、groupのlr・mu・β・cooldown）。
3. ledger：run_idとjob名の形と64文字以内、段階0・時間のledgerのglobと正規表現に合わないこと、同じ水準のLR 3本とA7の同じbatchの2つのKのjob名が重ならないこと。4節の表と違う設定のstartを断ること。`sweep`・`repro`のstartが計画の出力の一覧にないrunを断ること。閉じた欄を断ること。`precheck`（SHA-256の不一致、complete、running、retry、発散のretryを断る）。`cap-h`が8節の式と一致すること（目安の数ではなく式と照合。参考：基準の`lr` 3時間、他の`lr` 2時間、1本目2時間、K_maxで1/4×〜2× 9時間・4× 8時間）。run 1を含める条件（行が等しいと通る、1欄でも違うと止まる、表のSHA-256だけが違うのは通る）。`status`がval lossを出さないこと（目印の数値で）。`upload-deferred`がcommit 3の印のない間は送らないこと。
4. 計画の道具：
   - LRの選択：最小の倍率、発散した候補を選ばない、3本とも発散で`all_diverged`、決定31（端で差0.002超→外側、0.002以下→印、外側は一度だけ）、ΔL_LR。
   - commitの印：`origin/main`だけを見ること（作業ツリーだけに印があっても効かない）。印のない間は、`sweep`・`repro`と1×以外のrunの最終lossを読まない（読むと失敗する作り物のledgerで）。commit 2の後に1×の2本目のKが1点とβ₁から出ること。
   - Kの規則：点がないbatchで`decide()`を呼ばないこと、1本目が`ref_steps`、選んだLRのrunが`new`として数えられること、K_maxが最初の95 shardから計算されること（作り物のshardのヘッダで）。そのほかはTODO8の計画の道具と同じ次のKになること（作り物の点で）。
   - 範囲の外の追加（どの組も超えない→8×、さらに超えない→16×、最初の組が超える→1/8×だけ、決まらない組→足さない）。
   - A7の選び方（はさむ2つのbatch、界、決まらない、3.28に最も近い上下の1本、同じなら小さいjob id）。`repro`が主の点に入らないこと。
   - 表示がcommit 3の後だけ出ること。点の順がjob idの昇順。発散のbatchが`diverged`。
5. 確かめ（7節）：作り物の写しの出力で、`STAGE2`の行、保存の行、groupのcooldown。出力にval lossが出ないこと。
6. sbatchとsubmit：`bash -n`、パスの強制、DRY_RUNの表示、5節のjob名、`lr 0950 1000`と条件の前の外側を断ること、HEADに段階2の節がないと断ること、`plan`がcommit 2の印のない間は1×以外と`sweep`を断ること、出力が古い・hashが違うと断ること、commit 3の前のjobに`TODO9_S2_DEFER_WANDB=1`がつくこと、300 SU・20 SU・日程・dfで止まること、GPUの問い合わせ（4欄が読めないと止まる、足した欄が読めなくても止まらず`gpu_extra_fields`に書く、理由の欄の16進、名前の切り替え）、`TODO9_S2_DEFER_WANDB=1`でconsoleをSlurmのlogに写さないこと。
7. 事前登録の写し：`experiments/exp03_track3_baseline/todo/todo9_s2_streamW_sec5.md`のbytesが、`git show 150ece2:paper/paper_parts/v3/README_JA.md`の「## 5.」で始まる行から「## 6.」で始まる行の前までと同じ。todo9.mdの段階2の節（commit 1）に、行頭が`### 段階2 commit 2：`・`### 段階2 commit 3：`の行がないこと。
8. 変わるファイルの範囲（基準はmain `150ece2`）：CLAUDE.mdの差が5節の1行の追加だけ。todo9.mdとnotebookの差が末尾への追加だけ。2節のファイルのSHA-256が変わらない。既存のテストが全部通る（0節の2か所の直しの後）。

## 10. 報告（チャットに出す）
1. 変えたファイルの一覧（パスと行数の増減）。
2. pytestの全文。
3. 表、CLAUDE.md、`tests/test_todo9_s0.py`、`tests/test_todo9_time.py`の`git diff`の全文。2節のファイルのSHA-256。
4. 新しいファイルの全文。
5. DRY_RUNの表示（`lr 0950 0707`、`plan <作り物の出力>`）。計画の道具を作り物のledgerで走らせた出力（commit 2・3の前と後）。
6. specと違う実装、spec外の判断。
7. CPUのテストで確かめられないこと（nvidia-smiの欄の名前、実物のledger・shardのヘッダ、sacct、`git fetch`のネットワーク）。
8. `git status`と`git diff --stat main`。
9. 質問。

## 11. 作業の順序と受け入れ条件
1. ブランチ`feat/11-3b-muonh-stage2`を、main `150ece2`から作る。spec 11-3b、todo9.mdの追加の2節、`experiments/exp03_track3_baseline/todo/todo9_s2_streamW_sec5.md`、notebookの追加は作業ツリーに置いてある（未commit）。中身を変えない。
2. 3→5→7→6→8の順に実装し、9節のテストを書く。
3. 受け入れ条件：テストがすべて通る。0節の6つのほか、11-1・11-2・11-3aのファイルが変わらない。10節の報告がある。
4. commit・merge・pushはしない。

## 12. 改定1（2026-10-29 17:0x EDT。実装のレビューの後、commitの前、投入の前、結果を見る前）
- 出所：独立レビュー（agentId ad733947150989cea）と、ユーザーの決定47〜50（`claude/streamM_11-3b_decisions3_2026-10-29.md`）。todo9.mdの段階2の節も同じ時に直した（決定47〜50の文。チャットのClaudeが書いた。Claude Codeは中身を変えない）。
1. retryのW&Bの後回し（must）：`todo9_s2_submit.sh retry`は、W&Bの後回しを今の`origin/main`で決め直さず、元のjobの値（元のledgerの`wandb_deferred`と、元のjobが使った計画の出力の項目）をそのまま使う。retryは元のjobと同じ計画の出力を使い、計画の古さの確かめ（出力の後にledgerが増えた・変わった、出力の`origin/main`のhashが今と違う）の対象にしない。`plan`のサブコマンドは今のまま。テスト：commit 3の前に投入した`sweep`のrunを、commit 3の後に`retry`すると、submitが通り、jobに`TODO9_S2_DEFER_WANDB=1`がつき、ledgerの`start`が通る。
2. 決定47（中央の×1が発散したとき）：LRの選択で、×1/√2が最小で×1が発散なら、×1のlossを＋∞として決定31を当てる（状態は`expand`、外側は×1/2。外側を足すのは一度だけ）。×√2が最小で×1が発散なら、今のとおり`ask`で止まる。`submit lr <水準> 0500`は、計画の道具の最新の出力がその水準に`expand`と`0500`を出しているときだけ通る（今の守りのまま）。テストで両方の場面を確かめる。
3. 決定48（`edge_flag`）：`edge_flag`の倍率を「選んだLR」として扱う今の実装のままにする（1×以外の1本目の計画、`rerun`の元のrun）。8節の`rerun`の「`selected`」は`edge_flag`を含む。テストで`edge_flag`の水準から1本目が計画され、`rerun`の元になれることを確かめる。
4. 決定50の2（組の判定）：片方のbatchが`unfittable`・`censored_below`・`diverged`なら、その組は「決まらない」（今の実装のまま）。3つそれぞれのテストがなければ足す。
5. `CODE_FILES_S2`に`scripts/track3_muonh_check.py`を足す（s2_checkがimportするため）。
6. 計画の出力の場所：`submit plan`は、計画の出力のファイルが`$PROJECT`の下（`pwd -P`で解いたパス）にないとき断る（計算nodeから読めないため）。
7. Kの規則の点：各水準の`sweep`のrunは、settingがその水準の今の選んだLRの行（基準の水準の×1は`dang`・`dang_interp`、範囲の外は`s2_mu0950_x1000`）であるものだけを点に入れる。ほかのsettingのrunは点に入れず、出力に数だけを書く（lossは書かない）。
8. テストの守り：commit 3の前にlossを読まないことを確かめる作り物のledgerを、`get`・`[]`のほか、`items()`・`values()`・`dict()`・`json.dumps`・`copy`でも、閉じた欄に触れたら落ちる形に強める。できない形があれば報告に書く。
- 報告：10節の1〜9の形で、改定1の差（`git diff`の全文）、pytestの全文、8つそれぞれをどのテストで確かめたか、テストを一時的に壊して落ちることを確かめたもの（少なくとも1・2・6）。
- 受け入れ条件：テストがすべて通る。0節の6つと、改定1で変えるファイル（ledger、計画の道具、submit、テスト）のほかは変えない。commit・merge・pushはしない。本物のrepoでネットワークにつながるgitの命令を走らせない。

## 13. 改定2（2026-10-29 20:3x EDT。commit 2をtodo9.mdに足した後、commitの前。テストだけの直し）
- 事実：`tests/test_todo9_s2.py`は、作業ツリーの`todo9.md`をそのまま「commit 1のtodo9.md」として読む（624行の`TODO9_TEXT`、`test_7_commit_1_has_no_heading_of_commit_2_or_3`）。todo9.mdの末尾に、行頭が`### 段階2 commit 2：`の節（commit 2、決定51〜67）を足したので、これらのテストは前提が崩れる。
- 直し：
  1. `TODO9_TEXT`を、作業ツリーのtodo9.mdのうち、行頭が`S2.COMMIT2`の最初の行より前の部分（その行がなければ全体）にする。改行の扱いは元と同じにする。
  2. `test_7`を、(i) `## 段階2：推定量の検証`で始まる行が1つ、(ii) commit 1の部分（1と同じ切り方）に`S2.COMMIT2`・`S2.COMMIT3`で始まる行がない、(iii) ファイル全体に`S2.COMMIT2`で始まる行は0か1、(iv) 行頭が`S2.COMMIT2`の行があれば、それより後に`S2.COMMIT3`で始まる行がない（決定49。commit 3の前の今）、を確かめる形にする。
  3. ほかのテストで、作業ツリーのtodo9.mdをcommit 1として使うものがあれば、同じく1の部分を使う。
- 変えないもの：テスト以外のすべてのファイル（scripts、sbatch、submit、todo9.md、notebook、README、spec）。
- 受け入れ条件：全体のpytestが通る。変えたのは`tests/test_todo9_s2.py`だけ。

## 14. 改定3（2026-10-29 21:0x EDT。commit 2の後、1×以外の1本目の投入の前。submitの1行の直し）
- 事実【照合済：Bridges-2の出力とMacでの再現】：`todo9_s2_submit.sh` 96行の`git show "HEAD:$DIR/todo/todo9.md" | grep -q '^## 段階2：推定量の検証'`は、`set -euo pipefail`（40行）の下で、todo9.mdがcommit 2で106,171 bytesになった後、`grep -q`が最初の一致（48,432 byte目）で読むのをやめ、`git show`がSIGPIPEで141を返し、pipelineが失敗する。その結果、HEADのtodo9.mdに段階2の節があるのに「HEAD's todo9.md has no stage-2 section (commit 1)」で止まる（2026-10-29 21:00 EDT、`DRY_RUN=1 … plan`）。Macで`set -o pipefail`のもとで同じpipelineを走らせると、status 141（PIPESTATUS 141 0）。
- 直し：
  1. 96行の確かめを、pipeの途中で読むのをやめない形にする（例：`git show … > 一時ファイル`か変数に入れてから`grep -q`、または`grep -c`で数えて1以上か）。確かめる中身（HEADのtodo9.mdに、行頭が`## 段階2：推定量の検証`の行がある）は変えない。`git show`自体の失敗（HEADにファイルがない）は、今と同じく止める。
  2. `todo9_s2_submit.sh`・`todo9_s2_run.sbatch`のほかの所に、`set -o pipefail`のもとで、読む側が途中でやめうるpipeline（`| grep -q`、`| head`、`| grep -m`など）があれば挙げ、同じ問題が起きうるか（書く側の出力が64 KBを超えうるか）を報告する。直すのは問題が起きうるものだけ。
  3. テスト：64 KBより大きく、一致の行が前の方にあるtodo9.md（今の`origin/main`の形）を一時のrepoに置いて、submitの`DRY_RUN`がこの確かめを通ることを確かめるテストを足す（今のコードで落ち、直すと通ること）。段階2の節がないtodo9.mdで止まるテスト（`test_6_submit_refuses_without_commit_1_or_origin`）は変えずに通ること。
- 変えないもの：ほかのscripts、ledger、計画の道具、sbatchの中身（2で直すと決めたものを除く）、todo9.md、notebook、README、このspecの0〜13節。
- 受け入れ条件：全体のpytestが通る。変えたのは`todo9_s2_submit.sh`（と2で直したもの）と`tests/test_todo9_s2.py`だけ。
