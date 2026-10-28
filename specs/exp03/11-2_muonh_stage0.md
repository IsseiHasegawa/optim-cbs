# spec 11-2：流れM（MuonH）の段階0のjob一式（run 1・2・3、つながり3、推定値を開かない確かめ、判定、ledger・W&B）

- 作成：2026-10-28（流れMのチャットのClaude）。下書き1（13:3x EDT）→下書き2（13:5x EDT）：独立レビュー（agentId aa4a090ed2dd0f179）のmust 3・should 13・minor 12を入れた。→下書き3（14:2x EDT）：ユーザーの決定（14:13 EDT：投入は同時、LRの選び方、11-3aに分ける、probeの失敗の規則、`MUONH_CBS_DETERMINISM=keep`）を入れた。→確定（14:4x EDT）：ユーザーの決定16（14:35 EDT）で【提案】6つを【決定】にし、11-1のmergeとSHA-256を書き足した。
- 決めたことの記録（claude.aiのプロジェクトの資料）：`claude/streamM_decisions_2026-10-28.md`（決定2〜7・11〜14・16）、`claude/streamM_blind_walltime_2026-10-28.md`（決定12・13の中身）。
- 事前登録：`experiments/exp03_track3_baseline/todo/todo9.md`の「段階0」の節（このspecと同じcommitに入る）。specと食い違ったら事前登録が正。食い違いに気づいたら止めて報告する。つながり3の比べ方の全fieldの表は事前登録にあり、このspecの8節はそれを写したもの。
- ブランチ：`feat/11-2-muonh-stage0`（spec 11-1のmergeの後のmainから。mergeのcommitは`57fcffd`（`57fcffdebe9f47be32e23d95aecff2ad8906aba8`、2026-10-28 14:20 EDT、origin/mainにpush済み））。
- このspecと決定の記録・事前登録・CLAUDE.mdが食い違ったら、実装を止めてチャットで聞く（CLAUDE.md 1節）。
- ラベル：CLAUDE.md 4.3。【提案】は残っていない（6つは決定16で【決定】にした）。

## 0. 目的と範囲
- 目的：段階0の3本のrun（決定2）とつながり3（決定4）を、事前登録・ledger・W&B・判定つきで走らせる仕組みを作る。推定値を開かない決まり（決定12）を道具と手順で支える。
- 作るもの（どれも新しいファイル。既存のファイルは変えない。例外は12節のREADMEの2行とnotebook）：
  1. `scripts/track3_muonh_ledger.py`（6節）
  2. `scripts/track3_muonh_check.py`（7.1）
  3. `scripts/track3_muonh_blind_check.py`（5.1）
  4. `scripts/track3_muonh_recheck.py`（8節）
  5. `scripts/track3_muonh_s0_verdict.py`（9節）
  6. `scripts/upload_track3_muonh_wandb.py`（5.3）
  7. `experiments/exp03_track3_baseline/todo9_s0_train.sbatch`・`todo9_s0_det.sbatch`・`todo9_s0_recheck.sbatch`・`todo9_submit.sh`（10節）
  8. `tests/test_todo9_s0.py`（11節）
- 範囲に入らないもの：時間の専用job（spec 11-3aに移す【決定 2026-10-28 14:13 EDT、ユーザー】。1/2×はDangらの表にMuonHの行がなく、写しが`hparams()`で止まる。1/2×の行と時間のjobだけの小さいspec 11-3aを先に作り、段階2のspec 11-3bと分ける。投入は決定13のとおり段階0のrunの後、段階2の投入の前。1/2×の値は決定15（setting `dang_interp`）。11-3aが段階2の準備より遅れると、段階2の投入が約1〜1.5時間遅れる）。開いた後にW&Bへ推定値を送るrunの実装（11-3。名前は5.3で決める）。段階2のrun。共有のコード・11-1で作ったファイルの変更。ジョブの投入。

## 1. 前提とする事実
### 1.1 写しと部品（spec 11-1、`57fcffd`）
- `scripts/track3_sweep37_tuned.py`（写し）、`scripts/track3_sweep37_cbs.py`（Hooks）、`scripts/track3_muonh_hparams.py`（表）、`third_party/modded_nanogpt/track3_37_muonh.py`（#37）。SHA-256【照合済：mainの`57fcffd`、14:4x EDT】：写し`82e25267bf0fc4a1d329c8a9a28bd7eeb9d28a30be5065c1204fd099b964acc2`、Hooks`0eb59aa2ade88ad720efbfd07b7548fde7fea85fe5dd16a4e50de212a9136003`、表`b050e4a8ee68ce02cbcbc5cc7717b440eb2687dd81cbb3e727497e2d3bf3681d`、#37`0e6bec478444692ce83f3c94f98f3ea1b09a899310bd38360f0637d0f7958403`。
- 設定は`SWEEP_*`と`MUONH_*`。未知の変数はSystemExit。出力（`SWEEP_OUT`の下）：`metrics.jsonl`（eval・lr・grad・save）、`summary.json`、`hparams.json`、`cbs_events.jsonl`、`cbs_probe.jsonl`・`cbs_train.jsonl`・`cbs_ns.jsonl`（使うときだけ）、`cbs_summary.json`。保存は`SWEEP_SAVE_DIR/step%06d.pt`（model・optimizersのstate_dict・data_position・SHA-256）。
- 写しは`MuonH([p for p in model.blocks.parameters() if p.ndim == 2], …)`（写し342行）で作り、MuonHは`sorted(params, key=lambda x: x.size(), reverse=True)`（#37 214行。`torch.Size`の辞書順の降順、同じ形はmodelの順）で並べ替える。stateの番号はこの順。
- 写しはconsoleにstepごとの`train_time`を出す（logには書かない）。logとconsoleに推定値は出ない（spec 11-1 6.4）。
- 記録のstep（`record_steps`）は1×で0と25の倍数（`track3_sweep_common.py` 189〜191行）。s＝125は記録のstep、s＝1は違う。
### 1.2 既存の仕組み（main `57fcffd`。この節のファイルは11-1で変わっておらず、行番号は`5966575`のときと同じ。変えずにimportするか、形を写す）
- `scripts/track3_ledger.py`：`REQUIRED_AT_START`（35〜39行）、`check_required`、`write_ledger`、`read_ledger`、`sha256_file`、`trial_status`、`gpu_memory`、`parse_versions`。
- `scripts/track3_sweep_ledger.py`：`finish_path`（311〜346行。Track 3のlogを1つ要るので、学習のrunだけに使う）、`probe_status`、`save_lines`、`read_log`、`is_invalid`、`add_wandb_tag`（384〜414行）、`batch_multiple`、`repo_head`。TODO2・3・8の定数は流れMの値を通さないので、流れMのledgerは別のmodule。
- `scripts/track3_probe.py`と`scripts/track3_probe_compare.py`（`--check-records`つき）：TODO2のビット照合。`PROBE_STEPS`の既定は0,1,2,3,10,50,125,250（39〜40行）。決定論のときは`PROBE_SEED`と`CUBLAS_WORKSPACE_CONFIG=:4096:8`が必須。exitは合格0・不合格1・出力が既にある2。
- `scripts/track3_cbs_probe.py`：`ProbeRecorder.record_probe`（614〜670行）・`record_train`（672〜712行）が書く行、`composite2`（228〜272行）、`matrix_values2`、`alg1_terms2`、`probe_grads`（302〜340行。p.gradが1つでも残っているとProbeError）、`read_block`（456〜474行）、`probe_data`。`scripts/track3_cbs_estimators.py`：`Alg1Tracker`（554〜597行。LRの倍率が0.1未満の点は全keyがno_estimate）、`ns_input_stats`（452〜470行）、`seq_tok`（70〜71行）。
- 使わないもの：`scripts/upload_track3_sweep_wandb.py`（gradの2乗和と`metrics.jsonl`を送る、configにledgerの全欄を送る：58〜61・99・107行）、`scripts/track3_sweep_check.py`（cooldownがgroupで共通の前提）。
- 形を写す部品：`todo8_run.sbatch`（版125〜142行、GPU 147〜152・177行、時間の上限81〜99行、USR1とSIGTERM 192〜217行、dfの空き113〜121行、確かめの結果とexit 219〜245行）、`todo2_det.sbatch`（観測のrunを順に走らせて比べる）、`check42.sbatch`（保存点を読むjob、終わりの作業ツリーの確かめ200〜207行）、`check42_submit.sh`（作業ツリーのパスの強制20〜25行、SUの上限82〜110行）、`todo8_submit.sh`（sacctの使ったSU 141〜160行）、`scripts/track3_check42_ledger.py`（保存点を読むjobのledger）。
### 1.3 データ
- trainのshardは103個。予約は名前の順で95〜102番（83区画）。作業ディレクトリに`data/fineweb10B`のlinkを置く（check42と同じ）。

## 2. 変えてはいけないもの【決定】
- spec 11-1 2節のファイルと、11-1で作ったファイル。既存のscripts・sbatch・submit・tests（TODO1〜11）、既存のledger・保存ファイル・W&Bのrun・結果のファイル。既存のテストは変えずに全部通る。

## 3. runの表（段階0）【決定2・3・6・12・14・16】
| role | 何か | コード | 設定 | job | 保存 |
|---|---|---|---|---|---|
| `dang` | run 1 | 写し | `MUONH_SETTING=dang`、`SWEEP_BATCH_TOKENS=524288`、`SWEEP_TRAIN_STEPS=3250`、`SWEEP_RECORD=1`、`MUONH_PROBE=grid`、`MUONH_TRAIN_CBS=grid`、`MUONH_NS=off`（NSの記録は`MUONH_TRAIN_CBS`の行に入る。`MUONH_NS`を`off`以外にすると写しが止まる）、`MUONH_CBS_DETERMINISM=keep`、通常のモード | train | 8点（`track3_muonh_hparams.save_steps(3250)`＝407、813、1,219、1,625、2,032、2,438、2,844、3,250）を`$PROJECT/checkpoints/<run_id>/`へ |
| `rec37` | run 2 | 写し | `MUONH_SETTING=rec37`、同じB・K、`SWEEP_RECORD=1`【決定16の1：決定2の「記録なし」は流れMの推定を指し、`Recorder`の勾配の記録は全runで続ける】、`MUONH_*`の推定はすべて`off`、通常のモード | train | なし |
| `det-orig` | run 3 | #37を`track3_probe.py`の下で | `PROBE_DETERMINISTIC=1`、`PROBE_SEED=1`、`PROBE_STEPS`・`PROBE_STOP`は既定、`CUBLAS_WORKSPACE_CONFIG=:4096:8` | det | 観測の保存（s＝0,1,2,3,10,50,125,250） |
| `det-copy` | run 3 | 写しを`track3_probe.py`の下で | det-origと同じ観測の設定に加え、`MUONH_SETTING=rec37`（s＝0のgroupの設定を#37と比べるため）、`SWEEP_BATCH_TOKENS=524288`、`SWEEP_TRAIN_STEPS=3250`、`SWEEP_RECORD=1`、`MUONH_PROBE=steps`、`MUONH_TRAIN_CBS=steps`、`MUONH_CBS_STEPS=1,125`、`MUONH_CBS_DETERMINISM=keep`【決定 2026-10-28 14:13 EDT、ユーザー】、`SWEEP_SAVE_STEPS=1,125` | det | 観測の保存と写しの保存（s＝1、125） |
| `recheck` | つながり3 | `track3_muonh_recheck.py` | det-copyの保存と記録を読む。det-copyと同じ決定論の設定 | recheck | なし |
- 1つのjobに1つのrole（det-origとdet-copyは同じjob）。dang・rec37・detは同時に投入し、recheckはdetの終わりを待つ（10節）。

## 4. 名前と場所【決定：CLAUDE.md 5節・10節（spec 11-1 8節で足した例外）】
- W&Bのgroup `exp03-step5-muonh-s0`。run_id＝`exp03-step5-muonh-s0_<role>_B<batch tokens>_K<steps>_j<jobid>`（recheckのB・Kは親の値）。`job_type`とledgerのroleは`dang`・`rec37`が`step5_muonh_s0`、ほかは`step5_muonh_s0_<role>`（`-`は`_`）。ledgerのmethodは`dang`が`muonh_dang_tuned`、ほかは`muonh37`。
- job名は`exp03-todo9-s0-<role>`（det-origとdet-copyのjobは`exp03-todo9-s0-det`）【決定16の2】。作業ディレクトリは`$PROJECT/runs/exp03/<job名>_j<jobid>/`、ledgerは`$PROJECT/ledger/runs/<run_id>.json`。
- Bridges-2の作業ツリーは`~/soap-cbs-muonh`だけ。`todo9_submit.sh`とsbatchの両方が、`git rev-parse --show-toplevel`と`$HOME/soap-cbs-muonh`の`pwd -P`を比べ、違えば止まる。
- 切り分けのために同じ設定をもう1回走らせるときは、新しいjobidで同じroleのrun_idになる（`--retry-of <jobid>`、6節）。

## 5. 推定値を開かない決まりの道具（決定12）
### 5.1 `scripts/track3_muonh_blind_check.py <SWEEP_OUT> --out <json> [--expect-steps <s,...>] [--todo7 <todo7_points.csv>]`
- 読むもの：`cbs_events.jsonl`、`cbs_probe.jsonl`・`cbs_train.jsonl`・`cbs_ns.jsonl`（あれば）、`cbs_summary.json`、`metrics.jsonl`。
- 書くもの：`--out`のjson、`<SWEEP_OUT>/metrics_open.jsonl`（`metrics.jsonl`からgradの行の`first_mb_sqsum`・`batch_sqsum`を除いた写し。ほかの行と欄はそのまま）。
- 出してよいもの（consoleとjsonに、これだけ）：
  - 点ごと：kind、step、tokens、m、区画の番号、`status`、`reason`がnullかと、その種類（最初の`:`より前の文字列）、`alg1`の各keyの`status`と`reasons`の種類（各reasonの最初の`:`より前）、推定値の欄がすべて有限か（はい／いいえと、有限でない欄の数）、分母（muonhの`up`・`lo`・`d0t0`の`D`、s1の`d0`の`D`）が正か（はい／いいえ）、NSの欄が72行列すべて有限か（はい／いいえ）、秒（probeの内訳、学習の小分けのcollect・estimate・decomposition・ns・total、同期）、`first_call`の印、72行列の‖W_l‖_Fの最初からの相対差の最大、LRの倍率（≥0.1か）。
  - 粗い範囲（単位の取り違えを捕まえる）：probeと学習の小分けの各点で、s1の`d0`の𝔅（tokens）が、`todo7_points.csv`の1×の行（`batch_tokens`＝524288、j＝1〜7。j＝8はLR 0の点なので使わない）の`b_s1_tokens`を、消費tokenについてlog-線形に内挿した値（ln `b_s1_tokens`を消費tokenについて線形に内挿。csvに消費tokenの列はないので`step`×`batch_tokens`で作る。両端の外は端の値）の1/100〜100倍に入るか（はい／いいえ）。値そのものは出さない。`--todo7`の既定は`experiments/exp03_track3_baseline/results/todo7_points.csv`で、jobはこの既定で走らせる（14:4x EDTの補足）。
  - run全体：kindごと・statusごと・`alg1`のreasonの種類ごとの点の数、計画した点の一覧（`cbs_summary.json`）、`--expect-steps`の各sに、probeと学習の小分けの行がstatus okであるか。`metrics.jsonl`の行の種類ごとの数。
- 判定（exit）：0＝statusがinvalidの点がない（LRの倍率が0.1未満の点の`no_estimate`と、分母が0以下の`no_estimate`は数を出すだけで、exitに入れない）、かつ`--expect-steps`がすべてok、かつ粗い範囲がすべてはい。1＝そうでない（理由の種類を出す）。2＝読めない・形が違う。
- 出してはいけないもの：上以外の値。`reason`・`note`・`reasons`・`corr_note`の本文、推定値、NSの値、gradの2乗和。テストで、作り物の記録に置いた目印の数値が出力（console・json・`metrics_open.jsonl`）に現れないことを確かめる。
### 5.2 閉じたファイル
- jobの終わりに、`cbs_probe.jsonl`・`cbs_train.jsonl`・`cbs_ns.jsonl`・`metrics.jsonl`（とrecheckの計算し直しの行）を`<run dir>/closed.tgz`にまとめ（元のファイルも残す）、SHA-256をledgerの`closed_sha256`に書く。
- ledgerには推定値・NSの値・gradの2乗和・`reason`の本文を写さない（W&Bのconfigに送られるため）。`reason`は種類だけを写す。
- Macへの写しは、`closed.tgz`（展開しない）、5.1の出力、`metrics_open.jsonl`、`summary.json`、`hparams.json`、`cbs_summary.json`、`cbs_events.jsonl`。
- 開く手順（開く条件のcommitの後）と、開いたことの記録（時刻、開いた人、選択のcommitのhash、tgzのSHA-256をnotebookへ）はtodo9に書いてある。開いた後にW&Bへ推定値を送るrunの名前は`<run_id>-cbs`（`job_type`は`<role>_cbs`）【決定16の3】。実装は11-3。
### 5.3 `scripts/upload_track3_muonh_wandb.py <ledger> [--attach f]`
- `upload_track3_sweep_wandb.py`と同じ決まり（1 run＝1 W&Bのrun、id・name＝run_id、group・job_typeはledgerから、`wandb_status=ok`なら送り直さない、失敗はledgerに書きjobを失敗させない）。
- config：ledgerの欄のうち、5.2で写さないと決めた欄がないことを確かめてから送る（あれば送らずにfailed）。
- history：`metrics_open.jsonl`のevalの行（val_loss、tokens、train_time）、lrの行（`lr/<group>`）、gradの行の`update_norm`・`train_loss_first_mb`・`train_loss_batch`・`tokens`。
- Artifact：Track 3のlog、`metrics_open.jsonl`、`summary.json`、`hparams.json`、`cbs_summary.json`、`pip_freeze.txt`、5.1の出力、`--attach`のファイル（比べた結果、recheckの出力。推定値を含まないものだけ）。`metrics.jsonl`・`cbs_*.jsonl`・`closed.tgz`は送らない。
- summary：最終val loss、消費token、捨てたtoken、status、`closed_sha256`。

## 6. ledger：`scripts/track3_muonh_ledger.py`
- `track3_ledger.py`と`track3_sweep_ledger.py`の部品をimportして使う（どちらも変えない）。recheckのledgerは`track3_check42_ledger.py`の形を写す（Track 3のlogがないので`finish_path`を使わない）。
- 定数：`GROUP_S0`、roleとmethodの表（4節）、run_idの正規表現（roleは`dang|rec37|det-orig|det-copy|recheck`）。
- コマンド：`run-id`、`cap-h`、`precheck`、`start`、`finish`、`latest`、`invalidate`、`add-note`。
- `start`：protocol 13.2の必須の欄（`check_required`）に加えて、`todo`＝`todo9`、`stage`＝`s0`、`role_name`、`check`＝role、`mode`＝`prod`か`det`、`setting`、表の行、`muonh_config`、`sweep_config`、保存のstep、コードのSHA-256（写し、`track3_sweep_common.py`、`track3_muonh_hparams.py`、`track3_sweep37_cbs.py`、`track3_cbs_probe.py`、`track3_cbs_estimators.py`、#37、`track3_probe.py`、`track3_probe_compare.py`、`track3_muonh_recheck.py`、`track3_muonh_blind_check.py`）、データのmanifest、予約shardの番号とヘッダのtoken数、`estimated_gpu_hours`、`hard_gpu_hour_cap`、`retry_of`。
- `precheck`：段階0のinvalidでないledgerとコードのSHA-256がすべて一致。同じroleのcompleteのledgerがない（retryは`--retry-of <jobid>`で、元がfailed・stopped・invalidのときだけ。切り分けの2回目は`--diagnostic`で、判定に使わない印をつける）。recheckは、親（det-copy）がcompleteで、detのjobの比べた結果が合格で、det-copyのblind_check（`--expect-steps 1,125`）がexit 0であること。
- `finish`：学習のrunは`finish_path`で、Track 3のlogと保存と終わり方からstatusを決める（complete・failed・stopped）。7.1・5.1・比べた結果・recheckの結果は、statusに混ぜずに別の欄（`check_exit`、`blind_exit`、`compare_verdict`、`recheck_verdict`）に書く（TODO8と同じ）。recheckのledgerは自分の結果からstatusを決める（complete＝計算し直しが終わり比べた、stopped＝precheckか入力で止まった、failed＝例外）。合否は`recheck_verdict`。
- `invalidate <run_id> --reason`：ledgerにinvalidと理由を書き、W&Bにtag `invalid`をつける（`add_wandb_tag`）。runningのまま止めたrun（scancel）は、`finish`をstoppedで閉じてからinvalidにする。
- `cap-h`【決定16の4】：見積もりT（秒）からceil((1.3T＋900)/3,600)時間。1 stepの時間は1.06秒の見込み（#36の1枚1.10秒〔TODO1 r1、3,577秒/3,250〕×#37と#36の8枚の公開logの比0.96〜0.97）。MuonWの写しの1×の1.25秒（計画0節V5）でも上限は変わらない【計算、確認役】。
  | role | T | 上限（時間） | 上限SU |
  |---|---|---|---|
  | dang | 学習57分＋probe 25×60秒＝25分＋学習の小分けとNS 25×25秒≈10分＋評価と起動≈7分≈99分 | 3 | 6 |
  | rec37 | 57＋7≈64分（TODO2のB_full 1:09:51） | 2 | 4 |
  | det（2本） | TODO2のdet（3本×250 step、27分）の2/3＋probeと記録の2点≈25分 | 2（TODO2と同じ） | 4 |
  | recheck | 2点の計算し直し≈15分 | 1（check42と同じ） | 2 |
  - 計画の上限は合計16 SU。retry・切り分けの2回目・run 1の走らせ直しを含めた段階0の上限は20 SU（submitが止める値）【決定16の5】。

## 7. 確かめ
### 7.1 `scripts/track3_muonh_check.py <SWEEP_OUT> --setting <dang|rec37> --ledger <ledger>`
- `track3_sweep_check.py`と同じ確かめ（評価のstep、tokens＝step×B、val lossが有限、消費token＝K×B、保存の行・ファイル・SHA-256）に加えて：lrの行が毎stepちょうど1行で、groupごとに`initial_lr`×（#37の式で、そのgroupの`cooldown_frac`を使った倍率）と`==`で一致する。`hparams.json`のsettingと表の行が`track3_muonh_hparams.hparams(setting, B)`と一致し、表とHooksのSHA-256がledgerと一致する。groupの名前は`adamw_g0`〜`adamw_g2`と`muonh_g0`。
- gradの行は数と欄の有無だけを見る（値は出さない）。exit：0（合格）か1（不合格）。出力はjson。
### 7.2 止める条件（CLAUDE.md 8節）
- NaN・Infのloss、写しのSystemExit（予約shard、区画、設定）、保存のSHA-256の不一致、データの重なり：その場で止め、ledgerをfailedかstoppedにする。
- probe・学習の小分けの記録のinvalidは止める条件ではない（記録して学習を続ける、spec 11-1）。数はblind_checkが出す。扱いはtodo9の決まり。

## 8. つながり3：`scripts/track3_muonh_recheck.py`（決定4）
- 入力：det-copyの写しの保存（`step000001.pt`、`step000125.pt`）、det-copyの観測の保存（`s000001.pt`、`s000125.pt`）、det-copyの`cbs_probe.jsonl`・`cbs_train.jsonl`・`cbs_events.jsonl`・`metrics.jsonl`、det-copyのledger。
- 環境：det-copyと同じ決定論の設定（`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`torch.use_deterministic_algorithms(True, warn_only=False)`、`MUONH_CBS_DETERMINISM`の扱いを写しと同じ範囲に当てる）。`track3_sweep_common.backend_settings()`がdet-copyのledgerの値と一致することを確かめる。modelは`track3_gns_probe.GPT`（#37と同じ文字列【照合済：確認役】）を`model.compile(dynamic=False)`し、`model.train()`。Newton–Schulzの関数は#37のファイルから`zeropower_via_newtonschulz5`を文字列で取り出し、compileせずに使う（写し384〜385行と同じ）。区画は`track3_sweep37_cbs.reserved(plan)`で作る（planはK＝3,250）。
- 準備：MuonHのstateの対応。写し342行のlistに`sorted(..., key=lambda x: x.size(), reverse=True)`を当てた順が、保存の`optimizers[1]`のstateの番号の順。72行列の名前に対応させ、形が一致することを確かめる。写しの保存（`step%06d.pt`）のparameterとmomentumが、観測の保存（`s%06d.pt`）とビット単位で一致することを確かめる（並べ替えの取り違えを捕まえる）。保存のSHA-256はledgerの保存の欄で照合する。
- 手順（s＝1、125の順に。probe用と学習の小分け用の`Alg1Tracker(PROBE_KEYS)`を新しく1つずつ作り、2点で使い続ける。学習の中と同じ）：
  1. 保存を読み、modelとMuonHのmomentumを戻す。すべての`p.grad`がNoneであることを確かめる。
  2. probe：`probe_data(load_shard, blocks, m)`（s＝1はm＝1、s＝125はm＝2）。`record_probe`を写しと同じ引数（step、tokens＝s·B、m、`lr_mult`〔#37の式、K＝3,250、MuonHのgroupのcooldown_frac〕、`weights=params`、`beta=mu`、`K=s+1`、`mb_seq=8`、`k=1`）で、閉じた出力先に。終わったら`model.zero_grad(set_to_none=True)`。
  3. 学習の小分け：`data_position(plan, s)`の位置から、写しのdata loaderと同じ決まり（shardの残りがB＋1より少なければ次のshardの先頭）でB＋1 tokensを読み、inputsをint32、targetsをint64にする。SHA-256がdet-copyの`train_batch`の行と一致することを確かめる。`collector_v2(params, 8, k=1, mb_seq=64, names)`を作り、64系列のmicrobatchを順にforward・backwardして`p.grad`に足し、各microbatchの後に同期してから`collector.after_microbatch(i)`。`ns_sources`は`p.grad`と保存のmomentum。`record_train`を写しと同じ引数で、閉じた出力先に。s＝125では、`p.grad`の2乗和をgroupごとに計算し、det-copyの`metrics.jsonl`のs＝125のgradの行の`batch_sqsum`と一致するか（はい／いいえだけ）を出す（p.gradがビット単位で同じかの確かめ。値は出さない）。終わったら`model.zero_grad(set_to_none=True)`。
  4. 比べる：todo9の段階0の節の全fieldの表（下に写す）のとおり。出すのは、欄ごとの正規化した差の最大、クラスごとの合否、完全な一致の項目の合否、未分類の欄の数だけ。値は出さない。計算し直した行は`closed_recheck.tgz`に入れ、SHA-256をledgerに書く。
- 全fieldの表（todo9から写す。JSONのpath。`<f>`は`up|lo|d0t0|dit0`、`<g>`は`d0|di`、`<k>`は`PROBE_KEYS`）：
  | クラス | path | 合格 |
  |---|---|---|
  | 完全な一致 | `kind`、`step`、`tokens`、`m`、`block.index`・`file`（ファイル名だけ。改定（2026-10-28 16:2x EDT、決定18））・`shard`・`pos`・`tokens`・`sha256`、`B_probe_seq`、`B_probe_tokens`、`B_seq`、`B_tokens`、`R`、`b`、`mb_seq`、`k`、`lr_mult`、`beta`、`K`、`kappa.*`、`status`、`reason`（nullかどうかと、最初の`:`より前）、`estimates.R`・`b`・`B_seq`・`B_tokens`・`beta`・`K`・`kappa_w`・`kappa_stationary`・`invalid`、`estimates.invalid_reason`（nullかどうかと種類）、`estimates.muonh.<f>.note`・`estimates.s1.<g>.note`・`estimates.simple.corr_note`（nullかどうか）、`matrices[*].name`・`shape`・`transposed`・`c`・`col_method`・`invalid`、`alg1_terms.<k>.note`（nullかどうか）、`alg1_terms.<k>.m`（nullかどうか）、`alg1.<k>.status`、`alg1.<k>.reasons`（各reasonの最初の`:`より前の並び）、`ns[*].name`、`ns[*].n_nonpositive`、`write_error`（どちらにもない）、学習batchのSHA-256、s＝125の`batch_sqsum`の一致 | 同じ |
  | 1（正の和、N・D・Σの単位） | `estimates.N`、`estimates.N_s1`、`estimates.muonh.d0t0.D`、`estimates.s1.d0.D`、`estimates.simple.tr_sigma`、`estimates.simple.grad_sq`、`matrices[*].rho_row`・`rho_col`・`nu`・`tr_row`・`tr_col`・`D0`・`wn`・`frob_sq` | 相対1×10⁻⁴以内 |
  | 2（0の近くになりうるDの単位） | `estimates.muonh.up.D`・`lo.D`・`dit0.D`、`estimates.s1.di.D`、`estimates.radial.up`・`radial.lo`、`matrices[*].Di`・`ip_A`・`ip_B`・`ip` | \|差\|≤1×10⁻⁴×ΣcD0（学習の中の記録の`muonh.d0t0.D`。s1の量はΣD0＝`s1.d0.D`） |
  | NS | `ns[*].ell`・`ell_over_sqrt_r` | 相対1×10⁻⁴以内 |
  | NS | `ns[*].s_min`・`s_q001`・`s_q01` | \|差\|≤1×10⁻⁴/√r（r＝min(行, 列)） |
  | 3（記録だけ） | `estimates.muonh.<f>.b_core_seq`・`b_core_tokens`・`b_muonh_seq`・`b_muonh_tokens`、`estimates.width`、`estimates.radial.up_over_d0`・`lo_over_di`、`estimates.s1.<g>.b_s1_seq`・`b_s1_tokens`、`estimates.simple.b_simple_*`・`b_simple_corr_*`、`matrices[*].eig_ratio_row`・`eig_ratio_col`・`tr_rel_diff`、`alg1_terms.<k>.n`・`m`、`alg1.<k>.n`・`m`・`N`・`M`・`b_cand_seq`・`b_cand_tokens`、`ns[*].a`・`b`・`note`・`ba_sq`・`ba_sq_rho_sq`・`n_below_1e3`・`n_below_2_4e4` | 止める判定に使わない。相対差を記録する |
  | 比べない | `seconds.*`、`first_call` | — |
  - 0の近くの例外：クラス2の分母がどちらかの記録で\|D\|≤1×10⁻⁴×ΣcD0なら、その分母から決まる`note`・`alg1_terms.<k>.m`のnullかどうかの違いと、`status`・`alg1.<k>.status`・`reasons`の種類の違いは、不合格にしない（符号が許容の中で入れ替わりうるため）。そのことを出力に書く。
  - 表にないpathが記録にあれば、計算し直しを止めずに「未分類」として数とpathを出し、判定は不合格にする（分類の漏れを捕まえる）。
- 合否：完全な一致・クラス1・クラス2・NSの4つがすべて合格なら合格。不合格は止める条件（CLAUDE.md 8節）。同じ計算を2回走らせるのは原因の切り分けのためで、合否は変えない（決定4）。
- exit：0（合格）、1（不合格）、2（入力が足りない・形が違う・precheckで止まった）。

## 9. 判定：`scripts/track3_muonh_s0_verdict.py --ledger-dir <dir> [--repo <Modded-NanoGPTのclone>] --out <json>`（決定3）
- 読むもの：段階0のledger（invalidでないもの）、各runの`metrics_open.jsonl`のevalの行（val lossだけ）、detの比べた結果のjson、blind_checkの出力、recheckの出力。`--repo`があれば#37の公開の10本のlog（Macのclone、`todo1_check.py`と同じ読み方）。
- run 1：K＝3,250のval loss（eval行の全桁）と3.2772の差÷√(1/1＋1/1)＜0.004なら合格。3.27768との差も並べる。
- run 2：3.278635との差÷√(1/1＋1/10)＜0.004なら合格。`--repo`があれば、公開の10本の曲線（125 stepごと）とrun 2の曲線、時間、GPUメモリを並べる（判定に使わない。jobの中では`--repo`なしで判定だけ、Macでは`--repo`つき）。
- run 3：比べた結果のverdictが合格、`--check-records`が合格、det-copyのblind_check（`--expect-steps 1,125`）がexit 0。
- つながり3：recheckの`recheck_verdict`が合格。
- 出力：runごとの合否と、todo9の「外れたとき」の次の手（文で）。数値はval lossとその差、秒、メモリだけ。

## 10. sbatchとsubmit
- 共通：`SWEEP_*`・`PROBE_*`・`MUONH_*`をunset。作業ツリーのパス（4節）、clean、`sha256sum -c third_party/modded_nanogpt/SHA256SUMS`、ledgerの`precheck`、squeueの時間の上限が`cap-h`と同じか、ledgerと作業ディレクトリがまだないか。作業ディレクトリに`data/fineweb10B`のlink。版・GPUの記録。終わりに作業ツリーがcleanかを確かめてledgerに書く。exitは、complete・torchrunの0・確かめの0がそろったときだけ0（TODO8と同じ）。
- `todo9_s0_train.sbatch`（`TODO9_ROLE=dang|rec37`）：`todo8_run.sbatch`の形。保存があるときはdfの空きが8×1.5 GBより多いこと【決定16の6：MuonWの1.38 GBに余裕】。順：ledgerのstart→写し→finish→7.1→5.1→5.2→5.3。
- `todo9_s0_det.sbatch`：`todo2_det.sbatch`の形。`CUBLAS_WORKSPACE_CONFIG=:4096:8`をexport。det-orig→det-copy（前がcompleteでなければ後を始めない）→`track3_probe_compare.py <det-orig probe> <det-copy probe> --out … --check-records`（exit 1は結果、2以上はjobの失敗）→5.1（det-copy、`--expect-steps 1,125`）→5.2→5.3（比べた結果をattach）。
- `todo9_s0_recheck.sbatch`：`check42.sbatch`の形。ただしCUBLASは`:4096:8`をexport。親はledgerの`latest`で決める。precheckが通らなければ何も計算せずstoppedで終わる。8節→ledger→5.3（recheckの出力をattach）。
- `todo9_submit.sh <stage>`（`[DRY_RUN=1] bash experiments/exp03_track3_baseline/todo9_submit.sh s0|recheck|retry <jobid>`）：
  - 作業ツリーのパスの強制、clean、queueに同じ名前のjobがないこと。
  - `s0`：dang・rec37・detを同時に投入する【決定 2026-10-28 14:13 EDT、ユーザー】。detの比べた結果が不合格なら、ユーザーがdang・rec37をscancelし、ledgerをstoppedで閉じてinvalidにする（決定11の3）。recheckは`--dependency=afterany:<detのjobid>`で投入する（`afterok`はdetのexitが0でも比べた結果が不合格のことがあり防げず、detが失敗すると永久に待つため。合否はrecheckのprecheckが見る）。
  - SUの上限：sacctで使ったSU（JobNameが`^exp03-todo9-s0-`）＋queueにあるjobの上限＋今回のjobの上限が20 SUを超えたら投入しない（`check42_submit.sh`の形）。表示にCLAUDE.md 4.4の3の文（残りのSUと比べるのはユーザー）を出す。
  - 投入は「yes」の入力で決まる。DRY_RUNはsbatchのコマンドとcapと費用を表示するだけ。

## 11. テスト：`tests/test_todo9_s0.py`（CPU、GPUなし、ネットワークなし、W&Bなし）
1. run_idとroleとmethodとjob名が4節のとおり（6つのrole、`-`と`_`、64文字以内）。既存のledgerのglobと混ざらない。
2. ledgerのstartが`check_required`を通り、4節・6節の欄を書く。推定値・`reason`の本文が欄にない。`precheck`が、コードのSHA-256の不一致、同じroleのcomplete、recheckの親の条件、のそれぞれで止まる。`invalidate`の手順（stoppedで閉じてからinvalid）。
3. `cap-h`が6節の表の値。
4. blind_check：作り物の記録（目印の数値を`estimates`・`matrices`・`ns`・`reason`・`note`・`reasons`・gradの2乗和に置く）で、出力（console・json・`metrics_open.jsonl`）に目印の数値が1つも現れない。statusの数、`alg1`のreasonの種類の数、分母の符号、粗い範囲（内挿と端）、`--expect-steps`、exitの規則（LR＜0.1の`no_estimate`ではexit 0、invalidではexit 1）。
5. uploader（W&Bを作り物に置き換えて）：config・history・Artifactに、目印の数値・`metrics.jsonl`・`cbs_*.jsonl`・`closed.tgz`が入らない。5.2で禁じた欄がledgerにあると送らない。
6. 7.1の確かめ：作り物の写しの出力で、groupごとのcooldownのlrの式、表の行、保存の行。
7. recheck：(a) CPUの小さなmodelで、実物の`record_probe`・`record_train`（NSつき）の行を作り、8節の表に未分類のpathが0であること（表の漏れを捕まえる）。(b) 作り物の記録の組（同じ値、クラス1を超える差、クラス2を超える差、0の近くの値での相対の差、0の近くでの符号の入れ替わり〔例外〕、NSのs_minの差、nullの並びの違い、表にないpath）で、合否が8節のとおり。(c) 出力に値が現れない。(d) MuonHのstateの番号と名前の対応（`torch.Size`の辞書順の降順。fc×12、mlp.proj×12、768×768×48の順）と、観測の保存とのビット照合。(e) 2点の間で`zero_grad`し、2点目のprobeでProbeErrorが出ない。
8. 判定：run 1・2の式（境目の両側）、run 3とつながり3の組み合わせ。
9. sbatchとsubmit：`bash -n`、作業ツリーのパスの強制（HOMEを差し替えて）、unsetの一覧、DRY_RUNの表示、SUの上限で止まること、`afterany`の依存。
10. 2節のファイルのSHA-256が変わらない。既存のテストが変えずに全部通る。

## 12. 事前登録と記録（チャットのClaudeが書く。Claude Codeは中身を変えない）
- `experiments/exp03_track3_baseline/todo/todo9.md`の「段階0」の節は、チャットが書いて作業ツリーに置く（このspecと同じcommit）。
- README：TODOの一覧の末尾に「- [ ] 9. MuonH（流れM）：段階0（再現とpilot）・段階2（推定量の検証）・段階3（適応batch）。事前登録：[todo/todo9.md](todo/todo9.md)」。TODO4の行の後ろに「（2026-10-28：段階(a)の事前登録は未投入のまま`experiments/archive_2026-10/`へ移した。MuonHはTODO9で行う）」。
- notebook：`notebook/2026-10-28.md`がなければ作り、あれば末尾に「流れM 段階0の準備（setup）」の節（目的、run、合否の規則、推定値を開かない決まり、費用の上限。todo9.mdの段階0の節から写す）。

## 13. 報告（チャットに出す）
1. 変えたファイルの一覧（パスと行数の増減）。
2. `pytest`の出力の全文。
3. 2節のファイルのSHA-256と、`git diff 57fcffd -- <2節のファイル>`が空であること。
4. blind_check・uploader・recheck・ledgerの全文。sbatchとsubmitの全文。
5. `DRY_RUN=1`での`todo9_submit.sh s0`の表示（HOMEを差し替えて）。
6. specと違う実装にした点、spec外で判断した点（なければ「なし」）。
7. CPUのテストでは確かめられないこと。
8. `git status`と`git diff --stat main`。
9. 決めきれなかったこと、質問。

## 14. 作業の順序と受け入れ条件
1. ブランチ`feat/11-2-muonh-stage0`を、11-1のmergeの後のmainから作る。spec 11-2とtodo9.mdは作業ツリーに置いてある（未commit）ので、そのまま含める。
2. 6→5→7→8→9→10の順に実装し、11節のテストを書く。
3. 受け入れ条件：テストがすべて通る。2節のファイルが変わらない。13節の報告。
4. commit・merge・pushはしない（チャットのレビューの後に、ユーザーが行う）。

## 改定1（2026-10-28 16:2x EDT。実装のレビュー〔確認役A・B〕を受けて、ユーザー承認 16:13 EDT「承認」、決定18）
この節が、上の各節より優先する。todo9.mdの段階0の節も同じ時刻に改めた（`block.file`、粗い範囲、detのdf）。
1. 実装の誤りの直し（specの意図は変えない）：
   - ledgerの`ROLE_TABLE["dang"]["env"]`に`SWEEP_SAVE_STEPS`（`track3_muonh_hparams.save_steps(3250)`をカンマでつないだ値）を足す。sbatchが渡す環境変数とledgerの表が食い違い、dangのstartが止まるため。
   - recheckの要約（`verdict_of`のsummary）の欄名を、ledgerの`CLOSED_KEYS`にない名前にする（例：`ns`→`ns_class`）。consoleの表示とuploaderも合わせる。ledgerの`write()`とuploaderが`ns`を閉じた欄として拒み、recheckのledgerが`running`のまま残るため。
2. 8節の表（todo9.mdも同じ）：`block.file`はファイル名（`Path(file).name`）で比べる。`block.shard`・`pos`・`tokens`・`sha256`は完全な一致のまま。理由：probeの行の`block.file`はjobの作業ディレクトリを含む絶対パス（`track3_sweep37_cbs.reserved`の`Path.cwd().glob`）で、det-copyとrecheckで必ず違う。区画はshard・位置・token数・読んだtokenのSHA-256で一意に決まる。
3. 5.1・6節・9節（質問1、(c)）：blind_checkの粗い範囲は計算して出すが、recheckのprecheck（6節）とrun 3の判定（9節）の条件に入れない。
   - blind_checkは、jsonに`gate_ok`を出す：exit 0の条件から粗い範囲を除いたもの（statusがinvalidの点がない、`--expect-steps`がすべてok、hookのerrorの点がない、計画にある点の行が欠けていない、`write_error`の行がない、読めない行がない）。5.1のexitの規則は変えない。
   - ledgerは`blind_gate_ok`を記録する。recheckのprecheckとrun 3の判定は、`blind_exit`ではなく`blind_gate_ok`を見る。欄名は`CLOSED_KEYS`にない名前にする。
   - run 1の推定の記録を段階2で使う前の粗い範囲の扱いは、spec 11-3bで決める。
4. 6節（質問2）：detの時間の上限は2時間（式の値とTODO2の2時間の大きい方。todo9.mdの表のとおり）。
5. 11節1（質問3）：roleは5つ。`timing`はspec 11-3aへ移した（決定17）。ledgerが`timing`を拒むことを確かめる。
6. 9節（質問4）：判定はjobの中で走らせない。段階0の4つのledgerが閉じた後に、Bridges-2のlogin nodeで手で走らせる（`--ledger-dir $PROJECT/ledger/runs`）。Macでは`--repo`と`--runs-dir`をつけて、公開の10本と並べる。
7. 6節（質問5）：precheckが照合するコードのSHA-256に、`scripts/track3_gns_probe.py`（recheckのGPT）を足す。ledger・7.1・判定・uploaderは記録だけで、照合に入れない。
8. 10節（質問6）：detのjobも、走る前にdfの空きが(2×8＋2)×1.5 GB＝27 GBより多いことを確かめる。submitの注意書きにdetの約25 GBも書く。
9. recheckの出力：点ごとに、学習の中の行と計算し直した行の両方のstatusと、reasonの種類（最初の`:`より前）を出す（決定12で開いてよいもの）。計算し直した側だけがinvalidなら、exit 2（入力・環境の失敗として、不合格と分ける）。
10. 判定：recheckが観測の保存とのビット不一致で止まったら（exit 2）、`uses`に`run1_saves_usable`を足し、「原因が分かるまで使わない」とする（写しの保存はrun 1と同じ作り）。
11. blind_check：想定外の例外は、例外の型だけを出してexit 2にする（invalidの点のexit 1と分ける）。
12. precheck：同じ単位に、invalidでもcompleteでもない（failed・stopped）ledgerがあるときは、`--retry-of`を必須にする（protocol 13.2の「何のretryか」）。submitはそのとき`retry <jobid>`を案内する。
13. precheck：切り分けの2回目（diagnostic）のledgerを、completeの判定に数えない。
14. 判定の`uses`：4つのうちどれかが「判定なし」なら、段階2の欄は「判定待ち」とする。`run1_training_usable`に、run 1のledgerがcompleteであることを足す。
15. ledgerの`consumed_tokens`は計画の値ではなく、写しの`summary.json`の実際の値（なければnull）。
16. テストを足す：
    - sbatchが実際に渡す環境変数（DRY_RUNの表示と同じもの）で、5つのroleのstartが通ること。
    - recheckの実物の`verdict_of`の出力を、ledgerの`finish`とuploaderに通すこと。
    - 学習とrecheckのcwdを変え、planと区画を作り直したrecheckの端から端まで（2の改定で合格し、改定の前の比べ方では不合格になること）。
    - 3の`gate_ok`（粗い範囲だけが外れたとき、recheckのprecheckとrun 3の判定が通ること）。
    - 学習batchのSHA-256と`batch_sqsum`が一致しないとき。
    - blind_checkが足したexit 1の3つの条件。
    - blind_checkとrecheckのjsonについて、出てよい欄の一覧と、数値が入ってよい欄の一覧で調べること（目印の全桁の数字列のほかに）。
17. minor（任意。直したら報告に書く）：`near_zero`を例外を当てた点だけに出す、`ns[].note`の不一致の数え方、`kind_of`が文字列でない値を出さないこと、recheck sbatchの親が見つからないときの表示、submitのretryの後の案内とscancelしたrunの`close`の案内、`finish --stopped`の記録の文。

## 改定2（2026-10-28 17:0x EDT。改定1の実装のレビュー〔確認役A・B〕を受けて、ユーザー承認 16:57 EDT「承認」、決定19）
この節が、上の各節と改定1より優先する。todo9.mdは変えない。
1. recheckのexit 2（改定1の9を改める）：exit 2は、計算し直した行に`estimates`がない（計算が終わらなかった）点があるときだけにする（`stop_kind`は`recomputed_invalid`のまま）。計算し直した行に`estimates`があってinvalidのとき（行列の固有値の比の確かめなど）は、普通に比べる。`status`・`estimates.invalid`・`matrices[*].invalid`の違いは完全な一致の項目の不合格（exit 1）。理由：todo9の表では、これらは完全な一致の項目。
2. テスト：観測の保存とのビット不一致の印が、recheckの`Stop(kind="observation")`→`recheck.json`の`stop_kind`→ledgerの`recheck_stop_kind`→判定の`run1_saves_usable=False`まで通ることを、端から端まで確かめる（ledgerの欄を手で書かない）。
3. `todo9_submit.sh recheck`：detがqueueにあっても、親（det-copy）の確かめを除いたprecheck（コードのSHA-256、running、complete、`--retry-of`の必須）を投入の前に走らせる（例：precheckに`--no-parent`）。headerの手順に「stoppedのrecheckがあるときは`retry <jobid>`」を書く。
4. precheck：同じ単位にfailed・stopped（invalidでない）の回が残っているときは、`--retry-of`がそのうち最も新しい回のjobを指すことを求める（protocol 13.2の「何のretryか」）。
5. 判定：
   - つながり3が止まった（`recheck_stop_kind`が`observation`か`recomputed_invalid`）ときは、段階2の欄を「判定待ち」ではなく「つながり3が止まった（<種類>）。原因を切り分けてから、ユーザーが決める」とする。`connection3`の`why`にも種類を出す。
   - run 3かつながり3が不合格のときの文に、まだ判定のない回の一覧を添える（不合格を判定待ちより先に扱う今の順は変えない）。
   - recheckのledgerのexit 2のときの`status_note`は、`recheck_stop_kind`で始める（「input:」に固定しない）。
6. 判定のrun 3：val lossを比べたstepが0・125・250とちょうどそろっていなければ、run 3は合格にしない。
7. テスト：test_r1_16bに、recheckの要約の欄の集合とledgerの`RECHECK_SUMMARY`が等しいこと（`set(...) == set(...)`）を足す。
8. Claude Codeの質問への答え：
   - notebookの「流れM 段階0の準備（setup）」の節に、決定18でtodo9.mdに入った3か所（`block.file`をファイル名で比べる、粗い範囲を記録だけにしてrun 3とつながり3の条件に入れない、detのdf 27 GB）と、判定をjobの中で走らせず4つのledgerが閉じた後にlogin nodeで手で走らせることを、改定の印（2026-10-28、決定18）つきで足す。
   - ledgerの`consumed_tokens`：completeならK×B。detのrun（det-orig・det-copy）は止まったstep（`probe_stopped_at`）×B。それ以外はnull。最後の評価のstep×Bは`consumed_tokens_lower_bound`に書く。
   - 判定の順：上の5のとおり（今の順を保つ）。
9. minor（任意。直したら報告に書く）：blind_checkのconsoleの点の行の表示を例外を捕まえる範囲に入れる、`record`で出力の`expect_steps`と`--blind-expect-steps`の一致を確かめる、`finish --stopped`の記録の文をscancel以外（node failureなど）にも合うものにする。
