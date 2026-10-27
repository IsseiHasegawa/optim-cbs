# spec 10-5：TODO8 MuonWのbatch別の到達step数K*（Dangらのbatchごとの調整値）：学習の写し、設定の表、ジョブ、計画、当てはめ

- 作成：2026-10-26（チャットのClaude、ユーザー承認の決めごとD1〜D5・E1〜E4・G1・G2、12:41〜12:59 EDT）
- 事前登録：`experiments/exp03_track3_baseline/todo/todo8.md`（このspecと同じcommitで入る）
- 決めたこと：`claude/muonw_tuning_decision_2026-10-26.md`（claude.aiのプロジェクトの資料）。設定値の出所：Dangら arXiv 2610.08975v2（Table 4・11・12、43ページ）
- このspecとtodo8.mdが食い違ったら、実装を止めてチャットで聞く（CLAUDE.md 1節）

## 0. 目的と範囲
- TODO3と同じ仕組み（1 run＝1ジョブ、規則で次のKを決める計画、当てはめ）で、batchごとに設定（LR・WD・β・cooldownの割合）が違うMuonWを走らせる。
- 学習は、TODO3のコードの新しい写し`scripts/track3_sweep36_tuned.py`で行う。設定の表は`scripts/track3_tuned_hparams.py`（データだけ、torchを使わない）に置き、学習・check・ledger・計画・当てはめが同じ表を読む。
- TODO3のコード（`scripts/track3_sweep36.py`、`scripts/track3_sweep_common.py`）は1文字も変えない（2節）。
- ジョブは投入しない（CLAUDE.md 2節）。

## 1. 前提とする事実【照合済】
- `scripts/track3_sweep36.py`（SHA-256 `53c7dc987b14045c42088d7fa2c1fc2fc23f1da1801cc3e319e9aed9d7ff0e59`）と`scripts/track3_sweep_common.py`（`a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a`）は`8f0e6e6`から変わっていない（`git diff 8f0e6e6 HEAD`が空、2026-10-26）。
- `track3_sweep36.py`の設定の箇所：292〜297行（AdamWの3群のlr .7／.004／.015、betas (0.8, 0.95)、eps 1e-10、weight_decay 0.001、Muonのlr .025・weight_decay .05、mu既定0.95）、306〜315行（`set_hparams(step, cooldown_frac=0.7)`）。
- `track3_sweep_common.load_config`は`SWEEP_`で始まる知らない環境変数を拒否する（80〜82行）。新しい設定は`SWEEP_`の変数で渡さない。
- `Recorder`は`<SWEEP_OUT>`を作る（`track3_sweep_common.py` 302〜305行）。保存は`SWEEP_SAVE_STEPS`・`SWEEP_SAVE_DIR`（TODO2で作り、保存しても計算が変わらないことを決定論モードで確かめ済み）。
- `track3_sweep_check.py`は#36のlr（`REF_LR`）とcooldownの割合0.7（`COOLDOWN_FRAC`、27行）を固定で持つ。
- TODO3のβ₁：−0.151338259857905（`results/todo3_plans/*.json`の`beta1.value`）。
- TODO3で計算した実際のshardのK_max：1/4× 78,125、1/2× 39,050、1× 19,475、2× 9,725、4× 4,800（`claude/todo3_decisions_2026-10-25.md` 0節）。

## 2. 変えてはいけないもの【決定】
- `scripts/track3_sweep36.py`、`scripts/track3_sweep_common.py`、`third_party/`、data loader、初期化、lossの和、optimizerの式、勾配の集約、評価の規則。
- TODO2・TODO3の動作：`todo2_*`、`todo3_*`、`track3_sweep_plan.py`・`track3_sweep_fit.py`・`track3_sweep_ledger.py`・`track3_sweep_check.py`のTODO2・3の値と挙動、run_id。`tests/test_todo2_sweep.py`・`tests/test_todo3_sweep.py`は変えずに全部通ること。
- 既存のledger・W&Bのrun・結果のファイル（CLAUDE.md 3節）。

## 3. 設定の表：`scripts/track3_tuned_hparams.py`【決定 D1・D3・D4、todo8.md】
- 標準ライブラリだけ。batch tokensをkeyにした辞書。値はtodo8.mdの表のとおり（下に再掲）。Python のfloatで、表の桁をそのまま書く（計算で作らない）。

| batch tokens | muon_lr | muon_wd | muon_mu | adam_lr_embed | adam_lr_head | adam_lr_scalar | adam_beta1 | adam_beta2 | adam_eps | adam_wd | cooldown_frac | dang_steps | dang_val_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 131072 | 0.0176777 | 0.025 | 0.95 | 0.494974 | 0.00282842 | 0.0106066 | 0.8 | 0.993629 | 1e-10 | 0.001 | 0.8 | 13000 | 3.2656 |
| 262144 | 0.0210224 | 0.05 | 0.95 | 0.588627 | 0.00336358 | 0.0126134 | 0.8 | 0.984992 | 1e-10 | 0.001 | 0.8 | 6500 | 3.2678 |
| 524288 | 0.025 | 0.05 | 0.95 | 0.7 | 0.004 | 0.015 | 0.8 | 0.964645 | 1e-10 | 0.001 | 0.7 | 3250 | 3.2774 |
| 1048576 | 0.025 | 0.1 | 0.95 | 0.989949 | 0.00565685 | 0.0212132 | 0.8 | 0.930539 | 1e-10 | 0.001 | 0.8 | 1625 | 3.3108 |
| 2097152 | 0.025 | 0.1 | 0.95 | 0.7 | 0.004 | 0.015 | 0.858579 | 0.907 | 1e-10 | 0.001 | 0.4 | 813 | 3.3659 |

- 各値に出所の注記（Table・ページ、「正確な値」「復元値」「3桁の表示」）をコメントで付ける（todo8.mdの表の「値の出所」の列）。
- 関数：`hparams(batch_tokens)`（表にないbatchなら例外）、`save_steps(K)`＝[ceil(K×j/8) for j in 1..8]、`TABLE_SHA`は不要（ファイルのSHA-256をledgerに書く）。

## 4. 学習の写し：`scripts/track3_sweep36_tuned.py`【決定 2026-10-26 13:04、ユーザー。TODO2の決定1と同じ「記録ごとの最小の差の写し」】
`scripts/track3_sweep36.py`を写し、違いは次だけにする（`git diff --no-index scripts/track3_sweep36.py scripts/track3_sweep36_tuned.py`をレビューに出す）。
1. `import track3_tuned_hparams`を足し、`cfg = sweep.load_config()`の後で`hp = track3_tuned_hparams.hparams(cfg.batch_tokens)`（表にないbatchは学習の前に`SystemExit`）。
2. 292〜297行の定数を`hp`の値に置き換える：AdamWの3群のlr、betas＝(hp.adam_beta1, hp.adam_beta2)、eps、weight_decay、Muonのlr・weight_decay・mu（`Muon(..., mu=hp.muon_mu)`）。
3. `set_hparams`の`cooldown_frac`の既定値を`hp.cooldown_frac`にする（式は変えない）。
4. rank 0で、`Recorder`を作った直後に、使った値を`<SWEEP_OUT>/hparams.json`に書く（batch tokens、表の行、表のファイルのSHA-256、optimizerの各groupの実際の`lr`・`initial_lr`・`weight_decay`・`betas`・`eps`・`mu`を`param_groups`から読んだ値）。logにも1行（`print0`）。
5. それ以外（モデル、初期化、data loader、評価、記録、保存）は変えない。

GPUでのTODO3のコードとの一致の確認はしない【決定 2026-10-26 13:04、ユーザー】：理由：違いは定数の出所（リテラル→表）とcooldownの割合の既定値だけで、計算の式は同じ。代わりに、CPUのテストで「表の1×の行を#36の値（β2 0.95）に差し替えると、作られるoptimizerの`param_groups`が`track3_sweep36.py`と同じになる」ことを確かめる（10節の2）。

## 5. ledger（`scripts/track3_sweep_ledger.py`、標準ライブラリだけ）
`--todo todo8`を足す。TODO2・3の値と挙動は変えない。TODO8の値【決定 E1、12:59の名前】：
- `experiment=exp03`、`role=step4_sweep`、`method=muonw_dang_tuned`、`wandb_group=exp03-step4-todo8`、`seed_role=sweep`、`seed=torch_default`、`code_file=scripts/track3_sweep36_tuned.py`。
- run_id：`exp03-step4-todo8_muonw_B<batch tokens>_K<K>_j<jobid>`（64文字以内を確かめる）。
- 設定の確かめ：batch tokensは表のkeyのどれか、K≥25、`SWEEP_EVAL_TOKENS`＝65,536,000、`SWEEP_RECORD_TOKENS`＝13,107,200、`SWEEP_RECORD`＝1、通常のモード、probeなし。保存：Kが表の`dang_steps`と等しいrun（1回目）は、保存点が`save_steps(K)`と一致し、保存先が`$PROJECT/checkpoints/<run_id>/`であること。それ以外のrunは保存なし。
- 記録に足すもの（TODO3と同じもの＋）：`code_sha256`は3つのファイル（写し、common、表）、`hparams`（`hparams.json`の中身、`finish`で読む）、`hparams_match`（`hparams.json`の値が表と一致するか）、`dang_steps`、`dang_val_loss`、`is_round1`（K＝dang_stepsか）、`save_steps`、`save_dir`。
- `latest`・`invalidate`・`precheck`はTODO8のledgerでも使えるようにする（precheckは3つのファイルのSHA-256を最初の有効なTODO8 ledgerと比べる）。

## 6. ジョブ：`experiments/exp03_track3_baseline/todo8_run.sbatch`
`todo3_run.sbatch`を元にし、違いは次だけ。
- 受け取る値：`--export=ALL,TODO8_B=<batch tokens>,TODO8_K=<K>,CAP_H=<h>,RETRY_OF=<job id or empty>`。
- 学習のコードは`scripts/track3_sweep36_tuned.py`。
- 保存：K＝表の`dang_steps`のときだけ、`SWEEP_SAVE_STEPS`＝`save_steps(K)`（カンマ区切り）、`SWEEP_SAVE_DIR`＝`$PROJECT/checkpoints/<run_id>/`。それ以外は渡さない。
- job名：`exp03-todo8-B<batch tokens>`。作業ディレクトリ：`$PROJECT/runs/exp03/<job名>_j<jobid>/sweep_prod/`、cacheはその中。
- 走らせる前の確かめ：TODO3と同じ（ツリーがきれい、SHA256SUMS、manifest、3つのファイルのSHA-256が最初の有効なTODO8 ledgerと同じ、同じ(B,K)の有効なledgerがない〔retryを除く〕、時間の上限がCAP_Hと一致）。保存するrunでは、保存先が存在しないことと、Oceanの空きが保存の容量（8×1.38 GB）より大きいこと（`df`で確かめる。足りなければ止める）。
- 学習の後：ledgerの`finish`、`track3_sweep_check.py --ref todo8`（7節）、W&Bへの書き出し。exit 0はrunが完了しcheckが`pass`のときだけ。`DRY_RUN=1`は何も作らない。

## 7. check：`scripts/track3_sweep_check.py`
- `--ref todo8`を足す（既定と`36`の挙動は変えない）。`--ref todo8`のとき：
  - 毎stepのlrが、表の各groupの`initial_lr`×eta（eta：`progress<1−cooldown_frac`なら1、それ以外は(1−progress)/cooldown_frac、`cooldown_frac`は表の値）と一致する（TODO3と同じ許容）。
  - `hparams.json`の値（各groupのweight_decay、betas、eps、mu、initial_lr）が表と一致する。
  - 評価点・有限・消費tokenはTODO3と同じ。保存したrunでは保存の行とファイル（TODO2の`check_saves`）。

## 8. 計画：`scripts/track3_sweep_plan.py --todo todo8`
TODO3の5.1〜5.5の規則を使い、違いは次だけ【決定 E2・G2・12:59】。
- 入力：TODO8の有効なledgerのrun（既存の点はない。TODO3の1×の点を足さない）。キューのjob名は`exp03-todo8-B<batch>`。前提の確かめ（SHA-256〔3つのファイル〕、manifest、pip freeze、全桁とlogの値の照合）と、`hparams_match`が真であること。
- 1回目のK：表の`dang_steps`（813は25に丸めない）。
- β₁：定数−0.151338259857905（TODO3の値）。1×のK＝3,000のrunは作らず、ほかのbを待たせない。
- βの規則（そのbの点が2つ以上ならβ_b、範囲外ならβ₁）、次のKの式、×2・÷2、K_max、round25、25 step離す、止める・上限・打ち切りの規則はTODO3と同じ。K_maxは同じ関数（`--data-dir`のshard）。
- 8×・1/8×は足さない（5.6を使わない）。
- 再現の確認（表示）：1回目のrun（K＝dang_steps）が完了したbについて、最終val loss（全桁）、Dangらの値、差、|差|/√2、判定（＜0.004で合格）を出力に入れる。判定は次のKの計算に使わない。

## 9. 当てはめ：`scripts/track3_sweep_fit.py --todo todo8`
TODO3の6.1・6.3の方法を使う。違い【決定 E3・E4】：
- 入力は8節と同じ（既存の点なし）。
- 主（`todo8_border.json`の`primary`）：各bのK*と区間、隣り合うbの比r(b)＝K*(2b)/K*(b)と区間（bootstrap 10,000回、`default_rng(20261025)`）、r(b)の点推定が0.6を初めて超える組（区間が0.6をまたぐなら「誤差の範囲で決まらない」のフラグ）。
- 副：r(b)の区間がすべて0.5より上の組。
- E4のフラグ：r(b)の区間がすべて0.5より下の組があれば、その組について(1)両bのK*/dang_steps、(2)両bの`hparams_match`、(3)両bの捨てたtokenの割合、(4)区間の幅を並べる。
- 記録だけ（`recorded_only`）：TODO3の6.2のBcrit・B*とその判定（同じ関数）。主の読み方に使わない。
- 再現の確認の表：`todo8_repro.csv`（b、batch tokens、K、こちらの最終val loss、Dangらの値、差、|差|/√2、判定）。
- K*と調整の長さの比：`todo8_kstar.csv`に`kstar_over_dang_steps`の列。
- 出力：`todo8_runs.csv`、`todo8_kstar.csv`、`todo8_border.json`、`todo8_repro.csv`（単位を列名・key名に入れる）。

## 10. テスト：`tests/test_todo8_sweep.py`（CPU、ネットワークなし、GPUなし）
1. 表：5行、値がtodo8.mdの表と一致（テストに期待値を書く）、`save_steps`（1/4×：1625…13000、4×：102…813など全bの8点）、表にないbatchで例外。
2. 写しの差：`track3_sweep36.py`と`track3_sweep36_tuned.py`の差が4節の1〜4だけであること（行の差分を数えて確かめる形でよい）。表の1×の行を#36の値（adam_beta2＝0.95）に差し替えたとき、optimizerを作る部分が`track3_sweep36.py`と同じ`param_groups`（lr、betas、eps、weight_decay、mu、paramの割り当て）になること（小さなmodelか、作る部分を関数として取り出して比べる。取り出し方は任せるが、学習の写しの計算を変えないこと）。
3. ledger：TODO8のrun_id（最長で64文字以内）、設定の確かめ（1回目は保存あり・保存点一致、それ以外は保存なし）、`hparams_match`。TODO2・3のrun_idと挙動が変わらない。
4. check `--ref todo8`：bごとのcooldownの割合でlrの式が合う例と合わない例、`hparams.json`が表と違う例で`fail`。既定の挙動が変わらない（TODO2・3のテストが通る）。
5. 計画：1回目のK（813を含む）、β₁が定数、K＝3,000を作らない、8×・1/8×を出さない、次のKの規則（TODO3のテストと同じ型の例を数本）、再現の確認の判定（差0.0056で合格、0.0057で不合格の境目）、`hparams_match`が偽のrunで止める。
6. 当てはめ：雑音なしのK*からr(b)の回復、0.6を初めて超える組、区間が0.6をまたぐフラグ、副（0.5）、E4のフラグ、Bcritが`recorded_only`に入り主に使われないこと、`todo8_repro.csv`の値。
7. `todo8_run.sbatch`・`todo8_submit.sh`の`DRY_RUN=1`：round1の5本（環境変数、保存の変数、`--time`、job名）、2回目以降で保存の変数がないこと、CAP_H、SHA-256が違うときの拒否、キューに同じbがあるときに投入しない。
8. W&B：TODO8のledgerからgroup `exp03-step4-todo8`、`job_type=step4_sweep`、name＝run_id。

## 11. 投入：`experiments/exp03_track3_baseline/todo8_submit.sh`
- `todo3_submit.sh`と同じ形（`[DRY_RUN=1] bash …/todo8_submit.sh round1 | next | retry <jobid>`、表示して`yes`を求める、`echo yes |`で答えられる）。
- `round1`：TODO8のledgerが1つもないときだけ。(131072、13000)、(262144、6500)、(524288、3250)、(1048576、1625)、(2097152、813)の5本、保存あり。
- `next`：計画のスクリプトの出力の「次のK」だけ（保存なし）。計画のJSONを`$PROJECT/runs/exp03/todo8_plans/plan_<UTC>_<job ids>.json`に残す（上書きしない、DRY_RUNでは残さない）。表示に再現の確認の行を含める。
- `retry <jobid>`：TODO3と同じ（完了していないrunだけ、値を理由にしない）。保存するrunのretryでは、前の保存先を消さず、新しいrun_idの保存先を使う。
- 時間の上限：CAP_H＝ceil((1.3×T＋900＋S)/3,600)時間。TはTODO3と同じ式。S＝保存するrunでは8×120秒、それ以外は0【決定 2026-10-26 13:04、ユーザー。値は推測：1回の保存1.38 GBの書き込みとSHA-256の計算に余裕を見た値。実測はTODO2のB_fullの`save`の行の`seconds`。Claude Codeは値を変えず、報告で触れる】。48時間を超えたら止める。

## 12. 文書（このブランチに含める）
- `experiments/exp03_track3_baseline/todo/todo8.md`：今の下書きのまま入れる（中身を変えない。誤りを見つけたら変えずに報告する）。
- `experiments/exp03_track3_baseline/README.md`：TODO3の行の後にTODO8の行（「MuonWのbatch別K*（Dangらのbatchごとの調整値、調整後）。事前登録：[todo/todo8.md](todo/todo8.md)。実施の順は3→8→4→5」）を足し、TODO7の行を「曲線に使う調整後のrunで、各optimizerに対応した推定量を測り、実測の折れ曲がりと照合する（2026-10-26 長沼さんの返信で、1×の公開設定のrunだけから変更）」に改める（元の文は消さず、改定の注記を付ける）。
- `CLAUDE.md` 5節：TODO8の名前の例外（W&B group `exp03-step4-todo8`、run `exp03-step4-todo8_muonw_B<batch tokens>_K<steps>_j<jobid>`、`job_type`・ledgerのrole `step4_sweep`、spec 10-5、2026-10-26決定）。
- notebook：commitの日の`notebook/YYYY-MM-DD.md`に「TODO8: setup」の節（目的、変える変数、固定する条件、指標、完成の条件、費用、todo8.mdへのリンク）。
- commitしていない`todo/todo4.md`・`todo/todo5.md`・`specs/exp03/10-4_repro37_19.md`は、このブランチに含めない（作業ツリーに残したまま）。

## 13. 報告（チャットに出す）
1. 変えたファイルの一覧（パスと行数の増減）。
2. `pytest`の出力の全文（TODO2・3・8のテストを含む全部）。
3. `track3_sweep36.py`・`track3_sweep_common.py`のSHA-256と`git diff 8f0e6e6 -- <2つ>`が空であること。`git diff --no-index scripts/track3_sweep36.py scripts/track3_sweep36_tuned.py`の全文。`track3_tuned_hparams.py`の全文。
4. `DRY_RUN=1`の`round1`の表示（テストの中で置き換えた表示でよい）。
5. specと違う実装にした点、spec外で判断した点（なければ「なし」）。
6. CPUのテストでは確かめられないこと（保存の実際の時間、Oceanの空きの確かめ方、Bridges-2のsqueue・sacctの形など）。
7. `git status`と`git diff --stat main`。

## 14. 費用【todo8.md】
- 1回目：5本、見込み約11.5 SU（保存の時間は別）。上限の合計はCAP_Hから表示する。
- 見込み：約25〜35 SU。Oceanは保存で約55 GB。

## 15. 作業の順序と受け入れ条件
1. ブランチ`feat/10-5-todo8-tuned-muonw`を`main`（`a628faa`）から作る。todo8.mdとこのspecは作業ツリーに置いてある（まだcommitされていない）ので、そのまま含める。
2. 3→4→5→7→8→9→6→11→12の順に実装し、10のテストを書く。
3. 受け入れ条件：テストがすべて通る。TODO3の2つの学習のコードが`8f0e6e6`と同じ。TODO2・3のテストが変えずに通る。写しの差が4節の範囲だけ。13の報告。
4. commit・merge・pushはしない（チャットのレビューの後に、ユーザーが行う）。変更はブランチの作業ツリーに置いたままにする。

## 改定1（2026-10-26 14:09 EDT、ユーザー承認、1回目のrunの結果の前）：「0.6を初めて超える組」で途中の組が欠けたとき
- 理由：`scripts/track3_sweep_fit.py`のTODO8の部分は、r(b)の組を両方のbが同定された組だけで作り（342〜343行）、その中の最初の0.6超えを`first_above_0_6`にする（423行）。途中のbが打ち切り・未同定・当てはめ不能だと、欠けた組より後の組が「最初」と出る。todo8.mdの改定2で読み方を決めた（独立した確認の指摘S3）。
- 変えるもの（`track3_sweep_fit.py`のTODO8の部分だけ。TODO3の出力・挙動は変えない）：
  1. `todo8_border.json`の`primary`に`expected_pairs`（表の5つのbで隣り合う4組：1/4→1/2、1/2→1、1→2、2→4、小さい順）と`missing_pairs`（そのうちr(b)が出ていない組と、その理由〔どちらのbが打ち切り・未同定・当てはめ不能・途中か〕）を足す。
  2. `first_above_0_6`と`first_above_0_6_status`：4組を小さい順に見る。(i) 欠けた組に出会う前に、点推定が0.6を超える組に出会えば、その組で`"determined"`。(ii) 0.6を超える組に出会う前に欠けた組に出会えば、`null`で`"undetermined: missing pairs"`（後に0.6を超える出ている組があっても、どの組も超えなくても同じ）。(iii) 4組がすべて出ていて、どれも0.6を超えなければ、`null`で`"none_above"`。主の状態が`in_progress`のときは、値は参考（既存のとおり）。
  3. `first_above_0_6_among_available`：出ている組の中で0.6を超えた最初の組（参考、主の結果にしない）。
  4. 端末への表示（`main`の`print`）に`first_above_0_6_status`と`missing_pairs`を出す。
- テスト（`tests/test_todo8_sweep.py`に足す）：(a) 5つのbがすべて同定された例で、修正の前と同じ`first_above_0_6`になる。(b) 1/2×が未同定で1→2が0.6を超える例で、`first_above_0_6`が`null`、status が undetermined、`missing_pairs`に1/4→1/2と1/2→1、`among_available`が1→2。(c) 4×が打ち切りで、1/4→1/2〜1→2がどれも0.6以下の例で、`first_above_0_6`が`null`・statusがundetermined（2→4が欠けているので「どれも超えない」とは言えない）。(d) すべて出ていてどれも0.6以下の例で`none_above`。(e) 1/4→1/2が0.6を超え、後の組が欠けている例で`determined`（前に欠けた組がない）。
- 受け入れ条件：テストがすべて通る（TODO2・3のテストは変えずに通る）。`track3_sweep_fit.py`のTODO3の部分の出力が変わらない。学習のコード・計画・ledger・check・ジョブのスクリプトは変えない（実行中のジョブに関わるファイルに触れない）。

## 改定2（2026-10-26 16:05 EDT、ユーザー承認）：logを読むコードの不具合と、1回目の4本のledgerの判定し直し
- 事実【照合済】：1回目のjob 49883650〜49883653は、学習（`torchrun exit 0`）・保存・check（`exit 0`）が正常に終わったが、ledgerの`finish`が`status=failed`、`status_note`＝「the log cannot be read: line 408: a val_loss line before the first step:0 line」と判定し、ジョブがexit 1になった。原因：写し`track3_sweep36_tuned.py`がTrack 3のlogに書く1行`tuned_hparams: {…}`に`"dang_val_loss"`の文字が入り、`scripts/track3_log.py`の`parse`（80〜85行）が、`val_loss`を含み正しい形でない行を最初の`step:0`より前に見つけて`LogError`にした。4本のsummary.jsonの全桁の最終val loss、`hparams_match`（True）、checkの`pass`は正常。job 49883655（4×）は`scontrol hold`で待機のまま止めてある。
- 変えないもの：学習の写し、`track3_sweep_common.py`、設定の表（3つのSHA-256を変えない。投入前の確かめが通るため）、計画・当てはめ・check・ジョブ・投入のスクリプト、TODO1〜3の挙動と記録、結果のファイル。
- 変えるもの：
  1. `scripts/track3_log.py`の`parse`：区切り（`====`）の後で、`tuned_hparams: `（写しの`print0`が書く文字列そのもの、行の先頭）で始まる行は読み飛ばす（val lossの行として扱わない）。ほかの行の扱い（`val_loss`を含む形の違う行は`malformed`、`step:0`より前ならエラー）は変えない。
  2. `scripts/track3_sweep_ledger.py`に`recheck8`を足す：`python scripts/track3_sweep_ledger.py recheck8 --ledger-dir <dir> --job <jobid> --reason <text> [--dry-run]`。
     - 対象は次をすべて満たすTODO8のledgerだけ（満たさなければ何も書かずにexit 1）：`role=step4_sweep`かつ`wandb_group=exp03-step4-todo8`、`status=failed`、`status_note`が`the log cannot be read:`で始まる、`torchrun_exit_code=0`、`stopped_cap`が偽、`corrections`に同じ理由の記録がまだない。
     - `finish_path`と同じ手順（logの数、`track3_log.read`、`code_in_log_matches`、`trials_in_log`、`trial_status`、`final_step`・`final_val_loss`・`final_train_time_s`・`n_val_points`、`track3_log_path`・`track3_log_sha256`）で状態を判定し直す。`summary_values8`（`final_val_loss_full`、`hparams`、`hparams_match`など）も読み直す。start・end・経過時間・`torchrun_exit_code`・`stopped_cap`・保存の記録・GPUメモリの記録は変えない。
     - 元の値を消さない：判定し直す前の`status`、`status_note`、`final_step`、`final_val_loss`、`final_train_time_s`、`n_val_points`、`code_in_log_matches`、`trials_in_log`、`track3_log_path`、`track3_log_sha256`を、`corrections`（list、追記のみ）に`{"time", "commit"〔recheck8を走らせたリポジトリのHEAD〕, "reason", "before": {…}, "after": {…}}`として書く。`check_required`を通してから書く。
     - `--dry-run`：前と後の値を表示し、何も書かない。
     - W&B：書き込みに成功したら、そのrunにタグ`ledger_corrected`を付ける（既存の`add_wandb_tag`。失敗しても`recheck8`は失敗にしない。ledgerの`wandb_tags`などの既存の項目の扱いは`invalidate`に合わせる）。W&Bのrunは消さない、summaryは書き換えない。
  3. テスト（`tests/test_todo8_sweep.py`に足す）：(a) `tuned_hparams: {… "dang_val_loss": 3.31 …}`の行を`step:0`より前に含むlogが読め、val lossの点が正しく読めること。(b) その行がなく、`val_loss`を含む形の違う行が`step:0`より前にあるlogは、今までどおりエラーになること。(c) `recheck8`：今回と同じ形のfailedのledger（作り物）で、`status`が`complete`になり、`corrections`に前と後が残り、保存・時間・`torchrun_exit_code`が変わらないこと。(d) 対象外（`status`がcomplete、note が違う、`torchrun_exit_code`が0でない、TODO3のledger、2回目）では何も書かずにexit 1。(e) `--dry-run`で何も書かない。(f) `recheck8`の後のledgerで、計画のスクリプト（`--todo todo8`）がそのbatchを点として使うこと（全桁とlogの値の差が5×10⁻⁶以内であることを含む）。TODO1〜3のテストは変えずに全部通ること。
- 運用（ユーザーがBridges-2で行う。実装はしない）：mergeとpushの後、実行中のジョブがないことを確かめて`~/soap-cbs`でpull（4×のjob 49883655はholdで待機中。学習のコードの3つのSHA-256は変わらないので、release後に投入前の確かめが通り、ledgerには実際に走ったときのcommitが記録される）→4本に`recheck8 --dry-run`→表示を確かめて`recheck8`→`scontrol release 49883655`→`todo8_submit.sh next`のDRY_RUN。todo8.mdの「TODO8のすべてのジョブが終わるまでpullしない」に対する例外として、notebookとtodo8.mdの改定3に書く。

## 改定3（2026-10-27 10:01 EDT、ユーザー承認、結果の後）：TODO8の結果の図をコードで作る
結果の値・判定・記録は変えない。図は結果のファイルだけから作る（数値を手で書かない）。正式な図A（MuonH・KL-SOAP-Hと重ねる図）はTODO6で作る。これはTODO8の結果を、調整前（TODO3）と並べて示す図（todo8.md「結果の使い道」：TODO3の曲線は調整前として並べ、同じ図に描くなら凡例で区別する）。
- スクリプト：`experiments/exp03_track3_baseline/todo8_plot.py`（numpy・matplotlib、torchなし）。`python experiments/exp03_track3_baseline/todo8_plot.py [--kstar results/todo8_kstar.csv] [--border results/todo8_border.json] [--kstar3 results/todo3_kstar.csv] [--out figures/todo8_kstar.png]`。既定の出力は`figures/todo8_kstar.png`と同じ名前の`.pdf`。`todo3_plot.py`は変えない（定数や`batch_label`などをimportして使うのはよい）。
- 使う値：
  - 調整後（主）：`todo8_kstar.csv`で`state`が`identified`の行（K*、区間の下・上）。比rは`todo8_border.json`の`primary.r`（`pair`、`r`、`above_0_6`、`interval`）。
  - 調整前：`todo3_kstar.csv`で`state`が`identified`の行（K*、区間の下・上）。TODO3の比は使わない（図に書かない）。
  - 日付：`todo8_border.json`の`generated_at`。
  - 決まった値は、基準のbatch 524,288 tokens、理想の比0.5、目安0.6だけ。
- 止める（`STOP:`を出してexit 1）：`todo8_border.json`の`primary.status`が`done`でない。どちらかのファイルで`b`×524,288と`batch_tokens`が合わない。どちらかに1×の`identified`の行がない。`primary.r`の組の両方のbが調整後の点にない。`r＞0.6`と`above_0_6`が合わない。
- 図（英語、横に2つ、12.5×5.6 inch、dpi 150。背景・文字・補助・格子の色、上と右の枠線なし、フォントは`todo3_plot.py`と同じ）：
  - 全体の題（左寄せ）：「MuonW: steps to val loss 3.28 by batch size, with per-batch tuned settings (Dang et al.) and with one recipe for all batches (Track 3 #36)」。
  - 線の区別：
    - 調整後：`#2a78d6`、実線、塗りの丸、95%区間の誤差棒（`todo3_plot.py`と同じ太さ）。凡例「After per-batch tuning: Dang et al. values per batch (TODO8), 95% CI」。
    - 調整前：`#a3a29d`、点線（`:`）、白抜きの丸（`mfc`＝背景色）、細い誤差棒（lw 1.0、capsize 2）。凡例「Before: #36 public settings at every batch (TODO3), 95% CI」。
    - 完全なscalingの破線：`#52514e`、調整後の1×の点を通る傾き−1の線、`todo3_plot.py`と同じ範囲。凡例「Perfect scaling (2× batch → ½ steps), through tuned 1×」。
    - 重なりの順：調整前（zorder 2.5）の上に調整後（zorder 3）。
  - (a) 左、題「(a) Steps to val loss 3.28 and the ratio per batch doubling (tuned)」：x・yの軸、目盛り、軸の名前は`todo3_plot.py`の(a)と同じ。値のラベル（K*の整数、3桁区切り）は調整後の点にだけ付ける（オフセットは`todo3_plot.py`と同じ(8, 6)）。比のラベルも調整後の組にだけ付ける（位置は`todo3_plot.py`と同じ）：「×0.61」の形（小数2桁）で、点推定が0.6を超える比は`#eb6834`の太字。区間（`interval`）が0.6をまたぐ比は、後ろに「†」を付ける（例「×0.61†」）。左下の注記3行：「×: ratio of tuned K* when the batch doubles; perfect scaling = ×0.50.」「Orange: above ×0.60 (more than 20% above perfect scaling).」「†: its 95% interval spans ×0.60 (not determined within error).」。凡例は右上。
  - (b) 右、題「(b) Tokens to val loss 3.28 (fewer is more data-efficient)」：yはK*×batch tokens÷10⁹（線形、0から、上限は2つの曲線の区間の上端の最大値の約1.15倍）。両方の曲線を(a)と同じ区別で描く（凡例「After (TODO8), 95% CI」「Before (TODO3), 95% CI」）。破線は調整後の1×の値の水平線（凡例「Same tokens as tuned 1×」）。値のラベル（小数2桁＋「B」、オフセット(0, 20)、中央寄せ）は調整後の点にだけ付ける。凡例は右下。
  - 下の注記（小さめ、補助の色、左寄せ）：「Data: results/todo8_kstar.csv, todo8_border.json (exp03 TODO8, <generated_atの日付>) and results/todo3_kstar.csv (exp03 TODO3). K* from least squares of final val loss on ln K over runs of different length K (TODO8: 2 runs per batch). The settings changed as a set between the two curves, so the difference is not attributed to one setting.」。1行で図の幅に収まらないときは、2文目の前で2行に分ける（文字を6.5ptより小さくしない）。
  - 文字どうし、文字と線・点・誤差棒（調整前の曲線を含む）が重ならないこと（チャットのClaudeが画像で確かめる）。値・比のラベルの文字と、データの線・点・誤差棒とのすき間は、すべて8 px以上（150 dpi）。8 px未満の所があれば、位置を自分で決めずに報告する。
- テスト（`tests/test_todo8_sweep.py`に足す、CPU）：(a) コミット済みの`results/todo8_kstar.csv`・`todo8_border.json`・`todo3_kstar.csv`を入力に、PNGとPDFが一時ディレクトリにできること。(b) 比のラベルが`todo8_border.json`から「×0.50」「×0.54」「×0.61†」「×0.66」になり、橙色が「×0.61†」と「×0.66」だけ、「†」が「×0.61†」だけであること。(c) 止める条件のそれぞれ（作り物の入力）で`PlotError`になること。`todo3_plot.py`とそのテストは変えずに通ること。
- 図のファイル（PNGとPDF）は`figures/`に置いてcommitする（小さいファイル）。
- 作業の順序と受け入れ条件：ブランチ`feat/10-5r3-todo8-figure`を`main`（`4607ac9`）から作り、作業ツリーにあるこのspecの改定3をそのまま含める。テストがすべて通る。`todo3_plot.py`、学習のコード、計画・当てはめ・ledger・check・ジョブのスクリプト、結果のファイルは変えない。README.mdとnotebookはこのブランチでチャットのClaudeが直すので、触らない。commit・merge・pushはしない。報告：変えたファイルと行数、テストの結果、図のPNGの場所、文字のすき間が8 px未満の所（あれば）、spec外で判断したこと。
- 追記（2026-10-27、Claude Codeの1回目の報告と図の確認の後、ユーザー承認）：凡例とラベルの重なりを直す。数値・線・色・止める条件・テストの(a)〜(c)は変えない。
  1. (a)の凡例：右上のまま、文を短くし、順を調整後・調整前・完全なscalingにする：「After: per-batch tuned (TODO8)」「Before: #36 settings at all batches (TODO3)」「Perfect scaling (2× batch → ½ steps), through tuned 1×」。95%区間の説明は、左下の注記の1行目の末尾に「 Error bars: 95% CI.」を足して示す（注記は3行のまま）。
  2. (b)の凡例：文は変えず、順を調整後・調整前・水平線にする。
  3. ラベルの位置（ほかのラベルは変えない）：(a)の1/4×の値（「11,882」）は点の左下（ha right、va top、オフセット(−8, −6)）。(a)の比r(1/4)（「×0.50」）は線の下（ha right、va top、オフセット(−4, −10)）。(b)の1/4×と1/2×の値（「1.56B」「1.57B」）は点の下（中央寄せ、va top、オフセット(0, −12)）。(b)の4×の値（「2.68B」）はオフセット(0, 24)。
  4. 変えた後も、値・比のラベル（凡例の箱を含む）とデータの線・点・誤差棒とのすき間を測って報告する。8 px未満の所があれば、位置を自分で決めずに報告する。
  5. 追記の直し（2回目の報告の後、ユーザー承認）：1の「左下の注記の1行目の末尾に足す」をやめ、「Error bars: 95% CI.」を注記の4行目（最後の行）にする（注記は4行）。理由：1行目の末尾に足すと、完全なscalingの破線が「Error bars」を横切った（すき間−1.25 px）。短い行を一番下に置けば、破線から離れる。ほかは変えない。
  6. 図の文から「TODO」と記録番号（「#36」）を外す（2026-10-27 10:36 EDT、ユーザーの指示「グラフにTODOはいらない」。記録番号を外すのはメンターの指摘「記録番号では分からない。手法の名前で」による）。数値・線・色・ラベルの位置は変えない。
     - 全体の題：「MuonW: steps to val loss 3.28 by batch size, with per-batch tuned settings (Dang et al.) and with one setting for all batches (Track 3 public settings)」。
     - (a)の凡例：「After: per-batch tuned settings (Dang et al.)」「Before: Track 3 public settings at every batch」「Perfect scaling (2× batch → ½ steps), through tuned 1×」（順は変えない）。
     - (b)の凡例：「After (per-batch tuned), 95% CI」「Before (one setting for all), 95% CI」「Same tokens as tuned 1×」（順は変えない）。
     - 下の注記：「K* from least squares of final val loss on ln K over runs of different length K (tuned: <n> runs per batch; <generated_atの日付>). The settings changed as a set between the two curves, so the difference is not attributed to one setting.」（<n>は`todo8_kstar.csv`の`n_points`から、日付は`todo8_border.json`の`generated_at`から読む。ファイル名は図に書かない。1行に収まらなければ2文目の前で2行に分ける）。
     - 図の中に「TODO」「todo」「#36」の文字が残らないこと。どのファイルから作った図かは、スクリプトの説明（docstring）とtodo8.mdの結果の節に書く。
  7. 全体の題を短くする（2026-10-27 11:0x EDT、ユーザー承認。追記6の題は12 ptで図の幅を1 px超えたため）：「MuonW: steps to val loss 3.28 by batch size, per-batch tuned settings (Dang et al.) vs. one setting for all batches」。文字の大きさ12 ptと位置は変えない。外した「(Track 3 public settings)」は(a)の凡例に書いてある。追記6の題の文は、この文に置き換わる。
