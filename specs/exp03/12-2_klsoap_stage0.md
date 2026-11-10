# spec 12-2：流れK（KL-SOAP-H）の段階0のjob一式（run 1〜4、つながり、閉じたまま確かめる道具、判定、ledger・W&B）

- 作成：2026-10-30（流れKのチャットのClaude）。確定（11:2x EDT）：ユーザーが11:16 EDTに確認役2の指摘への推薦Q1（「判定できない」の後の走らせ直しは値によらない理由のときだけ1回）、Q2（run 3の許容を項目の種類ごとに）、Q3（外れたときに直した誤りはcommitしてから走らせ直す）を承認した【決定】。`$LOCAL`の大きさ（srunのjob 50039143）は結果待ちで、足りなければdetの部分だけを改定する。←下書き3（11:1x EDT）：ユーザーの依頼で、研究としての成り立ちと根拠の一次資料を、別の独立の確認役（agentId ac0db153208be06cc）が点検した。行番号の誤り（#19の483〜484行・476行）、引用、判断の印、言えることの範囲を直した。←下書き1（10:3x EDT）→下書き2（11:0x EDT）：独立の確認役（agentId af15924a495fd9336、K-i）のmust 4・should 12・minorを、チャットのClaudeがコードで確かめて入れた（M1：観測のコードの下の写しはsummaryが`finished=false`になる、M2：元のrunが欠けると許容が∞になる、M3：val lossの下限の浮動小数の比べ、M4：つながりの表の欠けた欄、S1〜S12）。判断K-a〜K-iは、ユーザーが2026-10-30 10:00 EDTに推薦のとおり承認した【決定】。下書き2で足した判断P1〜P4（8.4の5の歯止め0.1、9.4のmの尺度、`batch_sqsum`のクラス、run 1のinvalidの扱い）は、ユーザーが2026-10-30 10:37 EDTに承認した【決定】。
- 承認した判断（2026-10-30 10:00 EDT、ユーザー「K-a〜K-iに推薦のとおりでよい」）：
  - K-a：run 3の観測の保存（`track3_probe.py`の`s%06d.pt`）はnodeのローカルディスク（`$LOCAL`）に置き、比べる処理をjobの中で行う。Oceanには写しの保存だけを置く。写しの保存と観測の保存のビット照合もdetのjobの中で行う。jobの初めに`$LOCAL`の空きが140 GBより多いことを確かめ、足りなければ何も走らせずに止める（8節、12.3）。
  - K-b：run 3の差の定義（8.3）。K-c：つながりの比べ方（9.4）。K-d：閉じたまま確かめる道具の流れMとの違い（5節）。K-e：時間切れのときの`cbs_summary.json`（11節）。K-f：メモリとOOM（10.5）。K-g：run 4の形（3節）。K-h：名前・seed・費用（4節、6.3）。K-i：このspecとtodo10の段階0の節を、Claude Codeに渡す前に確認役1人でまとめて1回見る。実装のレビューは2人。
- 読んだもの：soap-cbs main `9047457`（spec 12-1と改定1・2、`track3_sweep19_tuned.py`・`track3_sweep19_cbs.py`・`track3_klsoap_composite.py`・`track3_klsoap_hparams.py`、`track3_probe.py`・`track3_probe_compare.py`、`track3_cbs_estimators.py`の`KLSums`・`klsoap_estimates`、CLAUDE.md、todo10）、流れMのspec 11-2（改定1・2）とtodo9の段階0の節（7〜166行）と、そのjobのファイル（形を写すため。流れMの結果は読んでいない）、`claude/mentor_messages.md`、Bridges-2の利用案内（PSC、node-local storage）。
- 決めたことの記録（claude.aiのプロジェクトの資料）：`claude/streamK_decisions_2026-10-29.md`（流れKの決定1〜8と改定R1〜R8。本文と改定が食い違うときは改定が優先）、`claude/streamK_scope_decision_2026-10-29.md`（2つの流れのあいだの決まり1〜12）、`claude/streamK_12-1_review_2026-10-30.md`、`claude/streamK_12-2_decisions_2026-10-30.md`（K-a〜K-i）。
- 事前登録：`experiments/exp03_track3_baseline/todo/todo10.md`の「段階0」の節（このspecと同じcommitに入る）。specと食い違ったら事前登録が正。食い違いに気づいたら止めて報告する。つながりの比べ方の表は事前登録にあり、このspecの9.4節はそれを写したもの。
- ブランチ：`feat/12-2-klsoap-stage0`（`origin/main` `9047457`から）。作業ツリーは`~/Documents/soap-cbs-klsoap`だけ。
- このspecと決定の記録・todo10・CLAUDE.mdが食い違ったら、実装を止めてチャットで聞く（CLAUDE.md 1節）。
- ラベル：CLAUDE.md 4.3と、【照合済】【計算】【推論】【推測】【判断】【未確認】【決定】【未決】。

## 0. 目的と範囲
- 目的：段階0の5つのjobの単位（run 1 `dang`、run 2 `rec19`、run 3 `det`、つながり`recheck`、run 4 `timing`。流れKの決定6と改定R5・R8）を、事前登録・ledger・W&B・判定つきで走らせる仕組みを作る。推定値を開かない決まり（流れKの決定7と改定R1〜R3、spec 12-1の改定2の(a)）を道具と手順で支える。
- 作るもの（どれも新しいファイル。既存のファイルは変えない。例外は11節の`scripts/track3_sweep19_cbs.py`の1か所と、14節のCLAUDE.md・notebook）：
  1. `scripts/track3_klsoap_ledger.py`（6節）
  2. `scripts/track3_klsoap_check.py`（7節）
  3. `scripts/track3_klsoap_blind_check.py`（5.1）
  4. `scripts/track3_klsoap_det_compare.py`（8節）
  5. `scripts/track3_klsoap_recheck.py`（9節）
  6. `scripts/track3_klsoap_s0_verdict.py`（10節）
  7. `scripts/upload_track3_klsoap_wandb.py`（5.4）
  8. `experiments/exp03_track3_baseline/todo10_s0_train.sbatch`・`todo10_s0_det.sbatch`・`todo10_s0_recheck.sbatch`・`todo10_s0_timing.sbatch`・`todo10_submit.sh`（12節）
  9. `tests/test_todo10_s0.py`（13節）
- 範囲に入らないもの：段階2・3のrunとそのspec、保存点からのprobe（段階2のH1・H2の推定）のjob、開いた後にW&Bへ推定値を送るrun、共有の3つのファイルの変更、流れMのファイルの変更、ジョブの投入。

## 1. 前提とする事実【照合済 2026-10-30、main `9047457`】
### 1.1 写しと部品（spec 12-1）
- SHA-256：`scripts/track3_sweep19_tuned.py` `33cd02e5b1256fa114151a49c9359656732f3475c3a66b6ad6f8257ad6053f72`、`scripts/track3_sweep19_cbs.py` `e3bdbf4ef7b7b7e9f4def0fee4e3363ea9a498572bd7f08fb4131b1a0d634a21`（11節で変わる）、`scripts/track3_klsoap_composite.py` `0348a005978db2f1c86ae15b0465df0452945c481f7f4ade25991786dc0e30cb`、`scripts/track3_klsoap_hparams.py` `faf7532600a69e51cdf4cb8768a16cd49cbcb21510ae86c1bc04029945659842`、#19（`third_party/modded_nanogpt/track3_19_klsoap_h.py`）`a3128b821d31f2ec22151ecd6312523f88a2bb4df35f6c18457cd546126f4d08`。
- 設定は`SWEEP_*`と`KLSOAPH_*`（未知はSystemExit）。seedは#19の環境変数`KL_SOAP_SEED`（写しも同じ行、既定1）。出力（`SWEEP_OUT`の下）：`metrics.jsonl`、`summary.json`、`hparams.json`、`cbs_events.jsonl`、`cbs_probe.jsonl`・`cbs_train.jsonl`・`cbs_unorm.jsonl`・`cbs_composite.jsonl`（使うときだけ）、`cbs_summary.json`。保存は`SWEEP_SAVE_DIR/step%06d.pt`（すべての状態、`Recorder.save`）と`step%06d_min.pt`（最小の組）。
- 開く・閉じるの区別はspec 12-1の6.8と改定2の(a)・(e)：閉じるのは`cbs_probe`・`cbs_train`・`cbs_unorm`・`cbs_composite`・`metrics.jsonl`（gradの行の`first_mb_sqsum`・`batch_sqsum`・`update_norm`）と保存ファイル。開いた出力で合成の点のstatusは`done`・`invalid`・`error`だけで、秒を持たない。
- 写しの`KLSOAPH`はparamsを大きさの降順に並べ替える（#19 275行）。stateの番号はこの順。
### 1.2 共有のファイル（変えない）
- `scripts/track3_sweep_common.py` `a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a`、`scripts/track3_cbs_estimators.py` `ca8270a9005133c328791791cd803d5a6bc7b55e2f50f1b4eb6609bf0a698551`、`scripts/track3_cbs_probe.py` `70503978f486d5286e4ff9b2c1cf641d767c39f13aa8fe4f6ea7071b0f161881`。
- `klsoap_estimates`の行列ごとの`num`（分散/d の和）・`sig`（h̄²/d の和）と変種I・Eは0以上の和。合成の`m`＝sig−num/Bは0の近くも負もありうる。`b_ph`・`k1`はm≤0でNone【照合済：`track3_cbs_estimators.py` 487〜530行】。
### 1.3 観測のコード（変えない）
- `scripts/track3_probe.py` `a7559b4830dc07681fda9c1e93ae5dd12c482820637a9ca6e8e08a661f319ca0`：`PROBE_TARGET`のコードをrunpyで走らせ、`PROBE_STEPS`（既定0,1,2,3,10,50,125,250）の各sで、全optimizerの全groupの全parameterと状態とgroupの設定を`PROBE_OUT/s%06d.pt`に保存し、`PROBE_STOP`（既定250）で止まる。`PROBE_OUT`は存在してはいけない。決定論のときは`PROBE_SEED`と`CUBLAS_WORKSPACE_CONFIG=:4096:8`が必須。
- `scripts/track3_probe_compare.py` `cfe97c4b249abd1d7c668888663e082ca0312602c2bf834816156739429c50b4`：2つのrunのディレクトリ（`probe/s*.pt`、`logs/*.txt`、新しいコードなら`sweep/metrics.jsonl`）をビット単位で比べる。`--check-records`つき。exitは合格0・不合格1・出力が既にある2。
### 1.4 大きさ【計算：流れKの決定5とR8。実測は段階0】
- 観測の保存とすべての状態の保存は1回約4.1〜4.25 GB（重み0.57、GG・Qの左右それぞれ1.19、exp_avg・exp_avg_sq各0.34、補助AdamWの状態）。s＝0は状態が空で約0.6 GB。最小の組は1回約2.10 GB。
- run 3の観測の保存は4本×(7×4.2＋0.6)≈約120 GB。Oceanの空き（約114 GB、2026-10-29 21:14 EDT）を超えるので、`$LOCAL`に置く（K-a）。
- `$LOCAL`：PSCの案内では、GPU nodeのnode-local storageは7.68 TB NVMe（V100のnodeの表）で、jobが終わると消える（「Once your job finishes, any files written to $LOCAL are inaccessible and deleted.」。案内には「The maximum amount of local space varies by node type」ともある）。H100のnodeとGPU-sharedのjobが使える量は、2026-10-30のsrunのjob（50039143）で確かめる【未確認：結果待ち】。
### 1.5 データ
- trainのshardは103個。予約は名前の順で95〜102番（83区画）。流れKの学習は0〜94番だけを読む（spec 12-1 6.2）。作業ディレクトリに`data/fineweb10B`のlinkを置く（流れMと同じ）。

## 2. 変えてはいけないもの【決定】
- 共有の3つのファイル（2つの流れのあいだの決まり3）。流れMのファイルすべて（`scripts/track3_sweep37_*.py`、`scripts/track3_muonh_*.py`、`scripts/upload_track3_muonh_wandb.py`、`tests/test_sweep37.py`、`tests/test_todo9_*.py`、`experiments/exp03_track3_baseline/todo9*`）。`third_party/`の全体。`scripts/track3_probe.py`・`track3_probe_compare.py`・`track3_ledger.py`・`track3_sweep_ledger.py`（importか実行だけ）。spec 12-1で作ったファイルのうち、`track3_sweep19_tuned.py`・`track3_klsoap_hparams.py`・`track3_klsoap_composite.py`。ほかの既存のscripts・sbatch・tests、既存のledger・保存ファイル・W&Bのrun・結果のファイル。既存のテストは変えずに全部通る。
- `track3_sweep19_cbs.py`は11節の変更だけ。

## 3. runの表（段階0）【流れKの決定6、改定R5・R8、K-g】
| role | 何か | コード | 設定 | job | 保存 |
|---|---|---|---|---|---|
| `dang` | run 1 | 写し | `KLSOAPH_SETTING=dang`、`SWEEP_BATCH_TOKENS=524288`、`SWEEP_TRAIN_STEPS=3250`、`SWEEP_RECORD=1`、`KLSOAPH_PROBE=grid`、`KLSOAPH_TRAIN_CBS=grid`、`KLSOAPH_CBS_DETERMINISM=keep`、`KLSOAPH_SAVE=min`、`KL_SOAP_SEED=1`、通常のモード | train | 8点（`track3_klsoap_hparams.save_steps(3250)`＝407、813、1,219、1,625、2,032、2,438、2,844、3,250）の最小の組を`$PROJECT/checkpoints/<run_id>/`へ |
| `rec19` | run 2 | 写し | `KLSOAPH_SETTING=rec19`、B＝524,288、`SWEEP_TRAIN_STEPS=3125`、`SWEEP_RECORD=1`（gradの行は閉じる、R1）、`KLSOAPH_PROBE=off`、`KLSOAPH_TRAIN_CBS=off`、`KL_SOAP_SEED=7`、通常のモード | train | なし |
| `det-orig1`・`det-orig2`・`det-orig3` | run 3 | #19を`track3_probe.py`の下で | `PROBE_DETERMINISTIC=1`、`PROBE_SEED=1`、`PROBE_STEPS`・`PROBE_STOP`は既定、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`KL_SOAP_SEED=1` | det | 観測の保存（s＝0,1,2,3,10,50,125,250）を`$LOCAL`へ |
| `det-copy` | run 3 | 写しを`track3_probe.py`の下で | det-origと同じ観測の設定に加え、`KLSOAPH_SETTING=rec19`、B＝524,288、`SWEEP_TRAIN_STEPS=3125`（R5の(b)）、`SWEEP_RECORD=1`、`KLSOAPH_PROBE=steps`、`KLSOAPH_TRAIN_CBS=steps`、`KLSOAPH_CBS_STEPS=1,2,125`（R5の(a)）、`KLSOAPH_CBS_DETERMINISM=keep`、`SWEEP_SAVE_STEPS=1,2,125`、`KLSOAPH_SAVE=both` | det | 観測の保存を`$LOCAL`へ。写しの保存（s＝1・2・125のすべての状態と最小の組）を`<run dir>/ckpt`（Ocean）へ |
| `recheck` | つながり | `track3_klsoap_recheck.py` | det-copyの写しの保存と記録を読む。det-copyと同じ決定論の設定 | recheck | なし |
| `timing` | run 4 | 写し | 1つのjobで1/4×（`dang`、131,072）→1/2×（`dang_interp`、262,144）→2×（`dang`、1,048,576）→4×（`dang`、2,097,152）を順に。各`SWEEP_TRAIN_STEPS=100`、`SWEEP_RECORD=0`、`KLSOAPH_PROBE=steps`、`KLSOAPH_TRAIN_CBS=steps`、`KLSOAPH_CBS_STEPS=20,40,60,80`、`KLSOAPH_CBS_DETERMINISM=keep`、`KL_SOAP_SEED=1`、通常のモード | timing | なし |
- 1つのjobに1つのunit。detのjobは4つのrole（det-orig1→det-copy→det-orig2→det-orig3の順。det-orig1が完走しなければ止める〔12.3〕。各roleのledgerは別に閉じる）。各roleは自分の`TORCHINDUCTOR_CACHE_DIR`・`TRITON_CACHE_DIR`を作業ディレクトリの中に持ち、空のキャッシュから始める（流れMのdetと同じ。2本目以降だけが温まったキャッシュを使うことを避ける。独立の確認役2のm9）。timingのjobは4つのrun（各batchで1つのledger。前が失敗しても次へ進む）。
- seed【K-h】：run 1は1（#19の既定を明示）、run 2は7（公開の6本のseed 1〜6と初期値を分ける。決定6）、det・timingは1。sbatchは`KL_SOAP_SEED`を必ず明示して渡し、投入したshellの値を使わない。
- run 4の100 stepのLRのscheduleはK＝100で下がる（記録の秒とメモリには効かない【推論】）。lossは使わない。
- dang・rec19・det・timingは同時に投入し、recheckはdetの終わりを待つ（12.5）。detが不合格なら、ユーザーがdang・rec19をscancelする（timingは止めない：判定に使わず、時間とメモリだけを測るため）。

## 4. 名前と場所【K-h。CLAUDE.md 5節・10節に14節の行を足す】
- W&Bのgroup `exp03-step5-klsoap-s0`。run_id＝`exp03-step5-klsoap-s0_<role>_B<batch tokens>_K<steps>_j<jobid>`（recheckのB・Kは親のdet-copyの値。timingは各batchとK＝100）。64文字以内であることをテストで確かめる。
- `job_type`とledgerのroleは、dang・rec19が`step5_klsoap_s0`、ほかは`step5_klsoap_s0_<role>`（`-`は`_`）。ledgerのmethodは、dangとtimingの1/4×・2×・4×が`klsoaph_dang_tuned`、timingの1/2×が`klsoaph_dang_interp`、rec19・det-orig1〜3・det-copy・recheckが`klsoaph19`。
- job名は`exp03-todo10-s0-<unit>`（unit：dang、rec19、det、recheck、timing）。作業ディレクトリは`$PROJECT/runs/exp03/<job名>_j<jobid>/<role>/`（timingは`<role>_B<batch>/`）、ledgerは`$PROJECT/ledger/runs/<run_id>.json`。
- Bridges-2の作業ツリーは`~/soap-cbs-klsoap`だけ。`todo10_submit.sh`とsbatchの両方が、`git rev-parse --show-toplevel`と`$HOME/soap-cbs-klsoap`の`pwd -P`を比べ、違えば止まる。jobが走っているか待っているあいだはpullしない（2つの流れのあいだの決まり5）。
- 切り分けのために同じ設定をもう1回走らせるときは、新しいjobidで同じroleのrun_idになる（`--retry-of <jobid>`、6節）。

## 5. 推定値を開かない決まりの道具（流れKの決定7、改定R1〜R3、spec 12-1の改定2、K-d）
### 5.1 `scripts/track3_klsoap_blind_check.py <SWEEP_OUT> --out <json> [--expect-steps <s,...>] [--probe-meta <probe_meta.json>]`
- 読むもの：`cbs_events.jsonl`、`cbs_probe.jsonl`・`cbs_train.jsonl`・`cbs_unorm.jsonl`・`cbs_composite.jsonl`（あれば）、`cbs_summary.json`（なければ「summaryなし」として`cbs_events.jsonl`から数え直す。11節）、`metrics.jsonl`。
- 書くもの：`--out`のjson、`<SWEEP_OUT>/metrics_open.jsonl`、`<SWEEP_OUT>/cbs_events_open.jsonl`、`<SWEEP_OUT>/cbs_summary_open.json`（5.2）。
- 出してよいもの（consoleとjsonに、これだけ）：
  - 点ごと：kind、step、tokens、m、区画の番号、開いた形のstatus（`ok`・`invalid`・`error`。合成の点は`done`・`invalid`・`error`）、statusが`invalid`か`error`の点だけ`reason`・`error`の種類（最初の`:`より前の文字列）、秒（probe・学習の小分け・`unorm`の行の秒。合成の秒は出さない）、`first_call`の印、GPUメモリ（`cbs_events`の値）、72行列の‖W_l‖_Fの最初からの相対差の最大、LRの倍率（≥0.1か）。
  - 形の確かめ（はい／いいえだけ）：(a) probe・学習の小分けの行の`matrices`の`num`・`sig`・`num_I`・`sig_I`・`num_E`・`sig_E`がすべて有限で0以上で72個、(b) `estimates.variants`のP・I・Eの`num`・`sig`が有限で0以上、(c) `cbs_unorm`の行のp_norm・u_norm・c_lがすべて有限で正で72個（R2）、(d) 合成の行に`main`・`variants`・`description`があり、`main.variants.<v>.num`・`sig`が有限で0以上、`main.weights`が72個で有限で正。分母m、𝔅、K1、`note`、Algorithm 1の値・status・reasonは、有限か・Noneかも含めて一切見ない（符号で変わるため。spec 12-1の改定2の(a)）。
  - run全体：kindごと・開いた形のstatusごとの点の数、計画した点の一覧（`cbs_summary.json`か、なければ`cbs_events.jsonl`）、`--expect-steps`の各sで、probe・学習の小分け・`unorm`・合成の行が揃い開いた形のstatusが`ok`（合成は`done`）か、`metrics.jsonl`の行の種類ごとの数、summaryがあるか・`finished`か、`errors`の数と種類。
- 判定（exit）と`gate_ok`：
  - `gate_ok`：statusが`invalid`・`error`の点がない、`--expect-steps`がすべて揃う、計画にある点の行が欠けていない、形の確かめ(a)〜(d)がすべてはい、`errors`が0、読めない行がない、summaryがあり`finished`が真。ただし観測のコードの下のrun（det-copy）では`--probe-meta`を与え、`probe_meta.json`の`stopped_at`が`stop`（250）と同じで、summaryがあり`terminated`の欄がなければ、`finished`が偽でもよい（M1【照合済】：`track3_probe.py`はs＝`PROBE_STOP`で`SystemExit(0)`を投げ〔174〜178行〕、写しの`hooks.finish()`が呼ばれず、atexitが`finished=false`で書く〔`track3_sweep19_cbs.py` 908〜922行〕）。
  - exit：0＝`gate_ok`、1＝そうでない（理由の種類を出す）、2＝読めない・形が違う・想定外の例外（例外の型だけを出す）。
- 出してはいけないもの：上以外の値。`reason`・`error`・`errors`・`note`・`reasons`の本文、推定値、p_norm・u_norm・c_l、radialの値、Algorithm 1、gradの2乗和と`update_norm`。
- 符号を出さないことの確かめ（13節の4）：合成の主の分母mだけを正と負で変えた2つの作り物の記録で、blind_checkの出力（json・console・3つの開いたファイル）が、秒の欄を除いてバイト単位で同じになる。
### 5.2 開いたファイルと閉じたファイル
- `metrics_open.jsonl`：`metrics.jsonl`からgradの行の`first_mb_sqsum`・`batch_sqsum`・`update_norm`を除いた写し（ほかの行と欄はそのまま）。
- `cbs_events_open.jsonl`：`cbs_events.jsonl`の各行から、`error`・`collector_error`・`w_frob_error`の本文を種類（最初の`:`より前）に置き換えた写し。行のkindごとの欄はspec 12-1の改定2の(b)の許可リストに入っていること（入っていなければexit 2）。
- `cbs_summary_open.json`：`cbs_summary.json`の`errors`を、種類ごとの数（`{type: count}`）に置き換えた写し。ほかの欄は改定2の(b)の許可リストに、11節の`terminated`を足したもの。
- jobの終わりに、`cbs_probe.jsonl`・`cbs_train.jsonl`・`cbs_unorm.jsonl`・`cbs_composite.jsonl`・`metrics.jsonl`・`cbs_events.jsonl`・`cbs_summary.json`（とrecheckの計算し直しの行）を`<run dir>/closed.tgz`にまとめ（元のファイルも残す）、SHA-256をledgerの`closed_sha256`に書く。`cbs_events.jsonl`と`cbs_summary.json`は開いてよいファイルだが、例外の本文を含みうるので、元はBridges-2と`closed.tgz`だけに置き、外へは5.1の開いた写しを出す【K-d】。
- 保存ファイル（`step%06d.pt`、`step%06d_min.pt`、観測の`s%06d.pt`）は閉じる（spec 12-1の改定2の(e)）。W&Bには送らない。ledgerにはパス・bytes・SHA-256だけを書く。
- Macへの写しは、`closed.tgz`（展開しない）、5.1の出力と3つの開いたファイル、`summary.json`、`hparams.json`、Track 3のlog、`check.json`、判定の出力。
- 開く手順と記録はtodo10（流れKの決定7の4・5、改定R3）。開いた後にW&Bへ推定値を送るrunの名前は`<run_id>-cbs`（`job_type`は`<role>_cbs`）。実装は後のspec。
### 5.3 ledgerに書かない欄
- ledgerには推定値・p_norm・u_norm・c_l・radial・Algorithm 1・gradの2乗和・`update_norm`・`reason`・`error`・`errors`の本文を写さない（W&Bのconfigに送られるため）。`reason`・`error`は種類だけを写す。書くたびに、閉じた欄の名前（`CLOSED_KEYS`）がどの深さにもないことを確かめる（流れMと同じ）。
### 5.4 `scripts/upload_track3_klsoap_wandb.py <ledger> [--attach f]`
- `upload_track3_muonh_wandb.py`と同じ決まり（1 run＝1 W&Bのrun、id・name＝run_id、group・job_typeはledgerから、`wandb_status=ok`なら送り直さない、失敗はledgerに書きjobを失敗させない、configを送る前に`CLOSED_KEYS`がないことを確かめる）。
- history：`metrics_open.jsonl`のevalの行（val_loss、tokens、train_time）、lrの行（`lr/<group>`）、gradの行の`train_loss_first_mb`・`train_loss_batch`・`tokens`。`update_norm`は送らない（流れMとの違い）。
- Artifact：Track 3のlog、`metrics_open.jsonl`、`summary.json`、`hparams.json`、`cbs_summary_open.json`、`cbs_events_open.jsonl`、`pip_freeze.txt`、5.1の出力、`check.json`、`--attach`のファイル（比べた結果、recheckの出力。推定値を含まないものだけ）。`metrics.jsonl`・`cbs_*.jsonl`（`_open`でないもの）・`cbs_summary.json`・`closed.tgz`・保存ファイルは送らない（許可リストで送り、テストで確かめる）。
- summary：最終val loss、消費token、捨てたtoken、status、`closed_sha256`。

## 6. ledger：`scripts/track3_klsoap_ledger.py`
- `track3_muonh_ledger.py`の形を写す（importしない。流れMの変更が流れKに入らないように）。`track3_ledger.py`と`track3_sweep_ledger.py`の部品はimportして使う（どちらも変えない）。recheckのledgerは`track3_muonh_ledger.py`のrecheckの扱いを写す（Track 3のlogがないので`finish_path`を使わない）。
- 定数：`GROUP_S0`、roleとunitとmethodの表（4節）、run_idの正規表現（roleは`dang|rec19|det-orig1|det-orig2|det-orig3|det-copy|recheck|timing`）、`CODE_FILES`（写し、`track3_sweep_common.py`、`track3_klsoap_hparams.py`、`track3_sweep19_cbs.py`、`track3_klsoap_composite.py`、`track3_cbs_probe.py`、`track3_cbs_estimators.py`、#19、`track3_probe.py`、`track3_probe_compare.py`、`track3_klsoap_det_compare.py`、`track3_klsoap_recheck.py`、`track3_klsoap_blind_check.py`）、`RECORDED_FILES`（ledger、check、verdict、uploader：記録だけで照合しない）、`CLOSED_KEYS`（5.3。既存の欄の名前と、この節の結果の欄・recheckとdet_compareの要約の欄の名前とぶつからないことをテストで確かめる。流れMの`ns`の教訓）、`CLOSED_FILES`（5.2）。
- コマンド：`run-id`、`cap-h`、`save-steps`、`precheck`、`start`、`finish`、`record`、`close`、`latest`、`invalidate`、`add-note`（流れMと同じ意味）。
- `start`：protocol 13.2の必須の欄（`check_required`）に加えて、`todo`＝`todo10`、`stage`＝`s0`、`role_name`、`check`＝role、`mode`＝`prod`か`det`、`setting`、表の行、`klsoaph_config`、`sweep_config`、`KL_SOAP_SEED`、保存のstep、コードのSHA-256（`CODE_FILES`と`RECORDED_FILES`）、データのmanifest、予約shardの番号とヘッダのtoken数、`estimated_gpu_hours`、`hard_gpu_hour_cap`、`retry_of`。detのroleは`$LOCAL`のパスとそのdfの空き（12.3）。sbatchが渡す環境変数がroleの表（3節）と違えば拒む（detの`PROBE_OUT`は`$LOCAL`の下のパス）。detのjobのdet-copy・det-orig2・det-orig3のstartは、前のroleのcompleteを要しない（流れMの`start_record`はdet-copyのstartにdet-origのcompleteを要したが、流れKではdet-orig1がcompleteでなければjobがそこで止まる。12.3）。
- `precheck`：流れMと同じ（段階0のinvalidでないledgerとコードのSHA-256がすべて一致、同じunitのcompleteがない、failed・stoppedが残っていれば`--retry-of`がその最も新しい回を指す、`--diagnostic`は判定に数えない）。detのunitでは加えて（todo10の規則3b）：前のdetのjobの比べた結果が`undetermined`で`undetermined_kind`が`incomplete`なら、`--retry-of <そのjob>`で1回だけ投入を認める（診断でないdetのjobが2つ目までの間だけ）。`value`なら、`--diagnostic`のほかは断る。比べた結果が`pass`・`fail`なら断る（`fail`の後は止める）。判定の道具は、診断でない最も新しいdetのjobだけを使い、前の回も一覧に出す。recheckは、親（det-copyの最も新しいもの）がcompleteで、detの比べた結果（8節）の`verdict`が`pass`で`own_vs_obs`が`pass`で、det-copyのblind_check（`--expect-steps 1,2,125`）の`gate_ok`が真であること（`--no-parent`で親を見ない形も流れMと同じ）。
- `finish`：学習とdetのrunは`finish_path`で、Track 3のlogと保存と終わり方からstatusを決める（complete・failed・stopped）。7節・5.1・8節・9節の結果は、statusに混ぜずに別の欄（`check_exit`、`blind_exit`、`blind_gate_ok`、`compare_verdict`、`compare_mode`、`own_vs_obs`、`recheck_verdict`、`recheck_stop_kind`）に書く。`consumed_tokens`は写しの`summary.json`の実際の値（completeならK×B、detのrunは止まったstep×B、それ以外はnull。流れMの改定2の8）。
- `cap-h`【K-h】：見積もりT（秒）からceil((1.3T＋900)/3,600)時間（流れMの決定16の4と同じ式）。1 stepの時間は2.5秒（1×）の見込み【推測：`experiments/archive_2026-10/10-4_repro37_19.md` 30行、公開logの1 stepの中央値351 ms×#36の1枚と8枚の比1.10/0.155。計画（`claude/overall_plan_2026-10-27.md`の段階0）は315 msと書いており、どちらかの誤記。315 msなら約2.2秒で、上限は同じかより余裕がある】、probe 1回は90秒【推測】。
  | unit | T | 上限（時間） | 上限SU |
  |---|---|---|---|
  | dang | 学習3,250×2.5秒≈135分＋probe 25×90秒≈38分＋学習の小分け25×15秒≈6分＋評価・保存・起動≈14分≈193分 | 5 | 10 |
  | rec19 | 3,125×2.5秒≈130分＋評価・起動≈13分≈143分 | 4 | 8 |
  | det | 4本×250 step×2.5秒×1.3（決定論の遅れ【推測】）≈54分＋compile 4×5分＋写しの3点のprobeと記録≈5分＋保存と比べる処理（3回の比べで約190 GB、det_compareで約130 GBを読む）≈30分≈110分 | 3 | 6 |
  | recheck | 3点の計算し直し（保存の読み込み、probe、学習の小分け、u_norm）≈20分 | 1 | 2 |
  | timing | 4つのbatchの100 step（2.5秒×B/512K）≈28分＋probe 16×90秒≈24分＋compile 4×5分＋起動≈10分≈82分（1/4×・1/2×では行列の前処理の秒がbatchによらず、比例より遅くなりうるので3時間【K-h】） | 3 | 6 |
  - 計画の上限は合計16時間・32 SU。見込みは約18 SU【推測】。retry・切り分けの2回目を含めた段階0の上限は40 SU（submitが止める値。流れKの決定6の上限案25 SUから上げた【K-h】）。

## 7. 確かめ：`scripts/track3_klsoap_check.py <SWEEP_OUT> --setting <setting> --ledger <ledger> [--timing]`
- `track3_muonh_check.py`と同じ確かめ（評価のstep、tokens＝step×B、val lossが有限、消費token＝K×B、保存の行・ファイル・SHA-256）に加えて：
  - lrの行が毎stepちょうど1行で、groupごとに`initial_lr`×（#19の`set_hparams`の式で、そのgroupの`cooldown_frac`を使った倍率）と`==`で一致する。groupの名前は`track3_sweep_common.group_names`のとおり`adamw0_g0`〜`adamw0_g2`と`klsoaph1_g0`〜`klsoaph4_g0`（同じclassのoptimizerが複数あるので番号がつく。S7【照合済：271〜279行】）。W&Bの`lr/<group>`も同じ名前。
  - 設定の照合（改定R5の(d)）：`hparams.json`のsettingと表の行が`track3_klsoap_hparams.hparams(setting, B)`と一致し、optimizerごと・groupごとのlr・betas・eps・weight_decay・beta1・beta2・shampoo_beta・cooldown_fracが表の値と一致し、Track 3のlogの設定の行（spec 12-1のD6）の値も表と一致する。表・Hooks・合成のSHA-256がledgerと一致する。
  - 保存：dangは8点の`save_min`の行（`cbs_events`）とファイルとSHA-256、det-copyは3点の`save`（`metrics.jsonl`）と`save_min`。
- det-copy（`--setting rec19 --det <probe_meta.json>`、S6）：Kまでの確かめの代わりに、評価が0・1・2・125・250、lrの行が0〜250の毎step、`save`と`save_min`が1・2・125、消費tokenはledgerの`probe_stopped_at`×B（流れMの改定2の8）、groupの設定と表の照合は同じ。
- `--timing <console.txt>`（run 4）：1 stepの時間の中央値と上側の分位（90%）。stepごとの`train_time`は#19の483〜484行の`print0(..., console=True, log=False)`でconsoleにだけ出る（S12【照合済】）ので、timingのsbatchがrunごとのconsoleを`<run dir>/console.txt`に残し、その差から、最初の10 step、CBSの点のstepとその直後のstep、評価のstepを除いて求める。probeの秒の中央値（`first_call`を除く）と1回目の秒、学習の小分けの秒の中央値、GPUメモリの最大（`cbs_events`の`max_allocated`。`gpu_memory.csv`は記録だけ）。
- gradの行は数と欄の有無だけを見る（値は出さない）。exit：0（合格）か1（不合格）。出力はjson。
### 7.1 止める条件（CLAUDE.md 8節）
- NaN・Infのloss、写しのSystemExit（予約shard、区画、設定）、保存のSHA-256の不一致、データの重なり：その場で止め、ledgerをfailedかstoppedにする。
- probe・学習の小分け・`unorm`・合成のinvalid・errorは止める条件ではない（記録して学習を続ける、spec 12-1）。数と種類はblind_checkが出す。扱いはtodo10の段階0の節。

## 8. run 3の比べ方：`scripts/track3_klsoap_det_compare.py <det job dir> --out <json>`（流れKの決定6の3、改定R5、K-a・K-b）
### 8.1 入力
- 4つのroleのディレクトリ（`<det job dir>/<role>/`。`logs/*.txt`、`probe`（`$LOCAL`の観測の保存へのsymbolic link）、det-copyは`sweep/`と`ckpt/`）。jobの中で走らせる（観測の保存はjobの終わりに消えるため）。
### 8.2 手順と出力
1. ビット単位の比べ：`track3_probe_compare.py`を変えずに、(det-orig1, det-copy)を`--check-records`つきで、(det-orig1, det-orig2)と(det-orig1, det-orig3)をなしで走らせる（出力のjsonは`<det job dir>/compare_*.json`、Ocean）。exit 2以上はjobの失敗。(det-orig1, det-copy)の比べと5の`own_vs_obs`は、det-copyのrunの直後、det-orig2を始める前に行い、結果をOceanに書く（S8：時間切れで後の処理が切れても、観測の保存が消える前に要る結果を残すため）。
2. 相対差（8.3）：各sで、(det-copy, det-orig1)、(det-orig2, det-orig1)、(det-orig3, det-orig1)の最大の相対差D_sと、項目の種類（parameter、`exp_avg`、`exp_avg_sq`、`Q`・`GG`・`eigen_sqrt_inv`、補助AdamWの状態）ごとの最大。値は出してよい（推定値ではなく、学習の状態の再現の差）。jsonに出す欄は許可リストで決める（D_s、種類ごとの最大、最大の項目の場所〔optimizer・group・parameterの番号、形、key〕。max\|b\|やtensorの値は出さない）。
3. val loss：step 0・125・250の5桁の値（Track 3のlog）。
4. s＝0のgroupの設定（paramsを除く全key）がdet-copyとdet-orig1で同じ（1の比べに含まれる）。
5. 写しの保存と観測の保存のビット照合（`own_vs_obs`。流れMではrecheckで行ったもの）：det-copyの`ckpt/step%06d.pt`（s＝1・2・125）のmodelの全parameterとKLSOAPH・補助AdamWの全状態が、det-copyの観測の保存`s%06d.pt`の同じtensorとビット単位で同じ。対応はparameterの名前と形（KLSOAPHの並べ替え〔#19 275行〕を当てた順で、形が一致することを確かめる）。最小の組`step%06d_min.pt`の重み・Q・exp_avg_sq・stepも、すべての状態の同じtensorとビット単位で同じ。
6. 判定（8.4）と、`verdict`（`pass`・`fail`・`undetermined`）、`mode`（`bitwise`・`tolerance`）、`own_vs_obs`（`pass`・`fail`）、各sのD_sと閾値、val lossの差、`--check-records`の結果をjsonに書く。exit：0（判定が出た。passでもfailでも）、2（入力が足りない・形が違う）。
### 8.3 相対差の定義【K-b】
- 2つの保存の同じ項目（optimizer、group、parameter、状態のkey。`Q`・`GG`・`eigen_sqrt_inv`のlistは要素ごと）のtensor a（比べる側）・b（det-orig1）について、d＝max|a−b|÷max|b|（max|b|＝0ならmax|a−b|）。float64で計算する。形・dtype・keyの集合が違えばd＝∞。数（`step`、`shampoo_beta`など）は`==`でなければd＝∞。どちらかにNaN・Infがあれば、ビット単位で同じでない限りd＝∞。
- D_s＝そのsの全項目のdの最大。
- 理由：要素ごとの相対差は0に近い要素で発散する。Frobeniusの相対差は大きなtensorの中の局所の違いを薄める。最大値どうしの比は発散せず、局所の違いも捕まえる。
### 8.4 判定（改定R5。結果を見る前に固定。todo10の段階0の節の規則1〜4と同じ）
1. (det-orig1, det-copy)が`track3_probe_compare.py --check-records`で合格（全sでビット単位で同じ、s＝0のgroupの設定が同じ、step 0・125・250のval lossの5桁が同じ、記録と保存が窓の中）なら合格（`mode`＝`bitwise`）。
2. 1が不合格で、(det-orig1, det-orig2)と(det-orig1, det-orig3)がどちらもビット単位で合格なら不合格（#19は決定論で再現するのに、写しが違う）。
3. 1が不合格で、元どうしのどちらかがビット単位で一致しないなら、許容による判定（`mode`＝`tolerance`）：各s（0,1,2,3,10,50,125,250）と項目の各種類τ（parameter、`exp_avg`、`exp_avg_sq`、`Q`・`GG`・`eigen_sqrt_inv`、補助AdamWの状態）でD_s,τ(det-copy, det-orig1)≤2×max(D_s,τ(det-orig2, det-orig1), D_s,τ(det-orig3, det-orig1))【決定 2026-10-30 11:16 EDT、ユーザー（Q2）。D_s,τは8.3のdを種類τの項目だけでとった最大。全項目の最大D_sは記録】、s＝0のgroupの設定が同じ、step 0・125・250のval lossが6の条件を満たす、`--check-records`の記録と保存の条件が合格、のすべてで合格（4・5の`undetermined`を除く）。結果は「元どうしの揺れの範囲」と書く。
4. 使えるrunの条件（M2）：閾値に使う元のrunは、completeで、観測の保存が8点そろい、`probe_meta.json`の`stopped_at`が250のものだけ。det-orig1がそうでなければ、判定は`undetermined`（判定できない）。3の場合で、det-orig2・det-orig3のどちらかがそうでないか、元どうしのD_sが有限でないsがあれば、`undetermined`。`undetermined`はrun 3の不合格と同じく段階2に進まない。jsonに`undetermined_kind`（`incomplete`：元のrunが完走しない・保存が欠ける、`value`：歯止め0.1・元どうしのD_sが有限でない）を出す。その後の扱いはtodo10の規則3b【決定 2026-10-30 11:16 EDT、ユーザー（Q1）】：`incomplete`ならdetのjobを1回だけ4本すべて走らせ直し、判定には2回目だけを使う（1回目は報告に残す）。`value`なら走らせ直さない（診断の2回目は判定に数えない）。`undetermined`のあいだrun 1・2は止めない。
5. 歯止め【決定 2026-10-30 10:37 EDT、P1。11:16 EDTに種類ごとに改めた（Q2）】：3の場合で、あるsと種類τの閾値2×max(D_s,τ(元2, 元1), D_s,τ(元3, 元1))が0.1を超えたら、`undetermined`とする（元どうしの違いが丸めの大きさを大きく超え、写しの違いを見分けられないため【判断】。3072×768の行列のGGの左側は階数が768以下で、残りの2,304次元は`eigh`の退化した空間になり、`Q`が元どうしでO(1)違いうる【推論、確認役】）。種類ごとの最大は記録する。
6. 比べるval lossは、Track 3のlogの5桁の文字列を1×10⁻⁵を単位とする整数にして比べる（M3：浮動小数の差では、最後の桁が1違う組の多くが`≤1×10⁻⁵`にならない【計算、確認役】）。3の条件は\|Δ写し\|≤max(2×max(\|Δ元2\|, \|Δ元3\|), 1)（単位は1×10⁻⁵）。
7. `own_vs_obs`はrun 3の合否に入れない。不合格なら、写しの保存の作りを直すまで、つながりと、保存を使う段階2のrunに進まない（10節）。
8. det_compareが出すのは`verdict`（`pass`・`fail`・`undetermined`）と`mode`。run 3の最終の判定（10節）は、これにdet-copyのblind_checkの`gate_ok`（todo10の規則5）を足す。

## 9. つながり：`scripts/track3_klsoap_recheck.py`（流れKの決定6のつながり、決定5の2、K-c）
### 9.1 入力と環境
- 入力：det-copyの写しの保存（`ckpt/step000001.pt`・`step000002.pt`・`step000125.pt`と`_min`）、det-copyの`cbs_probe.jsonl`・`cbs_train.jsonl`・`cbs_unorm.jsonl`・`cbs_composite.jsonl`・`cbs_events.jsonl`・`metrics.jsonl`、det-copyのledger、detの比べた結果（8節。`own_vs_obs`が`pass`であること）。保存のSHA-256はledgerの保存の欄と`cbs_events`の`save_min`の行で照合する。
- 環境：det-copyと同じ決定論の設定（`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`torch.use_deterministic_algorithms(True, warn_only=False)`、`KLSOAPH_CBS_DETERMINISM=keep`の扱い）。`track3_sweep_common.backend_settings()`がdet-copyのledgerの値と一致することを確かめる。
- model：`track3_gns_probe.GPT`をimportする（#19の59〜156行〔RMSNorm〜GPT、embedのbf16を含む〕は`scripts/track3_gns_probe.py`の中に同じ文字列で入っている【照合済 2026-10-30：98行がそのまま含まれる】。流れMのrecheckと同じ）。`klsoap_direction`など使うoptimizerの関数は、写しのファイルから文字列で取り出してexecし、取り出した文字列が#19の同じ行と同じであることを確かめる。modelは`model.compile(dynamic=False)`し、`model.train()`。区画は`track3_sweep19_cbs.reserved(plan)`（planはB＝524,288、K＝3,125）。
- 状態の対応：すべての状態の保存の`optimizers`のKLSOAPHの4つのstateを、写しの並べ替え（#19 275行）の順で72行列の名前に対応させ、形が一致することを確かめる。
### 9.2 手順（s＝1、2、125の順に。probe用と学習の小分け用の`Alg1Tracker(KLSOAP_KEYS)`を新しく1つずつ作り、3点で使い続ける。学習の中と同じ）
1. すべての状態の保存を読み、modelの重みを戻す。すべての`p.grad`がNoneであることを確かめる。72行列の状態の写し（`klsoap_state_copy`の形）を作る。
2. 最小の組と、すべての状態の一致（決定5の2）：最小の組の重み・Q・exp_avg_sq・step・eps・beta1が、すべての状態の同じ値とビット単位で（数は`==`で）同じ。
3. probe：`probe_data(load_shard, blocks, m)`（m＝1・2・3）、`KLSums(states, R=1,024, b=8)`、`probe_grads`、`feed`、`klsoap_estimates`、`radial_terms`を、学習の中（`Hooks._probe`）と同じ引数と順で。同じprobeのデータで、最小の組から作った状態でも`klsoap_estimates`と`radial_terms`を計算し、すべての状態からの値と`==`で一致することを確かめる。終わったら`model.zero_grad(set_to_none=True)`。
4. 学習の小分け：`data_position(plan, s)`の位置から、写しのdata loaderと同じ決まりでB＋1 tokensを読み、SHA-256がdet-copyの`train_batch`の行と一致することを確かめる。`GroupCollector(params, 8, k=1, mb_seq=64, names, method="klsoap_h", klsoap_states=states, jackknife=False)`を作り、64系列のmicrobatchを順にforward・backwardして`p.grad`に足し、各microbatchの後に同期してから`after_microbatch(i)`。`klsoap_estimates`と`radial_terms`。s＝125では、`p.grad`の2乗和を`Recorder`と同じ計算（`track3_sweep_common`の`group_names`のgroupごと、同じ順と型）でとり、det-copyの`metrics.jsonl`のs＝125のgradの行の`batch_sqsum`と比べる（9.4のクラス1。ビット単位で同じかも、はい／いいえで記録する）【決定 2026-10-30 10:37 EDT、P3】。
5. u_norm（決定8の改定3、spec 12-1のテスト11と同じ道）：72行列それぞれで、状態の深い写しと4の`p.grad`（学習の`all_reduce`の後と同じ値）とgroupのβ1・β2・epsから`klsoap_direction`で更新を作り、u_norm＝`update.norm()`、p_norm＝`param.norm()`、c_l＝p_norm/max(u_norm, 1e-10)。学習の`all_reduce`は`op=SUM`でworld size 1なので、`p.grad`は変わらない（#19 476行）。
6. 合成：3と5、4と5から、`weighted_composite`（主：c_l²、記述：R_l/‖U_l‖²、重みなし）と`describe_weights`、主の`klsoap_K1`・`klsoap_PP`の項で`Alg1Tracker`を更新（学習の中の`_record_composite`と同じ引数と順）。終わったら`model.zero_grad(set_to_none=True)`。
7. 比べる（9.4）。計算し直した行は`closed_recheck.tgz`に入れ、SHA-256をledgerに書く。開いた出力（console、`recheck.json`、ledger、W&B）に出すのは、クラスごとの合否、完全な一致・クラス1・クラス2の正規化した差の最大、未分類の欄の数、最小の組とすべての状態の一致の合否だけ。0の近くの例外を当てた数と、クラス3の相対差は、`closed_recheck.tgz`にだけ置く（S4：例外の数は\|m\|が小さい＝𝔅が大きい点があることを示し、クラス3の差のNoneの並びはm≤0を示しうる）。値は出さない。
### 9.3 止まり方
- 入力の不足・形の違い・SHA-256の不一致・`own_vs_obs`が`pass`でない：計算せずexit 2（`stop_kind`）。計算し直した行に`estimates`がない点がある：exit 2（`stop_kind`＝`recomputed_invalid`、流れMの改定2の1）。
### 9.4 比べ方の表【K-c。todo10の段階0の節が正で、ここはそれを写す】
- `<v>`は`P|I|E`、`<k>`は`KLSOAP_KEYS`、`<src>`は合成の`main`と`variants.r_over_u2`・`variants.unweighted`。
  | クラス | 対象 | 合格 |
  |---|---|---|
  | 完全な一致 | `kind`、`source`、`step`、`tokens`、`m`、`block.index`・`file`（ファイル名だけ）・`shard`・`pos`・`tokens`・`sha256`、`R`、`b`、`mb_seq`、`k`、`B_probe_seq`、`B_probe_tokens`、`B_seq`、`B_tokens`、`lr_mult`、`beta1`、`K`、`state_step`、`estimates`・`<src>`の`R`・`b`・`B_seq`・`B_tokens`・`beta1`・`K`・`kappa_1`・`kappa_1_stationary`・`invalid`、`invalid_reason`（nullかどうかと種類）、`note`（nullかどうか）、`matrices[*].name`・`shape`・`transposed`・`step`・`eps`・`beta1`、`status`、`reason`（nullかどうかと最初の`:`より前）、`error`（あるかどうかと最初の`:`より前）、`alg1.<k>.status`、`alg1.<k>.reasons`（各reasonの最初の`:`より前の並び）、`cbs_unorm`の`matrices[*].name`、`variants.unweighted.weights[*]`（すべて1.0）、`description.n`、学習batchのSHA-256、最小の組とすべての状態の一致（9.2の2・3） | 同じ |
  | 1（0以上の和と正の量） | `matrices[*].num`・`sig`・`num_I`・`sig_I`・`num_E`・`sig_E`、`estimates.variants.<v>.num`・`sig`、`<src>.variants.<v>.num`・`sig`、`main.weights[*]`・`variants.r_over_u2.weights[*]`、radialの行列ごとの`sig`、`cbs_unorm`の`p_norm`・`u_norm`・`c`、`description.c_min`・`c_max`・`c_max_over_min`・`c_median_by_kind.*`、s＝125の`batch_sqsum`（9.2の4。ビット単位で同じかは記録だけ）【決定 2026-10-30 10:37 EDT、P3】 | 相対1×10⁻⁴以内 |
  | 2（0の近くになりうる量） | `estimates.variants.<v>.m`と`<src>.variants.<v>.m`（尺度：学習の中の記録の同じ変種の`sig`＋`num`/B〔Bはその行の`B_seq`〕。mの丸めの大きさはsig＋num/B【決定 2026-10-30 10:37 EDT、P2】）、radialの行列ごとの`ip_g`（尺度：学習の中の記録の`matrices[l].sig_E`の平方根）、`ip_pg`（尺度：`matrices[l].sig_I`の平方根） | \|差\|≤1×10⁻⁴×尺度 |
  | 3（記録だけ） | `b_ph_*`、`k1_*`（有限Kと定常値）、radialの`ratio`、`alg1_terms.<k>.*`、`alg1.<k>.n`・`m`・`N`・`M`・`b_cand_*` | 止める判定に使わない。相対差を`closed_recheck.tgz`に記録する |
  | 比べない | `seconds`（数でも辞書でも）、`first_call`、`determinism` | — |
  - 尺度の理由：⟨Ŵ,ḡ⟩の絶対値は‖ḡ‖＝√sig_E以下、⟨Ŵ,P⁻¹ḡ⟩は‖P⁻¹ḡ‖＝√sig_I以下（Cauchy–Schwarz）。mはsig−num/Bで、sigとnum/Bの丸めが残る（num/B≫sigのときにsigだけを尺度にすると、丸めの差でも不合格になりうる）。
  - 0の近くの例外：同じ変種のmがどちらかの記録で\|m\|≤1×10⁻⁴×(sig＋num/B)なら、そのmから決まる`note`のnullかどうか、`b_ph`・`k1`のNoneかどうか、合成の閉じたstatus（`ok`と`no_estimate`）、`alg1.<k>.status`・`reasons`の種類の違いは不合格にしない（符号が許容の中で入れ替わりうるため）。そのことを`closed_recheck.tgz`にだけ書く（S4）。
  - 表にないpathが記録にあれば、計算し直しを止めずに「未分類」として数とpathの形を出し、判定は不合格にする。
- 合否：完全な一致・クラス1・クラス2がすべて合格なら合格。不合格は止める条件（CLAUDE.md 8節）。exit：0（合格）、1（不合格）、2（9.3）。

## 10. 判定：`scripts/track3_klsoap_s0_verdict.py --ledger-dir <dir> --out <json> [--runs-dir <dir>]`（流れKの決定6）
- jobの中では走らせない。段階0のledgerが閉じた後に、Bridges-2のlogin nodeで手で走らせる（流れMの改定1の6）。
- 読むもの：段階0のledger（invalidでも診断の2回目でもないもの）、各runの`metrics_open.jsonl`のevalの行（val lossだけ）、detの比べた結果、blind_checkの出力、check・recheckの出力、timingの`--timing`の出力。
- run 1：K＝3,250のval loss（eval行の全桁）と3.2707の差÷√(1/1＋1/1)＜0.004なら合格。3.26964との差と、記録だけとしてn₂＝12とした統計量（差÷√(1/1＋1/12)）も並べる（todo10の比較の前提）。7節の確かめ（設定の照合を含む）のexitが0であること。
- run 2：K＝3,125のval lossと3.2780033の差÷√(1/1＋1/6)＜0.004なら合格。
- run 3（診断でない最も新しいdetのjob。前の回も並べる）：8.4の`verdict`が`pass`、det-copyのblind_check（`--expect-steps 1,2,125 --probe-meta …`）の`gate_ok`が真（todo10の規則5）、det-copyの7節の確かめ（S6の形）のexitが0。`mode`と、`tolerance`のときは各sのD_s・種類ごとの最大・閾値を並べる。`undetermined`なら「判定できない（原因を切り分けてからユーザーが決める）」。
- つながり：`recheck_verdict`が`pass`。止まったとき（exit 2）は種類を出す。
- run 4：判定なし。batchごとの1 stepの時間（中央値と90%）、probeの秒、学習の小分けの秒、GPUメモリの最大と、段階2の1/4×のjobの時間上限の材料（13,000 step×1 stepの時間×1.3＋15分。流れKの決定6の4）。
### 10.5 メモリとOOM【K-f】
- 【推論】probeと学習の小分けの上乗せは、batchによらない（microbatchはいつも64系列、記録は和だけを持つ）。run 1（1×、25点）の`cbs_events`のGPUメモリと`gpu_memory.csv`が主の実測で、run 4は4つのbatchで同じかを確かめる。
- 判定の出力に書く：run 1とrun 4のどこかに、例外の種類が`OutOfMemoryError`の点があるか。GPUメモリの最大（`cbs_events`の`torch.cuda.max_memory_allocated()`）が72×10⁹ byte（80 GBの90%）を超えたか（S11：`gpu_memory.csv`のnvidia-smiの値はキャッシュとcontextを含むので記録だけ）。どちらかなら「段階2の学習の中の記録を投入する前に、原因を直す（ユーザーが決める）」とする。
### 10.6 使い道の欄（`uses`）
- 流れMの改定1の14・改定2の5の形：`run1_training_usable`（run 1のledgerがcomplete、run 3が合格）、`run1_saves_usable`（run 3が合格、`own_vs_obs`が`pass`、つながりが合格）、`in_training_records_usable`（つながりが合格で、10.5の印がなく、run 1のblind_checkの`gate_ok`が真）。run 1のblind_checkの`gate_ok`が偽なら、run 1の学習の中の記録は原因が分かるまで使わない（学習のlossと保存は使える）【決定 2026-10-30 10:37 EDT、P4】。どれかの判定がなければ「判定待ち」、つながりが止まったら種類を書いて「原因を切り分けてから、ユーザーが決める」。
- 出力：runごとの合否と、todo10の「外れたとき」の次の手（文で）。数値はval lossとその差、D_s、秒、メモリだけ。

## 11. 時間切れのときの`cbs_summary.json`【K-e】（`scripts/track3_sweep19_cbs.py`の変更）
- `Hooks.__init__`のrank 0で、記録のファイルを作った後に、SIGTERMの扱いを入れる：前の扱いを`signal.getsignal`で覚え（Noneなら`SIG_DFL`）、入れたprocessのpidも覚える。SIGTERMを受けたら、(0) pidが入れたときと違えば（forkした子）、何も書かずに(3)へ、(1) 2回目なら何もせず(3)へ（印で判定）、(2) `cbs_summary.json`を`finished=false`と`terminated="SIGTERM"`で書く（`summary()`と同じ中身。推定値を含まない。記録のjsonlのファイルはcloseせず、flushだけを試みる。書き込みの途中に入ったときにBufferedWriterへの再入で失敗しうるため。CUDAの関数を呼ばない）、atexitで書き直さないよう印をつけ、(3) 前の扱いに戻して自分にSIGTERMを送り直す。前の扱いが既定なら、processはSIGTERMで終わり、torchrunとsbatchから見た終わり方は今と同じ（S9）。
- summaryの書き込みに失敗しても、(3)は必ず行う。
- SIGKILL・nodeの故障ではsummaryは書けない。blind_check（5.1）はsummaryがないとき`cbs_events.jsonl`から数え直し、「summaryなし」と出す（`gate_ok`は偽）。
- テスト（13節の11）：子のprocessで小さなHooksの学習を走らせてSIGTERMを送り、summaryがあり`finished`が偽、子のreturncodeが−15（Hooksなしの子と同じ）。spec 12-1のテスト10（学習を変えないこと）が変えずに通る。

## 12. sbatchとsubmit
### 12.1 共通
- `set -euo pipefail`。`SWEEP_*`・`PROBE_*`・`KLSOAPH_*`・`KL_SOAP_SEED`をunset（`compgen -e`で）。train・timingのsbatchは`CUBLAS_WORKSPACE_CONFIG`もunsetする（det・recheckは`:4096:8`をexport）。作業ツリーのパス（4節）、clean、`sha256sum -c third_party/modded_nanogpt/SHA256SUMS`、ledgerの`precheck`、squeueの時間の上限が`cap-h`と同じか、ledgerと作業ディレクトリがまだないか。作業ディレクトリに`data/fineweb10B`のlink。版・GPUの記録。`nvidia-smi`で30秒ごとのGPUメモリを`gpu_memory.csv`へ。終わりに作業ツリーがcleanかを確かめてledgerに書く。
- 時間切れ：`#SBATCH --signal=B:USR1@300`で、USR1を受けたらtorchrunの子にSIGTERMを送る（子がなければtorchrunに）。ledgerは`finish --stopped-cap`（流れMの`todo9_s0_train.sbatch`と`todo9_s2_run.sbatch`の形）。
- `git show … | grep -q …`の形を使わない：全文を変数に読んでから`grep -q … <<< "$X"`（`set -o pipefail`のもとで、`grep -q`が先に終わると`git show`がSIGPIPEで失敗するため。流れMの`todo9_s2_submit.sh` 96〜99行の直し）。テストで64 KBを超えるファイル（todo10.md）でも通ることを確かめる。
- exitは、complete・torchrunの0・7節の確かめの0がそろったときだけ0（流れMと同じ）。
### 12.2 `todo10_s0_train.sbatch`（`TODO10_ROLE=dang|rec19`）
- `todo9_s0_train.sbatch`の形。dangは走る前にdfの空き（`$PROJECT`）が8×2.5 GB＝20 GBより多いこと（最小の組2.10 GBに余裕。流れKの決定5の3）。順：ledgerのstart→写し→finish→7節→5.1→`close`→5.4。
### 12.3 `todo10_s0_det.sbatch`
- `todo9_s0_det.sbatch`の形。`CUBLAS_WORKSPACE_CONFIG=:4096:8`をexport。
- 走る前に：`$LOCAL`が空でなく、ディレクトリで、dfの空きが140 GBより多いこと【K-a】。`$PROJECT`のdfの空きが3×(5.0＋2.5) GB＝22.5 GBより多いこと（写しの保存）。どちらかが足りなければ何も走らせずに止める（ledgerを作らない）。
- 観測の保存：`PROBE_OUT=$LOCAL/exp03-todo10-s0-det_j<jobid>/<role>/probe`。Oceanの作業ディレクトリ`<role>/probe`はそこへのsymbolic link（jobの後は切れる。ledgerに書く）。
- 順：det-orig1（completeでtorchrunの0でなければ、ここでjobを止める。比べる相手がないため。S8）→det-copy→(det-orig1, det-copy)のビット単位の比べと`own_vs_obs`（8.2の1・5、結果をOceanへ）→det-orig2→det-orig3（各roleのledgerのstartとfinish）→8節の残り（`track3_klsoap_det_compare.py`）→5.1（det-copy、`--expect-steps 1,2,125 --probe-meta …`）→7節（det-copy、S6の形）→`close`（det-copy）→5.4（各role。det-copyに比べた結果をattach）。比べた結果の`verdict`・`mode`・`own_vs_obs`は各roleのledgerの欄へ。
- USR1：torchrunが走っているあいだは流れMと同じく子にSIGTERM。torchrunの後の比べる処理のあいだに来たUSR1は印をつけるだけにし（流れMの`todo9_s0_train.sbatch` 268〜269行のように既定の扱いで殺されないように）、今の処理の後は新しい比べる処理を始めず、ledgerを閉じる（`--stopped-cap`）。
- jobのexitは、4つのroleがcompleteでtorchrunの0、8節がexit 0のときだけ0。
### 12.4 `todo10_s0_recheck.sbatch`と`todo10_s0_timing.sbatch`
- recheck：`todo9_s0_recheck.sbatch`の形。CUBLASは`:4096:8`をexport。親はledgerの`latest`で決める。precheckが通らなければ何も計算せずstoppedで終わる。9節→ledger→5.4（recheckの出力をattach）。
- timing：3節の4つのrunを順に（各runでledgerのstart→写し→finish→7節（`--timing <run dir>/console.txt`）→5.1→`close`→5.4）。各runのconsoleは`<run dir>/console.txt`にも残す（`tee`。S12）。`gpu_memory.csv`はrunごとに分ける。前のrunが失敗しても次へ進む。jobのexitは4つすべてがcompleteのときだけ0。
### 12.5 `todo10_submit.sh <stage>`（`[DRY_RUN=1] [DIAGNOSTIC=1] bash experiments/exp03_track3_baseline/todo10_submit.sh s0|recheck|retry <jobid>`）
- 作業ツリーのパスの強制、clean、`logs/`があること、HEADのtodo10.mdに段階0の節（見出し`## 段階0：`）があること（12.1の読み方で）、queueに同じ名前のjobがないこと、各unitのprecheck（recheckはdetがqueueにあれば`--no-parent`）。
- `s0`：dang・rec19・det・timingを同時に投入し、recheckを`--dependency=afterany:<detのjobid>`で投入する（流れMと同じ理由）。
- 保存の空き：投入の前に、`$PROJECT`のdfの空きが「今回の保存つきのjob（dang 20 GB、det 22.5 GB）＋queueにある流れKの保存つきのjobの分」より多いことを確かめ、足りなければ投入しない（流れKの決定5の3）。
- SUの上限：sacctで使ったSU（JobNameが`^exp03-todo10-s0-`、2026-10-30から）＋queueにあるjobの上限＋今回のjobの上限が40 SUを超えたら投入しない。表示にCLAUDE.md 4.4の3の文（残りのSUと比べるのはユーザー）を出す。
- 2つの流れのあいだの決まり9・10（S10）：queueにある流れMのjob（名前が`exp03-todo9-`で始まるもの）の名前・状態・時間の上限と、その合計SUを表示する（lossは読まない）。流れMの保存の見込みは表示できないので、両方の流れのSUとOceanの合計は、ユーザーが投入の前に確かめる（表示にその文を出す）。
- 投入は「yes」の入力で決まる。DRY_RUNはsbatchのコマンドとcapと費用を表示するだけ。

## 13. テスト：`tests/test_todo10_s0.py`（CPU、GPUなし、ネットワークなし、W&Bなし）
- 決まり（流れMの教訓）：テストがspecやtodoなどの文書を読むときは、決まったcommitの版か、見出しで切った部分だけを読む。本物のリポジトリでネットワークにつながるgitの命令やgitの書き込みを走らせない。
1. run_id・role・unit・method・job名が4節のとおり（8つのrole、`-`と`_`、64文字以内）。既存のledgerのglob（流れMの`exp03-step5-muonh-*`を含む）と混ざらない。
2. ledgerの`start`が`check_required`を通り、6節の欄を書く。sbatchが実際に渡す環境変数（DRY_RUNの表示と同じもの）で8つのroleのstartが通る。`CLOSED_KEYS`の欄を拒み、既存の欄の名前とぶつからない。`precheck`が、コードのSHA-256の不一致、同じunitのcomplete、`--retry-of`の決まり、recheckの親の条件（比べた結果、`own_vs_obs`、`gate_ok`）のそれぞれで止まる。detの走らせ直し（todo10の規則3b）：`incomplete`の後は1回だけ通り、2回目の後は断る、`value`・`pass`・`fail`の後は`--diagnostic`のほかは断る。`invalidate`の手順。
3. `cap-h`が6節の表の値。
4. blind_check：作り物の記録（目印の数値を量ごとに別の数字列で置く：行列ごとのnum・sig、u_norm、c_l、p_norm、合成の主のnum・sig・m・𝔅・K1、radialの`ip_g`・`ip_pg`、Algorithm 1のN・M、gradの2乗和、`update_norm`、`reason`・`error`・`errors`の本文の中の数字）で、出力（console・json・`metrics_open.jsonl`・`cbs_events_open.jsonl`・`cbs_summary_open.json`）に目印が1つも現れない。符号の確かめ（5.1の最後）。開いた出力の欄が許可リスト（テストに書く）に入る。exitの規則（invalid・error・欠け・形の確かめ・summaryなしでexit 1、想定外の例外でexit 2）。「壊して戻す」：c_lを`cbs_events_open`に通す、合成の`no_estimate`を開いた側に出す、`errors`の本文を残す、の3通りでテストが落ちること。
5. uploader（W&Bを作り物に置き換えて）：config・history・Artifactに、目印の数値・`update_norm`・閉じたファイル・`closed.tgz`・保存ファイルが入らない。禁じた欄がledgerにあると送らない。
6. 7節の確かめ：作り物の写しの出力で、groupごとのcooldownのlrの式、表の行と設定の照合（1つの値を変えると不合格）、保存の行。`--timing`の秒の取り出し（除くstep）。
7. run 3の比べ方（8節）：作り物の観測の保存の組（同じ、写しだけ違う・元どうしは同じ、元どうしも違い許容の中、許容の外、s＝0で元どうしが同じなのに写しが違う、形・keyの違い、NaN、数の違い、val lossの境目〔1×10⁻⁵を単位とする整数で、下限1の両側。例：3.28000と3.28001〕、元のrunの欠け・保存の欠け〔`undetermined`、`incomplete`〕、元のNaN・閾値0.1の歯止め〔`undetermined`、`value`〕、種類ごとの判定〔Qだけ元どうしで大きく違い、写しのparameterだけが違う組が不合格になる〕）で、`verdict`・`mode`・`undetermined_kind`が8.4のとおり。det_compareのjsonの欄が許可リストに入る。相対差の定義（max|b|＝0を含む）。`own_vs_obs`：KLSOAPHの並べ替えの対応、1つのtensorの1 bitの違いで不合格、最小の組の違い。
8. つながり（9節）：(a) CPUの小さなmodelで、実物の`Hooks`が書く`cbs_probe`・`cbs_train`・`cbs_unorm`・`cbs_composite`の行を作り、9.4の表に未分類のpathが0であること（`weights`、radialの`sig`、数の`seconds`、`description`、`error`を含む）。開いた出力に例外の数とクラス3の差が出ないこと（S4）。(b) 作り物の記録の組（同じ値、クラス1を超える差、クラス2を超える差、0の近くでの符号の入れ替わり〔例外〕、nullの並びの違い、表にないpath）で、合否が9.4のとおり。(c) 出力に値が現れない。(d) 最小の組とすべての状態の一致の確かめが、1つの値の違いで不合格になる。(e) u_normの計算し直しが、spec 12-1のテスト11と同じ値になる。(f) 3点のあいだで`zero_grad`し、2点目以降のprobeでProbeErrorが出ない。(g) 止まり方（9.3）が`stop_kind`→ledger→判定の`uses`まで通る（ledgerの欄を手で書かない）。
9. 判定：run 1・2の式（境目の両側）、run 3の`mode`、つながり、10.5の印、`uses`の組み合わせ。
10. sbatchとsubmit：`bash -n`、作業ツリーのパスの強制（HOMEを差し替えて）、unsetの一覧（`KL_SOAP_SEED`を含む）、DRY_RUNの表示、SUの上限とdfの空きで止まること、`afterany`の依存、detの`$LOCAL`の確かめ（空・小さい・ないで止まる）、64 KBを超えるtodo10.mdでHEADの段階0の節の確かめが通ること（SIGPIPEで失敗しない）と、節がなければ止まること。
11. SIGTERM（11節）：子のprocessのテスト。atexitとSIGTERMの両方でsummaryが2回書かれない。2回目のSIGTERM、forkした子（pidが違う）、jsonlの書き込みの途中のSIGTERMでもsummaryが書かれ、returncodeが−15。`terminated`の欄がblind_checkの許可リストに入る。det-copyの形（`SystemExit(0)`で止まり`finished=false`）で、`--probe-meta`つきの`gate_ok`が真になり、`--probe-meta`なしでは偽になる（M1）。
12. 2節のファイルのSHA-256が変わらない。`track3_sweep19_cbs.py`の変更が11節の部分だけ（`git diff 9047457`）。既存のテスト（`tests/test_sweep19.py`を含む）が変えずに全部通る。

## 14. 事前登録と記録（チャットのClaudeが書く。Claude Codeは中身を変えない。例外は下のCLAUDE.mdの2行とnotebookの節で、Claude Codeが足す）
- `experiments/exp03_track3_baseline/todo/todo10.md`の「段階0」の節は、チャットが書いて作業ツリーに置く（このspecと同じcommit）。同じcommitに、todo10の節「流れW 5節の補足：流れMの決定82〜88と同じ扱い」（流れKの決定9、2026-10-30 10:24 EDT、ユーザー。伝言`claude/note_streamM_to_streamK_2026-10-30b.md`の文を1文字も変えずに写したもの）も入る。Claude Codeはこの節も変えない。
- CLAUDE.md 5節の流れMの段落の後に、次の1行を足す：
  「Exception for stream K (KL-SOAP-H, todo10, decided 2026-10-30, spec 12-2): the W&B group is `exp03-step5-klsoap-s<stage>` (s0, s2, s3); runs are named `exp03-step5-klsoap-s<stage>_<role>_B<batch tokens>_K<steps>_j<jobid>`. Stage 0 roles: `dang`, `rec19`, `det-orig1`, `det-orig2`, `det-orig3`, `det-copy`, `recheck`, `timing`. `job_type` and the ledger role are `step5_klsoap_s0` for the training runs (`dang`, `rec19`) and `step5_klsoap_s0_<role>` with `-` written as `_` for the others; ledger `method` is `klsoaph_dang_tuned` (Dang et al.'s settings), `klsoaph_dang_interp` (stream K decision 2's 1/2x row) or `klsoaph19` (the #19 record's settings). Jobs are named `exp03-todo10-s0-<unit>`. Later stages fix theirs in their spec.」
- CLAUDE.md 10節の4つ目の作業ツリーの項目の後に、次の項目を足す：
  「- A fifth working tree on Bridges-2, `~/soap-cbs-klsoap` (pull only), is for the stream K (KL-SOAP-H, specs 12-x, todo10) jobs, both training and save-reading jobs. While a stream K job is running or waiting, do not pull in it (decided 2026-10-29, rule 5 between the streams; spec 12-2).」
- notebook：`notebook/2026-10-30.md`がなければ作り、あれば末尾に「流れK 段階0の準備（setup）」の節（目的、run、合否の規則、推定値を開かない決まり、費用の上限。todo10.mdの段階0の節から写す）。

## 15. 報告（チャットに出す。全文はファイルにしてパスを書いてよい）
1. 変えたファイルの一覧（パスと行数の増減）。
2. `pytest`の出力の全文。
3. 2節のファイルのSHA-256と、`git diff 9047457 -- <2節のファイル>`が空であること。`git diff 9047457 -- scripts/track3_sweep19_cbs.py`の全文。
4. blind_check・det_compare・recheck・ledger・判定・uploaderの全文。sbatchとsubmitの全文。
5. `DRY_RUN=1`での`todo10_submit.sh s0`の表示（HOMEを差し替えて）。
6. 7節の`train_time`を読む行をどこにしたか。
7. specと違う実装にした点、spec外で判断した点（なければ「なし」）。
8. CPUのテストでは確かめられないこと（GPUでの時間とメモリ、決定論モードでの#19の`qr`・`eigh`、`$LOCAL`の実物、Bridges-2のledgerと保存ファイルの実物、SIGTERMとtorchrunの組み合わせなど）。
9. `git status`と`git diff --stat 9047457`。
10. 決めきれなかったこと、質問。

## 16. 作業の順序と受け入れ条件
1. 作業ツリー`~/Documents/soap-cbs-klsoap`（ブランチ`fix/12-1-review`）で、`git status --short`が次の2行だけであることを確かめ（違えば止めて報告）：` M experiments/exp03_track3_baseline/todo/todo10.md`、`?? specs/exp03/12-2_klsoap_stage0.md`。`git fetch origin`の後に`git switch -c feat/12-2-klsoap-stage0 origin/main`。`origin/main`が`9047457`でなければ止めて報告する。spec 12-2とtodo10.mdは作業ツリーのまま含める。
2. 6→5→7→8→9→10→11→12の順に実装し、13節のテストを書く。
3. 受け入れ条件：テストがすべて通る。2節のファイルが変わらない。15節の報告。
4. commit・merge・pushはしない（チャットのレビューの後に、ユーザーが行う）。

## 改定1（2026-10-30 11:3x EDT、チャットのClaude。実装を始めたClaude Codeの確かめへの答え。ユーザーの承認は下の答えの送信をもって）
- 食い違い：16節の1と依頼文は「`origin/main`が`9047457`でなければ止めて報告する」。2026-10-30 11:2x EDTの`git fetch`で`origin/main`は`90f4533`（`9047457`に流れMのspec 11-3d〔`48e9572`〕を合わせたmerge、2026-10-30 10:13 EDT）。
- 確かめ（チャットのClaude、`git diff --name-status 9047457 90f4533`だけ。中身は開いていない）：差は`scripts/track3_muonh_s2_bstar.py`・`specs/exp03/11-3d_muonh_s2_bstar.md`・`tests/test_muonh_s2_bstar.py`の3つの追加（A）だけで、既存のファイルは1つも変わっていない。1節の照合の値（SHA-256と行番号）はそのまま有効。
- 改める：ブランチ`feat/12-2-klsoap-stage0`は`origin/main` `90f4533`から作る（spec 12-1の改定1と同じ扱い：mainとの差を小さくする）。16節の1の「`9047457`でなければ」は「`90f4533`でなければ」と読む。上の3つのファイルは2節（流れMのファイル）に入り、変えない・開かない（`tests/test_muonh_s2_bstar.py`はテスト全体の中で走らせるだけでよい。テストの件数は12-1の目安2400 passed・9 skippedより増える）。15節の3・9の比べは`9047457`に対して行い、あわせて`git diff 90f4533 -- <2節のファイル>`も空であることを報告する。

## 改定2（2026-10-30 13:4x EDT。実装〔ブランチ`feat/12-2-klsoap-stage0`、未commit〕の独立レビュー〔確認役A agentId aff736eac1183784e：判定の論理と仕様、確認役B agentId a241ec8ce0f86fe9a：学習の安全・盲検・jobの安全〕の指摘を、チャットのClaudeがコードで確かめ、ユーザーが13:41 EDTに承認した。実装の途中でユーザーが答えた2点〔12:0x・12:5x EDT〕と、流れMのCLAUDE.mdのテストの直し〔merge `917183f`〕も入れる）
- レビューの結果：学習の計算を変える誤りと、jobが壊れる誤りは、どちらの確認役も見つけていない。run 3の規則、つながりの表、規則3bの強制、`cap-h`、run 1・2の式は仕様どおり（確認役Aが照合）。
- todo10の段階0の節にも、同じ時刻の「改定（実装の後・投入の前）」を足した（判定と記録の扱いにかかわるもの）。todo10が正。
### 0. ブランチとCLAUDE.md
1. ブランチの基準を`917183f`に進める：`git fetch origin`の後、`origin/main`が`917183f`であることを確かめ（違えば止めて報告）、`git merge --ff-only origin/main`（`feat/12-2-klsoap-stage0`にcommitはまだない。`90f4533..917183f`は流れMの`tests/test_todo9_s2.py`・`tests/test_todo9_time.py`だけで、作業ツリーの変更とぶつからない【照合済：`git diff --name-status`】）。2つのファイルは2節（流れMのファイル）に入り、変えない。
2. CLAUDE.mdの2行（14節の文のまま）を、このブランチで足す（12:5x EDTの「このブランチでは足さない」を改める。流れMが2件のテストを「基準の行が同じ順で残り、流れMの行がちょうど1つずつ決まった場所にある」形に直したため）。置き場所：5節の行は、5節の末尾（「W&B: entity …」の段落の後、`## 6.`の前の空行の前）に、空行で区切った1行の段落として。10節の行は、4つ目の作業ツリー（`~/soap-cbs-muonh`）の項目の直後。基準の行は消さず、順も変えない。テスト全体で、流れMの`test_8_claude_md_keeps_its_lines_and_has_the_line_of_sec_5`と`test_8_claude_md_only_gains_one_line`が通ることを確かめる。
3. 実装の途中の答えを、ここで確定する：`tests/test_sweep19.py`の許可リストに`"signal"`の1語を足したこと（「既存のテストは変えずに全部通る」の例外）。
### 1. must
1. 判定（`scripts/track3_klsoap_s0_verdict.py`の`uses`）：`in_training_records_usable`の条件にrun 3の合格を足す（`records_ok = r3_ok and …`）。todo10の「run 1の段階2での役割」の文（run 3とつながりが合格、メモリとOOMの印がない、run 1の`gate_ok`が真）が正で、10.6の文の落ちを直す。テスト：run 3が不合格でつながりが合格の組で、`in_training_records_usable`が真にならないこと。
2. ledgerの`close`（`closed_members`）から`bytes`を外し、名前とSHA-256だけにする（閉じたファイルの大きさは、分母mの符号で`note`の文字列・Noneの欄・`no_estimate`・Algorithm 1のreasonが変わり、変わる。spec 12-1の改定2の8で合成の秒を閉じたのと同じ種類の道）。開いた出力（ledger、W&Bのconfig・summary・Artifact、blind_checkの出力、判定の出力）のどこにも、閉じたファイル（`cbs_*.jsonl`の`_open`でないもの、`metrics.jsonl`、`cbs_events.jsonl`、`cbs_summary.json`、`closed/`の中、`closed.tgz`）の大きさを出さない。テスト：作り物で、mの符号だけ違う2つのrunのledgerとW&Bに送るconfigが、run_id・時刻・SHA-256の欄を除いて同じになること。
### 2. should
1. 規則3bと無効のjob：`_det_precheck`と判定の`det_jobs`は、`invalidate`したdetのjobも数え、一覧に出す（無効にしたことで「1回だけ」や「値の後は断る」をすり抜けないため）。新しく走らせてよいかの判断は、無効のjobも含めて規則3bで決める。run 3が不合格のときに無効にするのはrun 1・2（dang・rec19）のledgerで、detのledgerは無効にしない（判定の`NEXT["det"]`の文とtodo10の改定で明記）。
2. 判定のメモリの印：dangの`blind_check`の出力、`gpu_memory_max`、timingの4つのbatchのどれかが読めない・ないときは、印を「不明」とし、`in_training_records_usable`を「判定待ち」にする（「確かめて超えなかった」ときだけ印なし）。
3. blind_checkの開いた出力の秒は、probe・学習の小分け・`unorm`の点の`total`だけにする（`seconds.estimate`などの内訳は出さない。推定の秒は重みなしの合成のm≤0のときにだけ文字列を作る分だけ変わるため）。`cbs_events`と`_done`の形にそろえる。
4. SIGTERMのときのsummary：`_on_sigterm`と`_write_summary`は、一時ファイル（`.cbs_summary.json.tmp`）に書いてから`os.replace`で置き換える（2回目のSIGTERMで書きかけのsummaryが残らないように）。`_on_sigterm`は`self.finished`が真なら書かない（`finish()`の後の窓）。
5. USR1（train・det・timing・recheckのsbatch）：子にSIGTERMを送り（子がなければtorchrunに：`pkill -TERM -P "$PID" || kill -TERM "$PID" 2>/dev/null || true`）、120秒後にまだ生きていればSIGKILLで止める（`( sleep 120; pkill -KILL -P "$PID" || kill -KILL "$PID" ) 2>/dev/null &`のような形。止めたかどうかをlogとledgerに）。Pythonの扱いは固まったworkerでは走らないので、300秒の中でledgerを閉じられるようにするため。
6. 環境変数：sbatchは`SWEEP_*`・`PROBE_*`・`KLSOAPH_*`・`KL_SOAP_SEED`に加えて、`NVIDIA_TF32_OVERRIDE`、`TORCH_*`、`TORCHINDUCTOR_*`・`TRITON_*`（sbatchが自分で決めるcacheのパスは後で入れる）、`PYTORCH_*`、`PYTHONPATH`をunsetする。`WANDB_*`はunsetせず、`WANDB_MODE`の値（なければnull）をledgerに記録する。テスト：unsetの一覧。
7. `$LOCAL`の後始末（改定待ちの1、12:02 EDT承認）：`todo10_s0_det.sbatch`は、作るときに`umask 077`（か`chmod 700`）で自分のディレクトリをほかの利用者から読めなくする。比べる処理・`own_vs_obs`・blind_check・7節・`close`・W&Bの送りが終わった後（成功・失敗・時間切れ・`--first`の失敗のどれでも。`trap … EXIT`で）、`[ -n "$LOCAL_DIR" ]`、`$LOCAL_DIR`が`/`でない、消すパスがちょうど`$LOCAL_DIR/exp03-todo10-s0-det_j$SLURM_JOB_ID`である、ことを確かめてから`rm -rf -- "$LOCAL_JOB"`する（DRY_RUNと`<jobid>`のときは消さない）。消す前の大きさ（`du -sb`）と消したことをledgerの各roleに書き、ledgerの`probe_note`を「jobの終わりにjob自身が消す」に改める。テスト：作り物の`$LOCAL`で、終わり方ごとに自分のディレクトリだけが消え、ほかのディレクトリと`$LOCAL`そのものが残ること、`$LOCAL`が空・`/`のときに何も消さないこと。
8. Claude Codeの質問への答え（ユーザー承認）：(1) 6つ目の種類`klsoaph_other`はそのまま（どちらの分け方でも判定は同じ【確認役Aの計算】）。(2) det-copyのledgerが`failed`（写し自身の例外）なら不合格、`stopped`や比べる処理が走らなかったときは`incomplete`（今の実装のまま）。(3) `scripts/track3_gns_probe.py`をledgerの`CODE_FILES`に入れる（つながりがこのファイルのGPTに依存する。流れMの改定1の7と同じ）。(4) errorsの種類を例外クラス名にしたことはそのまま（spec 5.1・5.2の「最初の`:`より前」は`reason_kind`として残す）。
### 3. minor
1. blind_check：`--probe-meta`のとき、`meta["stop"] == 250`も確かめる。
2. 判定：最も新しいdetのjobがすでに規則3bの走らせ直しで、前の回に`incomplete`があるときの`NEXT`の文は「走らせ直さない」にする。recheckの親のjob idが、run 3の判定に使ったdetのjobと同じかを並べて出す。
3. timingのsbatch：`tee`を待つ処理は、`kill -0`で数秒だけ待ってあきらめる形にする。torchrunを起動する直前に`STOPPED`をもう一度確かめる（detも同じ）。
4. detのsbatchにも`nvidia-smi`のGPUメモリの記録（30秒ごと、roleごとの`gpu_memory.csv`）を入れる。
5. blind_checkの`metrics_open.jsonl`は、行のkindを許可リスト（eval・lr・grad・save）で通す（ほかのkindはexit 2）。
6. ledgerの`CLOSED_KEYS`に、既存の欄の名前とぶつからない葉の名前（例：`num`、`sig`、`ip_g`、`ip_pg`、`class3`、`excused`など。ぶつからないことをテストで確かめたものだけ）を足す。
7. `track3_klsoap_check.py`は想定外の例外を包み、型だけを出してexit 1にする。
8. main threadでなくSIGTERMの扱いを入れられなかったときのテストを足す。
### 4. 報告
- 改定2の0〜3のそれぞれに、変えたファイルと行。`pytest`の出力の全文。`git diff 917183f -- <2節のファイル＋流れMの5つのファイル〔spec 11-3dの3つと、改定5の2つのテスト〕>`が空であること。`git diff 917183f -- CLAUDE.md`の全文。`git diff 917183f -- tests/test_sweep19.py`が1語だけであること。`git diff 917183f --stat`と`git status`。直しを確かめる「壊して戻す」（1の1と1の2のテストが、直す前のコードで落ちること）。spec外で判断した点（なければ「なし」）。
- commit・merge・pushはしない。

## 改定3（2026-10-30 18:3x EDT。流れMからの連絡3〔18:3x EDT〕を受けて、ユーザーが18:28 EDTに承認）
- 事実【照合済：`22541a1`の`tests/test_todo10_s0.py` 2970〜3045行】：
  - `test_12_sec_2s_files_are_those_of_917183f`は、`SEC2`のglob（流れMの`scripts/track3_sweep37_*.py`・`scripts/track3_muonh_*.py`・`tests/test_todo9_*.py`・`experiments/exp03_track3_baseline/todo9*`などを含む）について、`917183f`との`git diff --quiet`と「未追跡のファイルがない」ことを求める。globは新しいファイルにも当たるので、流れMの段階3（spec 11-4a）の新しいファイルで落ちる。
  - `test_12_claude_md_gains_the_two_lines_of_sec_14_where_revision_2_puts_them`は、`917183f`から足された行がちょうど流れKの2行と空行1つで、10節の行の次が`- Charging:`であることを求める。流れMのCLAUDE.mdの2行で落ちる。
  - どちらも、spec 12-2のブランチが余計なファイルを変えていないことを守るためのテストで、ほかの流れが後からファイルや行を足すことを考えていなかった。
- 改める（テストの目的は保つ。2節の「変えてはいけないもの」の決まりは、流れKの作業の決まりとしてそのまま有効）：
  1. 1件目【決定 2026-10-30 18:28 EDT、ユーザー：候補B】：確かめる対象を、流れKが頼っているファイルだけにする。共有の3つ（`scripts/track3_sweep_common.py`・`track3_cbs_estimators.py`・`track3_cbs_probe.py`）、`scripts/track3_probe.py`・`track3_probe_compare.py`、`scripts/track3_ledger.py`・`track3_sweep_ledger.py`、spec 12-1の`scripts/track3_sweep19_tuned.py`・`track3_klsoap_hparams.py`・`track3_klsoap_composite.py`、`scripts/track3_gns_probe.py`、`third_party/`（`917183f`で追跡されていたファイルすべて）。それらが`917183f`と同じであること、`third_party/`の下の未追跡のファイルは`third_party/kl_opt.py`だけであることを確かめる。流れMのglob（`track3_sweep37_*`、`track3_muonh_*`、`upload_track3_muonh_wandb.py`、`tests/test_sweep37.py`、`tests/test_todo9_*`、`tests/test_muonh_s2_bstar.py`、`specs/exp03/11-3d_*`、`experiments/exp03_track3_baseline/todo9*`）は外す。理由：このテストが長く守るべきなのは、流れKの入力が変わらないこと。流れKのブランチが流れMのファイルを変えていないことは、改定2の報告とレビューで`git diff 917183f -- <流れMのファイル>`が空だったことで確かめ、記録してある。流れMの案A（`917183f`にあったファイルだけを比べ、新しいファイルを許す）は、流れMが後で自分の既存のファイルを直すたびに流れKのテストを落とし続ける。
  2. 2件目【決定 同上：流れMの提案のとおり】：(a) `917183f`のCLAUDE.mdの全行が、新しいCLAUDE.mdに同じ順で現れる（部分列。消す・入れ替えるは落ちる）。(b) 流れKの2行（14節の文のまま）が、それぞれちょうど1つある。(c) 5節の行は、「configuration gets its own name」で始まる行で終わる段落の後の、独立した段落（前の行が空行）で、`## 6.`より前にある。10節の行は、「- A fourth working tree on Bridges-2, `~/soap-cbs-muonh`」で始まる項目（その続きの行を含む）の後にあり、`## 11.`より前にある。流れKの行の後に、ほかの流れの行が続くことを許す（流れMは10節で流れKの行の次に1行を足す予定）。
  3. テストの守りを確かめる作り物のケース（本物のリポジトリを変えず、tmpのファイルやgitリポジトリで）：1件目は、流れMのglobに当たる新しいファイルや変更があっても通る、流れKが頼っているファイルを1バイト変えると落ちる、`third_party/`の下に別の未追跡のファイルがあると落ちる。2件目は、5節末と10節の流れKの行の後にほかの流れの行が1行ずつ足されても通る、基準の行を1行消す・2行を入れ替えると落ちる、流れKの行が2つある・ないと落ちる、流れKの5節の行を`## 6.`の後に動かすと落ちる。
- 範囲：`tests/test_todo10_s0.py`のこの2件（と、作り物のケースのテスト）だけを変える。ほかのファイル（spec 12-2の本文、todo10、scripts、sbatch、CLAUDE.md）は変えない。走っている流れKのjob（2026-10-30 16:24 EDTに投入）には影響しない（jobはテストを読まず、ledgerのprecheckが照合する`CODE_FILES`にテストは入っていない）。mainへのmergeの後も、Bridges-2の`~/soap-cbs-klsoap`でpullする必要はない。
- 実装で決めた読み方（2026-10-30 19:1x EDT、Claude Codeの報告をチャットのClaudeが確かめて受け入れた）：(c)の「…の後」は「その直後」と読む（5節の行は「configuration gets its own name」の段落のすぐ次の段落、10節の行は4つ目の作業ツリーの項目〔続きの行を含む〕のすぐ次。ゆるめるのは流れKの行の後ろ側だけ）。流れMの予定（5節は流れMの11-3bの行の後、10節は流れKの行の次）は、この読み方で通る（作り物のケース`stream-m-stage-3`・`others-after`）。CLAUDE.mdに`## 11.`がないので、10節の終わりは`## 10.`の後の最初の`## `の見出し、なければファイルの終わり。「ちょうど1つ」は、行の頭（最初の`)`まで）で始まる行も1つであることを含む（書き換えた写しを捕まえる）。テストの名前は`test_12_the_files_stream_k_relies_on_are_those_of_917183f`と`test_12_claude_md_keeps_its_lines_and_has_the_two_lines_of_sec_14_in_place`に、`SEC2`は`RELIED_ON`に改めた。限界：1件目は`917183f`で追跡されていたファイルだけを比べるので、その後に`third_party/`へ新しくcommitされたファイルは捕まえない。

## 改定4（2026-11-09 11:58 EST、ユーザー承認。比較実験〔TODO12〕のチャットからの連絡〔2026-11-09〕を受けて）
- 事実【確認：`origin/main` `7b9896f`、ユーザーのMacでのpytest 2026-11-09 11:57 EST】：`aa4562e`（2026-11-08）がCLAUDE.mdの4行目「Paper target: CPAL 2027 (abstract registration 2026-11-13, paper deadline 2026-11-25).」を書き換えた。改定3の2(a)（`917183f`のCLAUDE.mdの全行が同じ順で現れる）がこれで落ち、`tests/test_todo10_s0.py`の4件（`test_12_claude_md_keeps_its_lines_and_has_the_two_lines_of_sec_14_in_place`と、`test_12_the_claude_md_check_on_made_up_files`の正しい状態の3例）が落ちる。流れKの2行と、その位置を決める行は変わっていない。
- 改める【決定 2026-11-09 11:58 EST、ユーザー：候補B】：改定3の2(a)をやめ、確かめるのを流れKの2行と、その位置を決める目印の行だけにする。
  (a') 目印の行：「configuration gets its own name」で始まる行、`## 6. Files and folders`、`## 10. Environment`、「- A fourth working tree on Bridges-2, `~/soap-cbs-muonh`」で始まる行が、新しいCLAUDE.mdにそれぞれちょうど1つある。順は「configuration…」＜`## 6.`＜`## 10.`＜4つ目の作業ツリーの行。
  (b) 流れKの2行（14節の文のまま）が、それぞれちょうど1つある（行の頭〔最初の`)`まで〕で始まる行も1つ）。改定3と同じ。
  (c) 5節の行は「configuration…」の行のすぐ次の段落（前の行が空行、その前が「configuration…」の行）で、`## 6.`より前。10節の行は、4つ目の作業ツリーの項目（新しいCLAUDE.mdの、その行と、続く空白で始まる行）のすぐ次で、10節の終わり（`## 10.`の後の最初の`## `の見出し、なければファイルの終わり）より前。4つ目の項目の続きの行の文は、`917183f`と同じであることを求めない（流れMの項目なので、流れMが書き換えてよい）。10節の行の次の行は空白で始まらない（流れKの10節の行は続きの行のない1行の項目なので、空白で始まる行が続くのは、10節の行がほかの項目の途中に入ったとき。10節の行がファイルの最後の行なら通す）。4つ目の項目の行の数は確かめない（流れMが1行にしてもよい）。
- 理由：このテストが守るべきなのは、流れKの2行があるべき位置に1つずつあること。流れKの行ではない行を誰かが書き換えたり消したりしても、流れKの作業の決まりは変わらない。比べる元を新しいcommitへ移す案（候補A）や、`aa4562e`の書き換えだけを許す案（候補C）は、次にCLAUDE.mdのどこかを書き換えたときにまた落ちる。流れMも同じ理由で自分のテストを緩めた（`eb9c387`）。
- 作り物のケース（本物のファイルを変えず、作ったリストで）：通るのは、今のCLAUDE.md（`now`）、5節末と10節の流れKの行の後にほかの流れの行（`others-after`）、流れMの段階3の行（`stream-m-stage-3`）、目印ではない行を1行消す、目印ではない行2行を入れ替える、目印ではない行を書き換える、4つ目の作業ツリーの項目の続きの行を書き換える。落ちるのは、改定3の流れKの行のケース（2つある・ない・書き換えた写し・`## 6.`の後へ動く・前の空行がない・ほかの段落の後ろ・4つ目の項目の中・ほかの項目の後ろ）に加えて、「configuration…」の行がない、`## 6.`の見出しがない、`## 6.`の見出しが2つある、4つ目の作業ツリーの行がない。
- 範囲：`tests/test_todo10_s0.py`の`check_claude_md`・`made_up_claude_md`・その2つのテストと、この節だけを変える。ほかのファイルは変えない。流れKの学習・判定・jobには影響しない（jobはテストを読まない）。Bridges-2でもAnvilでもpullは要らない。
