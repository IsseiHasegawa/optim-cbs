# TODO4：MuonH（Track 3 #37）の1×の再現と、batch別の到達step数K*（exp03）

- 作成：2026-10-26（チャットのClaude）。この版は段階(a)（1×の再現）の事前登録。段階(b)・(c)は、それぞれのrunを投入する前に改定で追記する（下の「段階(b)・(c)」）
- 状態：段階(a)の事前登録（未投入）。実装の詳細は`specs/exp03/10-4_repro37_19.md`
- メンターの承認：手順4の計画（比べる手法の順番MuonW→MuonH→KL-SOAP-H、到達stepをKを変えたrunの最終lossから求める方法、batchの範囲、目標3.28、固定レシピ）に「良さそうです」（2026-10-25、ユーザーの報告。`claude/step4_decisions_2026-10-25.md`の2026-10-25 20:15 EDTの追記は手法の順番を「返事待ち」としていたが、2026-10-26にユーザーが、この計画への返事が「良さそうです」だったと確認した）
- 根拠の資料：`claude/step4_decisions_2026-10-25.md`（v3、A節と1〜8）、`claude/step4_plan_2026-10-25.md`（9節）、`claude/handoff_2026-10-25_repro37_19.md`、`claude/handoff_2026-10-26_todo4.md`、`todo/todo1.md`（再現の仕組みと合格基準）、`todo/todo3.md`（batch別の規則と結果）
- ラベル：【決定】ユーザー承認済み、【照合済】一次資料で確認、【計算】、【推測】、【未確認】

## 概要
- 何をする実験か：Track 3の記録#37（MuonH：Muonの直交化した方向を、HyperBall〔更新の大きさをlr×‖p‖にし、更新の後にノルムを元の大きさに戻す〕で行う。行列のWDなし。補助AdamWは#36の調整済みの値を移植して再調整したもの）を、まず1×（batch 524,288 tokens、3,250 step）でコードを変えずに走らせて公開記録と照合し（段階(a)）、そのあとTODO3と同じ方法でbatchを1/4〜4倍に変え、val loss 3.28に届くstep数K*を測る（段階(b)・(c)）。
- 位置づけ：メンターの手順4（KL-SOAPやMuonHを1つずつ比べ、共通のval lossに達するstep数をbatch別に測る）の2つ目の手法。図A（横軸batch tokens、縦軸K*、両対数）のMuonHの曲線になり、TODO3のMuonWの曲線と比べる。
- 段階：(a) 1×の再現（元のコード、3本）→(b) batch別に走らせるコード（#37＋TODO2と同じ最小の差分）が元のコードと同じ計算をすることの確認と、1×・K＝3,250を最後まで走らせて途中の8点を保存（TODO7の親）→(c) batch別のK*。前の段階が合格したら次へ進む。
- 段階(a)の入力：`records/track_3_optimization/results/20260611_muonh_tuned_aux_3250/train_gpt_simple_muonh_tuned_aux_3250.py`（Track 3 commit 4ea6b93）、FineWeb 10B（`manifest_103.json`）。
- 段階(a)の出力：各runのstep 3,250のval loss・validation曲線・train_time・GPUメモリの最大値・SU、公開記録との比較表。W&B（group `exp03-step4-todo4`）とこのファイルに記録する。

## 目的
- 何を確かめるか（段階(a)）：#37を自分たちの環境（Bridges-2、PyTorch 2.14、H100×1）で走らせても、公開記録と有意な差がないか。
- なぜ行うか：メンターの方針（batchを広げる前に1×で公開記録と照合する。合わなければ設定・実装の差を先に確かめる）。環境が原因でlossがずれていると、MuonHのbatch別の結果をMuonWの結果や公開記録と比べられなくなる。
- 仮説（段階(a)）：Track 3の規則で比べたとき、#37の公開記録と有意な差がない。
- 段階(c)の仮説の扱い【決定 2026-10-25 10:00、(C)】：仮説を置かない探索的な実測。予想は段階(c)の改定で、結果を見る前に書く。

## 段階(a)：1×の再現
### 再現する記録【照合済：Track 3 commit 4ea6b93、2026-10-26】
| 項目 | #37（MuonH、補助AdamWを#36から移植して再調整） |
|---|---|
| 公開記録 | Track 3のREADMEの#37：3,250 step、3.2786（n＝10）。PR #324（kaiyue-wen）、2026/06/11 |
| 比較に使う元の値 | 3.278635（10本のlogのstep 3,250の値の平均、丸めない値。標準偏差0.00125、範囲3.27716〜3.28087）【計算：logから】 |
| 比較するstep | 3,250（最後のstep） |
| コード | `records/track_3_optimization/results/20260611_muonh_tuned_aux_3250/train_gpt_simple_muonh_tuned_aux_3250.py`（410行、SHA-256 `0e6bec478444692ce83f3c94f98f3ea1b09a899310bd38360f0637d0f7958403`）。10本のlogのコードの部分（最初の`====`の行の前まで）は、どれもこのファイル＋改行1つと一致する |
| 設定（コードのまま） | MuonH lr .018・mu .95（Nesterov、Newton-Schulz 12回）、行列のcooldown 1.0、行列のWDなし。補助AdamW embed .91・head .0064・scalar .0195、betas (.8, .95)、eps 1e-10、wd .001、cooldown .85。初期化は正規分布（std＝√0.33/√fan_in）にattn.proj×1.25・mlp.proj×3.0・mlp.fc×1.5、headは0にしない（コメントと違う、296〜315行）。評価は125 stepごとと最後 |
| 公開logの実行環境 | PyTorch 2.11.0+cu130、H100×8（logの413行）。1 stepの中央値206 ms（#36の公開logは155 ms）【計算】 |
| 走らせ方 | 1回ずつ別々のジョブ（引数`num_trials`は渡さない＝1回、277行）。公開の10本も1本ずつのlog |
| seed | コードにseedの設定がない（公開記録と同じ） |
| 回数 | 3回（r1、r2、r3） |

### 手順【決定 R1】
1. Claude Codeがspec 10-4を実装する（ブランチ`feat/10-4-repro37-19`）。
2. チャットのClaudeが実装をレビューする。
3. ユーザーがcommit・merge・pushする。このファイルのcommitが段階(a)の事前登録。
4. Bridges-2の2つ目の作業ツリー`~/soap-cbs-repro`を作り（またはpullし）、そこから投入する（CLAUDE.md 10節）。この作業ツリーでは、段階(a)のジョブがすべて終わるまでpullしない。
5. ジョブを投入する前に、ユーザーがメンターの指示からずれていないかを確かめる。
6. r1を走らせる（TODO5のKL-SOAP-Hのr1と同時でよい）。
7. 続行の条件（下）を満たせば、r2とr3を同時に走らせる。
8. 合格基準で判定し、結果の節に書く。

続行の条件（手順7）【決定 R2、TODO1と同じ形】：
- r1が最後まで終わり、val lossがすべて有限で、logのコードが取り込んだファイル＋改行1つと一致すること。
- |r1の値−3.278635|÷√(1/1＋1/10)＜0.004（差が±0.00420以内）。
- 時間・GPUメモリの最大値・validation曲線（公開の10本の平均と範囲に重ねた図）も、このときに確かめて記録する（判定には使わない）。
- 満たさなければ、r2・r3を走らせずに「不合格のときに調べる順序」に進む。r1も3回のうちの1回として数え、捨てない（Track 3の規則5）。

再投入の規則【決定、TODO1と同じ】：再投入してよいのは、ジョブが最後まで終わらなかったとき（時間切れ、nodeの障害など）だけ。val lossを見て再投入しない。再投入したrunはledgerに`retry_of`を記録し、判定にはr1〜r3のそれぞれで最後まで終わったrunを1つずつ使う。

### 測定する指標
- 主指標：step 3,250のval loss（logに出る小数5桁の値。コードを変えないので、それより細かい桁は得られない。TODO1と同じ）
- 副指標：validation曲線（125 stepごと）、train_time、GPUメモリの最大値（nvidia-smiの`memory.used`の30秒ごとの最大値）、SU（sacct）、hostname
- train lossは照合しない（公開logにもコードの出力にもない。TODO1と同じ）

### 合格基準【決定 R2】
- 判定式：|自分たちの平均−3.278635|÷√(1/3＋1/10)＜0.004なら「有意な差なし」とし、合格とする（Track 3のREADMEの記録どうしを比べる式。σ＝0.0013の3.08倍、片側p＜.001。差の絶対値で両方向に使うのはClaudeの追加、TODO1と同じ）。

| 記録 | 元の平均（n） | 許容幅 | 合格の範囲 |
|---|---|---|---|
| #37 | 3.278635（10） | ±0.002633（READMEの換算100 stepで0.0045により約59 step分）【計算】 | 3.276002〜3.281268 |

- 結果の書き方：「Track 3の規則による比較で、#37の公開記録と有意な差はなかった」と書く。「一致」「同等」とは書かない。
- 限界：示せるのは差が検出されなかったことだけ。n＝3では同等性を示せない（TODO1と同じ）。
- 記録だけ（判定に使わない）：各runの値、平均、標準偏差、差、統計量、係数2の案（|差|≤2×0.0013×√(1/3＋1/10)＝0.00171）、Track 3の有意性の規則（(3.28−平均)×√3≥0.004）、step 125・250のval loss。
- 不合格のときに調べる順序（一つずつ変える。batch別の段階には進まない）：
  1. 評価step・val tokens数・コードを照合する（GPUは使わない）
  2. 公開logと、途中のstepのvalidation曲線を比べる
  3. PyTorch 2.11（#37の公開logと同じ版）で、1 GPUのまま走らせる
  4. GPUの枚数を変える

### 元の記録との違い（変える変数）
公開記録のコードと設定は変えない。違うのは次の表の項目。

| 項目 | #37の元の記録 | 今回 |
|---|---|---|
| PyTorch | 2.11.0+cu130 | 2.14.0+cu130 |
| GPU | H100×8 | H100×1（8個のmicrobatchの勾配を足して1 step。コードの394〜400行がこの場合を想定） |
| 回数 | 10回（別々のプロセス） | 3回（別々のプロセス） |
| torch.compileのcache | 記録なし | ジョブごとに作業ディレクトリの中（`TORCHINDUCTOR_CACHE_DIR`・`TRITON_CACHE_DIR`）【決定 R8】。計算は変えないと考える【推測】 |

### 設定【決定】
| 項目 | 値 |
|---|---|
| コード | `third_party/modded_nanogpt/track3_37_muonh.py`（上のファイルのバイト列をそのまま。SHA256SUMSで照合） |
| モデル | GPT（12層、幅768、162,354,816パラメータ） |
| データ | FineWeb 10B、`$PROJECT/data/track3/fineweb10B`（train 103 shard＋val）、`manifest_103.json`（SHA-256 `a9c63e452b31436a6b98056e737645a12f02ca43932728e2c0364b9fa442cd28`）。3,250 stepで使うのは先頭の約17 shard |
| batch | 524,288 tokens |
| 実行環境 | Bridges-2のH100×1（GPU-shared）、PyTorch 2.14.0+cu130（`$PROJECT/envs/soap`）、torchrun、作業ツリー`~/soap-cbs-repro` |
| 作業ディレクトリ | `$PROJECT/runs/exp03/<ジョブ名>_j<jobid>/` |
| 時間の上限【決定 R6】 | r1は3時間。r2・r3はCAP_H＝ceil((1.3×T＋900秒)/3,600)時間、Tはr1のsacctの経過時間 |
| 名前【決定 R4】 | W&B group `exp03-step4-todo4`、run `exp03-step4-todo4_muonh37_repro_r<1〜3>_j<jobid>`、`job_type`・ledgerのrole `step4_repro`、ledger `experiment=exp03`、`method=muonh_track3_37` |
| 記録 | ledger（`$PROJECT/ledger/runs/<run_id>.json`）にjob ID、commit、コードとmanifestのSHA-256、GPU、hostname、ソフトウェアの版、`pip freeze`のSHA-256。ジョブの最後にW&Bに登録 |

### 固定する条件
コード（1文字も変えない）、データ、batch 524,288 tokens、モデル、3,250 step、ハイパーパラメータ。

### 費用【計算・推測】
- 見込み：1本約1.5時間、約3 SU【推測：TODO1の#36は1 GPUで1.10秒/step、公開logの1 stepの比206/155を同じと仮定して約1.46秒/step】。3本で約9 SU。
- 上限：r1 6 SU（3時間）、r2・r3は上の式で決まる（r1の経過が見込みどおり約1.5時間なら、ceil((1.3×5,400＋900)/3,600)＝3で各3時間、計12 SU）。合計の上限の見込み約18 SU。
- SUはsacctの経過時間から数える（CLAUDE.md 4.2）。投入の前にCLAUDE.md 4.4の3を確かめる。

### 結果の使い道（結果を見る前に決める）【決定 R7】
- 合格した場合、3本のstep 3,250のval lossを、段階(c)の当てはめの1×・K＝3,250の点に使う（TODO3でTODO1の3本を使ったのと同じ）。条件：段階(b)で、batch別に走らせるコードが1×で元の#37と同じ計算をすると確かめられたこと。runは捨てない。
- 1本の時間とSUは、段階(b)・(c)の費用の見積もりに使う。
- 不合格の場合、段階(b)・(c)に進まず、上の順序で原因を切り分け、メンターに報告する。

## 段階(b)・(c)
段階(b)のrunを投入する前に、段階(b)の内容（決定論モードでのビット単位の一致、B_full、8点の保存）を改定で追記する。段階(c)の1回目を投入する前に、段階(c)の内容（K*(1×)の見込みと1回目のK、Kの決め方、当てはめ、8×・1/8×・K_maxの規則、MuonWとの比べ方、比較の前提の表、予想）を改定で追記する。比べ方はMuonHのbatch別の結果を見る前に決める（CLAUDE.md 4.1、8節の2）。

## 結果
（段階(a)の結果は、判定の後にここに書く）

## 改定の記録
（なし）

## 参照
- プロジェクトの資料：`claude/handoff_2026-10-26_todo4.md`、`claude/step4_decisions_2026-10-25.md`、`claude/step4_plan_2026-10-25.md`、`claude/handoff_2026-10-25_repro37_19.md`、`claude/todo3_decisions_2026-10-25.md`
- 実装のspec：`specs/exp03/10-4_repro37_19.md`
- Track 3（commit 4ea6b93）：`records/track_3_optimization/README.md`の#5・#37の行、`records/track_3_optimization/results/20260611_muonh_tuned_aux_3250/`（コードと10本のlog）
- 関連するTODO：`todo/todo1.md`（再現の仕組み、合格基準）、`todo/todo3.md`（batch別の規則、MuonWの結果）、`todo/todo5.md`（KL-SOAP-Hの1×の再現、並行して走らせる）
