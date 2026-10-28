# TODO5：KL-SOAP-H（Track 3 #19）の1×の再現と、batch別の到達step数K*（exp03）

- 作成：2026-10-26（チャットのClaude、TODO4のチャット）。この版は段階(a)（1×の再現）の事前登録だけ。KL-SOAP-Hの1×の再現は、TODO4のMuonHの1×の再現と並行して走らせる【決定 2026-10-26 11:14、step4_decisions A節の並行投入の条件のもと】。段階(b)・(c)（batch別）は、TODO5の新しいチャットで、それぞれのrunを投入する前に改定で追記する
- 状態：段階(a)の事前登録（未投入）。実装の詳細は`specs/exp03/10-4_repro37_19.md`（TODO4と共通のspec）
- メンターの承認：手順4の計画（手法の順番MuonW→MuonH→KL-SOAP-H、到達stepの測り方ほか）に「良さそうです」（2026-10-25、ユーザーの報告。`todo/todo4.md`の冒頭と同じ）
- 根拠の資料：`claude/step4_decisions_2026-10-25.md`（v3、A節と1〜8）、`claude/handoff_2026-10-25_repro37_19.md`、`todo/todo1.md`、`todo/todo4.md`
- ラベル：【決定】ユーザー承認済み、【照合済】一次資料で確認、【計算】、【推測】、【未確認】

## 概要
- 何をする実験か：Track 3の記録#19（KL-SOAP-H：Linら arXiv 2509.03378のKL-SOAP〔Shampooの左右の行列をKLダイバージェンスの最小化の見方で推定し、その固有基底の中でAdamを行う〕に、HyperBall〔更新の大きさをlr×‖p‖にし、更新の後にノルムを元の大きさに戻す〕を組み合わせたもの）を、まず1×（batch 524,288 tokens、3,125 step）でコードを変えずに走らせて公開記録と照合し（段階(a)）、そのあとbatch別にval loss 3.28に届くstep数K*を測る（段階(b)・(c)、TODO5のチャット）。
- 位置づけ：メンターの手順4の3つ目の手法で、研究の主な対象のKL-SOAPに最も近い公開設定（Track 3にHyperBallなしの単独のKL-SOAPの記録はない、step4_decisions 1節(c)）。1×の再現だけを先に並行して走らせる理由：1 GPU・PyTorch 2.14では未実行で、最も不確かな手法であること、1 stepの時間（約2.4〜2.9秒【推測】）がTODO5の費用と日程（11/9のBridges-2の停止まで）を決めること。
- 段階(a)の入力：`third_party/modded_nanogpt/track3_19_klsoap_h.py`（2026-10-24に取り込み済み）、FineWeb 10B（`manifest_103.json`）。
- 段階(a)の出力：各runのstep 3,125のval loss・validation曲線・train_time・GPUメモリの最大値・SU、公開記録との比較表。W&B（group `exp03-step4-todo5`）とこのファイルに記録する。

## 目的
- 何を確かめるか（段階(a)）：#19を自分たちの環境（Bridges-2、PyTorch 2.14、H100×1）で走らせても、公開記録と有意な差がないか。あわせて、1 stepの時間を実測する。
- なぜ行うか：メンターの方針（batchを広げる前に1×で公開記録と照合する。合わなければ設定・実装の差を先に確かめる）と、TODO5の費用の見積もり。
- 仮説（段階(a)）：Track 3の規則で比べたとき、#19の公開記録と有意な差がない。

## 段階(a)：1×の再現
### 再現する記録【照合済：Track 3 commit 4ea6b93、2026-10-26】
| 項目 | #19（KL-SOAP-H） |
|---|---|
| 公開記録 | Track 3のREADMEの#19：3,125 step、3.2780（n＝6）。PR #290（kaiyue-wen）、2026/05/08 |
| 比較に使う元の値 | 3.2780033（6本のlogのstep 3,125の値の平均＝19.66802/6、丸めない値。標準偏差0.00078、範囲3.27706〜3.27895）【計算：logから。`summary.md`の表とも一致】 |
| 比較するstep | 3,125（最後のstep） |
| コード | `records/track_3_optimization/results/20260508_klsoap_h_clean_tuple_sweep/b1095_sh090/klsoap-h-b1095_sh090-K3125-seed-1.full.txt`の最初の`====`の行の前まで（487行、SHA-256 `a3128b821d31f2ec22151ecd6312523f88a2bb4df35f6c18457cd546126f4d08`）。seed 1〜6のlogのコードの部分は同じ（`third_party/modded_nanogpt/SOURCE.md`）。リポジトリに別の.pyファイルはなく、READMEの指示どおりlogから取り出したもの |
| 設定（コードのまま） | KL-SOAP-H lr .018、β1 .95、β2 .9、shampoo_beta .9、eps 1e-8、precondition_frequency 1（毎stepにQR 1回で基底を更新）、行列のcooldown 1.0、行列のWDなし。補助AdamW embed .3・head 1/320・scalar .01、betas (.8, .95)、eps 1e-10、wd 0、cooldown 0.4。初期化はreset_parametersのあとattn.proj×1.25・mlp.proj×3.0・mlp.fc×1.5、headは0。評価は125 stepごと、最後の10%は25 stepごと、と最後 |
| 公開logの実行環境 | PyTorchの版とGPUの枚数はlogに記録がない【未確認】（handoffの「PyTorch 2.10、8×H100」は根拠を確かめられない）。train_timeは1,046〜1,292秒（`summary.md`）、1 stepの中央値351 ms【計算】 |
| 走らせ方 | 1回ずつ別々のジョブ（コードの`num_trials`は1に固定） |
| seed | 環境変数`KL_SOAP_SEED`（コードの338行、既定1）。公開の6本はseed 1〜6 |
| 回数 | 3回、seed 7・8・9【決定 R3】 |

- seedを7〜9にした理由【決定 R3】：公開の6本と同じseedを使うと初期値が公開のrunと同じになり、比較式が前提にする「独立な2群」にならない。seedは公開のコードの機能（環境変数）で与えるので、コードは変えない。
- 公開の値の偏り【推測】：公開の6本は、β1が0.90と0.95の2組を各6本走らせ、Track 3の規則を通った0.95の組（`summary.md`。0.90の組は平均3.28294で不合格）。結果を見て選んだ組の平均は良い側に少し偏りうるので、こちらの平均が公開の平均より少し高く出ることがありうる。合格基準は変えず、限界として結果に書く。

### 手順【決定 R1】
1. Claude Codeがspec 10-4を実装する（TODO4と同じブランチ`feat/10-4-repro37-19`）。
2. チャットのClaudeが実装をレビューする。
3. ユーザーがcommit・merge・pushする。このファイルのcommitが段階(a)の事前登録。
4. Bridges-2の`~/soap-cbs-repro`から投入する（CLAUDE.md 10節）。この作業ツリーでは、TODO4・TODO5の段階(a)のジョブがすべて終わるまでpullしない。
5. ジョブを投入する前に、ユーザーがメンターの指示からずれていないかを確かめる。
6. r1（seed 7）を走らせる（TODO4のMuonHのr1と同時でよい）。
7. 続行の条件（下）を満たせば、r2（seed 8）とr3（seed 9）を同時に走らせる。
8. 合格基準で判定し、結果の節に書く。

続行の条件（手順7）【決定 R2、TODO1と同じ形】：
- r1が最後まで終わり、val lossがすべて有限で、logのコードの部分（最初の`====`の行の前まで）が取り込んだファイル＋改行1つと一致し（コードは自分自身をprintでlogに書くので改行が1つ増える。取り込んだファイルは公開logから取り出したもので、すでに元のファイルより改行が1つ多いので、今回のlogは公開logより改行が1つ多くなる。10〜11・332行）、logの`Using seed=7`がledgerのseedと一致すること。
- |r1の値−3.2780033|÷√(1/1＋1/6)＜0.004（差が±0.00432以内）。
- 時間・GPUメモリの最大値・validation曲線（公開の6本の平均と範囲に重ねた図）も、このときに確かめて記録する（判定には使わない）。
- 満たさなければ、r2・r3を走らせずに「不合格のときに調べる順序」に進む。r1も3回のうちの1回として数え、捨てない。

再投入の規則【決定、TODO1と同じ】：ジョブが最後まで終わらなかったときだけ、同じseedで再投入する。val lossを見て再投入しない。ledgerに`retry_of`を記録する。

### 測定する指標
- 主指標：step 3,125のval loss（logに出る小数5桁の値。コードを変えないので、それより細かい桁は得られない。TODO1と同じ）
- 副指標：validation曲線（125 stepごと、最後の10%は25 stepごと）、train_time、1 stepの時間、GPUメモリの最大値、SU（sacct）、hostname
- train lossは照合しない（公開logにもコードの出力にもない）

### 合格基準【決定 R2】
- 判定式：|自分たちの平均−3.2780033|÷√(1/3＋1/6)＜0.004なら「有意な差なし」とし、合格とする（Track 3のREADMEの式、TODO1と同じ扱い）。

| 記録 | 元の平均（n） | 許容幅 | 合格の範囲 |
|---|---|---|---|
| #19 | 3.2780033（6） | ±0.002828（READMEの換算により約63 step分）【計算】 | 3.275175〜3.280832 |

- 結果の書き方：「Track 3の規則による比較で、#19の公開記録と有意な差はなかった」と書く。「一致」「同等」とは書かない。
- 限界：差が検出されなかったことしか示せない。n＝3と6では同等性を示せない。公開の値は2組から選ばれた組の平均（上）。
- 記録だけ（判定に使わない）：各runの値、平均、標準偏差、差、統計量、係数2の案（|差|≤2×0.0013×√(1/3＋1/6)＝0.00184）、Track 3の有意性の規則（(3.28−平均)×√3≥0.004）、step 125・250のval loss。
- 不合格のときに調べる順序（一つずつ変える。batch別の段階には進まない）：
  1. 評価step・val tokens数・コード・seedを照合する（GPUは使わない）
  2. 公開logと、途中のstepのvalidation曲線を比べる
  3. PyTorch 2.11（承認済みの切り分け用の版。#19の公開logの版は未確認）で、1 GPUのまま走らせる
  4. GPUの枚数を変える

### 元の記録との違い（変える変数）
| 項目 | #19の元の記録 | 今回 |
|---|---|---|
| PyTorch | 記録なし【未確認】 | 2.14.0+cu130 |
| GPU | 記録なし【未確認】（コードは1・2・4・8 GPUを想定、316行の`assert 8 % dist.get_world_size() == 0`） | H100×1（8個のmicrobatchの勾配を足して1 step。optimizerの計算も1枚で全行列を受け持つ） |
| seed | 1〜6 | 7〜9 |
| 回数 | 6回 | 3回 |
| torch.compileのcache | 記録なし | ジョブごとに作業ディレクトリの中【決定 R8】。計算は変えないと考える【推測】 |

### 設定【決定】
| 項目 | 値 |
|---|---|
| コード | `third_party/modded_nanogpt/track3_19_klsoap_h.py`（SHA256SUMSで照合） |
| モデル | GPT（12層、幅768、162,354,816パラメータ） |
| データ | FineWeb 10B、`$PROJECT/data/track3/fineweb10B`、`manifest_103.json`（SHA-256 `a9c63e452b31436a6b98056e737645a12f02ca43932728e2c0364b9fa442cd28`） |
| batch | 524,288 tokens |
| 実行環境 | Bridges-2のH100×1（GPU-shared）、PyTorch 2.14.0+cu130（`$PROJECT/envs/soap`）、torchrun、作業ツリー`~/soap-cbs-repro` |
| 作業ディレクトリ | `$PROJECT/runs/exp03/<ジョブ名>_j<jobid>/` |
| 時間の上限【決定 R6】 | r1は5時間。r2・r3はCAP_H＝ceil((1.3×T＋900秒)/3,600)時間、Tはr1のsacctの経過時間 |
| 名前【決定 R4】 | W&B group `exp03-step4-todo5`、run `exp03-step4-todo5_klsoaph19_repro_s<7〜9>_j<jobid>`、`job_type`・ledgerのrole `step4_repro`、ledger `experiment=exp03`、`method=klsoaph_track3_19` |

### 固定する条件
コード（1文字も変えない）、データ、batch 524,288 tokens、モデル、3,125 step、ハイパーパラメータ。

### 費用【計算・推測】
- 見込み：1本約2.4時間、約5 SU【推測：公開logの1 stepの中央値351 msに、#36の1 GPUと8 GPUの比1.10秒/155 msを掛けて約2.5秒/step】。3本で約15 SU。
- 上限：r1 10 SU（5時間）、r2・r3は上の式で決まる（見込みどおりなら各4時間、計16 SU）。合計の上限の見込み約26 SU。

### 結果の使い道（結果を見る前に決める）【決定 R7】
- 合格した場合、3本のstep 3,125のval lossを、段階(c)の当てはめの1×・K＝3,125の点に使う。条件：段階(b)で、batch別に走らせるコードが1×で元の#19と同じ計算をすると確かめられたこと。runは捨てない。段階(b)・(c)のrunのseedの扱いはTODO5のチャットで決める（そのとき、再現の3本がseed 7〜9であることを比較の前提の表に書く）。
- 1 stepの時間とSUは、TODO5の段階(b)・(c)の費用の見積もり（step4_plan 9節の約92〜113 SU、1/4×の扱い）に使う。
- 不合格の場合、段階(b)・(c)に進まず、上の順序で原因を切り分け、メンターに報告する。

## 段階(b)・(c)
TODO5の新しいチャットで、それぞれのrunを投入する前に改定で追記する。KL-SOAP-Hの1/4×を入れるかは、Muon系（TODO3・TODO4）の結果を見てから決める（step4_decisions 2節）。

## 結果
（段階(a)の結果は、判定の後にここに書く）

## 改定の記録
（なし）

## 参照
- プロジェクトの資料：`claude/step4_decisions_2026-10-25.md`、`claude/step4_plan_2026-10-25.md`、`claude/handoff_2026-10-25_repro37_19.md`
- 実装のspec：`specs/exp03/10-4_repro37_19.md`
- Track 3（commit 4ea6b93）：`records/track_3_optimization/README.md`の#8・#19の行、`results/20260508_klsoap_h_clean_tuple_sweep/summary.md`と`b1095_sh090/`の6本のlog
- 文献：Linら、Understanding and Improving Shampoo and SOAP via Kullback-Leibler Minimization（arXiv 2509.03378、ICLR 2026）
- 関連するTODO：`todo/todo1.md`、`todo/todo4.md`
