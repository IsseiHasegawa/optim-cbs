# TODO2（改）：batchと学習の長さを変えられるコードの準備と、#36と同じ計算であることの確認（exp03）

- 作成：2026-10-25。手順4（batch別の到達step数）の計画に合わせて、延期していたTODO2（記録・保存・LR schedule・seedの追加、`claude/todo2_decisions_2026-10-24.md`）の中身を置き換えたもの
- 状態：事前登録（下書き）。実装の詳細は`specs/exp03/10-2_todo2rev_sweep36.md`（改定2、改定1の節が本文に優先）
- 改定2（2026-10-25 16:40 EDT、detの再投入の前、合格基準は変えない）：det job 49822575で、seedを設定しない#36では別々のプロセスの初期値が違うことが分かった（step 0で、乱数で初期化する49個のtensorだけが違い、同じコードのnew対e25も同じく違った）。比べる前提（同じ初期値）が成り立っていなかったので、このjobは改造の判定に使わず、記録を残したうえで無効にする。決定論モードの観測では、観測スクリプトの側でseedを固定する（`PROBE_SEED=1`、3本とも同じ）。#36と新しいコードは変えず、本番のrun（B_full、TODO3以降）はseedなしのまま。
- 改定1（2026-10-25 13:05 EDT、ジョブの前）：メンターの返信（2026-10-25 11:44〜11:45 EDT）を受けて、途中経過の保存を追加した。あわせて、実装のレビューで見つかった事前登録と実装の食い違い3点（勾配のノルムの書き方、e25の合格基準、記録が動いたかの確認）を直した。メンターの返信へのこちらの理解（下の「メンターの返信」）は、2026-10-25 13:09 EDTまでにメンターが承認した
- 根拠の資料：`claude/step4_decisions_2026-10-25.md`（v3、決めること1〜8、2026-10-25 10:14 EDT承認）、`claude/step4_plan_2026-10-25.md`、`claude/todo2rev_decisions_2026-10-25.md`（このTODOの決めること1〜7、2026-10-25 10:43〜11:02 EDT承認）
- ラベル：【決定】ユーザー承認済み（2026-10-25）、【未確認】未検証、【推測】Claudeの推測

## 概要
- 何をする作業か：Track 3の基準コード#36（`train_gpt_simple.py`）の写しを作り、batchと学習の長さK（と評価の間隔・記録・途中経過の保存）だけを変えられるようにする。そのうえで、batch 1×・K＝3,250のとき元の#36と同じ計算になることを確かめる。あわせて、FineWeb 10Bのtrainを103 shardまで取得する。
- 位置づけ：メンターの手順4（KL-SOAPやMuonHを1つずつ比べ、共通のval lossに達するstep数をbatch別に測る）の最初の作業項目。TODO3（#36のbatch別K*）、TODO4（#37 MuonH）、TODO5（#19 KL-SOAP-H）は、このコードの差分を使う。Track 3は公式にはbatch固定なので、batch sweepはTrack 3を土台にした別の実験として扱う（メンターの指示）。
- 入力：`third_party/modded_nanogpt/track3_36_muon.py`（変えない）、FineWeb 10B（`kjj0/fineweb10B-gpt2`）、TODO1のr1〜r3（費用0の参照）。
- 出力：`scripts/track3_sweep36.py`と共通の部品、確認の結果（ビット単位の一致の表、B_fullの最終val loss・時間・GPUメモリ）、B_fullの途中経過8点（MuonWのCBSの推定の親になる）、103 shardのデータと新しいmanifest。W&Bとこのファイルに記録する。

### メンターの返信（2026-10-25 11:44〜11:45 EDT）と、こちらの理解（確認を送付し、メンターが承認、2026-10-25 13:09 EDTまでに）
- 到達step：長さKを変えたrunを何本か走らせ、最終val lossが3.28になるKを求める。どのKでも届かなければ、Chinchillaを超えるtoken数までKを伸ばす。
- CBSの推定：各手法の公開設定（1×で調整済みのLR・WD）のrunだけで、学習中に8回くらい取る。途中のcheckpointからbatchを変えて少し学習させる方法で行い、gradient noise scaleは全runで記録する。
- このTODOへの影響：B_fullを、MuonWのCBSの推定の親のrunにするため、途中経過を8点保存する。保存したものを読み込んで分岐させる機能と、分岐のやり方は、CBSの推定を設計するTODOで決める（2026-10-25 12:59 EDT承認）。

## 目的
- 何を確かめるか：新しいコードが、batch 1×・K＝3,250で元の#36と同じ計算をすること。記録を足しても計算が変わらないこと。
- なぜ行うか：TODO3以降の到達step数は、すべてこのコードで測る。TODO3は1×・K＝3,250の点にTODO1の3本（元の#36）も使うので、新しいコードが元と同じ計算でなければ、点を混ぜられない。また、メンターの指示「公開設定を変えず、まず完走してメモリ・時間・曲線を確かめる」を、新しいコードにも当てはめる。
- 仮説：(1) 決定論モードでは、新しいコード（記録すべてオン）と元の#36の全parameterとoptimizerの状態が、step 250までビット単位で一致する。(2) 通常のモードで最後まで走らせた新しいコードの最終val lossは、Track 3の式で#36の公開記録と有意な差がない。

## 何をするか
### 新しいコードで変えてよいもの【決定】
承認済みの設計（step4_decisions v3の4・7・8）の範囲だけ。

| 項目 | #36 | 新しいコード |
|---|---|---|
| batch | 524,288 tokens（249行） | 524,288×b tokens。65,536の倍数。mbsは64系列のまま |
| 学習の長さ | 3,250 step（267行） | K step。scheduleは#36と同じ式（`progress=step/K`、30%一定→70%で0、warmupなし） |
| 評価の間隔 | 125 stepごと、最後の10%は25 stepごと（328行） | 消費tokenが65,536,000の倍数に初めて達したstepと、最後のstep（下の規則）。val_tokensとmbsは#36のまま |
| 記録 | val lossとtrain_timeだけ | 下の「記録するもの」を足す。記録は読むだけで、計算を変えない |
| 途中経過の保存 | なし | 指定したstepで保存する（下の「途中経過の保存」）。保存は読むだけで、計算を変えない。読み込む機能はこのTODOでは作らない |
| 設定の渡し方 | なし（257行の`num_trials`は`sys.argv[-1]`） | 環境変数。`num_trials`の行には触れず、引数は渡さない |

変えないもの：LR・β・momentum・weight decay（step基準の値のまま）、初期化、data loaderの関数（27〜52行、1文字も変えない）、modelの定義、lossの和（`reduction="sum"`）、optimizerの式、勾配の集約（microbatchの和）。seedの設定は足さない（#36と同じ、ledgerは`torch_default`）。

### 評価点の規則【決定】
- 評価するstep：m＝1、2、…について、ceil_div(m×65,536,000, batch tokens)のstep（消費tokenが65,536,000×mに初めて達したstep）、step 0、最後のstep K。重なれば1回。
- 1×では125 stepごとで、TODO1・#36と同じ評価点になる（最後の10%の25 stepごとの評価はない）。2×・4×では評価点がtokenの区切りから最大0.8%・2.4%（8×で5.6%）ずれるので、各評価点の実際の消費tokenを記録する。
- 図Aは最終val lossからK*を求めるので、評価の間隔は図Aに影響しない。

### 記録するもの【決定】
- 各評価点：step、消費token、val loss（全桁）、時間。
- 毎step：optimizerに実際に入っている各groupの`lr`（式から計算した値ではない。LRの減衰の配線をstep 975以降も確かめるため）。
- 13,107,200 tokensごと（1×で25 step、端数は評価点と同じ規則）：最初のmicrobatch（常に65,536 tokens）の和の勾配の二乗ノルムと、batch全体の和の勾配の二乗ノルム（optimizerのstepの前に計算する。optimizerのparam_groupごと＝Muonの行列と補助のparameterを分ける）、それぞれのtoken数（65,536とbatch tokens）、更新のノルム（実際の重みの変化）、そのstepのtrain lossと消費token。token数で割った値（平均の勾配の二乗ノルム、gradient noise scaleの材料）は、記録した和の値とtoken数から解析の側で計算する。
- runごと：b、K、最終val loss（全桁）、消費token、shardの末尾で捨てたtoken、時間、GPU、hostname、SU、コードのSHA-256（`track3_sweep36.py`と共通の部品の両方）、データのmanifest、backendの設定（TF32など）。

### 途中経過の保存【決定 2026-10-25 12:59・13:04 EDT】
- 保存するstep：全体のstep数Kを8等分した区切り、ceil(K×j÷8)（j＝1〜8、整数で計算）。「step sの途中経過」はs回の更新の後の状態。B_full（K＝3,250）では407、813、1,219、1,625、2,032、2,438、2,844、3,250。
- 中身：modelの重み、全optimizerのstate_dict（param_groupの設定を含む）、step、データの読み込み位置（shardの番号と位置。shardの計画から計算する）、設定、2つのコードのSHA-256、torchの版。
- 保存先：B_fullは`$PROJECT/checkpoints/<run_id>/`（CLAUDE.md 6節）。書きかけのファイルを残さない（一時ファイル→名前の変更）。各ファイルのバイト数・SHA-256・保存にかかった時間を記録する。
- 大きさ【推測：todo2_decisions F7】：1回約1.4 GB、B_fullで約11 GB。Oceanの残り370 GB。
- 根拠：メンターの「学習を通じて8回くらい」を、全体の8等分として読んだ（Claudeの判断、文献で決まった間隔ではない）。どの点から分岐させるかは、CBSの推定を設計するTODOで選ぶ。

### 投入前の確認（新しいコードに入れる）【決定】
- 必要なshard数を、data loaderの規則（46行：`pos+batch_size+1>=len(tokens)`で次のshard）で数え、手元のshard数が足りなければ学習の前に止める。shardを使い切るとrunが落ちるため（46〜47行）。

### データ【決定】
- `cached_fineweb10B.py 103`で、trainを103 shardまで取得する（追加83 shard、約16.6 GB【計算】）。既存の20 shardは書き換えない（8行目で飛ばす）。
- manifestを作り直す。TODO1の記録が参照している今のmanifest（SHA-256 `4dfef810…`）は、別名で残す。
- Oceanの残り370 GB（`projects`、2026-10-25 10:40 EDT）。

### 確認の方法【決定】
1. CPUのテスト（Mac、pytest）：scheduleの倍率がK＝3,250で#36の式と全step`==`、評価点・記録点・保存点の一覧が規則どおり、必要shard数の計算が46行の規則の数え上げと一致、batchが65,536の倍数でmbsで割り切れる、`val_tokens`と評価のmbsがbに依らない、data loaderの関数が#36と同一（diff）、保存したものを読み込むと重みとoptimizerの状態がビット単位で戻ること、保存の前後で重み・勾配・optimizerの状態が1ビットも変わらないこと。
2. 観測スクリプト`scripts/track3_probe.py`：元の#36（ファイルは変えない）と新しいコードを同じ方法で走らせ、step s（s回の更新の後）の全parameterとoptimizerの状態を、s＝0、1、2、3、10、50、125、250で保存し、s＝250で止める。決定論モードの観測では、対象を走らせる前に`torch.manual_seed(1)`を呼び、すべてのrunを同じ初期値から始める（改定2）。
3. 決定論モードのジョブ（H100×1、1ジョブで順に3本）：
   - A_det：元の#36（K＝3,250、probeでstep 250まで）
   - B_det：新しいコード（b＝1、K＝3,250、記録すべてオン、step 125と250で途中経過を保存）
   - B_det_e25：B_detの評価の間隔を13,107,200 tokens（25 step）にしたもの（保存もB_detと同じ）
4. 通常のモードのジョブ（H100×1）：B_full（新しいコード、b＝1、K＝3,250、記録すべてオン、途中経過を8点保存、probeなし、最後まで）。3の合格の後に投入する。
5. 合わなかったとき（一つずつ）：A_detをもう1本（A対A）で決定論モード自体の再現を確かめる → 記録をオフにしたB0_det（保存はB_detと同じ）で、原因が改造か記録かを分ける。決定論モードがエラーで動かないときは止めて、ユーザーが次を決める【未確認：前例は旧train.pyのbf16＋compileだけ】。

- 決定論モードは、attentionなどのkernelが本番と違う（PyTorch 2.14 Reproducibility）。決定論モードで確かめるのは改造の論理だけで、本番のモードではB_fullで確かめる。
- 通常のモードでは、同じ#36でもstep 125で約0.017ずれる（TODO1のr1〜r3、todo1.md 161〜167行）。そのため通常のモードの途中の値は合否に使わない。

### 手順【決定】
1. Claude Codeがspec 10-2を実装する（ブランチ`feat/10-2-todo2rev-sweep36`）。CPUのテストを走らせ、出力をチャットに報告する。
2. チャットのClaudeが実装をレビューする（承認済みの範囲の外の変更がないか、#36とのdiff）。
3. ユーザーがcommit・merge・pushし、Bridges-2でpullする（実行中のジョブがないことを先に確かめる）。
4. ジョブを投入する前に、ユーザーがメンターの指示からずれていないかを確かめる（ユーザーの依頼）。
5. データ取得のジョブ（V100）→決定論モードのジョブ→（合格なら）B_full。
6. 下の合格基準で判定し、このファイルの結果の節に書く。

### 測定する指標
- 主指標：決定論モードでの、8時点の全parameterとoptimizerの状態のビット単位の一致。B_fullの最終val loss（step 3,250）。
- 副指標（判定に使わない）：B_fullのsacctの経過時間（TODO1：r1 1:10:27）、GPUメモリの最大使用量（nvidia-smiの`memory.used`、TODO1：36,025 MiB）、validation曲線（TODO1のr1〜r3・公開10回と125 stepごとの点で照合）、記録を足したことによる時間の増え方。

## 設定【決定】
| 項目 | 値 |
|---|---|
| 元のコード | `third_party/modded_nanogpt/track3_36_muon.py`（SHA-256 `d39470e5…`、変えない） |
| 新しいコード | `scripts/track3_sweep36.py`、`scripts/track3_sweep_common.py`、`scripts/track3_probe.py` |
| モデル・ハイパーパラメータ | #36のまま（Muon lr .025・wd .05、補助AdamW lr .7/.004/.015・wd .001） |
| batch・K | b＝1（524,288 tokens）、K＝3,250 |
| データ | FineWeb 10B、train 103 shard＋val、新しいmanifest |
| 実行環境 | Bridges-2のH100×1、PyTorch 2.14（`$PROJECT/envs/soap`）、torchrun |
| 決定論モード | `torch.use_deterministic_algorithms(True, warn_only=False)`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`（sbatchでプロセスの前に設定）。TF32の設定は変えない |
| 作業ディレクトリ | `$PROJECT/runs/exp03/<ジョブ名>_j<jobid>/`。runごとに`TORCHINDUCTOR_CACHE_DIR`を分ける |
| 名前 | W&B group `exp03-step4-todo2`。run `exp03-step4-todo2_muon36_<確認>_<モード>_B<batch tokens>_K<K>_j<jobid>`（確認：orig、new、new0、e25、origrep、full。モード：det、prod）。例：`exp03-step4-todo2_muon36_full_prod_B524288_K3250_j<jobid>` |

### 変える変数・固定する条件
- 変える変数：コード（元の#36→新しいコード）。決定論モードの比較では、ほかの条件はすべて同じ。
- 固定する条件：上の「変えないもの」すべて、データ、batch 1×、K＝3,250、GPUの種類。

### 費用
| ジョブ | ジョブ数 | 上限（時間） | 上限（SU） | 見込み（SU） |
|---|---|---|---|---|
| データ取得（V100） | 1 | 1 | 1 | 0.1未満【推測：TODO1の20 shardで0.02】 |
| 決定論モード（A_det、B_det、B_det_e25） | 1 | 2 | 4 | 約1.6【推測：1 step約1.1秒×1.55〜1.80、compile込みで1本10〜15分】 |
| B_full（通常のモード） | 1 | 2 | 4 | 約2.4【推測：TODO1のr1 2.35 SU＋記録の分】 |
| 合わなかったとき（A対A、B0_det） | 0〜1 | 2 | 4 | 約1【推測】 |
| 合計 | | | 13 | 約4〜5 |

SUの残り2,304（`projects`、2026-10-25 10:40 EDT）。SUはsacctの経過時間から数える（CLAUDE.md 4.2）。

## 合格基準【決定】
- CPUのテストがすべて通ること。
- 決定論モード：A_detとB_detで、s＝0、1、2、3、10、50、125、250の全parameterとoptimizerの状態がビット単位で一致し、s＝0の全param_groupの設定（lr、initial_lr、betas、eps、weight_decay、fused、mu）が一致し、logのval loss（step 0・125・250、5桁）が一致すること。B_detの記録（`metrics.jsonl`）に、評価・lr・勾配の3種類がそれぞれ1回以上あり、step 125・250の保存がそろっていること（記録と保存が実際に動いた上での一致であることを確かめるため）。B_det_e25とB_detが、同じ8時点でビット単位で一致し、共通の評価点（step 0・125・250）のval lossが一致すること。
- B_full：最後まで終わり、val lossがすべて有限で、|最終val loss−3.278659|÷√(1/1＋1/10)<0.004（3.27446〜3.28285）。毎stepの`lr`の記録が#36の式と全step`==`。評価点が規則どおり。8点の保存がそろい、各ファイルのSHA-256が記録されていること。
- 結果の書き方：決定論モードで一致すれば「決定論モードで、新しいコードは元の#36と最初の250 stepでビット単位で同じ計算をした」と書く。B_fullは「Track 3の比較式で公開記録と有意な差はなかった」と書く。「一致」「同等」とは書かない。
- 記録だけするもの：B_fullの時間・GPUメモリ・曲線。「seedなしで別プロセスでも初期化が同じか」（todo2_decisions G3）は、job 49822575で「同じにならない」と分かった（結果の節に書く）。

### 結果の使い道（結果を見る前に決める）【決定 2026-10-25 10:58】
- B_fullの最終val lossを、TODO3の1×・K＝3,250の4本目の点として使う（Track 3の規則5：走らせたrunを捨てない）。
- B_fullの経過時間を、TODO3〜5の本数とSUの見積もりの更新に使う。
- B_fullの8点の途中経過を、MuonWのCBSの推定（後のTODO）の親に使う。
- B_fullが合格基準を満たさなかった場合【決定 2026-10-25 13:56 EDT、B_fullの投入前】：TODO3に進まない。B_fullの最終val lossはTODO3の点として使わず、8点の途中経過もCBSの推定の親に使わない。runの記録は残し（CLAUDE.md 3節）、原因をチャットで切り分けてから次を決める。

## 結果から言えること・言えないこと（事前に書いておく）
- 言えること（合格のとき）：b＝1・K＝3,250で、改造と記録は#36の計算を変えない（決定論モードで最初の250 step、LRの値は全step）。通常のモードでも最終val lossはTrack 3の基準で#36と区別できない。
- 言えないこと：b≠1で#36と同じ計算であること（比べる相手がない。b≠1で変わるのはbatch_sizeの値とmicrobatchの数だけで、data loader・scheduleの式・評価の規則はCPUのテストで確かめる）。通常のモードのkernelでのビット単位の一致。step 250より後の重みの一致（LRの値は全stepで確かめるが、重みは確かめない）。保存したものから分岐させたrunが正しく続くこと（読み込む機能は後のTODOで作り、そこで確かめる）。

## 結果
（未記入）
