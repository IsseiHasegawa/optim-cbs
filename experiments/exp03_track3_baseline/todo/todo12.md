# TODO12：MuonW・MuonH・Muonの比較（WD、Hyperball、momentum）（exp03）

- 作成：2026-11-02（チャットのClaude）。状態：段階1の事前登録（2026-11-02 21:52 ESTユーザー承認、改定1〔2026-11-02 23:16 EST〕、改定2〔2026-11-03 00:32 EST、基準の確定〕、どちらもGPUのrunの前、未commit。独立レビュー1回〔2026-11-02、経緯を渡さず一次資料とspecを読ませた〕の指摘を反映済み）。B0〜B7の基準の数値は、GPUのjobを投入する直前にユーザーと確認して確定し、このファイルに書いてからcommitする。
- 位置づけ：2026-11-01のメンターとのmeeting「まずMuonWとMuonHで、1つの基準を変えて実験する」（「1つの基準」は「1条件ずつ変える」の意味、2026-11-02ユーザーの確認）。全体の計画はClaude Docsの「MuonW・MuonH・Muonの比較実験計画書」（2026-11-02ユーザー承認、rev 99）を正とする。このファイルには段階ごとの事前登録を書く。段階2以降の節は、各段階のrunの前に足す。
- 根拠の資料：計画書、`claude/handoff_2026-11-02_muon_comparison_start.md`、`claude/muon_comparison_plan_pointer_2026-11-02.md`、`claude/elr_separation_survey_2026-11-02.md`、`claude/mentor_messages.md`（いずれもclaude.aiのプロジェクトの資料）、spec 14-1。
- ラベル：【決定】ユーザー承認済み（2026-11-02）、【提案】チャットのClaudeの案（ユーザーの承認待ち）、【照合済】一次資料で確認、【計算】、【推測】、【未確認】、【未決】。
- 流れM・流れKの結果（推定値、b*、loss、曲線）はこのTODOで開かない。値を流れの間で渡さない。

## 概要（TODO全体）
- 何をする実験か：Track 3のMuonW（#36）とMuonH（#37）から、行列のWDだけを外したMuon1と、Hyperballの処理だけを外したMuon2を作る。WD（MuonW vs Muon1）、Hyperball（MuonH vs Muon2）、momentum（各手法でβの大・基準・小）を1条件ずつ変えて、Q1（バッチを大きくしたときの到達step数の減り方）、Q2（学習中の推定CBS）、Q3（適応バッチ）、Q4（momentumとCBSの関係）を比べる。
- 段階：1 Muon1とMuon2を作り実装をテストする（下の節）。2 MuonWとMuonHの再現。3 Dangらの設定の適用（3-1 LR、3-2 揺れ、3-3 全バッチ）。4 問いに答える。
- 名前【決定 S1】：spec 14-x、ブランチ`feat/14-<n>-<内容>`、Macの作業ツリー`~/Documents/soap-cbs-muoncmp`、Bridges-2の作業ツリー`~/soap-cbs-muoncmp`（別のclone、pullだけ）、W&Bのgroup `exp03-step6-muoncmp-s<段階>`、run `exp03-step6-muoncmp-s<段階>_<テスト>_<手法>_B<batch tokens>_K<steps>_s<seed>_j<jobid>`、手法`muonw`・`muon1`・`muonh`・`muon2`、ledger `experiment=exp03`・role `step6_muoncmp_s<段階>_<テスト>`、job名`exp03-todo12-s<段階>-<テスト>`。段階1のテストのjobのrun名はP7。段階2以降の学習のrunの`<テスト>`は7文字以内（改定1）。

## 段階1：Muon1とMuon2を作り、実装をテストする

### 概要
- 何をする段階か：Muon1とMuon2の学習のコードを作り、比較相手と決めた点だけで違うこと、72行列の記録が学習を変えないこと、4手法が短いrunで走ることを、CPUのテストと1つのGPUのjobで確かめる。
- なぜ行うか：Muonには公開記録がなく、Muon1とMuon2の結果を記録と照合できない。段階3の差を「外した処理（と、そのとき選んだLR）による」と読むには、まずコードの違いが決めた点だけであることを示す必要がある（CLAUDE.md 3節、protocol 13.3の「実装の不整合」）。
- 入力：spec 14-1のコード（`scripts/track3_cmp_w.py`、`scripts/track3_cmp_h.py`、`scripts/track3_cmp_hparams.py`、`scripts/track3_cmp_common.py`）、観察用の`scripts/track3_probe.py`（TODO2のもの、変えない）、FineWeb 10B（`manifest_103.json`）。
- 出力：CPUのテストの結果、GPUのjobの各テストの測定値と判定（jobのディレクトリの`todo12_s1_check.json`。結果の後に`results/`へ写す）、72行列の記録、ledger、W&B（group `exp03-step6-muoncmp-s1`）。
- 対応する問い：どの問いにも直接は答えない。段階3の比較の前提（実装の正しさ）を作る。

### 決めたこと（2026-11-02、ユーザー）
| id | 項目 | 決定 |
|---|---|---|
| S1 | 名前 | 上の「名前」のとおり |
| S2 | 写しの作り方 | ペアごとに1つのファイル（案A）。`track3_cmp_w.py`はMuonW（36_tuned）の写しで、muonwとmuon1を切り替える。`track3_cmp_h.py`はMuonH（37_tuned）の写しで、muonhとmuon2を切り替える。seed、記録、予約shard、設定の選び方は2つのファイルに同じ形で入れる |
| S3 | 設定の表 | この計画専用の`track3_cmp_hparams.py`。値は一次資料（記録のコード、Dangらの付録E・F）から書き写す。流れMの`track3_muonh_hparams.py`は読み込まない |
| S4 | 予約shard | 2つのファイルに同じ仕組みを入れる。流れMの`track3_sweep37_cbs.py`は読み込まない |
| S5 | 学習中のCBS推定 | 入れない。Q2は保存点から別のjobで、4手法とも同じコードで測る |
| S6 | 段階1のMuon2のLR | 0.025（計画書の1×の3点の中心） |
| S7 | seed | `torch.manual_seed(seed)`を初期値を作る処理の直前に1回。値は反復の番号（0、1、2…）で、ペアの2手法、全バッチ、全Kで同じ番号を使う。初期の重みのハッシュを記録する |
| S8 | 72行列の記録 | 毎step、行列ごとに更新前の重みのノルム‖W_t‖と回転角φ_t（Xiaoらの`stable_weight_step_angle`と同じatan2の形、和はfloat64）。runの出力フォルダに配列で保存し、W&Bには72行列の平均だけを送る |
| S9 | 𝔅_Muon | 段階1に入れず、別の作業（spec 14-2）にする |
| S10 | テストの一覧 | 下のA1〜A6、B0〜B7。B6は1×だけ。A2は4手法×5バッチの全組み合わせ。shardの確認はGPUのjobの最初 |

### チャットのClaudeの提案（2026-11-02 21:52 EST、ユーザーがP1〜P7をすべて承認）
| id | 項目 | 提案 | 理由 |
|---|---|---|---|
| P1 | Q2の1点の時間（元のB8） | 段階1から外し、spec 14-2（𝔅_Muonと、保存点から推定量を測る道具）で測る。段階1のB6で4手法のstep 250の保存点を作り、14-2の入力にする | 保存点から測る道具がまだない【照合済：共有のprobeは学習の中で動く形】。段階1に入れると、新しい道具を段階1で作ることになる |
| P2 | 決定論モードの再現の対照（A対A） | GPUのjobで、muonwとmuonhをそれぞれ決定論モードで2本走らせ、ビット単位で一致するかを確かめる（ctl） | B2〜B5はビット単位の一致を基準にする。TODO2では決定論モードで別プロセスの一致を確かめた（job 49825460、合格）が、今回のコードで一致しない場合に、原因が再現性か実装かを分けるため。Bridges-2の待ち時間（流れKの段階0で約38時間）を考え、2回目のjobを出さずに済むよう最初から入れる |
| P3 | B2の確かめ方 | 更新方向Uを作り直さず、ペアの2本の差と、元のコードと同じ演算の順・dtypeで確かめる（下のB2） | Newton-Schulzと、MuonHの歩幅の計算（`lr*update*p_norm/u_norm`）はbfloat16で計算されるので、float64の式と比べると、正しい実装でも相対誤差が5〜7e-5になる【計算：レビューの模擬】。WDの項（ηλW₀、重みの約0.1%）も、float32の丸めだけで相対誤差が1e-5を超える【計算】。計画書の案「相対誤差1e-5以下」はこのままでは使えない |
| P7 | 段階1のテストのjobのrun名 | `exp03-step6-muoncmp-s1_check_<sub-run>_j<jobid>`（流れMの段階3のcheck jobと同じ形）。B、K、seedはledgerに書く | 決めた形（`…_<テスト>_<手法>_B524288_K3250_s0_j<jobid>`）では65〜73文字になり、ledgerの64文字の上限を超える【計算】。段階2以降の学習のrunは決めた形のまま。`<テスト>`を7文字以内にして最長64文字にする（改定1） |
| P4 | 予約shard | 流れMと同じ8 shard（103 shardの最後の8つ、83 block）にする。定義は共有の`track3_cbs_probe.py`の関数を使う | Q2のprobeのblockを4手法でそろえる。流れMのrunをこの計画で流用するときの条件にもなる |
| P5 | 段階2・3で使う設定 | 段階1のコードで、段階2・3が渡す設定（公開記録とDangらの設定、全バッチ、βの上書き、LRの倍率、seed、保存、記録）をすべて受け取れるようにする | 段階1でテストしたコードを、段階2・3でそのまま使うため（コードのSHA-256を変えない） |
| P6 | 1×以外のMuon2の基準のLRと、1/2×のMuonHの行 | spec 14-1の表には入れない（その組み合わせは学習の前に止まる）。段階3のspecで決める | 段階1は1×だけを走らせる。1/2×のMuonHの幾何平均を、βそのものに取るか1−βに取るかが未決【未決】 |

### 変える変数・固定する条件・測る指標
- 変える変数：手法（muonw、muon1、muonh、muon2）。テストの目的に応じて、記録の有無、seed、決定論モード、外した処理を戻すかどうか。
- 固定する条件：batch 524,288 tokens（1×）、公開記録の設定（#36、#37。Muon2のLRは0.025）、K＝3,250のLRの形（短いrunは途中で止める）、seed 0（B1の違うseedを除く）、FineWeb 10B、Bridges-2のH100×1、PyTorch 2.14（`$PROJECT/envs/soap`）。
- 測る指標：ビット単位の一致、相対誤差、NaN・Infの有無、lossの減少、72行列の記録の行数、1 stepあたりの時間。

### テスト
**A. CPUのテスト**（Claude CodeがMacで走らせる。合否は一致するかどうか）
| # | テスト | 比べるもの |
|---|---|---|
| A1 | コードの差 | `track3_cmp_w.py`と`track3_sweep36_tuned.py`、`track3_cmp_h.py`と`track3_sweep37_tuned.py`の差が、spec 14-1の5節・6節に挙げた差だけ。ペアの中の分岐が1か所だけ（muon1は行列のWDの値、muon2はHyperballの処理の分岐） |
| A2 | 設定の表 | Dangらの行が`track3_tuned_hparams.py`（TODO8）と一致。公開記録の行が記録のコードと一致。4手法×5バッチ×2設定の全組み合わせで、設定の読み取りが表どおり（表にない組み合わせは学習の前に止まる） |
| A3 | 更新の式 | 小さな行列で、muon1とmuon2の更新がW−ηU、muonwとmuonhの更新が元の関数と一致 |
| A4 | 回転角とノルム | 記録の関数の値が、乱数の行列でXiaoらの`stable_weight_step_angle`の式と一致 |
| A5 | 予約shard | 学習が予約shardに届く設定では、学習の前に止まる |
| A6 | 学習中の推定がない | 2つのファイルが`track3_sweep37_cbs.py`と`track3_muonh_hparams.py`を読み込まない |
| A7 | logの読み取り | 2つのファイルがstep 0より前に出す行を含む合成のlogを、`track3_log`（`track3_probe_compare.py`が使う）が誤りなく読む |

**B. GPUのテスト**（Bridges-2の1つのjob、1×、公開記録の設定）
| # | テスト | 比べるもの | 基準【未決：投入の直前にユーザーと確認する】の候補 |
|---|---|---|---|
| B0 | shardの割り当て | 段階3-1で使う全条件（4手法×5バッチ、KはDangらの長さの4倍まで）で、学習が予約shardに届かない | 全条件で届かない |
| ctl | 決定論モードの再現（P2） | muonw、muonhをそれぞれ決定論モードで2本、step 50まで | ビット単位で一致 |
| B1 | 初期値 | 同じseedのペアで初期の重みのハッシュが一致。seed 1のmuonwでは違う | 一致・不一致 |
| B2-0 | 設定の違い（決定論モード、s＝0） | 全groupの設定をkeyごとにペアで比べ、違うのが決めたkeyだけ（pair w：行列の`weight_decay`、pair h：行列の`lr`・`initial_lr`・`hyperball`） | 決めたkey以外はすべて一致 |
| B2-1 | 更新の入力（s＝1） | 行列のmomentumがペアで一致 | ビット単位で一致 |
| B2-w | WDの項（s＝1） | ‖W₀‖＞0の行列で、W₁(muonw)と、元のコードと同じ演算の順・float32で作った参照ref（W₀×(1−ηλ)にmuon1の更新W₁(muon1)−W₀を足したもの）の差を、要素ごとのmax(\|W₀\|,\|ref\|)のfloat32の1目盛り（ulp）で数えた最大（改定1）。‖W₀‖＝0の24行列（attn.proj、mlp.proj）はW₁がペアで一致 | 4 ulp以下【候補の理由：CPUでの正しい実装は2.00 ulp（Claude Codeの計算、改定1）。WDを掛け忘れると約1〜2万ulp〔ηλ≈1.25e-3を2⁻²³〜2⁻²⁴で割った値〕】。24行列はビット単位で一致 |
| B2-h | Hyperballの写像（s＝1） | (i)ノルムの保存：‖W₁(muonh)‖/‖W₀‖−1。(ii)回転角：W₀とW₁(muonh)の実際の角と、muon2の更新の向きから作った予測の角（Xiaoらの式）の相対誤差 | (i)1e-5以下【候補の理由：float32の丸めで約1e-6以下。再正規化を抜くと約η²/2≈1.6e-4】。(ii)1e-2以下【候補の理由：bfloat16の歩幅の丸めで最大約2e-3。LRを取り違えると数十%】 |
| B3 | 行列以外の更新 | 1 step目の後の補助AdamWのパラメータと状態が、ペアで一致 | ビット単位で一致 |
| B4 | 外した処理を戻すと一致（決定論モード） | muon1でWDを戻したrunがmuonwと、muon2でHyperballとMuonHのLRを戻したrunがmuonhと、step 0〜50で一致 | ビット単位で一致 |
| B5 | 記録の有無（決定論モード） | muonwとmuonhで、記録ありと記録なしがstep 0〜50で一致 | ビット単位で一致 |
| B6 | 短いrunの安定（通常のモード） | 4手法、K＝3,250のLRの形でstep 250まで。NaN・Infがない、lossが下がる、72行列の記録が毎stepある。pair wのstep 0と1の24行列（‖W_t‖＝0）の回転角は定義できないのでNaNと記録し、判定から除く（改定2） | step 250までNaN・Infなし（除く分を除く）、step 250のval lossがstep 0より低い、記録が250行 |
| B7 | 時間の上乗せ（通常のモード） | muonwとmuonhで記録なしもstep 250まで走らせ、step 125〜250の1 stepあたりの時間を記録ありと比べる。あわせて記録自身の時間（CUDA event） | 上限は直前に決める |

### 確定した基準（2026-11-03 00:32 EST、ユーザー確認。独立レビュー1回を反映。spec 14-1の改定2）
上のB表の「基準の候補」の列は、この節で置き換える。結果を見た後は変えない。
| テスト | 確定した基準 |
|---|---|
| ctl | muonw、muonhとも、2本がs＝0、1、50の保存とval lossの行でビット単位で一致。一致しないときの扱いは「合格しなかったとき」 |
| B0 | 段階3-1の全条件（2 pair×2手法×表のバッチ×Kは表の長さの1・2・4倍）で、学習が予約shardに届かない |
| B1 | pairごとに、seed 0の全sub-runの初期の重みのハッシュが一致し、seed1-muonwはdet-muonwと違う |
| B2-0 | s＝0で違う設定のkeyが決めたkeyだけ（pair w：行列の`weight_decay`、pair h：行列の`lr`・`initial_lr`・`hyperball`）。各runのs＝0の全groupの設定の値が`resolve`の戻り値と完全に一致 |
| B2-1 | s＝1の行列のmomentumがペアでビット単位で一致 |
| B2-w | max(\|W₀\|,\|ref\|)のfloat32の目盛りで4以下。‖W₀‖＝0の24行列はW₁がペアでビット単位で一致。s＝1で72行列のmomentumがすべてちょうど0、24行列のW₁がちょうど0 |
| B2-h | \|‖W₁(muonh)‖/‖W₀‖−1\|が1e-5以下、回転角の相対誤差が2e-2以下 |
| B3 | s＝1の補助AdamWのパラメータと状態がペアでビット単位で一致 |
| B4・B5 | s＝0、1、50の保存とval lossの行がビット単位で一致（`track3_probe_compare.py`）。両方のrunが`PROBE_STOP`まで走らなかったときは「欠け」 |
| B6 | short-*の4本で、val lossと記録の値がNaN・Infなし（除くのは、pair wのattn.proj・mlp.projの24行列の0行目と1行目で、ノルムがちょうど0の回転角だけ）。2行目からその24行列のノルムが0より大きい。val lossがstep 0、125、250の順に下がる。記録が250行 |
| B7 | pairごとに、(記録ありのrunの記録自身の時間の合計÷行数)÷(記録なしのrunのstep 125〜250の1 stepあたりの時間)が0.02以下 |
| 記録の値 | det-muonw、det-muon1、det-muonh、det-muon2で、記録の0行目のノルム（4本）と回転角（det-muonh、det-muon2）が、s＝0とs＝1の保存から計算した値と相対誤差1e-9以内で一致 |

### 費用【推測】
- GPUのjob：決定論モードのrun 11本（step 50まで。seed1-muonwはs＝0まで）と通常のモードのrun 6本（step 250まで）で、合計約2.3時間、約5 SU【推測。根拠はspec 14-1の14節：決定論モードはTODO2のjob 49825460（250 stepの2本で27分13秒）、通常のモードの1 step約1.4秒はTODO8の実績25.47 SU／10本から】。時間の上限は4時間（使い切っても8 SU。SUは実際の経過時間で数える）。
- Ocean：観察用の保存（`track3_probe.py`、1回約1.4 GB）と、B6のstep 250の保存点4つで、合計約57 GB【計算：spec 14-1の14節】。観察用の保存を解析の後に消すかは、結果の後にユーザーが決める。
- 投入の前にCLAUDE.md 4.4の3（使った量＋実行中の上限＋予定の上限＋予備≤残り）をsacctで確かめる。流れMと流れKの予定のjobと上限は、ユーザーを通して確かめる（2026-11-02決定、流れKの扱いは案A）。Oceanの割り当ての残りも`projects`で確かめる（改定1）。

### 完成の条件
- A1〜A6がすべて通る。
- GPUのjobの全runが最後まで走り、B0〜B7の測定値と判定が`todo12_s1_check.json`にある。
- 止める条件（protocol 13.3）：NaN・Inf（B6以外で）、状態の復元の不一致、データの重複、実装の不整合。結果が予想と違うことは止める理由にしない。runの記録は消さない。

### 合格しなかったとき（結果を見る前に決める）
- ctlが一致しない（pairごと）：そのpairでは決定論モードの再現ができていない。そのpairのビット単位の判定は保留し、合格に数えない。そのpairの段階1は未完了とし、原因を調べてから走らせ直す。差の大きさとctlの差の比較は記録だけ。ctlがs＝0と1で一致し、s＝50で初めて違うときは、s≤1だけを使う判定（B2-0、B2-1、B3）は普通に判定する（改定2で確定）。
- B1〜B5のどれかが不合格：実装の誤りとして、ログと保存点から原因を切り分け（どのstep、どのパラメータが最初に違うか）、コードを直してから段階1をやり直す。段階2・3には進まない。
- B6で発散：その手法のLRや設定を疑う前に、コードの差（A1）とB2〜B4の結果を確かめる。Muon2で発散した場合は、段階3-1のLRの範囲を見直す材料にする。
- B7の上乗せが上限を超える：記録の実装を直すか、記録の頻度を決め直す（ユーザーの判断）。

### 結果の使い道
- 合格したら、段階1の学習のコード（SHA-256）を段階2・3で使う。学習のコードを変えたら、段階1のテストのうち関係するものをやり直す。設定の表に行を足すとき（段階3のMuon2の基準のLR、1/2×のMuonHの行）は、A2だけをやり直す。
- B7の時間を、段階3の費用の見積もりに使う。
- B6の4手法の保存点を、spec 14-2でQ2の1点の時間を測る入力にする（P1）。

### 段階3に引き継ぐ注意
- #37のコードのHyperballの歩幅（`lr*update*p_norm/u_norm`）はbfloat16で計算され、Dangらの公開コードの`hyperball_update_`はfloatで計算する【照合済：Dangらのコード（commit `be3822d`）`llm/src/bsz_lm/optimizers.py` 54〜62行は`update.float()`で計算する。#37の214行がbfloat16のまま計算されることは推測（PyTorchの型昇格の規則）で、段階1のA3で確かめる】。DangらのMuonHの設定（Table 13・14）を#37のコードで走らせるときの既知の違いとして記録し、Dangらの値との照合の読み方に含める。

### 結果から言えること・言えないこと（事前に書いておく）
- 言えること：Muon1はMuonWと行列のWDだけで違い、Muon2はMuonHとHyperballの処理とLRだけで違う（初期値、データの順、補助AdamW、スケジュールはペアで同じ）。72行列の記録は学習の結果を変えない（決定論モード）。4手法が1×の最初の250 stepでNaN・Infなく走る。1×での記録の上乗せの時間。
- 言えないこと：研究の問い（CBS、WDやHyperballの効果）。公開記録を再現できること（段階2）。Dangらの設定がMuon1とMuon2に合うこと（段階3-1）。3.28に届くこと、step 250より後に発散しないこと（特にMuon2はWDもHyperballもないので、重みのノルムが育ち続ける可能性がある【推測】）。1×以外のバッチでの動作と時間。通常のモードでのビット単位の一致。差の原因が「Hyperballの処理だけ」であること（MuonHとMuon2はLRの意味が違い、LRも別に選ぶ）。

### メンターの指示との照合
`claude/mentor_messages.md` 6節と、2026-11-01のmeetingのメモ。
- 「まずMuonWとMuonHで、1つの基準を変えて実験する」（11/1）：Muon1とMuon2は1条件だけを変えた手法として作り、段階1でそれを確かめる。
- 「合わない場合は、独自チューニングで合わせる前に設定・実装差を確認」（10-24夜1回目 2）：段階1の不合格時の扱い。
- 「global batchと勾配の集約・正規化を元と揃える。モデルを小さくしない」（10-24夜1回目 3）：microbatch・勾配の集約・モデルは元のコードのまま。
- 「原論文・公開実装のどの設定を使うかを明示」（10-24夜1回目）：設定の表に行ごとの出典を書く。
- 投入の前に`claude/mentor_messages.md`と照らし直す。

## 改定の記録
- 改定2（2026-11-03 00:32 EST、ユーザー承認、GPUのrunの前・結果を見る前）：段階1の基準を確定した（「確定した基準」の節）。独立レビュー1回の指摘を反映：pair wのstep 0と1のNaN（出力層が0で始まるため、step 0の勾配が0）、ctlが一致しないときの扱い、B2-0の値の確認、pair wのB2の初期値の確認、途中で止まったrunを「欠け」にすること、B7の判定の式、B2-hの回転角の上限を2e-2に、記録の値の照合、B1の範囲。spec 14-1の改定2（R9〜R18）。B2-0の値の照合で比べるkeyはR11の一覧のとおりで、pair hの補助AdamWの`cooldown_frac`は`resolve`と比べない（表の値はA2、写しのその行はA1で確かめる。2026-11-03の3回目のレビューで確認）。
- 改定1（2026-11-02 23:16 EST、ユーザー承認、GPUのrunの前・結果を見る前）：spec 14-1の末尾の「改定1」R1〜R8。このファイルで変えたのは、B2-wの判定の量（refの目盛り→max(\|W₀\|,\|ref\|)の目盛り。正しい実装でも元の量が打ち消しで大きくなるため。候補の基準4 ulpは変えない）と候補の理由、P7の文（段階2以降の`<テスト>`は7文字以内）、費用の節（`projects`の確認）。CLAUDE.mdへの名前の例外の追記は、流れMのテストが緩められるまで後に回す（spec 14-1 R2）。B2-wの誤りは、チャットのClaudeが書いた案の誤り。

## 参照
- 計画書：Claude Docs「MuonW・MuonH・Muonの比較実験計画書」（rev 99）。
- 公開記録：Modded-NanoGPT Track 3、commit 4ea6b93、#36（`third_party/modded_nanogpt/track3_36_muon.py`）、#37（`third_party/modded_nanogpt/track3_37_muonh.py`）。
- 設定：Dang, Wen, Malladi, arXiv 2610.08975v2（付録E：Table 4・6、付録F：Table 11〜18）。公開コード github.com/dangxingyu/batch-size-scaling（commit be3822d、`llm/configs/protocol.yaml`のH/muonの行列のcooldown「full」、`llm/src/bsz_lm/recipes.py`のHyperballの補助WD 0）。
- 回転角の定義：Xiaoら arXiv 2607.22444、公開コード github.com/mangocrazz/hyperball-may-not-be-a-free-lunch（commit 80b4741、`experiments/alignment/train.py`の`stable_weight_step_angle`、`alignment_math.py`）。
- 公平な比較：Choiら arXiv 1910.05446（optimizerの比較はハイパーパラメータの探し方に左右される）。
