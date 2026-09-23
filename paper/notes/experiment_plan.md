# 実験設計・既存資産監査

日付: 2026-09-15。独立実験担当の一次判断と実装用メモ。これは結果報告ではなく、今後の検証計画である。旧原稿にある数字は、以下で明示するものを除き、本監査で再計算していない。

## 1. 独立判断 D1–D5

| 判断 | 独立実験担当の票 | 理由・条件 |
|---|---|---|
| D1 中心命題 | **賛成**: 「前処理・正規化が CBS を増減させる条件と、その順位逆転」を主題にする | 平均的な optimizer ランキングより、反証可能な条件付き予測に価値がある。局所 CBS だけ成立した場合は、その範囲で結論を書く。訓練 CBS まで成立したことにはしない。 |
| D2 optimizer 範囲 | **条件付き賛成**: Muon、SOAP、KL-SOAP を中核、Hyperball は対応する base と対比較 | 主訓練は AdamW、Signum、Muon、SOAP、KL-SOAP、Hyperball(Muon) の 6 系列。SignSGD と stateless spectral descent は理論対照と局所実験で必須。Signum と SignSGD、Muon と exact spectral は名称も推定量も区別する。Hyperball(SOAP/KL-SOAP) は第二段階。 |
| D3 理論の核 | **賛成**: 更新後のノイズを曲率で重み付けし、増減の条件を示す | 生の GNS が等しくても、信号・ノイズ・曲率の向きによって CBS の順位が変わる、という介入実験に直結する理論を優先。全分散公式や一般的な恒等式だけでは中心的貢献として弱い。 |
| D4 評価・予算 | **賛成**: まず training knee が観測できる条件を探し、1500 GPU 時間を上限に反復実験 | 局所予測だけ精密化する優先順位には反対。optimizer × batch ごとの LR 調整、独立 seed、打ち切りの扱いが必須。合成問題で成功を確認してから、実モデルで外れる条件まで評価する。 |
| D5 原稿構成 | **賛成**: 問い→条件付き理論→介入→実訓練の順 | 試行世代、quick/confirm、guard の改訂履歴、細かな運用は本文からこの種のメモへ移す。本文には再現に必要な最終条件と、結論を変える制約を残す。 |

この表は合議前の一次票であり、他担当との合意を表すものではない。

## 2. 現原稿で確認できたことと、確認できないこと

### データの所在

この checkout には原稿、既成 PDF 図、図生成スクリプトがある。`archive/displacement_law/figures/make_figures.py` が期待する親リポジトリの `experiments/out/r4_b90.csv`、`r4_probes.csv`、`experiments/lm/out/...` は、2026-09-15 の監査時点で存在しない。したがって、原稿中の 2.82 倍、3.6%、履歴分散 80% 等は、ここから再集計できない。これは結果が誤りという判定ではなく、原データ・実験コードの所在を解決する必要があるという判定である。

現原稿の主証拠は小さな行列の合成問題と 0.44M パラメータの LM。固定重みで履歴を再標本化する実験は、実際に動く訓練 trajectory の履歴を再現しない。原稿自身も trajectory lag とこの区別を認めている。履歴分散比率の再現は有用な実装検証だが、training CBS の予測成功には相当しない。

### 結論に影響する評価上の問題

- 生 GNS が同じになるように作った合成実験で、生 GNS のランキング性能がゼロになることは設計上の帰結。条件付き機構の反例としては有効だが、実モデルでの有用性の証明にはならない。
- 原稿の予測器 2.82 倍は各推定器が異なる被覆集合で採点された数字。同じ 337 セルでは 1.55 倍。今後は共通集合での誤差と、全対象上の被覆率を主評価とする。棄却した難しい条件を消して成功率を上げない。
- 原稿自身によれば小型 LM の実測比率は 0.88–1.16、予測は 0.94–1.00 で、常に 1 を出す対照に近い。新しい実モデル評価には constant prediction と実測 update-GNS の対照が必要。
- `B90` が小さいことと速く学習することは違う。雑音ゼロでの進歩量 `D∞` が小さくなっても正規化後の飽和は速くなる。`B90`、絶対進歩量、最終 loss を併記する。
- Muon と KL-SOAP の履歴分散比の差は、Nesterov と EMA のフィルタの違いだけでも変わる。前処理の効果を主張するには、同一 momentum フィルタ・係数の介入が必要。標準設定同士の比較は別に残す。
- 原稿の「大きなモデルでないと CBS が出ない」という解釈は未確定。target が早すぎること、batch 範囲が knee を挟まないことでも同じ現象になる。モデルを拡大する前に target と範囲を検証する。

## 3. 二つの CBS を別の観測量として扱う

**局所量**: 固定 checkpoint と明示した state 条件で、独立な probe により `D(B)` を測定し、`R(B)=D(B)/D∞` が 0.9 に到達する `B90` を求める。非単調、基準進歩量が不正、曲率近似が破れる場合はそのまま報告する。閾値 0.8/0.9/0.95 の感度は付録用の副評価。

**訓練量**: 独立に定めた validation-loss target に達する step 数 `S(B)` の knee。候補モデルは `S(B)=S∞(1+Bcrit/B)`。これはデータに適合する場合のみ使い、profile/seed bootstrap 区間と残差を報告する。`Bcrit` が探索範囲外、区間が無制限、または曲線が不適合なら「未同定」とする。局所 `B90` と同じ定数になると仮定しない。

このモデルでは tokens は `B S(B)=S∞(B+Bcrit)` と単調増加する。したがって `argmin_B B S(B)` は knee の定義として使わない。旧資産にある SFO 最小化の CBS と新しい `Bcrit` は別物である。

target は pilot/development seed のみで選び、その後固定する。初期の急降下区間より後の target を主対象とし、近傍の二つを感度確認にする。held-out seed を見て target を動かさない。到達できない run は打ち切り観測として残す。未到達を最終 step で到達したかのように扱わない。

## 4. 実験の構成

### A. 数学的条件を一つずつ変える局所介入

固定線形更新 `u=A(g+ε)` では、局所二次損失上で

`N_A = tr(H A Σ Aᵀ) / ((Ag)ᵀ H Ag)`、`B90 = 9 N_A`

が得られる条件を正確に検証する。ここで `gᵀAg>0`、分母が正、`H` は正半定値、state は固定で current noise と独立である。これは SOAP の実更新を固定行列と同一視する式ではない。

最小介入では `g=(1,1)/sqrt(2)`、`H=I`、`A=diag(0.1,1)` を固定し、ノイズを第 1 軸から第 2 軸へ回す。`tr Σ=1` と raw GNS は一定でも、`N_A/N_I` は約 0.0198 から約 1.9802 に反転する。学習率の単なるスカラー再調整で消えない反転をまず検証する。両側で `D∞` も報告する。

その後、行列 teacher–student 問題で、信号特異値、雑音の向き、曲率の向きを独立に変える。SignSGD、exact spectral、Muon の exact-polar/実装近似、SOAP/KL-SOAP の fixed-state/更新 state を区別する。Hyperball は base、normalize-only、必要な球面操作の介入を同じ確率標本で比較する。単なる通常の二次損失での sphere wrapper の優劣を、scale-invariant network へ一般化しない。

### B. 実モデル checkpoint で局所条件を試す

主モデルの複数 training checkpoint で、同じパラメータと同じデータ上の cross-optimizer 比較を行う。さらに各 optimizer 自身の trajectory 上でも測定し、共通 checkpoint の結論が軌道差で変わるか確認する。

測るものは raw GNS、幾何対応 GNS、applied-update GNS、曲率重み付き予測、独立 probe による実進歩量。曲率は可能なら HVP と実 loss の有限変位チェックを組み合わせる。局所 Hessian が不定である場合、正半定値の定理をそのまま適用せず、不適用条件を記録する。

状態条件は次の三つを別々に扱う。

1. 実際の checkpoint state を固定して current batch のみ変える。
2. 固定重みで state を再構築する機構確認。これは訓練 trajectory の再現とは呼ばない。
3. batch を変えて短い訓練分岐を走らせる。実際の state と重みの相互作用を見る。

SOAP/KL-SOAP で特に必要なのは **学習される前処理 `P(B)` の介入**。同じ checkpoint で、共通の参照 batch から得た `P` を全 batch に使う条件、各 batch で再推定した `P(B)` を使う条件、実際の軌道で更新され続ける条件を比較する。固定重み・batch 平均の outer product は `ggᵀ+Σ/B` を含むので、batch の変更は入力ノイズ量と学習される前処理の両方を変え得る。ただし、この式から SOAP/KL-SOAP の最終 `P(B)` がどう変わるかは直ちには決まらず、basis・二次 moment・ridge を測定する必要がある。

「pre-update state を clone する」ことと、「今回の current gradient による前処理更新を止める」ことも別の介入である。作者実装の step を実行する測定では、その step 内の second-moment/basis 更新を含めた applied update を測る。固定線形 `A` の定理を使う対照では実際にその更新を止め、条件名を分ける。

局所予測を未測定 batch へ外挿してから測定する。基準値 `D∞` を有限大 batch で近似するときはその残留ノイズを推定し、近似誤差を隠さない。probe 同士で共有する乱数は paired 差の分散低減に使えるが、LR 選択用と評価用データは分ける。

### C. 訓練全体で CBS の増減を評価

一つの decoder LM を主対象にする。候補は 30–80M パラメータ程度だが、GPU 機種・throughput・knee の可観測性により決定する。固定のパラメータ数を守るために seed や LR 調整を削らない。データセット、tokenizer、系列長、実際の総パラメータ数を固定して記録する。

主系列は AdamW、Signum、Muon、SOAP、KL-SOAP、Hyperball(Muon)。各 5 batch、各 3 独立 seed を出発点にする。五点は pilot により knee を両側から挟むように選ぶ。段階中に外れたら追加計算の前に「範囲外」を記録する。LM では batch を token 数と独立 sequence 数の双方で記録する。系列内 token を独立標本数とみなさない。

SignSGD と stateless exact spectral は A/B の必須対照であり、C の全 sweep ではない。短い訓練分岐と momentum off/on 対照を機構予算から実施する。したがって、それだけで両手法の full-training CBS を主張しない。full-training の両対照が論文の中心主張に必要になった場合は、第二規模確認枠をそこへ振り替える。

全 optimizer で parameter group routing、embedding/head の扱い、weight decay、gradient clipping、精度、loss normalization を明示する。独自実装が必要な時は作者実装との小さな同値性チェックを済ませる。SOAP と KL-SOAP は同じものとしてまとめない。

LR は optimizer × batch ごとに development seed で調整する。主 run は LR を固定して別 seed で評価する。有限予算内で端点が最良なら、一回の探索拡張を優先し、それでも端点なら未調整の疑いを明示する。schedule の長さを batch ごとに恣意的に変えない。warmup/cooldown を tokens で定義し、少なくとも大 batch が必要 step 数を与えられる horizon を pilot で確保する。

momentum はまず標準の step 単位係数で比較する。因果対照として、同一フィルタでの比較と、sample/token 単位の記憶長をそろえる `β(B)=β_ref^(B/B_ref)` の短い sweep を行う。二次 moment や basis refresh 間隔も、batch を変えると一回の更新までに見る token 数が変わる点を記録する。この対照を省略した場合、「前処理だけが原因」という主張はしない。

## 5. 1500 GPU 時間の上限配分

GPU 機種は未確認。この表は購入見積もりや所要時間の予言ではなく、使い切りを防ぐ**割当上限**である。GPU 時間は `GPU 台数 × 占有時間`。8 GPU を 10 時間なら 80 GPU 時間で、wall-clock と取り違えない。CPU/Mac の小実験はこの枠外で別途記録する。

| 用途 | 上限 GPU h | 具体的な計画・打ち切り条件 |
|---|---:|---|
| throughput・knee pilot | 60 | 各手法の時間・メモリ、短い learning curve、target と batch 範囲を確認。これで本実験の可否を判定。 |
| 主実験の LR 調整 | 180 | 6 手法 × 5 batch × 4 LR × 1 dev seed。平均 1.5 GPU h/候補の上限。短時間評価と本 horizon の順位が安定するか、候補一部を延長確認。 |
| 主訓練の独立反復 | 540 | 6 手法 × 5 batch × 3 seed = 90 run。平均 6 GPU h/run の上限。時間が超える場合は下記縮約順で再設計。 |
| checkpoint probe・短い軌道分岐 | 150 | A/B の独立評価、HVP、reference 推定、測定 overhead を含む。測定コストを hidden cost にしない。 |
| 機構対照 | 150 | matched momentum、SignSGD/exact spectral、近似精度、対応する Hyperball 対比較。主要な反転条件に絞る。 |
| 第二条件での確認 | 240 | 第二規模 LM または異なる workload のどちらか一つ。中心効果を二条件・各 3 seed で確認。Hyperball(SOAP/KL-SOAP) 追加や stateless 全訓練対照への振替可。 |
| 障害・不確実性の予備 | 180 | 失敗 run、探索端点、knee 区間の補点、未解決の重要な再現チェック。新 optimizer の追加枠にはしない。 |
| **合計** | **1500** | 同時に複数の目的へ二重計上しない。 |

throughput の実測から、各 run の見積もりは `T / measured_tokens_per_second + 評価・checkpoint・optimizer overhead` で作る。複数 GPU の場合は最後に台数を掛ける。Muon/SOAP の optimizer overhead と basis refresh のばらつきを実測する。AdamW の throughput を全手法へ流用しない。

60 GPU h の pilot 後に必要な判定:

- 主対象で knee を挟める見通しがあること。モデルを大きくすれば必ず解決するとは考えない。
- 確認用 seed を含む残予算が表の範囲に収まること。
- 主張したい方向の効果だけでなく、符号が反転する条件または予測が外れる条件を実行できること。

超過する場合の縮約順は、第二規模/第二 workload と二つ目以降の Hyperball wrapper を削る→主モデルを小さくするか token horizon を変更して pilot をやり直す→論文の optimizer 範囲を明示的に狭める。LR 調整を片側だけ省略したり、成功条件だけ seed を残したりして計算を節約しない。1500 GPU h で大型 LM を多種類・全 optimizer・多数 batch で完全探索する計画は採らない。

## 6. 成功と失敗を何で判断するか

必須の成果は、(i) 成立条件が明示された理論、(ii) raw GNS などをそろえた介入での正負両方向の結果、(iii) 実モデルでの予測と誤差・不適用条件、(iv) training knee への接続を実測で評価したこと。すべての optimizer に有利な結果が出る必要はない。

主統計は局所 CBS/訓練 knee の比の区間、条件間の符号、log error、共有集合での予測誤差と全対象の coverage。seed、task、checkpoint を独立単位と誤認せず、同じ run 内 checkpoint は階層として扱う。局所 Monte Carlo の replicate 数を、訓練 seed 数の代わりにしない。

GNS 推定では推定平均の二乗ノルムにもノイズが含まれる。旧コードの plug-in `||mean gradient||²` を無条件に真の signal norm と扱わず、split-sample 内積や bias correction を検討する。補正値が不正になった条件を黙って小さな正数に置換しない。

予測器の開発や adaptive batch scheduler は必須成果にしない。単純な update-GNS や曲率重み付き対照で機構が説明できるなら、その結論を採用する。複雑な gate を追加して勝利条件を作らない。training CBS が説明できなければ、局所 saturation の論文として射程を狭める。

## 7. 再利用候補と移植時の注意

以下は読み取り監査した関連資産。ここにある過去の結果を新研究の confirm 結果として転記することはしない。

| 役割 | 絶対パス | 注意 |
|---|---|---|
| LM training loop | `/Users/naganumafam111/hiroki/workspace/cbs_muon/llama_+exp_torchtitan/torchtitan/train.py` | accumulation、clipping、schedule、ログの再利用候補。新実験は独立 config/manifest にする。 |
| LM 既存 sweep | `/Users/naganumafam111/hiroki/workspace/cbs_muon/llama_+exp_torchtitan/scripts/review_llama_v2/` | LR 調整・seed sweep の構造を利用可能。古い target や採択判定は移植しない。 |
| Muon 実装 | `/Users/naganumafam111/hiroki/workspace/cbs_muon/cbs_muon_analysis/src/optimizers/muon.py` | momentum、Nesterov、NS、補助 Adam の規約を比較可能。作者実装と同一とは未検証。 |
| GNS 計測 | `/Users/naganumafam111/hiroki/workspace/gns_muon/cbs_adaptive_bs/src/utils/variance_metrics.py` | microbatch 分散、L1/核ノルム測定の出発点。signal norm の推定バイアス、token 相関、matrix grouping を改めて検証。 |
| SignSGD | `/Users/naganumafam111/hiroki/workspace/gns_muon/cbs_adaptive_bs/src/optimizers/sign_sgd.py` | stateless sign 対照。Signum と別扱い。 |
| Signum | `/Users/naganumafam111/hiroki/workspace/gns_muon/cbs_adaptive_bs/src/optimizers/signum.py` | momentum の規約を Muon/SOAP とそろえる対照の出発点。 |
| 学習曲線抽出 | `/Users/naganumafam111/hiroki/workspace/cbs_muon/cbs_muon_analysis/notebook/analyze_llm_cbs.py` | target 到達の抽出構造を利用可能。未到達値・観測間隔・fit 対象を再設計。 |
| CBS fit の比較材料 | `/Users/naganumafam111/hiroki/workspace/cbs_muon/cbs_muon_analysis/notebook/analyze_theory_verification.py` | 284 行付近の McCandlish fit と 313 行付近の SFO argmin は別物。ceil を含む SFO 最小化を knee 推定へ流用しない。 |
| 旧実験 cache | `/Users/naganumafam111/hiroki/workspace/cbs_muon/cbs_muon_analysis/notebook/_report_cache/` | 計算速度・曲線形状の予備調査に利用。重複 run、名称/実パラメータ数の不一致、version 混在を確認する。 |

関連 repo の旧監査文書には embedding/output の Muon routing の疑義があるが、これは未解決の旧監査指摘であり、現コードのバグと断定しない。実行時に parameter name・shape・optimizer group・総数を保存して解決する。SOAP/KL-SOAP/Hyperball の現原稿用 pinned 実装は本 checkout に無いため、元実験成果物の所在確認が別途必要。

## 8. Mac mini で今すぐ行える検証

短い NumPy/PyTorch CPU 計算で、固定線形更新の正負両方向の解析式と Monte Carlo を確認するのが第一候補。ノイズ方向だけ変え、同じ GNS で CBS が増減し、絶対進歩量とは別の評価になることを示す。小行列なので GPU 不要。

次候補は exact polar と有限 NS の局所差、sign/Signum の理論対照、Hyperball の wrapper 分解。これらは低次元の機構確認であり、LM の training CBS の実証としては数えない。原データが回収できれば、現原稿の 2.82 倍/1.55 倍や coverage の再集計を、同じ時間をかけた新規合成 sweep より先に行う。
