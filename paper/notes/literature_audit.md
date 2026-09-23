# 文献・新規性監査（2026-09-15）

担当: 独立文献・査読エージェント。以下は研究方針を選ぶための検討メモであり、実験結果・採択見込みを保証するものではない。本文を執筆する際は、先行研究の事実と本研究の仮説を区別する。

## 監査の結論

「Muon/SOAP は AdamW より大きいバッチで学習できる」「非ユークリッド GNS を定義する」「任意の更新則の期待改善を平均と共分散で書く」だけでは、今回の主張として弱い。残る問いは、**どの信号・ノイズ・曲率の関係で、学習された前処理が CBS を増減させ、その順位を独立した訓練実験で予測できるか**である。

ただし、任意に選んだ固定行列 P に対する二次関数の反例だけでは、noisy quadratic model の既存研究との差が小さい。SOAP/KL-SOAP の実際の状態更新、あるいは有限精度の spectral update と結びつく具体的な機構を少なくとも一つ示す必要がある。新規性は現時点では候補であり、検証済みの発見ではない。

## 対象の同定

- ユーザー表記の MION は、研究文脈と既存原稿から **Muon** と解釈するのが妥当。独立した同名の勾配型 optimizer は今回の検索では確認できなかった。
- **SOAP** は Shampoo の固有基底で Adam を適用する方法。**KL-SOAP** は KL に基づく基底推定を使う別方式であり、**KL-Shampoo** と同一ではない。
- **Hyperball** は基礎 optimizer の更新を正規化し、重みを固定 Frobenius 半径の球面へ戻す wrapper。双曲空間の Poincaré ball 法とは異なる。

## 最も近い一次文献と残る差分

### 1. Naganuma et al.: 非ユークリッド GNS

[Adaptive Batch Sizes Using Non-Euclidean Gradient Noise Scales for Stochastic Sign and Spectral Descent, v2](https://arxiv.org/html/2602.03001v2)

理想化した sign と spectral descent の双対ノルムに合わせた GNS と改善量の下界を導出し、Signum/Muon を用いた適応バッチ実験を既に実施している。Muon を実験に入れること自体や、非ユークリッド GNS の導入は新規性ではない。今回の差分候補は、SOAP 系の学習された状態を含む比較条件、曲率を含む損失の飽和、実測 training CBS の順位予測である。下界から得た保証上の閾値を、実測 CBS の校正済み予測として比較してはいけない。

第2票時点で v2 本文と Appendix E を確認した。後者は GNS 計測の時間・通信・メモリ費用を明示し、nuclear GNS の時間 overhead も測定する（160M: 13.9%、1B: 39.9%、指定された測定頻度・環境）。したがって「先行研究は計測コストを評価していない」という差別化も成立しない。これらの値は今回の実装の費用を予測する数値ではない。

### 2. Sato, Naganuma, Iiduka: Muon の CBS

[Convergence Bound and Critical Batch Size of Muon Optimizer](https://arxiv.org/abs/2507.01598)

Muon の momentum/weight decay 付き収束率と、SFO complexity に基づく CBS を扱う。この CBS は steps-to-target scaling の knee や一段階改善の B90 と同一の定義ではない。本文の比較では定義を明示する。本研究が「Muon の CBS を初めて理論化した」とは言えない。既存 bib の `Sato, Ryoma` は一次書誌の **Naoki Sato** と一致しないため修正対象。

### 3. Khona et al.: 巨大バッチでの Muon/SOAP

[SOAP, Muon, and Beyond: Pushing LLM Pretraining Scales](https://arxiv.org/html/2607.20548v1)

最大 72B の MoE を含む訓練で Muon/SOAP の大バッチ特性を評価し、100M-token バッチを扱う。SOAP の基底更新の遅れによる不安定性を報告し、毎 step の current-gradient を含む基底更新と KL covariance estimation を検討している。§6 の batch scaling 議論は、scaling law を明示的に導出・測定した研究ではなく、バッチをシステム上の制約として扱ったことを説明している。

したがって、厳密に定義した CBS の測定、GNS/curvature による順位の予測、方向を変える介入で検証する因果的機構には余地がある。一方、大バッチ優位のカタログ、SOAP の stale basis の存在、毎 step 更新による安定化を初発見とは書けない。同論文の「AdamW の統計が大バッチで不適切になる」という説明も、本文では hypothesis であり、確立済み理論として引用しない。

### 4. Lin et al.: KL-SOAP と KL-Shampoo の定義

[Understanding and Improving Shampoo and SOAP via Kullback–Leibler Minimization, v10](https://arxiv.org/html/2509.03378v10)

§3.2 は momentum を無効にした **short-sided KL-Shampoo** と scaled Muon の関係を示す。§5 の KL-SOAP は、KL-Shampoo の固有基底に Adam/RMSProp の座標別二次モーメントを加える方法である。Table 1 も、KL-SOAP の前処理が一般には単一の Kronecker product として書けないことを区別している。

**現原稿の修正必須点:** 「この関係から Muon と KL-SOAP は stateless geometry が同じで、差は state のみ」と一般化する記述は成立しない。short-sided KL-Shampoo の指定された極限だけに限定する。`frozen KL-type preconditioner` の結果を実装済み KL-SOAP の結果として扱わない。

### 5. Wen et al.: Hyperball

[Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization](https://arxiv.org/html/2606.16899v1)

更新は `W_next = R Normalize(W - eta R Normalize(u))`。本文は Frobenius radius、更新の正規化、weight decay による角度方向の学習速度を扱う。比較対象は Muon 対 MuonH のような paired comparison であり、Hyperball を独立した基礎 optimizer として列挙しない。radius、parameter group、angular step、weight decay と schedule の違いが比較の対象になる。

### 6. Yuan et al.: HyperTransfer（特に重要）

[HyperTransfer: Understanding the Equivalence between Base Optimizer and Hyperball](https://arxiv.org/html/2609.07017v1)

Theorem 3.1 は **同じ minibatch 列**、scale invariance、適切な state の変換と effective learning rate の対応の下で、全 step の loss trajectory の一致を示す。単に full-batch の決定論的議論と位置づけてはいけない。

**本研究への直接的含意（推論）:** 対応条件を各バッチサイズで満たせば、trajectory による performance curve と CBS も一致する。独立した gradient-noise section がないというだけでは、その条件内での Hyperball 固有の CBS 利得を新規主張できない。対応を null control として用い、通常の wrapper と通常の schedule がどの条件を破るか検証する方が有益。

### 7. Xiao et al.: Hyperball の effective learning rate

[Hyperball May Not Be a Free Lunch](https://arxiv.org/abs/2607.22444)

radial/tangential 成分と角度方向の effective learning rate を分析し、MuonWD/MuonH の差が schedule によって説明される可能性を実験する。単純な norm 固定に固有の方向改善がある、という説明の対立仮説。著者公開コード: [hyperball-may-not-be-a-free-lunch](https://github.com/mangocrazz/hyperball-may-not-be-a-free-lunch)。

### 8. Beneventano et al.: polar map の局所 noise crossover

[The Spectral Dynamics and Noise Geometry of Muon](https://arxiv.org/html/2606.08388v1)

§5.5 Theorem 4 は full-rank square matrix、小ノイズの polar linearization に基づく signal/noise crossover を導出する。曲率で重み付けされた訓練損失の CBS とは異なる。仮定の更新式は polar operation の後に heavy-ball を加えるため、実装 Muon の pre-polar momentum と区別する。polar derivative によるノイズ感度の導出だけを今回の新規性とはできない。

### 9. Noisy quadratic model と実測 CBS

[Zhang et al., Which Algorithmic Choices Matter at Which Batch Sizes?](https://proceedings.neurips.cc/paper/9030-which-algorithmic-choices-matter-at-which-batch-sizes-insights-from-a-noisy-quadratic-model.pdf) は momentum、preconditioning、batch size の関係を既に扱う。固定線形 P での curvature-weighted trace identity は、この系譜に対する基礎式として位置づける。

[Merrill et al., Critical Batch Size Revisited](https://arxiv.org/abs/2505.23971) は実測 CBS と branched training の比較対象。小規模 checkpoint の一段階改善を、訓練全体の CBS と取り違えないために重要。

[Zhang et al., How Does Critical Batch Size Scale in Pre-training?](https://arxiv.org/abs/2410.21676) はモデルサイズとデータ量を切り分ける。今回の実験も、モデルを大きくするだけで knee が測定範囲に入ると仮定せず、訓練段階・目標 loss・token horizon を決める。

### 10. 同著者による sign/spec の局所優劣比較

[Naganuma et al., The Geometry of Spectral Gradient Descent: Layerwise Criteria for SignSGD vs SpecSGD](https://openreview.net/pdf?id=lDs4vkSX7J) は、勾配信号、ノイズ、方向別曲率に基づく一段階改善の下界を比較し、Spec-Sign Advantage Index を提案している。一次 PDF の検索索引で本文・要旨の該当箇所を確認したが、直接 open は OpenReview の browser challenge で阻まれたため、全証明の直接監査済みとはしない。

一般論として「geometry と noise が sign/spec の優劣を変える」と述べるだけでは、この研究との差が足りない。今回の候補は、既存の三つの scalar GNS をすべて一致させたうえで **exact local saturation の順位が逆転する**という識別不能性の反例である。下界の正当性を否定するのではなく、それだけでは実際の順位を同定できない条件を特定する。

### 11. Muon における momentum と polar operation の順序

[Li et al., Denoise First, Orthogonalize Later: Understanding Momentum in Muon via Spectral Filtering](https://arxiv.org/html/2606.03899v1) の §4 は、構造化した signal-plus-perturbation model における pre-polar momentum と post-polar momentum の signal alignment の差を理論化する。固定 checkpoint、実際の trajectory、複数 batch による probe も含む。今回の比較で momentum convention を揃える必要性を支えるが、順序の非可換性や pre-polar denoising を新発見として扱ってはいけない。この論文の主要 target は signal recovery であり、下記の optimized-loss saturation coefficient そのものではない。

## 独立第1票: 主要意思決定

| 判断 | 独立票 | 根拠・留保 |
| --- | --- | --- |
| D1: 中心命題 | 条件付き賛成 | 「大バッチ耐性を決める条件と順位逆転」を中心にする。既存の unified identity や予測器の勝率を中心にはしない。理想化 P の反例だけでは不十分。 |
| D2: 対象範囲 | 賛成・絞り込み | 主対象 Muon / SOAP / KL-SOAP、比較 Signum と AdamW、Hyperball は MuonH と KL-SOAP-H の paired control。KL-Shampoo の全 grid は不要。 |
| D3: 理論 | 条件付き賛成 | loss-curvature weighted criterion を出発点とし、実際の adaptive state を含む増減条件を少なくとも一つ導く。law of total covariance と master identity は補題/準備に降格。 |
| D4: 決定的実験 | 賛成 | steps-to-target CBS、frozen/adaptive state、noise orientation の介入、EMA と基底更新の token-time 対照、独立モデル/訓練段階での予測。 |
| D5: 論文構成 | 賛成 | 問い→実際の現象→条件を説明する理論→機構の反証実験→訓練 CBS の検証。主本文 10–12頁程度、実装の試行錯誤や guard の変更履歴は別メモへ。 |

独立票の留保は、特定の予想結果を出すまで実験を続けることではない。予測と逆の結果が出た場合も、何が反証されたか分かる設計にする。

## 独立第2票: 合議案への最終意見

| 判断 | 第2票 | 必要な限定 |
| --- | --- | --- |
| D1: geometry が CBS を増減させる条件 | 賛成 | 現段階は局所的な数学的結果と合成検証。実 SOAP と training CBS の一般理論が完成したと書かない。 |
| D2: 主訓練6系列 | 賛成 | AdamW、Signum、Muon、SOAP、KL-SOAP、MuonH。KL-SOAP-H は機構/第二枠の paired control。exact sign/spec は局所必須。 |
| D3: 3 GNS 同値の順位逆転と loss-sensitive polar coefficient | 条件付き賛成 | 確定できる射程は指定された local model。新規性は候補として管理し、初の発見や全 optimizer への定理としない。SOAP の P(B) 介入を次の実験の必須項目にする。 |
| D4: 1500 GPU h 上限・同一集合評価 | 賛成 | `notes/experiment_plan.md` の pilot、LR 調整、独立 seed、knee 未同定時の扱いを維持。費用配分は cap であり機種未定の実行時間見積もりではない。 |
| D5: 旧稿保持・別の簡潔な新稿 | 賛成 | `research_reframed.tex` は現在の証明・数値だけで構成。将来実験を既成結果として埋めず、GPU 計画・投票・実装詳細は notes に置く。 |

### 新しい定理候補と先行研究との差分

理論担当の [theory_audit.md](theory_audit.md) に対し、文献担当として次の範囲に賛成する。これは著者による最終数学検証と文献調査を完了したという意味ではない。

**候補A: scalar GNS 三つを同時に一致させた sign/spec 順位逆転。** raw Euclidean、entrywise dual-norm、nuclear dual-norm の尺度が同じでも、局所 B90 の順位が逆になる二つの問題を構成する。これは「これら三つだけでは順位を一意に決められない」ことを示す厳密な小反例である。全 covariance が同じ、同じ G、全ての scalar statistic が不十分、あるいは先行保証が誤り、とは主張しない。Naganuma の上記二論文との関係は保証と exact ordering の違いで説明する。

**候補B: square polar update の loss 飽和係数。** `G=U diag(s) V^T` が full rank、loss Hessian が `h I`、`K=U^T Z V`、小ノイズ条件の下で

`R(B) = 1 - c_spec/B + o(1/B)`

`c_spec = [sum_{i<j} E(K_ij-K_ji)^2/(s_i+s_j)] / sum_i s_i`

となる候補を検討する。対照の variance-only coefficient は

`c_var = (2/r) sum_{i<j} E(K_ij-K_ji)^2/(s_i+s_j)^2`。

Beneventano §5.5 の近い量は後者に属する update signal/noise crossover であり、候補Bの target は learning-rate を最適化した期待損失改善の飽和である。polar derivative 自体は古典的結果で、主な差分候補は平均変化も含めた loss への contraction と、それが具体的な CBS の順位・予測誤差に及ぼす影響にある。

単一 pair にノイズを置く場合、比は `c_spec/c_var = r(s_i+s_j)/(2 sum_i s_i)`。strong pair と weak pair で 1 をまたぐ例には **r≥3** が必要で、2×2 の唯一の pair では二つが一致する。ノイズ trace が同じでも variance-only の過大/過小が変わる予測は明確で、独立した数値検証に適する。

ただし `B90 ≈ 10 c_spec` は大 B の漸近式からの近似であり、任意の有限 B に保証された CBS ではない。最小特異値が小さい場合は小ノイズ領域が狭くなる。矩形・rank-deficient・非等方曲率・approximate Newton–Schulz・stateful SOAP に自動的には移らない。今回の Mac 検証はこの射程を明記したうえで示す。

**SOAP と Hyperball の役割。** SOAP/KL-SOAP の batch 依存 metric `P(B)` は新たな機構仮説として実験で調べる。上記係数がそのまま SOAP の理論になるとは書かない。Hyperball は HyperTransfer の pathwise equivalence を null control とし、そこから外れる state/schedule 条件の影響を調べる。

## 価値のある新規性候補と失敗条件

1. **学習された metric が batch 自体で変化する。** 固定 w でも minibatch の二次モーメントは `E[g_B g_B^T] = gg^T + Sigma/B`。したがって、SOAP 系の状態の平均は B に依存し、単に同じ更新に乗るノイズが減る問題ではない。この恒等式自体は既知の基礎事実であり、新規性は実際の更新則で CBS の増減条件や順位逆転を予測できるかにある。
2. **曲率に重要な方向の noise と signal を区別する。** 等しい raw GNS の問題群で、noise orientation を変えたときの CBS 順位を先に予測し、固定 P、学習 P、実装 optimizer の順に確かめる。raw GNS が定数なので順位を付けられないというだけの図は主結果にしない。
3. **時間尺度を同じ単位で比較する。** batch を大きくして beta と基底更新間隔を step 単位で固定すると、状態が記憶する token 数は増える。native tuning と token-time を揃えた対照を分け、これだけで説明できる差を geometry の発見としない。
4. **Hyperball のゼロ差も情報として扱う。** 対応する state と angular update を揃えた条件で差が消える場合、これは先行する pathwise equivalence の検証であり、新しい geometry advantage ではない。限られた予算を差の出ない wrapper の大規模探索に使わない。

反対すべき拡張: 全 optimizer の leaderboard、新たな adaptive scheduler の追加、数十個の guard/certificate の主本文掲載、同じ合成分布の乱数 seed を変えただけで transfer と呼ぶこと。

## 現原稿から除くか限定すべき表現

- `no noise scale is known` のような網羅的否定は強すぎる。未解決なのは本稿が定義する対象・状態・予測範囲である。
- 2.82 倍は手法ごとに異なる covered cells を使った比較で、同じ対象上では 1.55 倍。主結論に採るなら後者を使い、coverage を併記する。
- history の 80% 対 39% は設計と momentum convention の違いが混ざる。KL-SOAP 全般の構造定数として書かない。
- replay history を固定 w で作り直した ensemble は、実際の B 別 training trajectory ではない。
- 小さい局所 B90 は、大きな訓練 CBS や高い token efficiency と同義ではない。CBS と attainable loss / steps / tokens / time を別に報告する。
- 「全 scalar GNS では不可能」は未証明の universal claim。比較した具体的な指標に限定する。
- 神経網の Hessian は一般に PSD ではない。PSD local model を仮定する定理と、実モデルの適用条件を混同しない。

## TMLR に照らした評価

[TMLR reviewer guidelines](https://www.jmlr.org/tmlr/reviewer-guide.html) は、正確・明確で説得力のある根拠が主張を支えるか、読者にとって知る価値があるかを重視する。新 optimizer や巨大モデルの勝利は必須ではないが、現原稿の training-level CBS という問題設定に一段階 probe の証拠しかない状態は、この基準に照らして不十分。

[TMLR FAQ](https://www.jmlr.org/tmlr/faq.html) は新しい未公刊内容を対象とし、既刊内容を取り込む extended work は JMLR を勧める。Naganuma 論文の焼き直しではなく、明確な別の科学的問いと新しいデータで構成する。また同 FAQ は LLM 利用の開示と著者の責任を説明している。エージェントの投票は検討の補助であり、著者本人の数式・コード・データの検証を代替しない。「LLM らしくない論文」は、利用を隠すことではなく、不要な形式化を減らし、一つの反証可能な問いを実証することによって実現する。

## 書誌の確認待ち/修正候補

- Sato の given name: Naoki。
- HyperTransfer: Jinghui Yuan, Hongtao Zhang, Jade Zou, Tianyu Li, Wenjie Zhou, Tianyu He, Wei Chen。
- Hyperball May Not Be a Free Lunch: Yihao Xiao, Jialong Sun, Zitian Gao, Zeming Wei, Chutian Wang, Ran Tao, Jiaye Teng, Bryan Dai。
- `author={...and others}` や placeholder は投稿前に一次書誌で置換。
- 2607.20548 は現在の最重要の empirical comparator として本文に追加する。
- 参照した版は上記 URL に固定し、主張が版に依存する場合は記録する。
