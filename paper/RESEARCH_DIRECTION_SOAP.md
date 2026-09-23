# SOAP / KL-SOAP の CBS を中心にした研究方針

2026-09-15。指定された二論文を含む再調査と、Mac 上の理論・実装検証に基づく。前案の sign/spectral 中心の構成を撤回する。文献・理論・実験の3担当が独立審査し、最終方針の5項目に全員が条件付き賛成した。合議は新規性・正しさの証明ではなく、判断根拠の点検に使った。

## 結論

中心の問いは、**SOAP/KL-SOAP が学習する基底・座標別分母・履歴の相関が、バッチを増やす効用と CBS をどう変えるか**。Hyperball は「更新長の揺らぎを除くと、いつ得をし、いつ有益な方向情報まで失うか」という paired comparison に置く。

仮題：*Critical Batch Sizes of SOAP and KL-SOAP: The Role of Optimizer State*。

現在扱えているのは固定基底の実 moment recurrence と局所損失。著者実装の有限履歴でも一部の現象を確認した。ただし、**学習される基底による SOAP 対 KL-SOAP の差を予測し、実訓練 CBS に接続する主結果はまだない**。この不足を synthetic case の数で埋めたことにはしない。今回の成果は feasibility study であり、投稿完成の判断ではない。

## 先行研究からの位置づけ

| 先行研究 | 既に扱われていること | 今回残す問い |
|---|---|---|
| [長沼ら](https://arxiv.org/abs/2602.03001v2) | sign/spectral の非 Euclidean GNS と adaptive batching | 学習される基底・分母・有限履歴を持つ更新の CBS |
| [Davis–Drusvyatskiy, 2512.04299](https://arxiv.org/abs/2512.04299) | gradient rank と activation stable rank による spectral 更新の有利な条件 | SOAP/KL の state と stochastic batch response |
| [Everett–Qiu, 2609.04577](https://arxiv.org/abs/2609.04577) | overtraining による順位・memory の変化。付録にも batch 実験 | 基底と分母の異なる記憶時間が horizon 別 CBS にどう作用するか |
| [SOAP 原論文 §6.3](https://arxiv.org/html/2409.11321v2#S6.SS3) | **SOAP の CBS 改善を共通 loss への steps-to-target で既に測定** | 改善・悪化の条件の説明と介入検証 |
| [Adam or Gauss-Newton?](https://arxiv.org/abs/2510.13680)、[Batch size invariant Adam](https://arxiv.org/abs/2402.18824) | basis と noise、second-moment target の batch 依存とその除去 | 実 Kronecker 基底と有限履歴を含めた中間 batch の予測 |

「SOAP/KL/Hyperball の列を追加」「二次モーメントが batch で変わると発見」「overtraining 軸も追加」は単独では弱い。詳しい重複範囲は [文献監査](notes/positioning_soap_hyperball.md) に記録した。

## 今回の理論と小実験

### 1. SOAP の m と v の相関を含めた batch 応答

固定基底、非零平均勾配、対角曲率、定常 iid 履歴、ゼロ damping、さらに各座標の per-sample 値が固定符号・有界でゼロから離れる条件で、m と v を両方ランダムなまま扱った。方向別 `r_i=σ_i²/μ_i²`、信号重み `w_s∝|μ_i|`、曲率重み `w_H∝h_i` に対して

\[
R(B)=1-c/B+o(B^{-1}),\quad
c=C E_{w_H}r+T(E_{w_H}r-E_{w_s}r),
\]
\[
C=\kappa_1+\kappa_2-2\kappa_{12},\quad
T=-1+3\kappa_2-2\kappa_{12},\quad
\kappa_j=\frac{1-\beta_j}{1+\beta_j},\quad
\kappa_{12}=\frac{(1-\beta_1)(1-\beta_2)}{1-\beta_1\beta_2}.
\]

第一項は更新分散、第二項は平均更新のずれ。ノイズの大きい方向が信号と曲率のどちらに重なるかで符号が変わり、`c<0` もあり得る。有限履歴では対応する EMA weights の二乗和・内積に置き換える。これは固定基底の Adam 型内部更新の理論であって、learned basis の理論ではない。先行と同一式かは未確定であり、新しい万能 GNS と命名しない。

incoming state のみを固定する別の実験では、current v も更新するため分散係数は `(β₂−β₁)²`。分母まで固定した `(1−β₁)²` と違う。著者実装の部分照合と大標本計算で確認した。[理論メモ](notes/soap_theory.md) に証明と制限がある。

### 2. 著者の SOAP / KL-SOAP コードでも有限履歴を検証

公開実装を commit/hash 固定し、2×2 行列で96履歴calls＋1 current probeを実行した。初回の初期化callはmomentを更新しないため、実moment更新は96回。3 seeds、各24履歴、各履歴を復元して4 current-gradient probe。固定重みの実験であり、ニューラルネットワーク訓練ではない。

正の scalar amplitude だけが揺れる構成では、sign と spectral は全 batch で一定。一方 SOAP/KL-SOAP の `m/√v` の長さは揺れる。数値安定性を確認した対照で、無雑音履歴の参照に対する局所相対進歩は約 B=1 で .513、B=16 で .877、B=64 で .967。sign/spectral は全て 1。**制御した有限履歴枝で、SOAP の局所90% crossing が大きくなる例**である。ただし基底の新機構ではなく、momentum を揃えた signum/polar もこの例では一定である。

逆に、信号の弱い方向へのノイズが denominator により抑えられ、有限 batch の絶対進歩が無雑音時より大きくなる構成もある。near-zero skew mean の著者実装でも、batch 増加につれて局所進歩が低下した。小さい相対 CBS と良い最適化を同一視してはいけない。

失敗例も残した。等方・縮退した基底の FP32 QR 誤差が、極小 damping 下で増幅され、無雑音の参照自体を壊した。default と damping/refresh 対照を分け、壊れた参照比を成功結果として採用していない。全条件・数値・手順は [実験メモ](notes/soap_experiment.md) と `experiments/results/soap_*.json`。

### 3. Hyperball の有利・不利は更新長と方向の関係で変わる

等方二次モデルで `u=T V, ||V||=1, A=gᵀV` と置く。normalize-only の比較で、正の平均 alignment の下では正規化が有利になる必要十分条件は

\[
\operatorname{Cov}(T,A)\le E[A]\{\sqrt{E[T^2]}-E[T]\}.
\]

長さだけが雑音なら除去が有利。大きい更新ほど良い方向なら、その対応も消してしまう。実 Hyperball に二次式を流用せず、真の scale-invariant loss で有限 step の損失を直接計算した。

| 固定基底・指定 state の条件 | SOAP branch | Hyperball branch |
|---|---|---|
| 方向は同じで長さだけ揺れる | held-out R(1)=.7973、R(4)=.9428 | 全 batch で R=1 |
| 大きい更新が良い方向、incoming m=0 | R(8)=.9484 | R(8)=.8752 |

後者は binomial 全 support の数値計算で、全整数の first B90 は 4 と 11。独立担当の計算とも一致した。最初の粗い Monte Carlo で見えた 8 と 16 は採用しない。前者は別標本で LR を選び、3 held-out seeds で評価した。

これは fixed-basis SOAP の paired 比較であり、learned SOAP/KL-SOAP の一般的優位性ではない。momentum を揃えた Signum/Polar は前者で B90=1、後者でも優秀であり、都合の悪い対照を除いていない。[理論・実験メモ](notes/hyperball_theory_experiment.md) に制限を明記した。

## TMLR 向けの主結果にするために

主仮説は一つ：**SOAP/KL-SOAP の batch 応答の一部は、ノイズ量だけでなく、基底と分母の joint state が batch ごとに変わることで予測できる。** 実験で支持されなければ、説明変数を追加し続けて救済しない。

同一 checkpoint で (a) incoming state 固定、(b) 各 batch の履歴で状態再構築、(c) 実訓練の分岐を比較する。basis のみ・denominator のみの介入で原因を確かめる。介入技法自体の新規性は主張しない。basis の列順交換ではなく、非可換な回転・非分離な second moment を扱う。同じ状態なら SOAP と KL が同じ更新になる null も必要。

局所 B90 と訓練 CBS、相対飽和と絶対進歩を分ける。訓練では共通品質への steps/tokens/GPU時間、全曲線と不確実性を示す。

overtraining は CBS を変える条件の一つに限定する。例として `OT=T/(20P)` の1×・8×で、基底と分母の memory mismatch を比較する。native memory 再調整と token-memory 固定介入を分け、既知の長 memory の有効性を発見に数えない。ADANA の scaling exponent を競う全面 sweep はしない。

## 1500 GPU時間の改訂配分

機種未確定なので所要時間予測でなく上限。主比較は SOAP、KL-SOAP、Muon、AdamW。Signum と Hyperball は原因切分け・paired slice に置く。

| 用途 | GPU時間上限 |
|---|---:|
| throughput・CBS範囲・数値安定性 pilot | 60 |
| 各 batch/horizon の LR・memory 調整 | 210 |
| 主比較：4 methods × 5 batches × 3 seeds × 2 horizons | 630 |
| checkpoint、basis/denominator/memory 介入 | 180 |
| Hyperball paired slice と Signum 対照 | 120 |
| 第二サイズまたは独立条件で主要現象を確認 | 120 |
| 失敗・再試行・追加 seed の予備 | 180 |
| **合計** | **1500** |

1× run を c GPUh、8×を約8c とすると `60×9c≤630`、すなわち `c≤1.17 GPUh` が条件。満たせなければサイズか grid を縮め、seed と公平な調整は優先する。1×・8×で LR schedule が違う場合、trajectory prefix を無料共有した計算にはしない。機種確認・実測前の大規模ジョブは投入していない。

## 原稿と記録

この段階の新稿は現在 [archive/research_drafts/research_soap_hyperball.tex](archive/research_drafts/research_soap_hyperball.tex) に保管している。理論・仮定・観測・未解決部分に集中し、投票・作業段階・詳細な実行手順は notes に分離した。前の `research_reframed.tex` と元原稿も `archive/` に保持するが、現在の主稿ではない。

採択へ進む判断線は、**固定基底の説明では足りない実 SOAP/KL-SOAP の現象を示し、joint state の説明が介入と実訓練で検証されること**。それ以前に、採択可能・新規性確定とは述べない。
