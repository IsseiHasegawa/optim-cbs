# HyperballのCBS：定理の対象と実験を対応させる

2026-09-15。SOAP/KL-SOAPを中心にする再検討のための理論・実装メモ。ここでの結果は局所一段階の比較であり、ニューラルネットワークの訓練CBSではない。既存の正規化法やHyperTransferに対する優先権は主張しない。

## 1. まず、変わらない条件を固定する

Hyperballの定義は

\[
w_+=R\frac{w-\eta R u/\|u\|}{\|w-\eta R u/\|u\|\|}.
\]

重みのscaleに不変な真の損失では、最後のretractionは候補点のlossを変えない。従って一段階比較に残るのは、更新長の正規化がどのように確率的step lengthを変えるかである。

単一full-rank spectral blockはupdate normが決定的で、entryがゼロにならないsign blockも同様。この場合、baseとHyperballの最適化済み一段階曲線は、学習率の定数変換の下で一致する。異なるshapeの複数block、一つのglobal LR、stateの後続変化、非scale-invariantな損失まで等価とは言わない。

このnullはHyperTransfer等の先行と整合し、その再発見を主貢献にしない。SOAPのように更新長が確率的な場合には、以下の条件を調べる意味がある。

## 2. 正規化で得をする／損をする厳密条件

最初に、sphere retractionを含まない等方二次モデルの正規化対照を考える。`u=T V`、`T=||u||>0`、`||V||=1`、`A=gᵀV`、曲率`hI`、`EA>0`、`E[TA]>0`とする。

共通の決定的な学習率で期待改善を最大化すると

\[
D_{\rm base}=\frac{(\mathbb E[TA])^2}{2h\mathbb E T^2},\qquad
D_{\rm norm}=\frac{(\mathbb E A)^2}{2h}.
\]

従って

\[
\frac{D_{\rm norm}}{D_{\rm base}}
=\frac{\mathbb E T^2(\mathbb E A)^2}{(\mathbb E[TA])^2}.
\]

同じnoiseless directionを比較するので、無雑音での最適進歩量は同じ。正規化が有利になる必要十分条件は

\[
\operatorname{Cov}(T,A)
\leq \mathbb E A\left(\sqrt{\mathbb E T^2}-\mathbb E T\right).
\]

右辺は更新長の揺らぎによる損失であり、左辺は「大きい更新ほどよい方向」という有益な対応である。更新長が方向の良さと無関係なら、正規化は更新長のノイズを除く。大きい更新に有益な方向情報が入っている場合は、その対応を消して悪化させうる。

この式は二次モデルのnormalize-only対照。実Hyperballの有限stepの等式として流用しない。次の実験は、retraction後の真の損失を直接使ってこの境界を調べる。

## 3. 真のscale-invariant lossによる有限step実験

パラメータを2×2行列とし、flattenして`w=e0`、半径1を初期点とする。

\[
L(w)=-\frac{v^\top w}{\|w\|},\qquad
v=(\cos\theta,-g_1,-g_2,-g_3),\quad
\|g\|=\sin\theta,\ \theta=0.3.
\]

このとき真のgradientは`g=(0,g1,g2,g3)`。各sampleの接方向ノイズは、同じ形のsample lossの係数に加えることで実現できる。任意のbase update `u` に対して、baseの進歩量を

\[
\mathbb E\left[
\frac{v_0-\eta\langle v,u\rangle}
{\sqrt{1-2\eta u_0+\eta^2\|u\|^2}}
\right]-v_0
\]

から直接評価する。Hyperballでは`u/||u||`を代入する。retraction後も同じlossであるため、この計算は有限stepで正確。学習率はlog gridで大域的な候補を確認後、隣接区間で連続最適化する。

SOAP側は固定identity basisにおける、current gradientを含む実際のm/v更新の特殊ケース：

\[
u_i=\frac{\beta_1m_i+(1-\beta_1)x_i}
{\sqrt{\beta_2v_i+(1-\beta_2)x_i^2}+\epsilon}.
\]

`beta2=.999,epsilon=1e-8`。incoming vは各sample分布のpopulation second moment、すなわちbatch1のcalibration stateを全Bに固定したもの。各Bで再構築した状態ではない。incoming mは現在のmean、または明示したzero-momentum介入。これは実SOAPの**固定basis・指定stateの分岐**であって、学習されたKronecker basisの実験ではない。後者の作者実装実験は別スクリプトに置く。

### A. 長さだけが不確かで、履歴の方向は正しい

sample gradientは`(1+xi)g, xi~Unif[-9,9]`。`beta1=.9,m=g`なら、current-gradientと履歴を混ぜた分子は全sampleで正の同じ方向になる。current vも共通のscalarだけを変えるため、SOAP更新方向は一定で長さだけが揺らぐ。Hyperballはこの長さの揺らぎを完全に消す。

### B. 大きな更新のほうが方向として有益

sampleの接方向は確率.1で`(100,1,.1)`、確率.9で`(.1,1,.1)`を取り、meanのnormが`sin(.3)`になるよう共通に縮尺を合わせる。incoming mを0にする対照では、rareな大きい第1座標の更新がmean-gradientにより強く整合する。正規化すると、この有益な更新長の違いも弱めてしまう。

zero mは明示した状態介入で、定常SOAPの代表状態とは呼ばない。`beta1=0`でも同じ有限step曲線になり、`beta1=.9`ではupdate全体の定数倍だけが異なる。この等価性から、結果に都合のよいbetaを選ぶ必要はない。

### 実行と結果

実装: `experiments/hyperball_state_probe.py`。
出力: `experiments/results/hyperball_state_probe.json`。
初期探索は3 seeds、各8192 Monte Carlo標本、batchは1,2,4,8,16,32,64,256,1024。全3条件×2betaを保存している。同一標本でLR選択・評価する推定の楽観性と、閾値付近のMC誤差を除くため、最終版は下記の独立検証も保存した。全実行CPU約6.7秒。

| 条件（beta1=.9） | baseの最初の観測B90 | Hyperball版 | D0（両者共通） |
|---|---:|---:|---:|
| A: directionを保ち、normだけ揺らぐ | 4 | 1 | .0446635 |
| B: confidenceとnormが対応、incoming m=0（全support期待値） | 4 | 11 | .00394057 |
| Bのincoming mを現在のmeanに戻す | 1 | 1 | .00394057 |

AのB90は測定gridのfirst crossingであり、連続・全整数の正確な値ではない。Bについては1..32の全整数と追加大batchをbinomial全supportで計算した。期待値は有限和として厳密、LRの最大化は数値的である（有限log-gridと局所連続探索、境界最大なし）。独立担当はより広い4001点gridで同じ結果を得た。

最初のMCではBのSOAP crossingが8と見えたが、B4の比率 `.89954 ± .00893`（seed SD）は閾値に近かった。全supportでの比率はB4 `.9015329062`、B8 `.9484051396`。HBはB8 `.8751504596`、B10 `.8999055011`、B11 `.9089409119`。従って旧MCの8→16を確定的結果として採用しない。JSONの`summary`は初期MC、最終解釈には`confidence_oracle`を使う。

Aでは65536独立標本で一つのLRを選び、3 held-out seeds×32768標本で評価した（`amplitude_heldout`）。baseの比率はB1 `.797338 ± .000608`、B2 `.890136 ± .000904`、B4 `.942803 ± .000501`。HBは全て1。テストseedごとのLR最適化はしていない。SOAPとHyperballの無雑音進歩量は数値的に一致し、Sign/Spectralのconstant-norm nullの最大進歩量差は`6.7e-16`だった。

同じ表にはstateless Sign/Spectralと、同じfirst-momentを使うSignum/Polarも保存した。Aにおけるstatelessとの違いの一部はmomentumの既知効果なので、SOAP-Hがstatelessよりよいという差をすべて新しいgeometry効果にしない。paired SOAP/HB差で正規化の影響を切り分ける。

## 4. この実験が答えていないこと

- 学習されたSOAP/KL-SOAP basisや実training trajectoryを再現していない。
- basisが固定の特殊ケースなので、SOAP対KL-SOAPの差を示していない。
- 半径方向の真の目的関数がある場合や、scale invarianceが近似的な場合には、retraction自体が目的を変える可能性がある。
- 多数層で同じlearning rateを使う実装では、各blockの定数変換を自由に独立調整できない。
- 本結果は既知の正規化・有効学習率の研究との優先権確認を済ませた新規性主張ではない。条件を明示してCBSを比較する研究が実行可能かを検証するための足場である。
