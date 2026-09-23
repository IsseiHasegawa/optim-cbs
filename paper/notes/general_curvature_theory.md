# 一般曲率のjoint moment理論と有限support検証

2026-09-15。本文設計合意後の追加検証。固定basisのmoment recurrenceを対象とし、学習されたSOAP/KL-SOAP basisやtraining CBSを測った実験ではない。

## 1. 主定理の対象と式

固定orthogonal basis `Q` で、`mu=Q^T g`、その座標でのcurvatureを `H≻0`、sample covarianceを `Sigma` とする。各coordinateのsample gradientは固定符号で、絶対値が正の下限と有限上限の間にある。sampleはbatch内・history step間でiidだが、coordinate間の相関は許す。history長K、beta1/beta2、basisはbatchを変えても固定。

zero初期値からK回更新したm/vをbias correctionして、

\[
m=\sum_{k=0}^{K-1}w_{1,k}x_k,\quad
v=\sum_{k=0}^{K-1}w_{2,k}x_k^{\odot2},\quad
w_{j,k}=\frac{(1-\beta_j)\beta_j^k}{1-\beta_j^K},\quad u=m/\sqrt v
\]

とする。epsilonは0。bias correctionをraw momentにかけず学習率のscalarへ吸収する実装も、局所最適progressでは同じになる。ただしpositive epsilonの場所はcoordinatewise効果を持つので、この同値をそのまま適用しない。

`s=sign(mu), A=diag(1/abs(mu)), r_i=Sigma_ii/mu_i², a=||mu||_1, q=s^T Hs` とし、

\[
\kappa_{j,K}=\sum_k w_{j,k}^2,\quad
\kappa_{12,K}=\sum_k w_{1,k}w_{2,k},
\]
\[
C_K=\kappa_{1,K}+\kappa_{2,K}-2\kappa_{12,K},\quad
M_K=-1+3\kappa_{2,K}-2\kappa_{12,K}
\]

と置く。Kを無限にしたstationaryの場合も同様のgeometric sumsになる。

\[
\mathbb E u=s+\frac{M_K}{2B}(s\odot r)+o(B^{-1}),\qquad
\operatorname{Cov}(u)=\frac{C_K}{B}A\Sigma A+o(B^{-1}).
\]

従って、共通の一つの学習率を期待値の後で最適化した二次progressは、

\[
\frac{D(B)}{D_\infty}=1-\frac{c_K}{B}+o(B^{-1}),\quad
D_\infty=\frac{a^2}{2q},
\]
\[
c_K=C_K\frac{\operatorname{tr}(HA\Sigma A)}q+
M_K\left\{\frac{s^\top H(s\odot r)}q-
\frac{\sum_i|\mu_i|r_i}a\right\}.
\]

第一項は非負のvariance効果。第二項は平均updateのshiftがalignmentとcurvature energyをどう変えるかの差で、正負どちらにもなりうる。`C_K=Σ(w1-w2)²`なのでbeta1=beta2で第一項が消えるが、第二項は必ずしも消えない。

Hが非対角ならnoiseのcoordinate間covarianceが第一項にも入る。固定Qの変更ではmu、Sigma、Hを同時に変換しなければならない。履歴から推定されるrandom Qはm/vと依存するため、この式へQを代入するだけでは学習basisの定理にはならない。

英語の証明は `paper_parts/proofs_en.tex`。有限KでのTaylor remainderはsampleの固定符号と正の下限から制御でき、平均の残差はO(B^-3/2)。これらの強い仮定を隠して一般のneural gradientへ拡張しない。

## 2. 事前固定した追加検証

- `mu=(1,.4)`。
- 一sampleのgradientは `mu+zeta*(.3,.2)`、zetaは独立なRademacher ±1。
- K=3、beta1=.9、beta2=.98、zero初期state、normalized finite-history weights。
- `H+=[[2,.7],[.7,1]]`、`H−=[[2,-.7],[-.7,1]]`。両方SPDで固有値は約(.639767,2.360233)。
- B=1,2,4,8,16,32,64,128。
- 同じgradient分布と同じ全history supportでHのみ変更。parameterやsample lawの探索なし。

batch平均のzetaは `2*Binomial(B,.5)/B−1`。3履歴の全Cartesian support、計(B+1)^3点を積算する。最大B128で2,146,689点。1履歴分でchunk化するため、大きな全history tensorは保持しない。loss側も学習率の数値探索ではなく期待値からの閉形式を使う。

実装：`experiments/general_curvature_check.py`。
出力：`experiments/results/general_curvature.json`。
実行：`python3 experiments/general_curvature_check.py`。

## 3. 結果

| H | 予測c_K | B128のB(1−R) | R(B1) | D_infinity |
|---|---:|---:|---:|---:|
| 正のcross curvature | −.01051310990 | −.01049375422 | 1.0083793063 | .2227272727 |
| 負のcross curvature | +.01070762555 | +.01074955805 | .9875586954 | .6125000000 |

`C_K=.00160632813`、`M_K=−.66733898192`。
H+ではvariance寄与+.00023364773に対しmean-shift寄与−.01074675763。
H−ではそれぞれ+.00022087012、+.01048675543。
更新のdistributionが同じでも、mean shiftのcurvatureへの寄与によりbatch効果の符号が反転する。

全batchと全supportを保存し、良い例だけを抜き出していない。H+のR>1は無雑音limitより有限batchの局所進歩が大きいという意味で、負のvarianceではない。ここでは両曲線ともB1から.9を超えるためB90は有用な要約にならず、signed large-batch係数とcurveを使う。D_infinityが異なるので、relative curveの上下を異なるoptimizerの絶対速度比較に流用しない。

## 4. 数値精度と再現性

Monte Carlo標本を使わないためseedはnull。finite supportの切り捨てとquadrature近似もない。ただし平方根と加算は浮動小数点であり、実数算術として厳密とは呼ばない。

このMacではnumpy.longdoubleとfloat64のmantissaが共に52bitだった。したがって両dtypeの一致（最大差0）は独立な高精度検証にならない。別実装として、B1,4,16の全supportをPython Decimalの60桁でscalar積算し、ratioの差が1e-12未満であることをassertした。実測差はJSONのdecimal_auditへ全て保存。これは観測された算術照合であり、B128の厳密誤差上界を証明したという意味ではない。

CPU wall timeは最終JSONへ記録（初回約0.15秒）。Python、numpy、platform、source SHA256、確率総和誤差、binomial平均・分散の照合も同じJSONに保存。本文には作業の段階やこの運用ログを転記しない。
