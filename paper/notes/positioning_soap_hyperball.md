# SOAP / KL-SOAP / Hyperball を中心にした位置づけの再監査

2026-09-15。文献・査読担当の独立提案。実験結果ではなく、検証すべき仮説と既存研究との差分を記録する。旧 sign/spec の反例・polar 展開は補助結果へ降格する。

## 最優先の境界：SOAP 原論文が既に CBS を測っている

[Vyas et al., SOAP, v2, §6.3](https://arxiv.org/html/2409.11321v2#S6.SS3) は、360M モデルを 256k-token batch で訓練した AdamW の loss 2.842 を共通目標に設定し、AdamW / SOAP の steps-to-target を batch 間で比較する。SOAP が理想的な線形 scaling に近いことを、CBS 改善の根拠とする。小 batch では基底更新の interval を逆比例で増やし、`batch × interval` を固定して計算 overhead を揃える。著者自身がこの規則を最適とは主張していない。§6.4 は `tokens = 100 × parameters` の長期訓練も扱う。

したがって「SOAP の CBS を新たに測る」「長期訓練も足す」「KL-SOAP と Hyperball の列を追加する」だけでは extension catalogue に終わる危険が高い。原論文の当該実験は、state の population target、有限 memory、基底と分母の異なる時定数を切り分けて CBS の増減条件を予測するものではない。この具体的な説明課題を解けるかが今回の判断線である。

## 結論

主題は「大バッチで新しい optimizer が勝つ」でも「geometry により CBS が変わる」でも狭まりきっていない。候補は、**SOAP/KL-SOAP が batch ごとに学習する基底・座標別分母と、それらの異なる記憶時間が、batch の効用をどう変えるか**である。Hyperball は独立した万能改善としてではなく、角度方向の学習率と state の対応を揃える対照として組み込む。

ただし、batch で二次モーメントが変わるという恒等式も、基底とノイズを分ける発想も、stale basis の害も、既に文献にある。新規性を確定するには、中間 batch における実 SOAP/KL-SOAP の予測可能な現象と、それを変える介入を示す必要がある。本日時点で TMLR に十分な主結果が得られたとは判断しない。

## 指定された二論文の本文確認

### Davis and Drusvyatskiy

[When do spectral gradient updates help in deep learning?, v2](https://arxiv.org/html/2512.04299v2)（2026-01-14）。本文の導入、モデル・ランク解析の構成、§7 の比較、Appendix A/B を確認。

中心は、勾配の nuclear rank と入力 activation の stable rank による spectral / Euclidean 更新の一段階保証の比較である。§7.4 は局所二次モデルと remainder の下での保証を比較しており、実ネットワークの全 trajectory の優劣を必要十分に判定する定理ではない。低 stable rank の生成・伝播と勾配 rank の増加を理論・小規模訓練で支える。

重要な境界：Appendix A は SwiGLU sparse regression の full-batch データ数を 512 から 8196 に増やすと spectral の初期優位が消える例を既に含む。したがって「batch が geometry の優劣を変えるという初の発見」は不可。ただしこれは stochastic SOAP/KL-SOAP の state、memory、CBS を解析した結果ではない。実験設計への示唆は、単なる球対称二次関数に限らず、activation covariance が作る非等方曲率を測ることにある。

### Everett and Qiu

[Optimizer Memory Schedules for Outscaling the Overtraining Axis, v1](https://arxiv.org/html/2609.04577v1)（2026-09-04）。主本文と Appendix C.4/F/I を確認。

主比較は AdamW / ADANA / Muon / SOAP。OT は `T/(20P)`。51M は最大 256x、124M は 32x、253M は 8x であり、全モデルが 256x ではない。主実験の batch は 256 sequences、長さ 2048。horizon による順位変化と長い memory の有効性は既存結果である。

SOAP では rotated denominator の `beta2` を調整するが、`beta1=betaSh=.95`、基底 refresh `K=10` を固定する。C.4 の QR 更新では second-moment slots を順位に従って並べ替えるが、一般の基底変換による transport はしない。Appendix I は 51M / 8x で AdamW・ADANA の batch 32–1024 を調べ、fixed-token 比較の update count / noise の混同、token-memory、補完実験を明示する。

残る差分候補は、SOAP/KL-SOAP の基底側と分母側の時定数を分けた中間 batch の機構と CBS である。batch×horizon を追加することや、固定 token と固定 step の違いを指摘するだけでは足りない。

## 追加で重要な一次文献

| 一次資料 | 既存の主張と今回避ける重複 |
| --- | --- |
| [Vyas et al., SOAP, v2](https://arxiv.org/html/2409.11321v2) | §6.3 は SOAP の CBS 改善を明示的に評価する。SOAP の CBS を初めて測定したとは言えない。基底更新頻度と分母更新の役割も原論文の動機に含まれる。 |
| [Liu et al., Adam or Gauss-Newton?, v1](https://arxiv.org/html/2510.13680v1) | basis と diagonal scaling、gradient noise を分離する。二次・logistic 理論、MLP/Transformer 実験を含む。§3.1.1 footnote 3 は有限 B の second moment `mu_i^2+sigma_i^2/B` を明記する。理論の主比較は full batch と B=1。Alg.1 は gradient batch と basis batch を分離する。したがって population-metric shift と cross-fitting 自体は既知。差分は SOAP/KL-SOAP が学ぶ Kronecker basis と有限 memory の中間 B / CBS への作用に限定する。 |
| [Wang and Aitchison, Batch size invariant Adam, v1](https://arxiv.org/html/2402.18824v1) | §3 で second-moment target の batch 依存を明示し、batch mean の二乗を microbatch 二乗の平均へ変更して除く。§4 は LR と EMA 係数を共に batch scaling した小 step の state-update 同値を示す。microbatch statistics で target を固定する案自体も既存である。 |
| [Khona et al., SOAP, Muon, and Beyond, v1](https://arxiv.org/html/2607.20548v1) | 最大 100M-token batch、SOAP の stale basis 不安定性、current-gradient を入れた毎 step QR、KL covariance estimation、KL-SOAP の比較まで含む。単なる大 batch 優位や basis lag の再発見では不足。 |
| [Lin et al., Understanding and Improving Shampoo and SOAP via KL Minimization, v10](https://arxiv.org/html/2509.03378v10) | SOAP / KL-SOAP の full-diagonal eigenvalue correction と KL 推定を区別。§5 Claim 5 は stale basis 下の rotated second moment の最適化も説明する。KL-SOAP は KL-Shampoo と同一ではない。 |
| [Milligan et al., Reparametrizing Shampoo and SOAP, v1](https://arxiv.org/html/2605.26327v1) | subspace basis updates と BF16 storage を SOAP / KL-SOAP に適用する。単なる refresh 費用削減や basis 更新の工夫は別の既存研究線である。 |
| [Yuan et al., HyperTransfer, v1](https://arxiv.org/html/2609.07017v1) | 同一 minibatch 列、scale invariance、state と effective learning rate の対応条件の下で pathwise equivalence。対応を各 B で満たす trajectory の CBS は一致する、というのが今回への直接的推論。 |
| [Xiao et al., Hyperball May Not Be a Free Lunch](https://arxiv.org/abs/2607.22444) | parameter norm と effective learning-rate schedule が Hyperball 比較を変える。nominal LR だけの一致から wrapper 固有の利得を主張しない。 |

Liu et al. の著者は Bingbin Liu, Rachit Bansal, Depen Morwani, Nikhil Vyas, David Alvarez-Melis, Sham M. Kakade。arXiv:2510.13680、2025。調査時点で確認した一次版は v1。学会採択状況はこのノートでは断定しない。

## 新しい小定理候補に対する近接文献

- [Balles and Hennig, Dissecting Adam, ICML 2018](https://proceedings.mlr.press/v80/balles18a.html) は相対 gradient variance による Adam の update magnitude と EMA の有限時間 variance factor を解析する。定常 factor `(1-beta)/(1+beta)` は新規ではない。
- [Malladi et al., On the SDEs and Scaling Rules for Adaptive Gradient Algorithms](https://arxiv.org/html/2205.10287v2) は LR、betas、epsilon を共に変える batch transfer を解析する。noise-dominated regime と signal-dominated regime を区別し、Appendix G.2 では current-v と lagged-v の実装差も検証する。今回の fixed-beta・大 B・有限 state の展開と同一の定理とは確認できていないが、広い「Adam の noise / memory scaling」という主張は重なる。
- [Busbridge et al., How to Scale Your EMA](https://arxiv.org/html/2307.13813v3) は model EMA を主対象として `rho_new = rho^kappa` の batch scaling を扱う。optimizer memory へ適用する代数を独立の新原理と呼ばない。
- [Liu et al., On the Variance of the Adaptive Learning Rate and Beyond](https://arxiv.org/html/1908.03265v4) は inverse second-moment estimator の有限サンプル変動を扱う。RAdam の adaptive-rate variance は、current gradient と denominator の相関を含む normalized update の loss coefficient とは異なる量である。同じ式が既出とも、無関係とも断定しない。

**暫定 novelty 判定：** zero-signal で `m/sqrt(v)` の noise scale が消える事実は、epsilon を除いた Adam の gradient-scale invariance の直接的帰結であり、SOAP 固有の新機構ではない。`beta(B)=exp(-B/tau)` を定常 EMA variance に代入した `Sigma tanh(B/(2tau))/B` と小 B plateau も、既知式と時間単位の対応から直ちに得られる対照である。current-v の非線形展開に現れる厳密な beta-dependent loss coefficient の先行一致は未確認だが、これだけを SOAP/KL-SOAP の新規主貢献にはしない。実 learned Kronecker basis の中間 B に関する予測・介入を最低要件とし、今回の小定理と実装確認は feasibility study と位置づける。

## 一つの研究問題にするための分解

同一 checkpoint でも、次の三つは異なる。

1. **更新に入る勾配のノイズ**：`g_B = g + noise`、通常 `Cov(g_B)=Sigma/B`。
2. **状態の population target**：SOAP の row Gram の平均は `G G^T + E[Z Z^T]/B`。column 側にも対応式があり、基底も変わり得る。この基礎恒等式自体は新定理ではない。
3. **有限履歴で target を追う誤差**：基底 memory、rotated-denominator memory、refresh、gradient drift が異なる時間尺度を持つ。B を増やして step 単位の設定を固定すると、その token 時間も変わる。

候補の主張は、(2)(3) を無視すると CBS の変化を誤予測し、それらを測って介入すると予測が改善する、というもの。その結果が出なければ、GNS 以外の複雑な説明を無理に追加しない。

KL-SOAP は row/column factor が結合するため、SOAP の独立 Gram EMA と同じ式をそのまま割り当てない。数学は実装の特定された update に対応させる。一般の固定 `P` の式を示して KL-SOAP の定理と呼ぶことは不可。

Hyperball の主たる問いは、通常の wrapper が生む batch 別の norm・angular-step・state の変化のうち、どこまでが対応する base optimizer の schedule で再現されるか。条件を揃えたゼロ差は有益な確認だが、HyperTransfer の新証明とはしない。非 scale-invariant parameter 群まで同じ議論を延長しない。

## 本日実行可能な最小の反証実験

既存の実 SOAP / KL-SOAP update を pin して、小さい matrix regression または非可換な stochastic quadratic で調べる。局所 oracle surrogate から始める場合、surrogate と明記し、実 optimizer 検証と別に数える。

- 同一 parameter、曲率、gradient mean、共通乱数に対し、batch と state を crossed にする。更新の noise だけを変える対照と、state の target だけを変える対照を区別する。
- usual / frozen / rebuilt basis、分母 memory、refresh の最小介入を比較する。stationary replay と実 trajectory の branch は別の実験とする。
- 評価は basis angle だけでは足りない。実際の update、独立評価集合上の一段階 loss decrease、最適化した LR、attainable improvement を併記する。
- current gradient が state と update の双方に使われる相関を除く cross-fitted replay を補助に置く。この手法自体の新規性は主張しない。
- Hyperball は angular step と state を合わせた paired null、通常 schedule の paired comparison を分離する。

落とし穴：固有値順の交換だけでは、Q の列と second-moment slots を正しく並べ替えた SOAP は変わらない。これを basis 機構として見せない。2×2 固有値 crossing の綺麗な図だけで実 optimizer の CBS が説明されたとも言わない。人工的に固定 mean を長く与えた履歴は、長期訓練の overtraining そのものではない。

## Overtraining の最小の入れ方

1500 GPUh では、全 optimizer ×全 batch ×多数 horizon を等しく埋めるより、SOAP/KL-SOAP 主体の二つの horizon（例 1x と 8x）を使う。Muon と AdamW は強い対照、Hyperball は paired slice、Signum は補助比較とする。これは推奨設計であり、機種・throughput 未確定の費用見積もりではない。

主評価は各 horizon の fixed-token 性能と、共通 loss への steps/tokens を混同しない。少数の fixed-update / controlled-noise slice で機構を切り分ける。native memory の再調整と token-memory を揃えた介入を別 treatment にし、後者を万能の最適 scaling rule としない。序盤・終盤の checkpoint は state/gradient drift の変化を調べるために採る。新しい overtraining scaling exponent の推定は今回の主題にしない。

## 独立第1票

| 判断 | 票 | 条件 |
| --- | --- | --- |
| D1 主要問い | 条件付き賛成 | SOAP/KL-SOAP の learned basis / denominator / memory が batch 効用を変える条件。generic geometry や単なる三軸 grid は反対。 |
| D2 理論対象 | 賛成 | 実 SOAP / KL-SOAP に対応する stateful model。Hyperball は equivalence を破る条件の対照。fixed-P と sign/spec は補題・付録。 |
| D3 本日小実験 | 賛成 | 小さい実 update に対する crossed-state replay と loss 評価。surrogate 結果を実 optimizer 実証として数えない。 |
| D4 Overtraining | 賛成・限定 | horizon は CBS の modifier。2 horizon 程度と機構 slice に限定し、既存 memory / ranking 結果を再主張しない。 |
| D5 原稿変更 | 賛成 | 主本文は SOAP/KL-SOAP の問い→観測→理論→介入、HB の条件付き対照。旧 sign/spec は付録。未測定の肯定結果は abstract に置かない。 |

## 投稿可能性の判断線

採択へ進めるに足る組合せは、実 optimizer の再現可能な batch 現象、既存の fixed-basis/noise-only 説明が失敗する具体的条件、その失敗を説明する理論、介入による検証、そして現実的な訓練に一つ以上の接続である。文献の空欄を埋める optimizer カタログ、既知恒等式に名称を付ける framework、多数の人工反例だけでは弱い。理論に反する実験が出た場合は、結論を狭めるか仮説を棄却する。

## 最終独立審査：Hyperball の有限球面 loss probe

対象：`notes/hyperball_theory_experiment.md`、`experiments/hyperball_state_probe.py`、保存済み結果。ソース・数式・出力を独立に照合した。以下は full SOAP/KL-SOAP training の審査ではない。

### 妥当な点と射程

`L(w)=-v^T w/||w||` の実際の有限 step loss を評価しており、二次 Taylor surrogate のまま sphere retraction を正当化しているわけではない。scale invariance により retraction が loss-neutral という説明は、この目的関数では正しい。sign / polar の定数ノルム null も適切な数値チェックである。

SOAP と呼ぶ枝は identity basis を固定した Adam 型内部更新である。incoming m と v を指定し、一回だけ current-gradient を入れる。特に incoming v は **per-sample second moment、すなわち B=1 の population calibration を全 B で共通に固定**している。各 B で履歴を作った定常状態ではなく、基底は学習していない。KL-SOAP との違いを一切検証していない。この枝を「SOAP 自体の CBS」や「学習された geometry の効果」と呼ぶことには反対する。

### 交絡・推定に関する留保

- amplitude 条件では momentum が current-gradient の符号反転を抑えて方向を固定する。`beta1=.9` の matched Signum / momentum-polar は既に B90=1。SOAP-H の B90=1 をそれらへの優位性として示してはいけない。
- confidence_zero_m は現在の mean と一致しない `m=0` という明示的な介入である。m を mean に戻すと SOAP / HB の両方が B90=1 になり、この依存性を隠さない。
- 相対飽和だけで効率を順位づけない。同 confidence 条件の D0 は SOAP 約 .00394057、Signum 約 .0183781、momentum-polar 約 .0269600。SOAP 内部の paired 正規化効果はあっても、これらの対照より良いという結果ではない。
- 当初コードは同じ MC 標本で LR を最適化し性能を評価し、seed ごとの最大値を平均する。この値は単一の共通 LR における母集団期待値とは異なる。amplitude は独立 tuning 標本で LR を選び held-out 標本で評価するのが適切。confidence は有限 support の期待値を直接足せるので MC を不要にできる。
- coarse log-LR grid と近傍連続最適化は数値的な最適化手続きであり、大域最適性の形式的証明ではない。first sampled crossing は training CBS、persistent crossing、全整数の厳密閾値と区別する。

### confidence_zero_m の独立 oracle 計算

`k~Binomial(B,.1)` の全 `k=0,...,B` を列挙して母集団期待値を計算した。更新式と state は元コードに合わせ、`beta1=.9,beta2=.999,epsilon=1e-8`、D0=.003940570817716704。log LR を -20 から 20 の 4001 点で調べ、最良点の近傍を連続最適化した。

| B | SOAP 内部更新 R(B) | Hyperball wrapper R(B) |
| --- | ---: | ---: |
| 3 | .8726236944 | .6758911508 |
| 4 | .9015329062 | .7535003204 |
| 8 | .9484051396 | .8751504596 |
| 9 | .9538934979 | .8888864456 |
| 10 | .9583266706 | .8999055011 |
| 11 | .9619822337 | .9089409119 |
| 16 | .9735735262 | .9372853722 |

従って元 grid 上の first crossing は **4 対 16** であり、元 MC の 8 対 16 から修正される。1–16 の全整数の数値確認では **4 対 11**。これは finite-support expectation を正確に合計したうえで LR を数値最適化した結果であり、閉形式の厳密 B90 定理ではない。元 MC で SOAP B=4 が .89954 だったことは、閾値推定の不確実性の実例である。

### 最終票

| 判断 | 最終票 | 反対に転じる条件 |
| --- | --- | --- |
| D1 実 SOAP/KL の joint basis + denominator + memory state を主題とする | 賛成 | 固定 identity basis の Adam 特殊ケースだけで主題を達成したと扱う場合。 |
| D2 Hyperball は追加の paired mechanism、主新規性ではない | 賛成 | samplewise LR/state 対応を無視して HyperTransfer を否定したり、nominal LR 比較から固有利得を主張する場合。 |
| D3 今回は feasibility、TMLR 論文完成とはしない | 賛成 | 小定理・合成 probe のみで practical optimizer の training CBS を説明済みとする場合。 |
| D4 OT 1x / 8x を modifier、step / token memory control を置く | 賛成 | この設計や memory scaling 自体を新規性にする、または tuning budget を極端に不公平にする場合。 |
| D5 sign/spec を主貢献から外す | 賛成 | 書き換え後も図・定理・abstract の中心が既存の sign/spec 比較に戻る場合。 |

五項目に賛成するが、これは現時点の新規性・採択可能性を肯定する票ではない。実 learned Kronecker basis の中間 batch における予測と介入が、新規主張へ進むための最低限の未完課題である。
