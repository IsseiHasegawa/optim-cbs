# Critical Batch Sizes of Stateful Optimizers in Language-Model Training
## exp06-colab-cbs ｜ 理論・検証方法の設計サマリー

2026-12-21 ｜ v1.0 ｜ Figure A〜D 個別・横断レビュー反映済み

**現在地**　研究設計は承認済み。実験結果はまだない。詳細条件はD1から順に決める。本文中の「採用」は今回の設計判断を指す。論文が証明した範囲、今回の導出、実測値による近似を区別する。メンター図の形状・大小関係・数値を再現目標にしない。

|図|横軸 → 縦軸|答える問い|
|---|---|---|
|A|Batch tokens → 目標までの更新数|固定基準からの20%超過はどこで起きるか|
|B|更新番号 → 推定Bound-based CBS（tokens）|固定バッチの学習軌跡で推定値がどう動くか|
|C|更新番号 → Validation Loss|適応制御で更新数と同一予算でのLossがどう変わるか|
|D|Momentum係数 → 局所CBSの絶対値・相対値|固定点で理論と実測がβ依存性をどこまで共有するか|

### 前提と資料

メンター指定は8層・幅384、約33.5M目安、3〜4億tokens/run、A100で15〜30分を目安に短期試走、軽ければLR約8候補、保存可能なら最低5個程度の重み。MuonH β=0.95を優先。別環境で再現済みのTrack 3のフル再現は必要時に最大1本。倍率回帰は行わない。

本人の選択はTrack 3系52.87M案、FineWeb、GPT-2 tokenizer、Colab A100優先・L4候補。D1で実数と差の根拠を確認。以下のtoken換算例は系列長 L=1024 の場合。Bは原則系列数、Tは累積学習tokens。固定長・全ラベル有効なら1更新は LB tokens。

- 論文① ICLR2027_CBS_EmergingOptimizers.pdf と同名ZIP（3）。ZIP内の参照は paper_parts/v2/ と experiments/v2/ 以下。本文と付属コードを区別。
- 論文② Naganuma et al. (2026), Adaptive Batch Sizes Using Non-Euclidean Gradient Noise Scales for Stochastic Sign and Spectral Descent。§4、Algorithm 1、pp.6–7、§5.1、Tables 2・5・8、pp.8,19,21。
- [Zhang et al. §3.1 Definition 1、Appendix D](https://arxiv.org/pdf/2410.21676) と [GitHub実験ブランチ](https://github.com/IsseiHasegawa/optim-cbs/tree/feat/exp06-colab-cbs)。既定ブランチmain。参照時の scripts/track3_cmp_h.py のblobは51b6706168277c62e79bd399b713976e8ad4d0a2。今後は最新版との差を報告。

## 1　理論の共通部分

論文① §2.1 Eq.(1)–(2)、Prop.1 Eq.(4)、§2.5、Remark 8。固定点で履歴の期待値を取ってから、共通の決定論的角度ステップを最適化する。

$$
\Delta^*(B)=\sup_{\eta\ge0}\mathbb E[\mathcal L(W)-\mathcal L(W^+)],\quad
B_\tau^{loc}=\inf\{B>0:\Delta^*(B)\ge\tau\Delta^*(\infty)\}.
$$

Exact Local CBS はこの母数。Dの実測Local CBSは有限履歴と有限LR探索による推定。Bound-based CBS は二次部分の飽和率から定義し、GNSを $\mathfrak B$ として $B^{bnd}_\tau=\mathfrak B/(1-\sqrt\tau)^2$。B・Dでは τ=0.9。真の局所CBSとの大小関係は一般に保証されない。AのTraining-level CBSは学習軌跡全体の指標で、論文①の証明範囲外。

### Momentumと行列統計量

Lemma 2(ii) p.4、Lemma 3 Eq.(7)–(8)、Lemma 4 Eq.(9)、Assumption 3、Theorem 2・3。各行列 j で期待勾配 G、系列勾配の偏差 E に対し、

$$
C_r=\mathbb E[EE^\top],\quad C_c=\mathbb E[E^\top E],\quad
\nu_j=\min(\mathrm{tr}\sqrt{C_r},\mathrm{tr}\sqrt{C_c}).
$$

ゼロ初期化、$M_t=\beta M_{t-1}+(1-\beta)\widehat G_t$、$C_t=(1-\beta)\widehat G_t+\beta M_t$。現在から遡る重みは $w_0=1-\beta^2,\ w_k=(1-\beta)\beta^{k+1}$（1≤k<K）。正規化重み $\bar w_k=w_k/(1-\beta^{K+1})$、$\kappa_w=\sum_{k=0}^{K-1}\bar w_k^2$。固定パラメータ・独立履歴・同一Bで分散係数は $\kappa_w/B$。B・CでK=t、DでK=20。実軌跡のドリフト、クリップ、可変Bでは厳密な保証なし。事前指定の可変Bでも係数は $\sum_k\bar w_k^2/B_{t-k}$。Cでは全履歴が共通Bだった場合の制御用近似を維持する。

### NSとHyperball

論文① Eq.(6)のNS5は係数 (3.4445,−4.775,2.0315)。今回の参照は scripts/track3_cmp_h.py 182–218行のBF16 NS12（正規化分母に1e−7）。$f=\varphi^{\circ12},\ \varphi(s)=2s-1.5s^3+0.5s^5$ とし、正規化非ゼロ特異値の下限から区間 $[s_{\min},1]$ 上のfの最小a・最大bを再計算する。各反復で区間端点と区間内の $2/\sqrt5,1$ を評価し像区間を更新。実数演算での導出。BF16・εでは実際の出力でEq.(9)の内積・作用素ノルム等を確認。NS5の表は流用しない。

$R_j=\|W_j\|_F,\ \hat w_j=W_j/R_j,\ u_j=p_{NS}(C_j)$。更新は $W_j-\eta R_j u_j/\|u_j\|_F$ を半径 $R_j$ に戻す。形状倍率は理想的な正規化で消える。$\ell=\|u_j\|_F,\ \rho_j=\ell_{\max,j}/\ell_{\min,j},\ q_j=b_j/a_j$。一般の接線信号は $T_j=\|G_j\|_* -q_j\rho_j|\langle\hat w_j,G_j\rangle|\|\hat w_j\|_*$。星は核ノルム。スケール不変性を仮定して補正を消さない。

### 今回の複数行列への拡張（原論文にこの定理の明記なし）

Theorem 3 Eq.(15)–(17)、Corollary 2、Appendix A.11–14。共通η、固定した正の上下限、全ブロックの結合二次モデル $H\preceq\lambda I,\lambda\ge0$ が前提。AdamW側を固定した部分空間で考える。各ブロックの最適化前の一次項を合計し、交差項を含む曲率を $\lambda\sum_j\|\Delta_j\|_F^2$ で抑える。ブロック間独立性は不要。

$$
S=\sum_j R_j a_j T_j/\ell_{\max,j},\qquad
N=\sqrt{\kappa_w}\sum_j R_j b_j\nu_j/\ell_{\min,j}.
$$

Full Rank版では $r_j=\min(m_j,n_j)$、上下限に $\sqrt{r_j}a_j,\sqrt{r_j}b_j$ を採用し $\rho_j=q_j$。従って

$$
S=\sum_j\frac{R_jT_j}{\sqrt{r_j}q_j},\quad
N=\sqrt{\kappa_w}\sum_j\frac{R_jq_j\nu_j}{\sqrt{r_j}},\quad
\mathfrak B=(N/S)^2\quad(S>0).
$$

負のTも符号付きで合計。$d_j=\langle\hat w_j,G_j\rangle,\ P_jG_j=G_j-d_j\hat w_j$ と置く。

$$
D=\sum_j[\lambda R_j^2+R_j(|d_j|+2\|P_jG_j\|_F)],\quad
C_3=\sum_j(4R_j\|G_j\|_F+7\lambda R_j^2).
$$

$A=S-N/\sqrt B$ に対し期待改善は $0\le\eta\le1/2$ で $\eta A-D\eta^2/2-C_3\eta^3$ 以上。$D>0$ なら $T_j\le\sqrt{r_j}\|P_jG_j\|_F$ より $\eta_q=A_+/D\le1/2$。二次部分の最大値 $A_+^2/(2D)$ の飽和からGNSを得る。実際の保証には $-C_3\eta_q^3$ が残る。単一行列でEq.(17)に帰着する。

S≤0は情報のない下界（∞の規約）。Rank不足・非有限演算・ゼロノイズは別記。FP64 SVDで数値Rankを診断し、対象行列を黙って除外しない。実測の下限と数値Rankは確率1の仮定を証明しない。

## 2　Figure A ｜ Training-level CBS

MuonH β=.95。横軸Batch tokens b、縦軸更新数 U、両対数。b=65,536（基準）、131,072、262,144、524,288。基準Runから目標Validation Lossを一度決め固定。目標自体は未定。Raw Lossが初めて目標を跨ぐ前後で更新番号を線形補間。未到達は外挿しない。Validationは2のべき乗、1000更新ごと、総更新の70〜100%を5%刻みと終端の和集合。

$$
U_{\rm ideal}(b)=U_{\rm ref}b_{\rm ref}/b,\quad
O(b)=bU(b)/(b_{\rm ref}U_{\rm ref})-1.
$$

理想線を破線で表示。O≤.20の最大測定点と隣接境界を併記。Zhang型の固定基準への変更であり最適バッチを保証しない。別の5%閾値、隣接比判定、回帰なし。初倍増で超過なら32,768を診断用に追加（基準維持）、全点許容なら1,048,576を一度追加。非単調なら単一境界を強制しない。基準到達tokensは予算の1/1.2以下が望ましい。未達は打切り、実消費量から超過が確定する時だけ超過とする。

探索Seedで各b約8 LRのうち最速到達を選ぶ。基準と境界前後の重複を除いた条件に共通の独立2 Seedを追加。Seed内の基準に対する超過率を報告し、判定不一致なら不確実と記載。

## 3　Figure B ｜ オンライン推定

Aの基準確認2本を予算末まで実施。横軸t、縦軸 $L\widehat{\mathfrak B}/(1-\sqrt{.9})^2$ tokens、両対数。第1回、100の倍数、最終更新の直前。更新前の重み、今回分込みの実際のNS入力 $C_t$ を使う。勾配・Momentum・乱数・データ位置を変えない。初回κ=1、100回目約.0307なので初期変化を勾配統計だけに帰さない。

B・C共通で等サイズm系列の区間平均 $G_i$ を累積前に取得。$R=B/m\ge2$、$\widehat G=\sum_iG_i/R$。論文② Eq.(21)を転置側にも適用。クリップ前に測る。

$$
\widehat C_r=\frac m{R-1}\sum_i(G_i-\widehat G)(G_i-\widehat G)^\top,\quad
\widehat C_c=\frac m{R-1}\sum_i(G_i-\widehat G)^\top(G_i-\widehat G).
$$

Bessel補正込み。独立系列の仮定を点検。非線形なGNS比の不偏性は保証しない。各時点・行列で最小非ゼロ特異値をFrobenius Normで割り、仮想的なB方向には固定。2 Seedを別線で表示、EMA・平均・帯なし。有限正値数／予定数と失敗理由を示し、欠測を結ばない。Aとの数値一致や収束は主張しない。

## 4　Figure C ｜ Adaptive制御

固定64・128・256系列とAdaptive。論文② §5.1の比較に中間点を追加（Table 8にsignSGDの先例）。探索Seedで各固定条件約8 LR、同じ最終token予算でLossが最低の条件と基本LRを選び、Adaptiveに継承。全条件で最初15% tokensは線形Warmup、以降Cosine。AdaptiveはWarmup中も測定・EMA更新、増量は終了後。Algorithm 1の0始まり k=0,100,… で測定し翌更新に反映。Bの記録番号と区別。

有効測定でのみゼロ初期化した二乗項のEMAを同時更新。共通の初期バイアス補正倍率は比で相殺。

$$
U\leftarrow .9U+.1N^2,\quad V\leftarrow .9V+.1S^2,\qquad
B_{\rm next}=\min\{B_{\max},\max[B,m\lceil U/(.6^2Vm)\rceil]\}.
$$

上限524,288 tokens（L=1024で512系列）、初期値と上限はmの倍数。m固定、R可変。S≤0、Rank不足、数値失敗時は両EMA・B・倍率を維持し理由を記録。初回有効値まで初期B。MuonH・補助AdamWの各基本LRに $\sqrt{B/B_0}$ を掛ける。τ=.9のCBSは直接入力しない。補助群への適用、初期化、上限、丸め、失敗時処理は今回の判断。予算は固定3条件で割り切る値とし最終残余のみ縮小。335,544,320 tokensは例。終端LR処理は詳細設計で明記。

共通予算の2%ごとに閾値を初めて越えるか到達した更新後に評価。初期込み51回。実tokens・更新番号を記録。共通の独立3 Seed、各パネルに4本のRaw Loss対Stepと目標線。各Seedで事前選択した固定Baselineの最低観測Lossを全系列の目標とし、初到達をStepで線形補間。到達tokensも実際の累積量に基づく。最終Loss差（Adaptive−Baseline）と $100(1-U_{\rm adaptive}/U_{\rm base})$ %を報告。全3 Seed到達時のみ削減率中央値。未達を補完せず個別値と達成数を報告。非劣性、速度向上、Statelessに対する優位、任意の固定Bへの優位を主張しない。

Raw統計、分割数、初回κのEMAへの影響、丸め・上限前の候補、適用B、LR、上限到達時点、失敗数を記録。固定Bの理論を用いた制御全体の評価。論文② Theorem A.5はMuonHの収束保証を与えない。

## 5　Figure D ｜ 固定Checkpointでの局所比較

1. Bの確認Seed 1、第100回更新直前（99更新済み）を指定。予備は第5回直前。Rank、数値成立性、正のReference、選択用履歴による測定可能性の基準を事前設定し、独立評価前に1つを固定。一致度で選ばない。
2. 固定Probe 128系列を有限母集団とし、全体でLossと平均勾配、行・列母共分散（分母128）を計算。全βで共有。AdamW側を固定し、MuonHだけ仮更新して全モデルのProbe Lossを評価。毎回同じ重みに戻す。
3. β=0,.5,.8,.9,.95,.99。ゼロからK=20、パラメータ固定で独立な復元抽出を20回行い最後に1回だけ仮更新。Bごとに独立48履歴、β間で同じ履歴を共有。β=0でもHyperballを維持。
4. 個別勾配FP32、統計・SVDはFP64。個別のRankと下限も確認。同じ系列のみを引く確率が正なので全個別勾配のFull Rankは必要条件に過ぎない。各β・行列で共通グリッド1,2,4,…,128の選択用24履歴から最小の正規化特異値を求めqを固定。追加範囲・評価側の違反は件数と割合を記録し再調整・履歴除外なし。Rank不足ならFull Rank式の適用不成立を明示し実測は可能な限り継続。
5. 各βで母平均勾配を20回入力しノイズなしReferenceを構築。LRは10の−6乗〜10の2乗を対数等間隔49点。各B・βのLRはReference最適値の1/3000〜3倍を対数14点。両方で最良点の両隣を含むlog LR上の放物線の頂点が区間内で凹なら追加実測。更新なしη=0も含める。端点最良は記録。Reference改善≤0なら正規化不能。η>0.5はEq.(15)の直接保証外。
6. 前半24履歴の平均改善で共通LRを選ぶ。Bは初期8点、必要時2倍ずつ最大16,384まで、選択側の初回90%到達の次の点も可能なら含める。探索範囲を独立評価前に固定。後半24履歴では選択LRのみ評価し、負の改善も残す。1組当たり最大384回の候補Loss評価。
7. 評価平均をReference改善で割った応答が初めて.9を跨ぐ区間で $\alpha=(.9-R_i)/(R_{i+1}-R_i)$、推定値は $B_i(B_{i+1}/B_i)^\alpha$。平滑化・整数丸め・外挿なし。最小点で既達なら≤1、未達は範囲内未観測。絶対改善量も残す。
8. 横軸β（0を表示可能な軸）。D-1は理論と実測のtokens、D-2は各系列自身のβ=0で割る。倍率回帰なし。評価24履歴を復元抽出し300回、同一Bでβ間の抽出番号を共有しB間は独立。LR・Reference固定、各回で比まで再計算。実測のみ2.5・97.5百分位。打切り標本を捨てず識別不能な端を明示。分母が非正・打切りなら比の点表示なし。基準1は恒等で誤差棒なし。区間はLR選択、モデル、母集団の不確実性を含まない。

Dで検証するのは固定点での補正込みのβ依存性。定常状態や学習全体への一般化はしない。Dのqは複数履歴の極値であり、B・Cの単一時点のqとは異なる。Dの一致はオンライン推定精度の証明にならない。

## 6　横断レビューを反映した運用条件

- 同じSeedでは初期値と系列の順序を揃える。Train・Validation・Probeは文書単位で分離。バッチ境界でShard末尾を捨てず、実際に予測対象となったtokensを数える。系列間の独立性は近似。
- 全蓄積分の損失を有効予測tokensで平均し、クリップと全Optimizer更新の前に勾配の尺度を統一する。特に可変Bで過去のMomentumと現在勾配の単位を揃える。
- A・Cは初期値、データ順、B、LRとそのスケジュール、予算、精度等が一致する場合のみRunを共有。評価時点の和集合を記録し、解析には各図で指定した時点のみ使う。探索と確認は分離。Aの最速到達LRとCの最終Loss最小LRを混同しない。
- DはBの指定時点の重みを元の精度で保存。履歴生成では抽出重複を重みとして扱い、分割Forwardでも全ProbeのLossをFP64集計。βごとの学習Runは不要。

### 出典と実装差

- リポジトリの scripts/track3_cmp_h.py 58–71行はShard切替、175行と447–453行は損失の和と蓄積、345–351行は補助AdamWの対象を照合する箇所。295行の12層・幅768・語彙50,304は参照モデル。小規模モデルの構成はD1で再計算する。
- ZIPの paper_parts/v2/muon.tex 15–32、36–57、81–92行、paper_parts/v2/muonh.tex 65–90行、paper_parts/v2/appendix_proofs.tex 62–85行を理論の参照とする。
- ZIPの experiments/v2/exp_checkpoint_probe.py 96–120、191–205、243–264、287–321、425–454行ではκと動径項を使うが、行列間は単純和で、上記のq・ρ補正を含まず、下限を1e−30に切り上げる。Referenceは直接polar(G)を使う。今回の補正付き導出・Referenceの定義は第1・5節に従う。
- 同ファイル483–510行の全履歴でのLR探索にはゼロ候補がなく、513–536行のBootstrapは有限値のみを残しβ間で対応を取らない。今回は選択・評価分離と打切りを含む対応付き評価を採用する。
- experiments/v2/results/probe_main.json 9–35行のfull設定は15履歴。スクリプト362行の既定値と区別する。experiments/v2/results/probe_main_summary.md 26–28行のMLP、β=.95、MuonHの121.2と52,105という隔たりは、両指標の数値的一致を前提にしない理由の一例。GPTの予測値には使わない。

## 7　計算予算と実装前の確認事項

約8 LRの場合、Aは32＋4〜6本、Cは24＋12本。BはAの確認Runを利用しDは保存点から測定する想定。合計72〜74本、探索24本を共有できれば48〜50本。追加探索・基準専用Run等は別。後者でメンターの15〜30分／本を仮定すると12〜25 GPU時間。実測前の概算で追加計測やDの費用は含まない。

52.87Mを仮定するとFP32重み5個／本で48〜50本分は約47〜49 GiB。保存時点は20%刻みを候補とし、D指定点と再開用の最新正常状態（Optimizer・乱数・データ位置を含む）は別途確保。Dの個別勾配FP32キャッシュ約6.75 GiB、逐次評価約24.6〜45.7億Forward tokensは暫定見積もり。D1の実パラメータ数と探索点数で再計算する。

短時間Pilotでは学習tokens/s、Validation込み時間、推定・保存の追加時間とピークメモリを測る。直接計算と履歴再構成をC行列、NS出力、仮更新後の重み、Lossまで照合。計測の有無で学習が変わらないこと、Rank・有限性・初回EMA失敗時の処理を確認する。実測前にColabでの実行可能性を断定しない。

**未確定事項**　D1 モデル構成、D2 データと系列化、D3 Optimizerと数値精度、D4 LRと共有条件、D5 予算とGPU、D6 推定量の数値判定、D7 保存、D8 Pilot。ここでのD1〜D8は詳細設計の議題であり、Figure Dのパネル番号とは区別する。
