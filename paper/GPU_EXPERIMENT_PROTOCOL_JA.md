# SOAP / KL-SOAP の batch 応答を実訓練へ接続するための GPU 実験指示書

作成日：2026-09-15。状態：**未実行の研究計画**。この文書の設定例、実行数、予算配分は取得済み結果ではない。GPU の機種・台数・利用条件は未確定であり、本書の作成によって GPU ジョブを投入したわけではない。

対応する論文設計は [MANUSCRIPT_DESIGN_JA.md](MANUSCRIPT_DESIGN_JA.md)。現在の Mac 実験は固定重み・固定基底または指定した状態に対する局所的な機構確認である。以下の実験の目的は、それを実際の learned basis と訓練軌道で検証することにある。本文には、完了して監査された結果だけを移す。

## 1. 何を明らかにする実験か

中心仮説は、「SOAP / KL-SOAP では、batch を変えると勾配の雑音だけでなく、基底と moment の joint state も変わり、それが大きな batch の利得を変える」である。この仮説を三つに分解する。

| 仮説 | 必要な観測 | 反証・主張を狭める条件 |
|---|---|---|
| H1：m と v の共分散を含む説明は、分母を平均値に固定する説明より局所曲線をよく予測する | 共通 checkpoint・固定基底で、joint history と独立 history を比較。未使用 batch の進歩量を予測 | 共分散を変えても予測方向へ動かない、または単純な update variance で同程度に説明できる |
| H2：学習される基底が、固定基底の説明では残る SOAP / KL-SOAP の batch 差を作る | 同じ重み・同じ履歴で basis を固定／再推定し、曲線の差と変化方向を測る | basis 介入の差が数値精度・slot の並べ替え・momentum の差で説明される、または効果が再現しない |
| H3：その局所差は、実訓練の batch 効率の変化を部分的に予測する | 予測を固定した後の短い訓練分岐と、共通品質への steps / tokens / GPU 時間 | 局所量は動くが実 loss や steps-to-target は動かない。局所量を training CBS と同一視しない |

Hyperball は H1–H3 の全 optimizer sweep をさらに倍増させる主軸ではない。「更新長だけの揺らぎを除く場合」と「更新長が有益な方向情報を含む場合」の対比較として、事前に選ぶ少数条件で調べる。Overtraining は仮説を変調する条件であり、独立した scaling law の論文にはしない。

SOAP の原論文は既に common loss への steps を用いて CBS を比較している。したがって「SOAP でも CBS を測った」は新規性と数えない。[SOAP 原論文 §6.3](https://arxiv.org/html/2409.11321v2#S6.SS3)

## 2. 最初に固定する測定対象

### 2.1 局所的な進歩量

固定した重みを w、population gradient を g、採用した曲率を H、実際に適用される更新方向を u_B とする。H が正定値、必要な期待値が有限である場合に限り、局所二次モデルの量

\[
D(B)=\frac{[g^\top E u_B]_+^2}{2E[u_B^\top H u_B]}
\]

を使う。これは、更新標本を見る前に選ぶ**共通の一つの学習率**について期待進歩を最大化した量である。履歴ごと・標本ごとに最良 LR を選び、それを平均する量ではない。複数 parameter group の既定 LR 比は実際の u_B に含め、group ごとに別々に最適化した値を足さない。

実モデルでは真の Hessian が不定になり得る。その場合、正定値の定理を適用したことにしない。実 loss の有限変位を主測定とし、Gauss–Newton 等の正半定値近似を使う場合は `curvature_kind` を別名で記録する。HVP による近似と実 loss 測定の一致する LR 範囲も確認する。

正の極限 D∞ が確認できた条件だけで R(B)=D(B)/D∞ を使う。有限の大 batch を参照にする場合は `finite_reference` と記録し、残留雑音を評価する。全勾配を平均値に置換した状態の D0 は、一般には D∞ と等しくない。

local B90 は R(B) が .9 を初めて超える batch とする。有限 grid では「最初の格子 crossing とその bracket」を報告し、補間値を厳密な整数 CBS と呼ばない。非単調、全域で .9 を超える、全域で下回る、参照が不安定な条件を、それぞれ別の outcome として残す。

### 2.2 Training CBS

同じ validation-loss target ℓ* へ到達する optimizer step 数 S(B) を測る。曲線が支持するときだけ

\[
S(B)=S_\infty(1+B_{\mathrm{crit}}/B)
\]

を fit する。これは推定モデルであり、全 optimizer に必ず成立する法則ではない。局所 B90 と Bcrit が同じ定数になるとは仮定しない。B が sequence 数なら Bcrit も sequence 数であり、固定系列長 L のときだけ tokens へ換算できる。[McCandlish et al.](https://arxiv.org/abs/1812.06162)、[Shallue et al.](https://jmlr.org/papers/v20/18-789.html)

各 run では少なくとも S(B)、消費 tokens、占有 GPU 時間、wall-clock、最終 validation loss を併記する。小さい相対 CBS が優れた optimizer を意味するとは限らず、絶対進歩が小さいため早く飽和する可能性もある。この fit では B S(B)=S∞(B+Bcrit) なので、token 数の最小点を knee の定義に使わない。

## 3. 実装に着手する前の確認票

GPU を確保する前に、以下を担当者が埋める。空欄のまま長時間ジョブを始めない。

- GPU 機種、VRAM、台数、台数を変えられるか、ジョブ時間制限、課金または計算資源の計数方法。
- training repository の実在する entry point、commit、Python / PyTorch / CUDA / 通信ライブラリ、利用可能 storage と dataset の持ち込み条件。
- optimizer の upstream commit とライセンス。SOAP / KL-SOAP の CPU 検証用 cache は存在するが、GPU training へそのまま移植済みではない。
- モデル設定、実測 parameter 数、語彙数、tokenizer revision、系列長、attention の document-boundary 規則。
- 1500 GPUh のうち、この計画以外に既に消費・予約されている時間。以下の台帳では二重計上しない。

現在の checkout にはこの計画専用の GPU training CLI はない。本書中の設定は実装すべき仕様であり、存在しない `train.py --...` を実行する指示ではない。既存 training loop を採用する場合は、entry point と受理する設定を確認したうえで、実在する実行コマンドを別の実行記録に記す。

## 4. 推奨する最小 workload

### 4.1 モデル

第一候補は単一の小型 decoder-only Transformer。開始案は 8 blocks、hidden width 384、6 attention heads、SwiGLU hidden width 1024、RMSNorm、RoPE、bias なし、input/output embedding を共有する構成とする。これは特定の公開モデルの再現という主張ではなく、本研究用の候補設定である。tokenizer の語彙により総 parameter 数は変わるため、「30M」等の丸めた名称で horizon を決めず、実際の P を数える。width または block 数を変更する場合、pilot からやり直す。

系列長の開始案は 1024。系列長 2048 を使う場合も、一つの主 sweep 内では固定する。dropout は 0 とし、まず minibatch 以外の乱数源を減らす。precision は BF16 forward/backward を候補とするが、moment・Gram factor・QR/eigendecomposition の dtype は別に指定し、重要な局所 slice は FP32 と照合する。BF16 で実装が安定するという前提で計画を通さない。

実測費用に収まらなければ、まずモデルを縮小する。単に CBS が見えないからモデルを拡大するのではなく、target、batch 範囲、schedule、学習不足を先に点検する。

### 4.2 データと分割

開始候補は [FineWeb-Edu の公式 `sample-10BT`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)。公式 card は `sample-10BT`、`sample-100BT`、`sample-350BT` を公開しており、名称の token 数は GPT-2 tokenizer に基づく概数である。本実験の tokenizer で再計数する。dataset revision と利用条件を固定し、ODC-By 表示、出典、必要な attribution を記録する。

文書単位の固定 hash で training / development / test に分ける。開始案は development と test を各 10M loss-bearing tokens 以上とし、同一文書が異なる split へ入らないようにする。近重複があるため文書 hash 分離だけで完全な非重複を保証したとは書かず、可能な範囲で URL / 正規化 text hash / 近重複を監査する。短い throughput pilot の validation subset は development 内の固定 subset とする。

長い run に足りる固有 training tokens を、先に数える。20P と 160P が二つの nominal horizon なので、例えば P=40M なら .8B と 6.4B tokens。sample の再tokenize後サイズや除外率で不足したら、事前に固定した `sample-100BT` の subset へ切り替えるかモデルを縮める。知らないうちにデータを周回し、unique-data overtraining と repeated-data training を混ぜない。

seed は初期重みと training 文書順の両方を決める。比較する optimizer / batch 間では、同じ seed に対応する token stream を共有する。batch の違いで token grouping は変わるが、同じ消費 token 数の prefix はそろえる。packing、EOS、loss mask、末尾の端数処理を固定し、実際の loss-bearing tokens 数をログへ残す。

### 4.3 Horizon の意味

`OT=T/(20P)` を記述上の convention として使い、OT=1 と 8 を比較する。20 tokens/parameter はこの workload の compute optimum を推定した結果ではない。[Chinchilla の原研究](https://arxiv.org/abs/2203.15556) を参照しつつ、「Chinchilla 型の基準で定義した長い horizon」と限定する。

1× と 8× ではそれぞれ独立に LR schedule を定義する。1× で decay 済みの checkpoint を8× runの自然な prefix と呼ばない。prefix を共有できるのは、その時点までデータ、LR、memory、refresh、その他設定がすべて同じ場合だけで、台帳も一度だけ計上する。

最近の overtraining 研究は optimizer memory と horizon を既に比較し、付録にも batch 実験がある。本計画ではその再発見を新規性にせず、basis と denominator の記憶時間が局所予測を変えるかを調べる。[Everett–Qiu](https://arxiv.org/abs/2609.04577)

## 5. Optimizer と公平な比較単位

主訓練候補は AdamW、Muon、SOAP、KL-SOAP の4つ。Signum、stateless sign、exact spectral、Hyperball は原因切分けの slice に置く。すべてを全 batch・全 horizon で走らせることを初期の必須条件にしない。

全手法で次を表にしてから実行する。

| 項目 | 必須記録 |
|---|---|
| Parameter routing | 全 parameter の name、shape、group、適用 optimizer、共有重みの重複有無 |
| 補助更新 | embedding、head、norm、bias を何で更新するか。補助 AdamW の LR / betas も含む |
| Moment | β1、β2、Nesterov の式、bias correction、state dtype、初期化で step を飛ばすか |
| Basis | Gram/KL factor の更新式と decay、refresh frequency、max dimension、blocking、factor dtype、transport |
| 数値安定性 | epsilon の位置、damping、clamping、gradient scaling、QR/SVD/NS 近似、非有限値への対応 |
| 正則化 | weight decay の対象・順序、clip の位置・閾値・実際の発火率 |
| 適用更新 | LR を含む実 parameter displacement、group LR 比、正規化・retraction の順序 |

weight decay と clipping を含む実訓練比較を主結果として残す。一方、局所 loss 理論と照合する control では、decoupled decay の変位を別に保存し、必要なら decay off の介入を明記する。異なる optimizer だけ clipping が頻発すれば、その影響を別の slice で調べる。

Muon の momentum が Nesterov、SOAP が EMA である比較を「幾何だけの差」と解釈しない。native 実装・妥当に調整した比較と、同じ EMA/filter を与える mechanism control は別系列にする。stateless sign / spectral と Signum / momentum-polar の名称を混ぜない。

## 6. Pilot：60 GPUh を上限に実行可能性を決める

1. **正しさの短い確認。** 各 optimizer で同じ小 batch を使い、保存・再開前後の更新と loss が許容誤差内で一致することを確認する。gradient accumulation を1回の大 batch と照合する。optimizer step と memory/basis 更新は accumulation ごとでなく、平均 gradient が完成した後に1回だけ行う。
2. **時間とメモリ。** 各 optimizer × 候補 batch について、warmup後の200 step以上を測る。refresh を含む複数周期を含める。tokens/s、step時間の中央値と上位分位、refresh時間、peak VRAM、checkpoint/evaluation時間を保存する。
3. **Batch の開始範囲。** L=1024 の場合、global sequences/update は `16, 64, 256, 1024, 4096` を探索用候補とする。これは本番 grid の確定ではない。大 batch で総 update 数が少なすぎる場合は上端を下げる。実装上の microbatch はメモリに合わせて変え、effective global batch を記録する。
4. **Target と knee。** development seed の学習曲線から、warmupと初期急減の後に全主要方法で評価可能な target を一つ選び、その上下二つを感度用に置く。小・中・大 batch で曲線が単なる全域 linear-scaling または全域 saturation になっていないか点検する。
5. **長 horizon の確認。** 8× run の後半に必要な update 数、validation 変化、numerical stability を代表条件で確認する。短い run の LR 順位が8×でも保たれるかを確認しないまま、短い screen の勝者だけで本番を埋めない。
6. **実行判定。** 本番・調整・probe・再試行の費用をすべて台帳へ展開する。第13節の予算と、target/range の可観測性の両方を満たしたときだけ次へ進む。

本番 grid は原則5点で、共通の範囲が各 method の knee を挟むように選ぶ。5点で複数桁離れた knee を同時に挟めない場合、共通中心gridと事前登録した補助端点を使い、全点・費用を残す。「希望する順位が出た範囲」だけを残さない。

## 7. LR・memory の調整

### 7.1 調整用と評価用を分ける

development seed を1つ、確認用 training seed を少なくとも3つ、別々に予約する。値の例は dev=101、confirm=211/307/419。これは検定の標本数を保証する選び方ではなく、run の独立性と再現性を明確にする規約である。

LR は method × batch × horizon ごとに選ぶ。開始案は pilot で安定した中心 LR の `{1/4, 1/2, 1, 2}` 倍。端点が最良なら、確認用 seed を見る前に一度だけ外側へ拡張する。発散した候補も試行として記録する。

候補 memory は、各方法で意味が一致するパラメータを先に対応づける。例えば β2 と basis-factor decay が独立に指定できる実装では、同じ数値だから同じ memory と解釈しない。最初は upstream設定と、pilot で定義した一つの長memory候補を比較し、その結果に応じた範囲の変更を記録する。全βを巨大gridに広げない。

### 7.2 短い screening の使い方

短い screen は明らかな不安定候補を落とすために使い、必ず各 cell の有力な少なくとも2候補を full horizon で確認する。screen用に圧縮した LR schedule と full-horizon schedule は異なる実験である。screen順位が full horizon で逆転した場合は、調整が終了したとみなさず残予算内で再設計する。

選択基準は事前に一つ固定する。主 target への時間を目的にするなら steps-to-target を、固定token比較なら最終development lossを使う。full-horizon評価で目標に未到達の候補は未到達として扱う。最終 loss、target 到達、wall-clock のうち都合のよいものへ事後に切り替えない。

確認用3 seedsでは、決めた LR / memory / schedule を固定する。test split は探索・target選択に用いず、最終的な品質と一般化の確認用に保つ。

## 8. Native memory と controlled memory

三つを別の treatment とする。

1. **Native/tuned：** step 単位の係数と refresh を使い、方法ごとに妥当に調整する。実務上どの方法が有効かを測る比較。
2. **Matched filter：** 同じ EMA の式、係数、Nesterov有無をそろえる。前処理または正規化の効果を切り分ける比較。
3. **Token-fixed：** tokens/update を b とし、`β(b)=exp(-b/τ)` または `β_ref^(b/b_ref)` で token time scale τ をそろえる。β1、β2、basis-factor decay ごとにτを指定する。basis refresh も累積 tokens に基づく trigger とし、丸め誤差・実際のrefresh時点を保存する。

Token-fixed memory は同じ update variance を保証しない。step数の減少、EMA の離散化、曲率・軌道の変化は残る。すべての係数を一緒に変えた結果を「β2だけの因果効果」と呼ばない。個別介入は、主結果に必要なβ2またはbasis memoryの1–2 slicesに限定する。

Horizon差は、同じ consumed tokens の checkpoint と、同じ optimizer update 数の checkpoint の両方で比較する。後者は追加の独立な training run を無条件に要求するものではなく、存在する軌道上の checkpoint を使い、異なる消費 tokensを明示する。1×と8×でscheduleが異なるなら、同じtokensでも同じ軌道ではない。

## 9. Checkpoint 実験：同じ重みで三種類を区別する

各 horizon の25%、50%、90% tokensを開始案として checkpoint を保存する。すべての層・全条件を計測する前に、事前指定した attention と MLP の各1–2行列、および全モデルの actual-loss probe で費用を見積もる。層を「効いたもの」だけ事後選択しない。

### A. Incoming state を固定する

checkpoint の重み、optimizer state、RNG state を複製する。current gradient の B だけを変え、毎回元の state から1 stepを作る。current gradient による m/v 更新は native step に含める。「state をcloneした」ことを「current denominator を凍結した」ことと同一視しない。

期待値の独立単位は current probe。開始案は batchあたり64独立probeとし、paired差が粗い場合は128へ増やす。これは training seed数を増やしたことにはならない。更新後に basis refresh を行う実装では、今stepの方向は refresh前basisで決まる点を保持する。

### B. 固定重みで state を再構築する

重みを固定したまま、独立な履歴勾配で state を構築する。開始案は16独立履歴、各履歴4 current probes。十分長いhistoryのコストを先に測り、有限historyの実際の重みを用いて理論と比較する。最長memoryの時定数を満たさない履歴を「定常」と呼ばない。

history batchとcurrent batchを交差させる。第一段階は small/middle/large の3点ずつの3×3とし、全25cellへ自動的に拡張しない。この実験は実際に動く重みの訓練履歴を再現しておらず、stateの機構確認である。

### C. 実際の訓練を分岐する

共通checkpointから小・大batchへ分岐し、その後は重みとstateを通常どおり更新する。開始案は追加tokensを1×horizonの5%とし、同じtoken予算で比較する。対応するsame-update-count sliceも保存する。分岐に用いた親checkpointを共有するため、分岐間を独立trainingseedとして数えない。

まず局所predictorと効果の符号を固定し、その後に分岐lossを測る。予測に使ったprobeと評価用probeを分ける。短い分岐で支持された効果だけを full training CBS の解釈へ進めるが、失敗した分岐も全数報告する。

## 10. Basis / denominator / covariance の介入

次の介入は「新しいoptimizer」の提案ではなく、説明を検証する道具である。

| 介入 | 実際に固定・変更するもの | 解釈上の注意 |
|---|---|---|
| Basis refresh停止 | incoming Qを固定し、m/v更新は続行。Gram factor更新を続けるかも記録 | native optimizer全体の凍結ではない |
| Current-v停止 | current stepのv更新だけ止め、incoming vで割る | current-v理論と比較するcounterfactual。native結果とは別名 |
| Denominator固定 | 共通basisにおける参照vを全Bで使用、mはnative規則で更新 | history batchやεを同時に変えない |
| Joint / independent history | 固定basisで、mとvを同一履歴から作る／独立だが同分布・同長の履歴から作る | marginal分布を保ち共分散を変える機構確認。実訓練の通常stateではない |
| Basis再推定 | 同じ過去gradient列でSOAP/KLのbasisを構築し、そのbasisで同じgradient履歴を再生してm/vを構築 | basisと、それに整合したmomentへの効果。生のv slot交換をbasis-only効果と呼ばない |
| 同一state null | Q,m,vとscalar規約を一致させたSOAP/KL更新 | 現在更新の一致を確認。trajectoryが同じという主張ではない |

一般の回転Qに対して、対角vを単なるvectorとみなして回転してはいけない。full second-moment matrixを持たない場合、厳密な座標変換に必要な情報は失われている。基底比較では、同じ過去gradientを新basisへ射影してmomentを再構築する方法を優先する。既存slotの近似transportを調べる場合は別の近似介入として明示する。

列順・符号だけが異なるbasisについては、m/v slotを正しくそろえれば差が消えるnullを置く。非可換回転・非分離second moment・finite estimation・state lagのいずれが差を作るかを特定する。縮退した固有値の任意basis変更や、FP32 QR誤差を理論上のbasis効果に数えない。

## 11. Hyperball の paired slice

対象はSOAPかKL-SOAPの一方を起点とし、主probeで更新長の分散と方向alignmentの関係が異なる二条件を、development条件だけで選ぶ。比較は base、normalize-only、著者仕様に整合したfull Hyperballの3系列。LRは各系列で調整し、同じgradient標本と初期状態を共有する。

記録する量は update norm T、正規化方向V、alignment gᵀV、Tとalignmentの共分散、実loss変化、parameter norm、radius、retractionの損失への効果である。単一blockのsignまたはfixed-rank polarが定ノルムとなるnullも実施する。複数blockのnorm、group LR、適用対象は明記する。

普通のTransformerのlossを厳密にscale-invariantと仮定しない。使用するHyperball parameterizationでどの変換が関数を保つかを確認し、そうでなければlocal toyのloss-neutral retraction定理を適用しない。normalize-onlyの効果と、parameterization / retraction / regularizationの効果を分ける。予算内でこの区別ができなければ、Hyperballについては現行の局所結果に主張を限定する。

## 12. 推定・不確実性・報告

### 12.1 局所predictor

比較対象は raw gradient noise、更新後のnoise、曲率を重み付けした量、joint-state理論、一定比を出すsimple baseline。すべて同じ評価cellで比較する。難しいcellを除く場合、除外理由とcoverageを全対象上で示す。

gradient平均の二乗normは有限標本で上方biasを持つ。split-sample inner product等でbiasを点検する。負の補正値や小さいsignalを小さな正数へ黙って置換しない。曲率、g、stateの推定に使ったデータとactual-progress評価データを分け、LRの選択にも評価用標本を使わない。

符号一致、log-scale予測誤差、全curve、absolute D、予測不能率を報告する。local B90だけを目的変数にして、非単調・zero-signal・不安定referenceを消さない。N個のprobeをN個のtraining実験として扱わない。

### 12.2 Steps-to-target と knee

validationはtokens間隔を一定にして測り、step数も同時記録する。主runの開始案はhorizonを200分割した間隔。pilotで到達点のbracketが粗すぎる場合は間隔を縮める。その費用も台帳に入れる。

targetの前後の評価点が作る到達step区間を保存する。曲線が単調である範囲の補間は点推定として併記できるが、観測した正確な到達stepと呼ばない。run終了まで未到達ならright-censored、発散ならdivergedであり、最終stepを到達値として代入しない。

fitはoptimizer × horizonごとに行い、seed-levelのcurveを保つ。profile intervalまたはseed-level bootstrapによる95%区間、残差、範囲外kneeを報告する。3seedsのbootstrapは精密な分布推定ではないので、各seedのfitと全curveも載せる。unbounded intervalは「未同定」、不適合は「このモデルではCBSを要約できない」とする。未到達runが多く識別できない場合、成功runだけのfitを主結果にしない。

確認用seedでtargetを変更しない。必要な変更は新しいprotocol revisionとしてdevelopmentへ戻し、それまでの確認結果を探索扱いで保存する。targetを上下に動かした感度結果と、本来の主targetを区別する。

## 13. 1500 GPUh の台帳と停止基準

GPUhはGPU台数×占有時間。8 GPUを10時間なら80 GPUh。CPU準備時間やMac検証は別欄に残す。GPUが待機したdataset読み込み、evaluation、checkpoint保存、失敗runも占有時間に含め、純粋なtraining時間だけで予算を計算しない。

### 13.1 初期割当上限

| 用途 | GPUh上限 | 位置づけ |
|---|---:|---|
| 正しさ・throughput・knee pilot | 60 | 後続の可否を決める |
| LR / memory調整 | 210 | short screenとfull-horizon候補確認を両方含む |
| 主比較の確認用training | 630 | 4 methods × 原則5 batches × 3 seeds × 2 horizonsの希望構成 |
| Checkpointとstate介入 | 180 | HVP / loss probe / rebuilding / branch費用を含む |
| Hyperballとmatched Signum対照 | 120 | 全sweepでなくpaired slices |
| 第二規模または独立条件 | 120 | 一つの主現象の再現だけ |
| 失敗・再試行・追加seedの予備 | 180 | 新しいoptimizer追加枠にしない |
| **合計** | **1500** | 保証された所要時間ではなく使用上限 |

### 13.2 調整費用も含めて成立を確認する

1×runの費用を全method/batchで仮にc GPUh、8×を8cと近似すると、主比較は `4×5×3×(1+8)c=540c`。630h枠だけなら `c≤1.167h` だが、それで全計画が成立するわけではない。

各method×batch×horizonで**2候補だけ**full-horizon調整しても `4×5×2×(1+8)c=360c`、210hには `c≤.583h` が必要で、short screen費用はさらに必要になる。4LR×2memoryを全cellでfull実行すると `1440c`、210hには `c≤.146h`。したがって4LR×2memoryの全面sweepを、210hでできると仮定してはならない。

本番の判定には、この一様cの近似でなく、各runの実測費用を使う。

\[
\widehat C_r=\frac{n_{\mathrm{GPU},r}}{3600}\left(\frac{T_r}{q_r}+t_{\mathrm{eval},r}+t_{\mathrm{checkpoint},r}+t_{\mathrm{startup},r}\right).
\]

q_rは当該method/batch/precisionの**ジョブ全体**のtokens/s。q_rが既にevaluation等を含むend-to-end値なら、括弧内にその時間を再加算しない。refresh周期、gradient accumulation、OOM回避設定が変われば再測定する。AdamWの速度をSOAPへ流用しない。

各runについて、次の台帳recordを実装する。ファイル形式はJSONL等でよく、以下はschema例である。

```yaml
run_id: unique_immutable_identifier
protocol_revision: version_and_commit
role: pilot_or_tune_or_confirm_or_probe_or_intervention
status: planned_or_running_or_complete_or_censored_or_diverged_or_failed
method: soap
horizon_ot: 1
global_sequences: null  # pilot後に確定
tokens_per_update: null
seed_role: development_or_confirmation
seed: null
model_parameters: null  # 実測値
planned_tokens: null
gpu_model: null
gpu_count: null
estimated_gpu_hours: null
hard_gpu_hour_cap: null
actual_gpu_hours: null
parent_checkpoint: null
data_manifest_hash: null
optimizer_config_hash: null
lr_schedule_hash: null
failure_reason: null
artifact_paths: []
```

nullが必要項目に残るrecordは投入しない。再試行は新しいrun_idを与えて失敗runと紐付ける。実行開始前に `消費済み＋実行中の上限＋全採択予定runの上限＋確保する予備≤1500` を確認する。見積もりを越えたrunはcheckpointを保存して停止し、承認した台帳改訂なしに自動延長しない。

### 13.3 費用または識別性が足りないとき

縮約順は次とする。

1. 第二規模・第二workloadを延期し、Hyperballを一つのbaseのpaired sliceへ絞る。
2. 主モデルを小さくし、throughputとkneeのpilotをやり直す。
3. optimizer数を明示的に絞る。SOAP/KLを中心に残し、MuonまたはAdamWを対照sliceに移す場合、full-training比較の主張も対応して縮める。
4. それでも成立しない場合、OT8×を少数の事前指定条件へ限定し、overtraining一般の結論を撤回する。
5. training kneeを識別できなければ、局所stateful batch responseの論文として境界を保つ。

seed・公平なLR調整を片側だけ削る、未到達を到達扱いする、都合のよいtargetへ変更することで帳尻を合わせない。60h pilot終了時点で上記の選択を記録し、同じ問題に対し無制限にpilotを続けない。

数値的NaN/Inf、参照の不正、state復元の不一致、データ重複、実装不整合は、そのcellの即時停止条件。主仮説と逆の結果は停止理由ではない。予測と逆でも、実装が正しく残予算内なら事前登録した確認を完了する。

## 14. 保存物と実行順の仕様

run manifestには第13節に加え、全optimizer設定、upstream commit/hash、code diff、環境、データsplit、tokenizer、packing、seed、parameter routing、scheduleを保存する。checkpointは重みだけでなく、m/v、Gram/KL factors、basis、step counters、LR scheduler、RNG、data cursorを含む。

最小ログは step / cumulative tokens / epoch相当のunique-data消費 / train loss / validation loss / LR / gradient norm / clipping rate / applied-update norm / moment norm / basis refresh時刻 / step時間 / GPU使用時間。probeではsample ID、history ID、reference種別、curve、absolute進歩、推定誤差、予測不能理由も残す。生テキストやアクセスcredentialをログへ混ぜない。

実装者が満たすべき実行順は以下。これは擬似手順であり、現時点で実行できるCLIではない。

```text
環境・dataset・optimizer実装を固定し、unit/smoke testを完了する
pilot runを実測し、全runの費用台帳を作る
developmentだけでbatch grid・target・screen規則を固定する
各cellで候補をscreenし、有力候補をfull horizonで確認する
LR/memory/scheduleを固定し、確認用3 seedsを実行する
checkpoint probeの予測を保存してからheld-out probeと分岐を評価する
state介入とnumerical/null controlsを完了する
失敗・未到達を含む全run manifestからcurveと不確実性を再集計する
別の担当者がログ→図→表→本文の数値を照合する
成立した範囲だけ英語稿と日本語解説へ反映する
```

## 15. どこまで完了すれば原稿に何を書けるか

| 完了した証拠 | 書けること | まだ書けないこと |
|---|---|---|
| 固定basisでjoint-history予測と介入が再現 | 明記したcheckpoint/状態で、分母固定近似の不足を確認 | learned basisが原因、full trainingで優位 |
| SOAP/KLのbasis介入が再現しnull・精度・memory対照を通る | 当該条件で学習basisが局所batch曲線を変える | すべてのモデルでKLがSOAPより良い |
| 予測後の短い訓練分岐で効果が再現 | 局所機構がその分岐のloss変化と整合 | 全training CBSを説明した |
| 共通targetの主training curveと不確実性が取得 | 当該workload/horizonでのtraining kneeと効率差 | 局所B90とtraining kneeの普遍的同一性 |
| OT1×/8×でstate介入と実効率が再現 | 二つのhorizonにおける差と説明 | overtraining scaling exponentや全horizonの順位 |

必要な効果が出なかったとき、説明変数を後付けで増やして元の仮説を救済しない。固定basisの説明で十分だった、局所量がtrainingへ移らなかった、Hyperballの差がmomentumで説明された、といった結論も記録する。

## 16. 投稿前の人間による確認と AI 利用開示

ICLR 2027 の公式規定は、AI利用を本文の専用節と投稿フォームで開示し、内容の責任を人間著者が負うとしている。理論・仮説・実験設計・方法実装・翻訳・結果解釈など、この研究で実際に行った利用を具体的に記載する。文章を専門的に整えることは、AI利用を隠すことを意味しない。[公式 AI Policy for Authors](https://iclr.cc/Conferences/2027/AIPolicyForAuthors)、[Author Guidelines](https://iclr.cc/Conferences/2027/AuthorGuidelines)

提出前に人間著者が、(i)定理の仮定と証明、(ii)先行研究との重複と引用、(iii)主要コード・独立再計算、(iv)全失敗を含むログからの数値、(v)データとコードの利用条件、(vi)本文と補足の整合、を確認する。担当者名と確認日を別のレビュー記録へ残す。複数AI担当の合意は、この人間レビューの代替ではない。未実施のレビューを「著者全員で検証済み」と記載しない。

公式規定・テンプレートは投稿直前にも再確認する。本書は2026-09-15時点の設計であり、GPU実験の成功や会議採択を保証するものではない。
