# SOAP / KL-SOAP の実装実験と監査

2026-09-15。実験担当による実行記録。目的は SOAP 系の状態と現在の二次 moment 更新を含めて CBS 理論の実験可能性を調べること。これは固定重みでの合成勾配による局所実験であり、ニューラルネットワークの training CBS の実証でも、投稿可能な完成結果でもない。

## 1. どの実装を実行したか

実験コードは `experiments/soap_state_probe.py`。作者のソース本文は `experiments/results/soap_sources.json` に保存し、読み込み時に SHA-256 を検証する。

| 実装 | 固定した commit | ソース SHA-256 |
|---|---|---|
| [Nikhil Vyas SOAP](https://github.com/nikhilvyas/SOAP/blob/a1e553530fde97d0e6b307d7c82ac6d38b072340/soap.py) | `a1e553530fde97d0e6b307d7c82ac6d38b072340` | `9e9021335ad02371584622fa256e73fe75f3eb74446a8d8a216e956534148f6b` |
| [KL-Methods KLOpt](https://github.com/yorkerlin/KL-Methods/blob/a02e6221556301cf84f9607c73f327910afb2b95/optim/kl_opt.py) | `a02e6221556301cf84f9607c73f327910afb2b95` | `442d743e516f7ed453e60d0502460ffdc744b8e1708dbdac56d4aef0929a9c1a` |

変更したソースは KL の `@torch.compile` decorator を外した点だけで、演算は eager で実行した。実験上の設定は双方とも FP32、momentum `(0.9, 0.98)`、weight decay 0、basis refresh 10、epsilon `1e-8`。SOAP 作者の標準 beta `(0.95,0.95)`、KL 作者の標準 BF16 をそのまま使った比較ではない。ファイル名の `main_default` は epsilon と basis refresh の基準条件を指し、全ハイパーパラメータが作者の初期値という意味ではない。

学習率 1 で実際の `optimizer.step()` を適用し、パラメータ変位の符号を反転して更新を取得した。その後、局所二次目的 `H=I` 上で共通のスカラー学習率を解析的に最適化する。履歴中は毎回重みを 0 に戻すため、勾配分布は変化しない。作者実装の最初の state 初期化 step がパラメータを更新しない挙動も保持した。

両実装とも、incoming basis に current gradient を射影し、**current gradient で m と v を更新した後**に方向を作る。その方向が決まってから basis を更新する。今回の方向に current basis refresh を先取りして使う実装にはしていない。SOAP の bias correction と KL-SOAP の違いは同じ step 数では共通スカラーなので、局所の最適化済み進歩量には影響しない。学習 trajectory の同値を意味する説明ではない。

SOAP の [MIT LICENSE](https://github.com/nikhilvyas/SOAP/blob/a1e553530fde97d0e6b307d7c82ac6d38b072340/LICENSE) の全文と著作権表示も同じ JSON に保存した。KL-Methods は固定 commit の完全な recursive tree に LICENSE がなく、GitHub license API も 404 だった。この事実を cache に記録し、ライセンス許諾を推測していない。今回の実行は出典確認とローカル検証のためであり、論文へのソースコード添付は必要ない。

## 2. 推定対象を混同しない

各条件で 3 seed、seed ごとに 24 個の独立履歴、履歴ごとに current-gradient replicate 4 個。history 長 96、batch は原則 `1,4,16,64,256,1024`。現在勾配を調べるたびに pre-update state を deepcopy する。

`batch_coupled_history` は履歴も現在勾配も同じ B で作る。基準は同じ長さの **noiseless history anchor**。これを実測した真の `B→∞` 極限とは呼ばない。

`fixed_history_B32` は履歴の分布を B=32 のまま固定し、現在勾配の B だけ変える。基準は同じ履歴集合へ noiseless current gradient を入れた更新の期待進歩で、この推定対象での current-noise-free limit である。

`D=(max(E〈g,u〉,0))²/(2E||u||²)` の期待値を履歴と current-gradient 双方について先に集計し、その後に学習率を最適化する。各履歴に最適な学習率を与えてから平均する量ではない。JSON はこの区別を `D_reference` と `reference_kind` に保存する。

`first_grid_B90` は seed 平均曲線の最初の格子点 crossing にすぎない。区間内の精密な CBS、信頼区間、持続的飽和、training knee のどれでもない。例えば 16 と 64 の間の crossing は `16–64` の格子 bracket と併記する。非単調や基準の数値的不安定性があれば、crossing を主結論に使わない。

Gaussian ケースは正確な Gaussian batch-mean 分布から直接生成し、B 個の標本を実体化していない。正振幅ケースだけは後述の binomial による正確な離散 batch-mean 分布を使う。大 batch を CPU で訓練した実験ではない。

## 3. current-v 更新の理論確認

`Q=I,m=G=ones,v=ones` を指定した constructed state で、current-v を含む

`u_i(x)=[β1+(1−β1)x_i]/sqrt[β2+(1−β2)x_i²]`

を確認した。これは学習済み state と主張する条件ではない。1 coordinate あたり分散 16、`H=I` の等方問題で、leading coefficient は `16(β2−β1)²`。v を更新しない counterfactual の係数は `16(1−β1)²=0.16`。

| β1 | β2 | 予測係数 | 実測 `B(1−R)` @ B=64 | 実測 @ B=4096 |
|---:|---:|---:|---:|---:|
| 0.9 | 0.98 | 0.1024 | 0.103012 | 0.102299 |
| 0.9 | 0.9 | 0 | 0.015575 | 0.000253 |

高精度 MC は上の明記した閉形式を 131,072 標本で評価した。各 B の 32 draws について両方の作者 `step()` と直接比較し、共通スカラーを除いた最大差は `2.0e-7` 未満。全 131,072 draws を作者 optimizer に通した結果ではない。β1=β2 のケースが示すのは leading `1/B` 項の消失であり、全 B で雑音が完全に消えるという意味ではない。

この検証は `soap_main_default.json` 等の `current_v_controls` に入っている。

## 4. 作者実装の小実験: 正振幅でも SOAP 系には更新振幅の雑音が残る

構成は `G=I₂`、各標本勾配 `A I₂`、`A=.1` を確率 .99、`A=90.1` を確率 .01 で取る。`E A=1`、`Var A=80.19`。batch mean は `Abar=.1+90 Binomial(B,.01)/B` から生成した。Gaussian 近似を使うと A が負になり、対照の性質を壊すので使用していない。

Sign と exact spectral の更新は、すべての B と全標本で `I₂`。一方、SOAP/KL-SOAP の m と v は異なる記憶時間で A を取り込むため、m/√v がランダムになる。数値安定性を確保した二つの独立な対照が次の曲線を与えた。

| 条件 | B=1 | B=16 | B=64 | B=1024 | 最初の格子 crossing |
|---|---:|---:|---:|---:|---|
| SOAP、basis refresh 停止 | 0.51322 | 0.87724 | 0.96652 | 0.99824 | 64、bracket 16–64 |
| KL-SOAP、basis refresh 停止 | 0.51322 | 0.87724 | 0.96652 | 0.99824 | 64、bracket 16–64 |
| SOAP、epsilon `1e-4`、refresh 10 | 0.51337 | 0.87722 | 0.96654 | 0.99830 | 64、bracket 16–64 |
| KL-SOAP、epsilon `1e-4`、refresh 10 | 0.51335 | 0.87723 | 0.96652 | 0.99824 | 64、bracket 16–64 |
| Sign / exact spectral | 1 | 1 | 1 | 1 | 1 |

表は anchor に対する相対進歩。basis refresh 停止は `precondition_frequency=100000` の明示的介入で、m/v と Gram-factor 自体の更新は続く。固定線形 map に置き換えた実験ではない。epsilon 対照も作者 step のパラメータ変更であり、source は変えていない。

basis refresh 停止条件の seed SD は B=1 で .03774、B=16 で .04204、B=64 で .01398。従って「厳密に CBS=64」とは書かない。ここでの比較は局所有限履歴のもので、実ニューラルネットの最適 batch の順位を立証しない。

## 5. joint m/v history の係数は population-v 近似と異なる

正振幅構成の fixed-basis 枝では、全履歴の joint m/v をスカラーとして厳密に記述できる。H 回の更新に対する normalized EMA weights を

`w_j,k=(1−β_j) β_j^k/(1−β_j^H)`

とすると、leading loss coefficient は

`c_H = Var(A) Σ_k (w_1,k−w_2,k)²`。

H=96、β1=.9、β2=.98 では `c_H=2.1280186`。stationary joint-state coefficient は `2.3122212`、v を population mean に固定した近似では `4.2205263` となる。単なる現在勾配の GNS だけでなく、二つの EMA の共分散が必要である。EMA 共分散の計算自体を新規と主張する結果ではない。

3 seeds × 32,768 independent histories × 96 updates のスカラー MC は次の通り。

| B | `B(1−R)` 平均 | seed SD |
|---:|---:|---:|
| 64 | 2.48801 | .00264 |
| 256 | 2.32392 | .02881 |
| 1024 | 2.19736 | .02258 |
| 4096 | 2.14469 | .01694 |
| 16384 | 2.14630 | .00850 |

有限 B の曲線が finite-history 理論 2.128 に近づくことを支持する。最終点が理論に厳密一致したとは書かない。作者 SOAP/KL-SOAP の実履歴と step を、B=64/4096 各 16 histories について照合した最大差は `3.33e-7`。高 MC 部分は明示した scalar reduction であり、学習 basis が変化する一般ケースの検証ではない。出力は `soap_joint_memory.json`。

## 6. batch を増やしても消えない更新雑音と、近零平均の対照

`G=I₂`、`Z=8 ξ J`、`J=[[0,−1],[1,0]]`、`ξ~N(0,1)` を使う。理想演算では Gram factors は scalar I。off-diagonal 座標は平均 0 で、batch-coupled history では m が `1/√B`、v が `1/B` に比例する。epsilon を無視できる範囲では比 m/√v が変わらない。

| 更新・対照 | D(B=1) | D(B=1024) | D(B=262144) |
|---|---:|---:|---:|
| SOAP、basis refresh 停止 | .951872 | .951872 | 未実行 |
| KL-SOAP、basis refresh 停止 | .951872 | .951872 | 未実行 |
| SOAP、epsilon `1e-4` | .951864 | .951901 | .952470 |
| KL-SOAP、epsilon `1e-4` | .951864 | .951901 | .952471 |
| exact spectral | .080184 | .945439 | .999756 |
| stateless Sign | .5 | .5 | .5 |

この floor は SOAP のみの性質ではない。Sign も平均ゼロ座標の符号が消えない。SOAP 系では momentum が雑音を小さくしている。スペクトル法との差と、normalization 後の雑音量の違いとして読む。

epsilon=0 では noiseless anchor と `B→∞` の有限 B 分布の極限が一致しないことがある。実験では epsilon>0 だが、その支配領域が非常に大きい B にある。従って、この表を「真の D∞ は .951872」とすることも、「B90=1 なので最適化性能が最良」とすることも誤り。今回は絶対 D と全曲線を主に報告する。

平均のゼロ座標だけによる話にしないため、`G=I₂+.05J` の事後指定 control も全結果を保存した。default epsilon `1e-8` の作者 step で、SOAP/KL-SOAP はどちらも D が B=1 の .953114 から B=262144 の .573220 に低下し、noiseless anchor .55125 に近づいた。epsilon `1e-4` でも .953105→.574185 で同じ傾向。弱い平均方向の normalization が強まるため、ノイズを減らすほど進歩が悪化する場合を含む。この結果を単調 saturation law に押し込まない。

## 7. 隠してはいけない精度・basis 更新の失敗

最初の短い smoke で、理論上 scalar/diagonal の Gram factor を QR で更新すると、FP32 の `Q` に `1.1921e-7` 程度の off-diagonal 成分が現れることを確認した。それにより m の座標がわずかにずれる一方、対応する v が `1e-18` 付近に残り、epsilon `1e-8` で割ると spurious update が大きくなる。例として正振幅の一履歴で SOAP の off-diagonal update は約 5.28 に達した。KL 側にも同型の現象があった。

H=96 の noiseless `G=I` 履歴では、作者 default epsilon/refresh 条件の anchor が SOAP `.00295595`、KL-SOAP `.19655354` に崩れた（理想は 1）。従って default run の非常に大きな相対 R は理論成功ではない。

以下は default の全六構成を隠さず示した診断表。生の crossing は保存 JSON に残したが、この表の不安定条件を optimizer ランキングには使わない。

| 構成 | 方法 | noiseless anchor | D(B=1) | D(B=1024) | 解釈 |
|---|---|---:|---:|---:|---|
| strong-axis noise | SOAP | .360000 | .180044 | .358612 | 局所増加の対照 |
| strong-axis noise | KL-SOAP | .360000 | .180044 | .358612 | 中間 B は SOAP と異なり、basis/精度介入が必要 |
| weak-axis noise | SOAP | .360000 | .101578 | .390680 | 小 B の basis/精度影響を含む |
| weak-axis noise | KL-SOAP | .360000 | .411465 | .390680 | 非単調で anchor を上回る |
| rotated strong-axis | SOAP | .086099 | .023870 | .047454 | 理論的回転対称性が数値実装では失われる診断 |
| rotated strong-axis | KL-SOAP | .155868 | .103324 | .169248 | 同上、定量的 CBS 主張には不適 |
| off-diagonal noise | SOAP | .360000 | .375984 | .347961 | 非単調対照 |
| off-diagonal noise | KL-SOAP | .360000 | .330161 | .338410 | 非単調対照 |
| skew noise floor | SOAP | .002956 | .951872 | .951872 | 絶対 floor は確認、anchor は不適 |
| skew noise floor | KL-SOAP | .196554 | .951872 | .951872 | 絶対 floor は確認、anchor は不適 |
| positive amplitude | SOAP | .002956 | .020097 | .023643 | default 精度失敗、安定化 control と分離 |
| positive amplitude | KL-SOAP | .196554 | .086967 | .489798 | default 精度失敗、安定化 control と分離 |

安定化 control は都合の悪い試行の置換ではない。default 結果も保存し、`epsilon=1e-4` と basis refresh 停止という異なる介入が同じ clean mechanism を復元することを確認した。なお epsilon の変更は数学的な optimizer の変更でもあるので、結果を元の default 実装に無条件転用しない。

## 8. ファイル・再実行・実行時間

| 出力 | 設定 | 実行秒 |
|---|---|---:|
| `soap_smoke.json` | 2 cases、1 seed、4 histories、H=24。探索的 implementation check | 1.25 |
| `soap_main_default.json` | 6 cases、3 seeds、24 histories、H=96、B 6 点 | 57.42 |
| `soap_epsilon_control.json` | skew / positive / near-zero、epsilon `1e-4`、B 8 点 | 38.31 |
| `soap_basis_frozen_control.json` | skew / positive、refresh 100000、B 6 点 | 19.48 |
| `soap_near_zero_default.json` | near-zero、epsilon `1e-8`、B 8 点 | 12.83 |
| `soap_joint_memory.json` | 3 × 32768 scalar histories、H=96、B 5 点、author checks | 2.11 |

保存した主要実行の合計は約 131 秒。joint-memory の実装確認再実行を含めても約 134 秒で、CPU 10 分の上限内。GPU は使用していない。各 run はソース SHA と環境・設定を保存する。main の後に binomial count の健全性チェックと joint-memory 用の関数を追加したため、古い出力の script SHA と現 script SHA は異なる。作者ソース SHA は全 run で同じ。

再実行コマンド:

```sh
python3 experiments/soap_state_probe.py --output experiments/results/soap_main_default.json
python3 experiments/soap_state_probe.py --eps 0.0001 --cases skew_noise_floor positive_amplitude near_zero_skew_mean --batches 1 4 16 64 256 1024 16384 262144 --output experiments/results/soap_epsilon_control.json
python3 experiments/soap_state_probe.py --frequency 100000 --cases skew_noise_floor positive_amplitude --output experiments/results/soap_basis_frozen_control.json
python3 experiments/soap_state_probe.py --cases near_zero_skew_mean --batches 1 4 16 64 256 1024 16384 262144 --output experiments/results/soap_near_zero_default.json
python3 experiments/soap_state_probe.py --joint-memory-only --output experiments/results/soap_joint_memory.json
```

正振幅の quantile 生成時に SciPy binomial ppf の内部 overflow warning が一部で発生した。保存結果は有限で、最終コードでは count が有限・整数・`0≤count≤B` であることを検査する。Gaussian で代替したり、負の振幅を clipping したりはしていない。将来の confirm 実験では ppf を直接 binomial sampling に替えて独立な再確認を行うのがよい。joint-memory 高 MC は最初から NumPy の直接 binomial sampling を使い、同じ機構を別生成経路で確認した。

再利用する API は `make_optimizer`、`build_state`、`probe_updates`。`probe_updates` は毎回 state を復元し、作者 step の全操作を含む更新を返す。raw source は検証済み hash と一致した場合にだけ読み込む。

## 9. 原稿に使える結論と、まだ使えない結論

使える結論は、current-v を含めると係数が変わること、joint m/v history の covariance が有限 B の進歩を左右すること、batch-coupled normalization により更新雑音が減らない領域があること、SOAP 系で sign/spec より大きい局所 crossing と非単調な進歩の両方を作れること。そのうち後二者の定量値は明示した finite-history/precision/basis 条件付きである。

まだ使えない結論は、SOAP と KL-SOAP の一般的優劣、KL 学習 basis が CBS を一定比だけ変えるという実証、ニューラルネットの training CBS の予測成功、1500 GPU 時間の大規模実験を完了したという表現。今回の結果はそれらへ進む価値と、先に潰すべき実装上の不確実性を具体化した。

最終方針への実験担当票は、joint learned SOAP/KL state を中心に置く D1、Hyperball を paired mechanism とする D2、今回を feasibility と位置付ける D3、理論 modifier の前提を明記し既知 memory controls と分離する D4、sign/spec を対照へ下げる D5 に賛成。D4 は前提外の実更新へ閉形式を転用しないことを条件とする。
