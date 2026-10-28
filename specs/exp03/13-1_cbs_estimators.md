# spec 13-1：準備B 共有のCBS推定量のモジュール（MuonH・KL-SOAP-H、CPUテストまで）

- 作成：2026-10-27（準備Bのチャットのclaude）。決めたことの記録：`claude/handoff_2026-10-27_prepB.md`、`claude/overall_plan_2026-10-27.md`（2節の準備B、3節の2、9節、11節）、`claude/q4_muonh_estimator_bias_2026-10-27.md`（claude.aiのプロジェクトの資料）。
- 承認：specの分け方・特異値の記録・このspecを並行して進めること（2026-10-27 20:13・20:28 EDT、ユーザー）。このspecの中の【提案】（4節2のt_l＝1を主にすること、4節1のc_lとKL-SOAP-Hの合成を仮に使うこと、MuonHの分母を3つとも記録すること、7節のEMAの初期化とlr_floorの既定0.1）は、2026-10-27 21:06 EDTにユーザーが承認した。
- ブランチ：`feat/13-1-cbs-estimators`（main `ff9bbe4`から）。
- このspecと計画・ドラフトが食い違ったら、実装を止めてチャットで聞く（CLAUDE.md 1節）。

## 0. 目的と範囲
- 目的：学習のループの中で、F stepごとに勾配蓄積の小分け（R個）からCBSの推定量を計算して記録するための、共有のモジュールを作る。段階2の曲線のrunで推定量を記録し（計画A2の(b)）、段階3の適応batch（長沼らのAlgorithm 1）でそのまま使う。
- 作るもの：`scripts/track3_cbs_estimators.py`（torchだけ、学習のコードをimportしない）と`tests/test_cbs_estimators.py`（CPU）。
- 完了の条件（計画2節の準備Bの(1)〜(3)・(5)）：(1) R＝2の手計算との一致、(2) 和のlossを1系列あたりに直す倍率と、−tr(P⁻¹Σ̂)/Bの「B」の単位（系列数）、(3) 信号が0以下のときの規則、(5) 学習コードの既存部分のSHA-256が不変。(4)（保存点からTODO7の方法で測った値との一致）は流れごとのspec（11-x・12-x）で行う。
- 範囲に入らないもの：学習の写し（#37・#19をbatch別に走らせるコード）への組み込み、推定の頻度F・どのstepで推定するか、ジョブ、W&B（11-x・12-x）。MuonHの分母・分子の決め方のうち追加の計算が要るもの（Q4の候補N-A：推定のstepだけ小分けを計算し直す、N-B：推定点のあいだの全stepで偏差を足し合わせる、N-C：別のB_probe）。Q4の結論のあと、このspecの改定で足す。

## 1. 前提とする事実【照合済、2026-10-27、main `ff9bbe4`】
- 変えないファイルのSHA-256：
  - `scripts/track3_sweep36_tuned.py` `4276e1a6d9a325157d9afb27be25ee704eb5db3920e29b678d8a278f6c2b79bf`
  - `scripts/track3_sweep_common.py` `a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a`
  - `scripts/track3_tuned_hparams.py` `47c8b04b1c17e5ecc7908d9f115f39bc8917dbfc5981cb1f35d21e2a279d24c2`
  - `scripts/track3_gns_probe.py` `bb4983e0b1a0668952889927abb312de75158029d9187a3e456e01fcadae4215`
  - `third_party/modded_nanogpt/track3_36_muon.py` `d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec`
  - `third_party/modded_nanogpt/track3_19_klsoap_h.py` `a3128b821d31f2ec22151ecd6312523f88a2bb4df35f6c18457cd546126f4d08`
  - `third_party/modded_nanogpt/track3_12_muonw.py` `feeeadea9082448f26303bdc34a8c8c76dfece06a79720dd15be05a31baf649e`
- 勾配の蓄積：学習は64系列のmicrobatchごとに`loss.backward()`し（lossは`reduction="sum"`、tokenの和）、`p.grad`に足していく。全microbatchの後に`dist.all_reduce`、`opt.step()`（`track3_sweep36_tuned.py` 257・382〜394行、`track3_19_klsoap_h.py` 345・471〜473行）。microbatchの数はbatchの系列数÷64（1/4×で2、4×で32）。
- Muon（#36）：`muon_update`は`momentum.lerp_(grad, 1−mu)`、`grad.lerp_(momentum, mu)`の後にNewton–Schulz（`zeropower_via_newtonschulz5`、(2, −1.5, 0.5)を12回、Frobeniusノルムで正規化、行が列より多ければ転置）、`update *= max(1, rows/cols)**0.5`（`track3_36_muon.py` 163〜188行）。MuonH（#37）のコードはまだリポジトリにない（同じNewton–Schulzの方向を使う：`claude/muonh_step1_settings_2026-10-27.md` 3節）。
- KL-SOAP-H（#19）：72行列（q・k・v・mlp.fc・attn.proj・mlp.proj）を4つの`KLSOAPH`で更新。状態は`Q`（[左, 右]）、`exp_avg`・`exp_avg_sq`（回転した基底）、`step`。1回目のstepは状態を作るだけで更新しない。`klsoap_direction`は`exp_avg_sq`に今の勾配を足してから`exp_avg/(exp_avg_sq.sqrt()+eps)`を作り、その後に`refresh_klsoap_basis_`でQを作り直す（`track3_19_klsoap_h.py` 191〜312・379〜399行）。
- TODO7の推定（`scripts/track3_gns_probe.py` 211〜427行）：行列はm≤nに向けてから（行が列より多ければ転置）、ずらしs（最初の小分け）つきの和で共分散を作る。このspecの式は、その形を学習の中の小分けに当てはめたもの。

## 2. 変えてはいけないもの【決定】
- 1節のファイル（SHA-256を変えない）、`third_party/`の全体、既存のテスト（変えずに全部通る）、既存のledger・保存ファイル・W&Bのrun・結果のファイル。
- モジュールは学習の状態を変えない：`p.grad`・パラメータ・optimizerの状態はすべて読むだけ（写しを作って計算する）。乱数を使わない（テストを除く）。推定の中の例外は捕まえて記録し、学習を止めない（10節のテストで確かめる）。

## 3. 記号と単位
- 行列l（72個）。向き：`p.grad`の形(out, in)でout＞inなら転置してm_l≤n_lにする（MuonH・S1の計算だけ。KL-SOAP-Hは元の向きのまま、QのLが行、Rが列）。
- 小分け：連続したk個のmicrobatchをまとめてR＝(microbatchの数)/k個にする（kは呼び出し側が渡す。既定k＝1、つまりRはmicrobatchの数）。小分け1つの系列数b＝64k。B＝Rb（そのstepのbatchの系列数）。
- 小分けの勾配（1系列あたり）：g_{j,l}＝（小分けjに属するmicrobatchの勾配の和）÷b、float64。microbatchの勾配は、各microbatchの`backward`の直後の`p.grad`とその前の写しの差（読むだけ）。
- 単位：推定量（𝔅）は系列。token単位は×1024（両方書く）。
- 共分散（1系列あたり）：ずらしs_l＝g_{0,l}、d_{j,l}＝g_{j,l}−s_l、Ḡ_l＝(1/R)Σ_j g_{j,l}、
  Ĉ_row,l＝(b/(R−1))·(Σ_j d_j d_jᵀ − R(Ḡ−s)(Ḡ−s)ᵀ)（m×m）、Ĉ_col,l＝(b/(R−1))·(Σ_j d_jᵀd_j − R(Ḡ−s)ᵀ(Ḡ−s))（n×n）。
  （TODO7の(B/(R−1))·(1/R)·(…)と同じ値。B＝Rbを代入すると一致する。）

## 4. MuonHと対照のS1（関数`muonh_estimates`）
入力：72行列の小分けの勾配（またはその和の溜め込み）、各行列の重みW_l（今のstepの更新前）、元の形、β（momentum）、K（momentumに入った勾配の数＝step＋1、step は0から数える）。
1. 行列ごと：
   - ρ_row,l＝tr Ĉ_row,l^{1/2}、ρ_col,l＝tr Ĉ_col,l^{1/2}（固有値の平方根の和。負の固有値は0にし、最小÷最大を記録。−1e-10より小さければその行列に`invalid`の印、例外にしない）。ν̂_l＝min(ρ_row,l, ρ_col,l)。tr Ĉ_l（両側で一致することを記録）。
   - 分母の3つ（Q4の候補のうち追加の計算が要らないもの）：
     - D0_l＝‖Ḡ_l‖_S1（plug-in）。
     - Di_l＝½(⟨Ḡ_A,l, polar(Ḡ_B,l)⟩＋⟨Ḡ_B,l, polar(Ḡ_A,l)⟩)。A＝小分け0〜R/2−1、B＝R/2〜R−1の平均。Rが奇数ならnull。polar(X)＝UVᵀ（特異値分解）。
     - Dii_l＝R·D0_l−(R−1)·mean_k‖Ḡ_(−k),l‖_S1、Ḡ_(−k)＝(RḠ−g_k)/(R−1)（jackknife）。小分けの勾配を持っておく必要があるので、`jackknife`の引数（既定True）で切れる。持っておく場所は`store_groups`（"gpu"・"cpu"）。
   - 半径方向：ŵ_l＝W_l/‖W_l‖_F（向きをそろえた写し）、ip_l＝⟨ŵ_l, Ḡ_l⟩（符号つき）、wn_l＝‖ŵ_l‖_S1。
   - c_l＝√max(1, out_l/in_l)（元の形。mlp.fcは2、他は1。ドラフトのCor muon-blocks、計画3節の2）。仮の値：Cor muon-blocksのc_lはMuonの更新の倍率から来ており、HyperBallで行列ごとに正規化するMuonHの合成は、導出とレビューの後に決める（計画4節）。行列ごとの値を全部記録するので、合成を変えても記録から計算し直せる。
2. 合成（ドラフトのCor muon-blocks＋Thm muonh-cbs、計画3節の2）：
   - N̂＝Σ_l c_l ν̂_l。
   - 接線の分母 D̂^T＝Σ_l c_l (D_l − t_l·|ip_l|·wn_l)。t_l＝(b/a)ρ_ℓは、主＝1（正確な極分解、【提案】：計画3節の2で(b/a)²ρ_ℓ²は【未確認】で、5節の記録で水準間の変化を確かめるため、主の値には掛けない）。変種＝5節の記録からのt_l＝(b_l/a_l)²（全階数のときρ_ℓ＝b/a）と、t_l＝0（半径方向の項なし）。
   - 𝔅_core＝N̂²/(D̂^T)²（D̂^T≤0なら`null`と理由「信号が0以下」）。
   - 𝔅_MuonH＝κ_w·𝔅_core。κ_w＝κ^Nes_{β,K}（ドラフトの式muon-kappa、有限K）。定常値κ^Nes_βと、5節の(b/a)²ρ_ℓ²の値も別に書く。
   - 3つの分母（D0・Di・Dii）それぞれで𝔅_core・𝔅_MuonHを出す。主の分母はQ4で決める（このspecでは決めない。全部記録する）。
3. 対照（長沼らのS1 GNS、TODO7と同じ定義）：N̂_S1＝Σ_l ρ_row,l（向きをそろえた行の側、c_lなし）、D̂_S1＝Σ_l D_l（3つの分母それぞれ、半径方向の項なし）、𝔅_S1＝N̂_S1²/D̂_S1²。
4. 記録の補助：普通のGNS 𝔅_simple＝Σ tr Ĉ_l/Σ‖Ḡ_l‖_F²と、補正𝔅_simple,corr＝Σ tr Ĉ_l/(Σ‖Ḡ_l‖_F²−Σ tr Ĉ_l/B)（0以下ならnull）。

## 5. Newton–Schulzの入力の特異値の記録（関数`ns_input_stats`、計画3節の2【決定 20:13 EDT】）
- 入力：NSの実際の入力C（Muon・MuonHのNesterovの組み合わせ。補助の関数`nesterov_input(grad, momentum, mu)`＝(1−μ)g＋μ(μm＋(1−μ)g)を写しで計算する。`muon_update`の2つの`lerp_`と同じ値）と、学習のコードのNSの関数（呼び出し側が渡す）。
- 出力（行列ごと）：正規化した特異値s＝σ/‖C‖_F（全min(m,n)個、float32のSVDで特異値だけ）の最小値s_min、0.1%・1%分位点、s＜1e-3とs＜2.4e-4の個数、a(s_min)＝min_{s∈[s_min,1]}f(s)とb(s_min)＝max_{s∈[s_min,1]}f(s)（fはp(x)＝2x−1.5x³＋0.5x⁵の12回の合成。float64で、s_minから1までの対数で等間隔の20,001点と端点で評価）、ℓ＝‖NS(C)‖_F（渡された関数で写しを計算、bf16のまま）とℓ/√min(m,n)。
- MuonHの側だけで使う（KL-SOAP-HはNSを使わない）。

## 6. KL-SOAP-H（関数`klsoap_estimates`）
入力：72行列の小分けの勾配、各行列のoptimizerの状態（`Q`、`exp_avg_sq`、`step`、そのgroupの`eps`・`beta1`）。状態は`opt.step()`の前に読む（更新前のv̄、作り直す前のQ。計画3節の2、準備Aの結果4節2）。状態が空（1回目のstep）なら`null`と理由。
1. 行列ごと：回転h_{j,l}＝Q_Lᵀ g_{j,l} Q_R、d_l＝√v̄_l＋eps（要素ごと。学習のコードの分母と同じ形）。
   - num_l＝tr(P⁻¹Σ̂)＝Σ_ij [(b/(R−1))Σ_j(h_j−h̄)²]_ij / d_ij（ずらしつきの和で計算）。
   - sig_l＝‖ḡ‖²_{P⁻¹}＝Σ_ij h̄_ij²/d_ij。
   - H＝Iの変種：num_I＝Σ var/d²、sig_I＝Σ h̄²/d²。H＝P²の変種：num_E＝Σ var、sig_E＝Σ h̄²。
2. 合成【提案】：行列の和。𝔅_{P,P}＝Σnum/(Σsig−Σnum/B)、K1＝κ₁·𝔅_{P,P}（分母が0以下ならnull）。H＝I・H＝P²も同じ形。κ₁＝κ_{β1,K}（ドラフトの式muon-kappaの後の文のEMAの有限Kの値(1−β)/(1+β)·(1−β^{2K})/(1−β^K)²、K＝`step`＋1）と定常値(1−β1)/(1+β1)。理由：HyperBallつきの72行列の合成はまだ導いていない（計画4節）。行列ごとのnum・sigを全部記録するので、合成を後で変えても記録から計算し直せる。

## 7. Algorithm 1の列（関数・クラス`Alg1Tracker`）と信号が0以下のときの規則
- 推定量ごと（MuonHの3つの分母、S1の3つの分母、K1、𝔅_{P,P}）に、その点の雑音の項n_kと信号の項m_kを決める：MuonH n＝κ_w·N̂²、m＝(D̂^T)²（D̂^T＞0のときだけ）。S1 n＝N̂_S1²、m＝D̂_S1²（D̂_S1＞0のときだけ）。K1 n＝κ₁·Σnum、m＝Σsig−Σnum/B。𝔅_{P,P} n＝Σnum、m＝同じ。
- 規則（計画2節の準備Bの(3)）：mが0以下・NaN・Infの点は「推定なし」とし、EMAを更新せず、Bの候補も変えない。LRの倍率が`lr_floor`（引数、既定0.1【提案：計画4節の候補】）を下回る点も同じに扱い、理由を分けて書く。
- EMA：N_k＝β^N N_{k−1}＋(1−β^N)n_k、M_kも同じ（β^N＝β^M＝0.9、引数）。最初の有効な点ではN＝n、M＝m【提案】。記録はn_k・m_k・N_k・M_k・N_k/M_k（θ＝1のBの候補、系列とtoken）。θとBの更新（⌈N/(θ²M)⌉、増やすだけ）は関数として用意するが、このspecでは呼ばない（段階3）。

## 8. 小分けの集め方と記録（クラス`GroupCollector`・`CbsRecorder`）
- `GroupCollector(params, n_microbatches, k, mb_seq=64, ...)`：推定のstepで、学習のループの各microbatchの`backward`の直後に`after_microbatch(i)`を呼ぶ。前の写しとの差でmicrobatchの勾配を出し、k個ごとに小分けの勾配をfloat64で溜める（3節のずらしつきの和：S1の前半・後半、Σdd_ᵀ、Σd_ᵀd、jackknife用の小分けの勾配、KL-SOAP-H用の回転した和）。`p.grad`は読むだけ。メモリの目安（72行列、float64）：行の側340 MB、列の側約2 GB、前の写し（float32）340 MB、jackknifeの小分け（float32）340 MB×R【計算】。GPUのメモリは段階0で測る。
- `CbsRecorder(out_dir)`：`<out_dir>/cbs.jsonl`に推定点ごとに1行。`kind="cbs"`、method（`muonh`・`klsoap_h`）、step、tokens、B（系列）、R、b、LRの倍率、K、κ、4・6節の主の値と変種、行列ごとの値（名前、元の形、向き、4節1または6節1の値）、5節の値（MuonH）、7節の値、状態（`ok`・`no_estimate`・`invalid`と理由）、時間（集めるのにかかった時間、推定、SVD、NSの記録、合計の秒）。`metrics.jsonl`（既存のRecorder）とは別のファイル。

## 9. しないこと
- 1節のファイル・`third_party/`の変更、学習の写しの作成と組み込み、ジョブの投入、W&Bの書き込み。
- Q4の候補N-A・N-B・N-Cの実装（必要と思ったら報告に書く）。主の分母・主の合成を決めること。

## 10. テスト：`tests/test_cbs_estimators.py`（CPU、float64、GPUなし、ネットワークなし）
1. 手計算（R＝2、乱数の小さな行列、2つの形のうち1つは転置される形）：Ĉ_row・Ĉ_col・ν̂・D0・Di・Dii・ip・wn・c_l・N̂・D̂^T・𝔅_core・𝔅_MuonH・𝔅_S1と、KL-SOAP-Hのnum・sig・𝔅_{P,P}・K1を、式をテストの中に直接書いて計算した値と1e-12の相対差で一致させる。R＝2でDiは⟨g_0, polar(g_1)⟩と⟨g_1, polar(g_0)⟩の平均になること。
2. 単位：既知のG・Σ（行の共分散と列の共分散を持つ行列の雑音）とPから、1系列ずつの勾配を作り、64系列ずつ和をとってmicrobatchの勾配（和のlossの勾配）にし、`GroupCollector`に通す。Rを大きくするとĈがΣに、numがtr(P⁻¹Σ)に近づくこと（b＝64kの64を誤ると捕まる）。多数回の平均で、sig−num/Bの期待値が‖G‖²_{P⁻¹}に一致し、Bを系列でなくtokenや小分けの数にすると一致しないこと。
3. 信号が0以下：m≤0の点で`no_estimate`と理由が書かれ、EMA（N・M）とBの候補が前の点のまま。LRの倍率が`lr_floor`未満の点も同じで、理由が別。最初の有効な点の初期化。
4. 集め方：小さなモデル（CPU）で、microbatchごとに別々に計算した勾配と、`GroupCollector`の差で出した勾配が1e-12で一致。k＝2のまとめ方。フックありとなしで数stepの学習をし、パラメータと`p.grad`がビット単位で同じ（学習を変えない）。推定の中で例外を起こす作り物で、学習が続き、`invalid`と例外の文が記録されること。
5. SHA-256：1節の7つのファイルの値が作業ツリーと同じ。
6. κ：有限KのNesterovのκが、重み(1−β², (1−β)β^{k+1})から直接計算したΣw̄²と1e-12で一致。β＝0.95の定常値0.03039（丸めて）。EMAのκ_{β,K}も同じく。
7. a・b：s_min≥1e-3でa・bが[0.999, 1.002]、s_min＝1e-4でaがf(1e-4)（pを12回直接計算した値）と一致。`nesterov_input`が2つの`lerp_`を写しに適用した値と一致。
8. 向きとc_l：転置はout＞inのときだけ。mlp.fc（3072×768）のc_l＝2、他は1。
9. 負の固有値：最小÷最大が−1e-10の境目で`invalid`の印が付き、例外にならないこと。
10. 既存のテストが変えずに全部通る。

## 11. 報告（チャットに出す）
1. 変えたファイルの一覧（パスと行数の増減）。
2. `pytest`の出力の全文。
3. 1節の7つのSHA-256（`sha256sum`）と、`git diff ff9bbe4 -- scripts/track3_sweep36_tuned.py scripts/track3_sweep_common.py scripts/track3_tuned_hparams.py scripts/track3_gns_probe.py third_party/`が空であること。
4. `scripts/track3_cbs_estimators.py`の4・6・7節の部分の全文。
5. specと違う実装にした点、spec外で判断した点（なければ「なし」）。
6. CPUのテストでは確かめられないこと（GPUでの時間とメモリ、compileしたモデルでの勾配の差、bf16のNSの値など）。
7. `git status`と`git diff --stat main`。

## 12. 作業の順序と受け入れ条件
1. ブランチ`feat/13-1-cbs-estimators`を`main`（`ff9bbe4`）から作る。このspecは作業ツリーに置いてある（まだcommitされていない）ので、そのまま含める。未追跡の`experiments/exp03_track3_baseline/todo/todo4.md`・`todo5.md`・`specs/exp03/10-4_repro37_19.md`は含めない。
2. 3〜8節を実装し、10節のテストを書く。
3. 受け入れ条件：テストがすべて通る。1節のファイルが変わっていない。既存のテストが変えずに通る。11節の報告。
4. commit・merge・pushはしない（チャットのレビューの後に、ユーザーが行う）。変更はブランチの作業ツリーに置いたままにする。

## 改定1（2026-10-27 21:3x EDT、ユーザー承認。実装中の質問を受けて）：invalidの点とnが有限でない点
- 推定量が使う値に`invalid`の印がある点（MuonH・S1では72行列のどれかの固有値の最小÷最大が−1e-10未満、どの推定量でも推定の中の例外）と、n_kがNaN・Infの点は、7節の「推定なし」と同じに扱う：EMA（N・M）とBの候補を更新しない。理由は「invalid: <元の理由>」「n not finite」と書き、m≤0・lr_floorの理由とは分ける。値そのもの（行列ごとの値を含む）はcbs.jsonlに全部残す。
- 理由：invalidの点の値は数値として信頼できず、増やすだけの規則では、EMAに入った誤った値によるBの上ぶれを取り消せない。
- テスト（10節の3に足す）：invalidの点と、nがNaNの点で、EMAとBの候補が前の点のままであり、理由が分けて書かれること。

## 改定2（2026-10-27 21:3x EDT、ユーザー承認。実装中の質問を受けて）：s_minが0以下・有限でないとき
- float32のSVDで、正規化した特異値の最小値s_minが0以下または有限でない行列では、a・bをnullとし、理由「s_min<=0」または「s_min not finite」を書く。分位点・個数・ℓは記録し、s≤0の個数も記録する。t_l＝(b_l/a_l)²の変種は、72行列のどれかがnullなら、その点の値をnullにし、理由を書く。
- 理由：ドラフトのa_NS(s_min)は、正の最小特異値の下限がないと正の値をとらない（muon.tex 48行）。a＝0にすると(b/a)が無限になり、変種はいずれにせよ使えない。
- テスト（10節の7に足す）：s_minが0の入力で、a・bがnullと理由になり、他の値は記録されること。

## 改定3（2026-10-27 21:3x EDT、ユーザー承認。実装中の質問を受けて）：jackknife用に持っておく小分けの勾配の型
- 引数group_dtype（既定torch.float32）で保存する。Diiの計算はfloat64に戻してから行う。Ḡ・Σddᵀ・Σdᵀd・回転した和は、3節どおりfloat64で溜める。8節のメモリの目安（float32で340 MB×R）はこの既定によるもの。
- 理由：小分けの勾配の元はfloat32の`p.grad`の写しの差で、float32で保存しても元の精度以上には失わない。jackknifeの打ち消しで誤差はR倍ほどになるが、R＝32でも相対3e-6程度で、統計のばらつきより小さい。
- テスト：CPUテストはgroup_dtype＝float64で1e-12を確かめる。float32の既定での丸めの影響の大きさを、報告6に書く。
