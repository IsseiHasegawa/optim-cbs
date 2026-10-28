# spec 13-2：準備B 共有のCBS推定量への追加（段階3のMuonHのprobe、学習の小分けの記録の費用、段階2の幅）

- 作成：2026-10-28（準備B後半のチャットのclaude）。決めたことの記録：`claude/prepB2_decisions_2026-10-28.md`（2節・4節）、`claude/q4_muonh_estimator_bias_2026-10-27.md`（8.7節）、`claude/overall_plan_2026-10-27.md`（9節）（claude.aiのプロジェクトの資料）。
- 承認：範囲・データ区間・token基準の間隔（2026-10-28 00:34 EDT）、段階3のAlgorithm 1の分母の形（01:24 EDT）、ユーザー。このspecの中の【提案】（9つ：0節・2節・3節・4節・7節の2つ・8節・10節・11節）は、2026-10-28 01:33 EDTにユーザーが承認した。
- ブランチ：`feat/13-2-cbs-probe`（main `18f9e4e`から）。
- このspecと計画・決定の記録・ドラフトが食い違ったら、実装を止めてチャットで聞く（CLAUDE.md 1節）。

## 0. 目的と範囲
- 目的：
  - (a) 段階3のMuonHの推定を、学習のbatchと切り離した大きさが固定のprobe（8系列×1,024の小分け＝8,192系列）で、token基準の間隔で行うための関数。段階2の保存点からのprobe（64系列×1,024＝65,536系列）にも同じ関数を使う。
  - (b) 学習の小分けによる探索的な記録の費用を下げる（列の側の共分散をGram行列で計算する）。
  - (c) 段階2の幅（水準間の比を、分母の上側の端と下側の端で別々に出す）。
- 作るもの：新しいモジュール`scripts/track3_cbs_probe.py`（torchと標準ライブラリだけ。13-1の`track3_cbs_estimators`をimportして使う。学習のコードはimportしない）と`tests/test_cbs_probe.py`（CPU）。【提案】13-1のファイルは1バイトも変えない（追加は新しいファイルだけ）。
- 範囲に入らないもの：学習の写しへの組み込み（どのstepでprobeを走らせるか、Algorithm 1のBとLRの更新、θ）、保存点からのprobeのjob・読み込み・ledger（流れMの11-x）、4.2の実データの確認のjob（13-3）、KL-SOAP-H（13-1のまま）、ジョブの投入、W&B。

## 1. 前提とする事実【照合済、2026-10-28、main `18f9e4e`】
- 変えないファイルのSHA-256：
  - 13-1の1節の7つ（`scripts/track3_sweep36_tuned.py` `4276e1a6d9a325157d9afb27be25ee704eb5db3920e29b678d8a278f6c2b79bf`、`scripts/track3_sweep_common.py` `a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a`、`scripts/track3_tuned_hparams.py` `47c8b04b1c17e5ecc7908d9f115f39bc8917dbfc5981cb1f35d21e2a279d24c2`、`scripts/track3_gns_probe.py` `bb4983e0b1a0668952889927abb312de75158029d9187a3e456e01fcadae4215`、`third_party/modded_nanogpt/track3_36_muon.py` `d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec`、`third_party/modded_nanogpt/track3_19_klsoap_h.py` `a3128b821d31f2ec22151ecd6312523f88a2bb4df35f6c18457cd546126f4d08`、`third_party/modded_nanogpt/track3_12_muonw.py` `feeeadea9082448f26303bdc34a8c8c76dfece06a79720dd15be05a31baf649e`）。
  - `scripts/track3_cbs_estimators.py` `ca8270a9005133c328791791cd803d5a6bc7b55e2f50f1b4eb6609bf0a698551`、`tests/test_cbs_estimators.py` `4856028f5c843e0bf39081bea8164ee3fdac2440741fc6ff41ead06eebb2dc85`。
- 学習のループ（`track3_sweep36_tuned.py` 360〜396行）：stepの始めに評価・保存、その後にmicrobatchのforward・backward、`all_reduce`、`opt.step()`、最後に`model.zero_grad(set_to_none=True)`（396行）。よって、stepの始め（評価・保存の後、学習の部分の前）では、すべての`p.grad`がNone。#36・#19の元のコードも同じ（`track3_36_muon.py` 367行、`track3_19_klsoap_h.py` 481行）。
- 13-1のモジュール：`MuonHSums`（ずらしつきの和、半分の和`sum_a`・`sum_b`、R//2で分ける）、`covariances`、`eig_check`、`nuclear`、`polar`、`orient`、`scale_c`、`kappa_nes`、`kappa_nes_stationary`、`seq_tok`、`Timer`、`Alg1Tracker`、`next_batch_size`、`GroupCollector`（学習のループの中で、`p.grad`の差から小分けの勾配を出す）。
- TODO7のprobe（`track3_gns_probe.py` 431〜456行）：microbatchごとに`backward`し、`p.grad`を読み、`zero_grad(set_to_none=True)`する。差をとらないので、`p.grad`が溜まって精度が落ちることがない。このspecのprobeも同じ形をとる。
- データ：trainのshardは103個（`experiments/exp03_track3_baseline/todo2_fetch_data.sbatch`、`manifest_103.json`）。shardのヘッダは256個のint32（[0]＝20240520、[1]＝1、[2]＝token数）、その後にuint16のtoken（`track3_sweep36_tuned.py` 31〜41行、`track3_sweep_common.py` 207〜215行）。学習のbatchの作り方：`buf＝tokens[pos:pos+B+1]`、`inputs＝buf[:-1]`、`targets＝buf[1:]`、`view(-1, 1024)`。
- ドラフトの分母（`paper/paper_parts/v2/muonh.tex` 67行）：接線の信号‖G‖^T_S1＝‖G‖_S1−(b/a)ρ_ℓ|⟨ŵ,G⟩|‖ŵ‖_S1。13-1でt_l＝(b/a)ρ_ℓを1にする形を主にすることは承認済み（2026-10-27 21:06 EDT）。

## 2. 変えてはいけないもの【決定】
- 1節のファイル、`third_party/`の全体、既存のテスト（変えずに全部通る）、既存のledger・保存ファイル・W&Bのrun・結果のファイル。
- probeは学習の状態を変えない：
  - 始めに、modelのすべてのparameterの`p.grad`がNoneであることを確かめる。Noneでなければ走らせず、その点をinvalidとして記録する（学習の勾配を壊さないため）【提案】。
  - 終わりに（例外のときも）`zero_grad(set_to_none=True)`でNoneに戻す。
  - パラメータ、optimizerの状態、学習のdata loaderには触れない。乱数を使わない（テストを除く）。
  - probeの中の例外は捕まえて記録し、学習を止めない。

## 3. 記号（13-1の3節と同じ。違うところだけ書く）
- 小分け：連続したmb_seq系列のmicrobatchをk個まとめた、b＝mb_seq·k系列の小分けをR個。B_probe＝Rb系列。小分けの勾配g_j＝(小分けのlossの和の勾配)÷b、float64、m≤nに向ける（13-1と同じ）。
- 【提案】Rは偶数に限る（奇数ならValueError）。半分A＝小分け0〜R/2−1、B＝R/2〜R−1（13-1の`MuonHSums`と同じ分け方）。
- ŵ_l＝W_l/‖W_l‖_F（勾配を計算したときの重み）。ip_A,l＝⟨ŵ_l,Ḡ_A,l⟩、ip_B,l＝⟨ŵ_l,Ḡ_B,l⟩、ip_l＝⟨ŵ_l,Ḡ_l⟩、wn_l＝‖ŵ_l‖_S1。
- probeを学習のstep s（0から数える）の始めに走らせるなら、K＝s＋1（step sの更新でmomentumに入る勾配の数。13-1と同じ数え方）、LRの倍率はstep sのもの。組み込みは11-x。

## 4. 和の溜め込みとGram行列（(b)、クラス`MuonHSums2`）
- `MuonHSums2(shapes, R, b, gram="auto")`：13-1の`MuonHSums`と同じ量（shift、S_row、sum_a、sum_b、S_col）を溜める。jackknife用の小分けは持たない（Diiは出さない。決定の記録2節の1）。
- 列の側の計算の切り替え【提案】：
  - gram＝"auto"のとき、向きをそろえた形m×nで(R−1)·m＜nの行列（768×3072ではR＝2・4）は、S_colを溜めない。代わりにHelmertの対比y_k＝(Σ_{j<k}d_j−k·d_k)/√(k(k+1))（k＝1〜R−1、d_j＝g_j−shift）をfloat64で溜める。Σ_k y_k y_kᵀ＝Σ_j(d_j−d̄)(d_j−d̄)ᵀ（中心化した散らばり）。
  - "never"は全部の行列でS_col、"always"は全部の行列でHelmert（テスト用）。
- Helmertの行列のtr Ĉ_col^{1/2}：Y＝[y_1;…;y_{R−1}]（(R−1)m×n）、Gram＝YYᵀ（(R−1)m四方）の固有値λから、Σ√(max(λ,0)·b/(R−1))。tr Ĉ_col＝tr(Gram)·b/(R−1)。
- 固有値の最小÷最大の記録と、−1e-10を下回るときの`invalid`の印は13-1と同じ（Helmertの行列ではGramの固有値について）。どちらで計算したかを`col_method`（"direct"・"gram"）に書く。
- 理由：768×3072の行列の列の側は3072四方の固有値分解。Gramにすると、R＝2で768四方、R＝4で2,304四方になり、小分けごとの3072四方の積の足し込みもなくなる。

## 5. 行列ごとの値と合成（関数`matrix_values2`・`composite2`）
入力：`MuonHSums2`、各行列の重みW_l（読むだけ）、β、K、names。
1. 行列ごと：rho_row、rho_col（4節）、nu＝min(rho_row, rho_col)、eig_ratio_row・eig_ratio_col、invalid、tr_row、tr_col、D0＝‖Ḡ_l‖_S1、Di（13-1と同じ式）、ip_A、ip_B、ip、wn、frob_sq、c（13-1の`scale_c`）、col_method。
   - 同じ形の行列の固有値・特異値は、まとめて（batched）計算してよい（値が1行列ずつの計算と同じことをテストで確かめる）。
2. 合成（決定の記録4節2、Q4の8.7節2）：
   - N＝Σ_l c_l·nu_l、N_S1＝Σ_l rho_row,l。
   - 半径方向の項：rad_up,l＝√(max(ip_A,l·ip_B,l, 0))·wn_l、rad_lo,l＝|ip_l|·wn_l。
   - 分母の形4つ：
     - up＝Σ_l c_l(D0_l−rad_up,l)（主。段階2の幅の上側の端、段階3のAlgorithm 1）
     - lo＝Σ_l c_l(Di_l−rad_lo,l)（下側の端）
     - d0t0＝Σ_l c_l D0_l、dit0＝Σ_l c_l Di_l（半径方向の項なし）
   - 各形で𝔅_core＝N²/D²（D≤0なら`null`と理由"signal <= 0"）、𝔅_MuonH＝κ_w·𝔅_core（κ_w＝`kappa_nes(β, K)`）。系列とtoken（×1024）の両方。
   - 幅：𝔅_MuonH(lo)÷𝔅_MuonH(up)（両方あるとき）。半径方向の項の大きさ：Σc·rad_up÷Σc·D0、Σc·rad_lo÷Σc·Di。
   - 対照のS1（長沼ら。13-1と同じ定義、c_lなし、半径方向の項なし）：𝔅_S1,D0＝N_S1²/(Σ_l D0_l)²、𝔅_S1,Di＝N_S1²/(Σ_l Di_l)²。
   - 普通のGNSとその補正（13-1の4節4と同じ）。
   - invalid：13-1と同じ規則（どれかの行列の`invalid`、または計算の中の例外）。
3. 13-1とのつながり：同じ小分けから、13-1の`muonh_estimates`（jackknife＝False）と同じ値になること（テスト12節の3）：nu・rho・D0・Di・ip・wn、d0t0の𝔅＝13-1の`muonh["D0"]["t0"]`、dit0＝`muonh["Di"]["t0"]`、lo＝`muonh["Di"]["t1"]`、S1の2つ。

## 6. Algorithm 1の項（関数`alg1_terms2`、定数`PROBE_KEYS`）
- 推定量ごとの(n, m, note)：
  - muonh_up（主）、muonh_lo、muonh_d0t0、muonh_dit0：n＝κ_w·N²、m＝D²（D＞0のときだけ）。
  - s1_d0（対照の主）、s1_di：n＝N_S1²、m＝D²。
- 13-1の`Alg1Tracker`をそのまま使う（keys＝`PROBE_KEYS`）。規則（m≤0・lr_floor・invalid・nが有限でない）は13-1の7節と改定1のまま。

## 7. probeの勾配（関数`probe_grads`・`feed`・`feed_many`・`run_probe`）
- `probe_grads(model, params, inputs, targets, mb_seq)`（generator）：
  - inputs・targets（系列×1024）を、連続したmb_seq系列のmicrobatchに分ける。
  - 各microbatchで`loss＝model(x, y)`、`loss.backward()`、72行列の`p.grad`をfloat64に写し（lossは和なので、和の勾配）、`model.zero_grad(set_to_none=True)`、写しを返す。lossや勾配が有限でなければ例外。
  - 始めの確かめと終わりの処理は2節のとおり。
- `feed(sums, grads_iter, k, mb_seq)`：連続したk個のmicrobatchの勾配を足し、b＝k·mb_seqで割って`sums.add_group`に渡す。
- 【提案】`feed_many([(sums, k), ...], grads_iter, mb_seq)`：同じmicrobatchの勾配を、kの違う複数のsumsに渡す（13-3で、8系列の小分けのprobeと、64系列にまとめた参照を、同じbackwardから作るため）。sumsごとにRが決まっていて、足りないか余るときは例外。
- `run_probe(model, params, names, inputs, targets, *, mb_seq, k=1, weights, beta, K, gram="auto")`：`MuonHSums2`を作り、`probe_grads`と`feed`を通し、5節の値を返す。時間を分けて測る（GPUでは同期して）：forward・backward、写しと溜め込み、固有値・特異値の分解、合計（秒）。
- compileしたmodelに別の大きさ（例：8系列）を入れると、compileのやり直しが起きうる【推測：`dynamic=False`】。1回目の呼び出しかどうか（`first_call`）を時間と一緒に記録する。GPUでの確かめは段階0。
- 【提案】NSの入力の特異値の記録（13-1の5節）は、probeの経路には入れない。理由：probeの時点では、次の更新でNSに入る勾配（Nesterovで混ぜた勾配）がまだない。記録は学習の小分けの経路（11節の`record_train`）で行う。

## 8. probe用のデータ（決定の記録2節2）
- `header_tokens(path)`：ヘッダを確かめ（magic 20240520、version 1）、token数を返す。
- `reserved_shards(files, n=2)`：名前の順の最後のn個（0から数えた番号とパス）。
- `probe_blocks(reserved, seqs=8192, seq_len=1024)`：予約したshardを順に、先頭からseqs·seq_len tokensずつの区画に分けた一覧（区画i：ファイル、先頭の位置、shardの番号）。区画1つにseqs·seq_len＋1 tokensが要り、区画はshardをまたがない。
- `read_block(load_shard, block, seqs, seq_len)`：区画のtokenを読み、inputs（int32）・targets（int64）を(seqs, seq_len)で返す（学習と同じ作り方）。読んだseqs·seq_len＋1 tokensのSHA-256と、ファイル・位置・token数の記録も返す。load_shardは呼び出し側が渡す（学習のコードの写しの`_load_data_shard`）。
- `check_no_overlap(max_shards_used, first_reserved_index)`：学習が使うshardの数（計画したすべてのrunのshard_planの`shards_used`の最大）が、予約したshardの最初の番号以下でなければ例外（等しいのは可）。
- `assert_not_reserved(path, reserved)`：学習のdata loaderが開こうとするshardが予約したものなら例外。学習の写しに入れるのは11-x。
- 区画と推定点：推定点の番号m（9節、1から）に区画i＝m−1を使う。【提案】区画が足りなければ、その点は走らせずにinvalid（理由"no probe block"）とし、学習は続ける。投入の前に区画の数が足りることを確かめるのは11-xの事前登録。

## 9. token基準の間隔（決定の記録2節3）
- `EVAL_INTERVAL_TOKENS＝65_536_000`（TODO8の評価の間隔）。
- `estimate_due(tokens_before, tokens_after, interval)`：(tokens_before, tokens_after]に入るintervalの倍数の番号mを返す。なければNone、2つ以上なら例外。tokens_*は、あるstepの前と後の消費token数。推定はそのstepの後（次のstepの始め）に行う。
- `choose_interval(cost, budget_tokens, lr_mult_at, start_tokens, *, unit=65_536_000, max_overhead=0.10, n_min=10, lr_floor=0.1)`：
  - cost：batchごとの(1回の推定の秒, 学習のtoken/秒)。上乗せ(I)＝max_batch(秒×token/秒)÷I。
  - I_10＝unitの整数倍のうち、上乗せ≤max_overheadになる最小の値。
  - 有効な点の数n(I)＝#{m≥1：m·I≤budget_tokens、m·I≥start_tokens、lr_mult_at(m·I)≥lr_floor}。
  - n(I_10)≥n_minならI＝I_10（rule＝"overhead"）。そうでなければ、I_10からunitずつ下げて、最初にn(I)≥n_minになる値（rule＝"n_min"）。unitでも届かなければI＝unit（rule＝"unit_floor"、flagを立てる）。
  - 返す値：I、上乗せ(I)、n(I)、rule、I_10。1回の推定の秒は、段階0の実測（compileを含む1回目を除いた中央値）を呼び出し側が渡す。どのrunのbudgetとscheduleで決めるか（計画した段階3のrunのうち最も短いもの）は11-xの事前登録。

## 10. 段階2の幅（(c)、関数`level_ratio`・`level_width`）
- `level_ratio(points_x, points_base, form, eta_min=0.1)`：
  - points：11節の記録の行（`estimates`とLRの倍率を含む）の一覧。form：MuonHは"up"・"lo"（𝔅_MuonH）、S1は"s1_d0"・"s1_di"（𝔅_S1）。
  - 各水準で、LRの倍率≥eta_minかつ値がnullでない点の𝔅の算術平均。nullで除いた点の数も返す【提案】。
  - 比＝平均(水準x)÷平均(基準)。
- `level_width(points_x, points_base, eta_min=0.1)`：upとloの比を別々に出し、幅＝[min, max]。端を交差させない（upとloを混ぜた比を作らない）。
- どの点を渡すか（3.28までなど）は11-xの事前登録で決める。

## 11. 記録（クラス`ProbeRecorder`）
- `ProbeRecorder(out_dir, name)`：`<out_dir>/<name>.jsonl`を排他的に作る（既存のファイルを上書きしない）。【提案】probeは`cbs_probe.jsonl`、学習の小分けの記録は`cbs_train.jsonl`（13-1の`cbs.jsonl`とは別のファイル）。
- `record_probe(...)`：1点1行、kind＝"cbs_probe"。
  - 書く値：step、tokens、m（間隔の倍数の番号）、区画の記録（ファイル、位置、SHA-256）、B_probe（系列・token）、R、b、mb_seq、k、lr_mult、β、K、κ_w、κの定常値、5節の値（行列ごとを含む）、6節の項、`Alg1Tracker`の更新の結果、状態（ok・no_estimate・invalidと理由）、時間（7節の内訳、データの読み込み〔呼び出し側が渡す〕、合計、first_call）。
  - 例外は捕まえる（学習を止めない）。
- `collector_v2(params, n_microbatches, k=1, mb_seq=64, names=None, gram="auto")`：13-1の`GroupCollector`（method "muonh"、jackknife＝False）を作り、最初のmicrobatchの前に`sums`を`MuonHSums2`に差し替える。差し替えでの例外は、13-1と同じく集め方の失敗として記録する。
- `record_train(collector, tracker, *, step, tokens, lr_mult, weights, beta, K, ns_sources=None, ns_fn=None)`：`collector_v2`の和から5節・6節の値を出し、kind＝"cbs_train"で書く。NSの記録は13-1の`ns_stats_all`をそのまま使う。

## 12. テスト：`tests/test_cbs_probe.py`（CPU、float64、GPUなし、ネットワークなし）
1. 手計算（R＝4、乱数の小さな行列、2つの形のうち1つは転置される形）：5節の行列ごとの値と合成（up・lo・d0t0・dit0、rad、幅、S1、普通のGNS）を、式をテストの中に直接書いて計算した値と1e-12の相対差で一致させる。
2. Helmert：Σy yᵀが中心化した散らばりと1e-12で一致。gram＝"always"と"never"で、rho_col・tr_colが一致（R＝2・4・6）。"auto"の選び方が(R−1)·m＜nの境目で正しい。
3. 13-1とのつながり（5節3）。
4. 単位：既知のΣから作った1系列ずつの勾配で、b＝8（mb_seq＝8、k＝1）とb＝64（mb_seq＝8、k＝8）の両方で、Rを大きくするとĈがΣに近づく（bの誤りを捕まえる）。`feed_many`で同じ勾配から作った2つのsumsが、別々に作ったsumsと一致する。
5. `probe_grads`・`run_probe`（小さなモデル、CPU）：
   - microbatchごとに別々に計算した勾配と1e-12で一致する。
   - 始めにどれかの`p.grad`がNoneでなければ走らせず、`p.grad`は変わらない。
   - 終わりにすべての`p.grad`がNone（例外のときも）。
   - probeの前後で、パラメータがビット単位で同じ。
   - probeを挟んだ学習と挟まない学習（数step、optimizerあり）で、パラメータとoptimizerの状態がビット単位で同じ。
6. Algorithm 1：6節の項と、`Alg1Tracker`の規則（upがnullの点は推定なしで、N・Mとbatchの候補が前のまま）。
7. データ：作り物のshard（ヘッダは学習と同じ形）で、`reserved_shards`、区画がshardをまたがないこと、区画の数、`read_block`の系列が学習の作り方（`buf[:-1]`・`buf[1:]`）と同じこと、SHA-256、`check_no_overlap`（等しいのは可、1多いと例外）、`assert_not_reserved`、区画が足りないときのinvalid。
8. 間隔：`estimate_due`の境目（ちょうど倍数、2つまたぐと例外）、`choose_interval`の3つのruleそれぞれの例、上乗せの式。
9. 幅：`level_ratio`・`level_width`の、eta_minでの除外、nullの数、端を交差させないこと。
10. 記録：`ProbeRecorder`が排他的にファイルを作ること、例外のときにinvalidと理由を書いて例外を出さないこと、時間の内訳のkey。`collector_v2`を使った学習のループ（13-1のテスト4と同じ小さなモデル）で、パラメータと`p.grad`がビット単位で変わらないこと。
11. batchedの固有値・特異値を使う場合、1行列ずつの計算と一致すること。
12. SHA-256：1節の9つのファイル。13-1のテストを含む既存のテストが、変えずに全部通る。

## 13. しないこと
- 1節のファイル・`third_party/`の変更、学習の写しの作成と組み込み、保存点からのprobeのjob、4.2のjob、ジョブの投入、W&Bの書き込み。
- 決定の記録とQ4の8.7節にない推定量や形の追加（必要と思ったら報告に書く）。

## 14. 報告（チャットに出す）
1. 変えたファイルの一覧（パスと行数の増減）。
2. `pytest`の出力の全文。
3. 1節の9つのSHA-256（`sha256sum`）と、`git diff 18f9e4e -- scripts/track3_sweep36_tuned.py scripts/track3_sweep_common.py scripts/track3_tuned_hparams.py scripts/track3_gns_probe.py scripts/track3_cbs_estimators.py tests/test_cbs_estimators.py third_party/`が空であること。
4. `scripts/track3_cbs_probe.py`の4〜7節と10節の部分の全文。
5. specと違う実装にした点、spec外で判断した点（なければ「なし」）。
6. CPUのテストでは確かめられないこと（GPUでの時間とメモリ、compileのやり直し、bf16の勾配、8系列のmicrobatchの効率、Helmertの数値の精度など）。
7. `git status`と`git diff --stat main`。

## 15. 作業の順序と受け入れ条件
1. ブランチ`feat/13-2-cbs-probe`を`main`（`18f9e4e`）から作る。このspecは作業ツリーに置いてある（まだcommitされていない）ので、そのまま含める。未追跡の`experiments/exp03_track3_baseline/todo/todo4.md`・`todo5.md`・`specs/exp03/10-4_repro37_19.md`は含めない。
2. 4〜11節を実装し、12節のテストを書く。
3. 受け入れ条件：テストがすべて通る。1節のファイルが変わっていない。既存のテストが変えずに通る。14節の報告。
4. commit・merge・pushはしない（チャットのレビューの後に、ユーザーが行う）。変更はブランチの作業ツリーに置いたままにする。
- 運用（ユーザーが行う。実装しない）：mergeの後、Bridges-2の作業ツリーでのpullは、その作業ツリーでjobが走っていないときだけ（CLAUDE.md 3節）。13-2は新しいファイルだけなので、既存のjobの挙動は変わらない。

## 改定1（2026-10-28 02:0x EDT、ユーザー決定。実装中の質問を受けて）：段階2の平均から除く点
- 決定：`level_ratio`の各水準の平均では、行の状態（status）が"invalid"の点を、値（𝔅）がnullでなくても除く。13-1の改定1（invalidの点の値は数値として信頼できないので、Algorithm 1のEMAに入れない）と同じ扱い。
- 数え方：1つの点は、最初に当てはまった理由で1回だけ数える。順番は、LRの倍率がeta_min未満（n_below_eta_min）→ invalid（n_invalid）→ 使う形の値がnull（n_null）。残りの点の𝔅の算術平均をその水準の平均とし、平均に入れた数（n）も返す。どちらかの水準で平均が作れなければ、比はnull（例外にしない）。
- 状態が"no_estimate"の点は、この規則では除かない（Algorithm 1の規則〔lr_floor、m≤0〕から付く状態で、段階2ではLRの倍率と値のnullで足りるため）。
- 理由：段階2（水準間の比）と段階3（Algorithm 1）で、信頼できない点の扱いをそろえる。規則は結果を見る前（実装中）に決めた。
- テスト（12節の9に足す）：invalidで値がnullでない点が平均から除かれ、n_invalidに数えられること。nullの点がn_nullに数えられ、n_invalidと重ならないこと。
