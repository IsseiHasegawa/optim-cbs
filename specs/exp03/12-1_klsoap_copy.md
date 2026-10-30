# spec 12-1：流れK（KL-SOAP-H）の学習の写し（#19のbatch別の写し、設定の表、学習の中の記録、最小の組の保存、決定8の合成）

- 作成：2026-10-30（流れKのチャットのClaude）。下書き1（04:2x EDT）→確定（04:3x EDT）：このspecの【提案】（下の一覧）を、ユーザーが2026-10-30 04:27 EDTにすべて承認した（「全ての推薦を承認」）。【提案】は残っていない。
- 承認した推薦：(1) 閉じたまま確かめる道具と`closed.tgz`はspec 12-2に入れ、このspecは閉じるファイルの区別（6.8）だけを決める（決定の文書の「未決」と引き継ぎ4節の食い違いの解き方）。(2) 16塊のjackknifeの作り方とCPUのテストはこのspecに入れる（改定R6に従う。jobは保存点からのprobeのspec）。(3) 保存点のval lossは、保存点のstepを評価の点に足して学習の中で出す（R8）。(4) c_l＝p_norm／max(u_norm, 1e-10)で、p_norm・u_normは写しの`scale_invariant_update_`の値そのもの（6.6の記録の形を含む）。(5) 学習の小分けの記録の点は、probeと同じ格子（65,536,000 tokensごと）、k＝1。(6) 1Mの`matrix_lr`は0.0254558。(7) 256Kの行は`INTERP`の`dang_interp`、6桁。(8) gradの行の`update_norm`は閉じる。(9) 環境変数の接頭は`KLSOAPH_`。(10) 決定8の(C)の比は`ip_g·ip_pg/sig_l`（生の値も記録）。
- 読んだもの：soap-cbs main `456a475`、Modded-NanoGPT `4ea6b93`の#19（`third_party/modded_nanogpt/track3_19_klsoap_h.py`、取り込み済み）、Dangら arXiv 2610.08975v2（PDF、Table 13・14・19〜22）、Dangら `dangxingyu/batch-size-scaling` `be3822d`（`llm/src/bsz_lm/optimizers.py`、`llm/configs/protocol.yaml`。2026-10-30 04:1x EDTに内蔵のブラウザで読んだ）、流れMのspec 11-1・11-2とそのコード（形を写すため。流れMの結果は読んでいない）。
- 決めたことの記録（claude.aiのプロジェクトの資料）：`claude/streamK_decisions_2026-10-29.md`（流れKの決定1〜8と末尾の改定R1〜R8。本文と改定が食い違うときは改定が優先）、`claude/streamK_scope_decision_2026-10-29.md`（2つの流れのあいだの決まり1〜12）。事前登録：`experiments/exp03_track3_baseline/todo/todo10.md`（main `456a475`）。
- ブランチ：`feat/12-1-klsoap-copy`（`origin/main` `456a475`から）。作業ツリーは`~/Documents/soap-cbs-klsoap`だけ。`~/Documents/soap-cbs`（流れM）と`~/Documents/soap-cbs-c3`（流れMの`main`）には触らない。
- このspecと決定の記録・todo10・CLAUDE.mdが食い違ったら、実装を止めてチャットで聞く（CLAUDE.md 1節）。
- ラベル：CLAUDE.md 4.3。

## 0. 目的と範囲
- 目的：KL-SOAP-H（Track 3の記録#19）を、batchと設定を変えて走らせ、決めたrunでは学習の中で(1)8,192系列のprobe、(2)学習の小分けの記録、(3)72行列の更新の大きさ（`scale_invariant_update_`の中の`u_norm`）、(4)流れKの決定8の合成をとり、決めたstepで最小の組（流れKの決定5）を保存する、学習の写しを作る。段階0と段階2の固定batchのrunは、すべてこの写しで走らせる。
- 作るもの（どれも新しいファイル）：
  1. 設定の表`scripts/track3_klsoap_hparams.py`（3節）。
  2. 決定8の合成と、保存点からのprobeに使う部品`scripts/track3_klsoap_composite.py`（5節）。
  3. 学習の中の記録の部品`scripts/track3_sweep19_cbs.py`（6節）。
  4. 学習の写し`scripts/track3_sweep19_tuned.py`（4節）。
  5. CPUのテスト`tests/test_sweep19.py`（9節）。
- 範囲に入らないもの（spec 12-2以降）：jobのsbatch・submit・ledger・W&B・判定、閉じたまま確かめる道具（流れMの`track3_muonh_blind_check.py`にあたるもの）と`closed.tgz`、決定論の確かめのjob（段階0のrun 3）とつながりの計算し直し、CLAUDE.mdの命名の例外と作業ツリーの行、todo10の段階0の節、保存点からのprobeのjob（段階2のH1・H2の推定）、段階2の水準とLRの行、適応batch。共有の3つのファイルの変更。ジョブの投入。

## 1. 前提とする事実【照合済 2026-10-30、main `456a475`】
### 1.1 #19
- `third_party/modded_nanogpt/track3_19_klsoap_h.py`：487行、SHA-256 `a3128b821d31f2ec22151ecd6312523f88a2bb4df35f6c18457cd546126f4d08`（spec 10-1で取り込み、6本のlogのコードの部分と一致）。
- コードの形（行番号は#19）：10〜11行で自分を読む。39〜52行のdata loader（43行`file_iter = iter(files)`、46〜47行でshardの残りを捨てて次を読む）。144行でembedだけbf16、ほかはfloat32。156行でlossは和。163〜168行`scale_invariant_update_`（`p_norm = param.norm()`、`u_norm = update.norm()`、`param − lr·update·p_norm/clamp(u_norm, 1e-10)`の後にノルムをp_normに戻す）。196〜215行の状態の初期化（`step`＝0、`GG`、`Q`〔eigh、179・181行〕、`eigen_sqrt_inv`〔init_factor 0.1〕、`exp_avg`・`exp_avg_sq`＝0）。250〜258行`refresh_klsoap_basis_`（QR、255行。exp_avgを新しい基底に移す）。261〜266行`klsoap_direction`（exp_avg_sqに今の勾配を足してから`exp_avg/(√exp_avg_sq＋eps)`）。269〜303行`KLSOAPH`（275行でparamsを大きさの降順に並べ替え、既定lr 0.018・β1 0.95・β2 0.9・shampoo_beta 0.9・eps 1e-8・precondition_frequency 1。293〜296行：状態が空なら初期化だけして更新しない。298〜302行：方向→前処理の更新→基底の作り直し→`scale_invariant_update_`）。338〜341行のseed（環境変数`KL_SOAP_SEED`、既定1）。343〜345行`val_tokens`・`batch_size`・`mbs`。349行`model.compile(dynamic=False)`。362行`train_steps = 3125`、363行の設定の表示（文字列に値が直接書いてある）。365〜381行の初期化。392〜399行のoptimizer（補助AdamW lr 0.3・1/320・0.01、betas (0.8, 0.95)、eps 1e-10、wd 0、fused。KLSOAPHは4つ：qkv、mlp.fc、attn.proj、mlp.proj、lr 0.018のほかは既定）。408〜412行のcooldown_frac（行列1.0、補助0.4）。414〜424行`set_hparams`。442〜443行の評価の条件（125 stepごと、最後の10%は25 stepごと、と最後）。469〜481行の学習の部分（microbatchのbackward、`all_reduce`、`set_hparams`、`opt.step()`、`zero_grad(set_to_none=True)`）。
- 1回目の`opt.step()`（loopのstep 0）は状態を作るだけで、行列を動かさない。loopのstep t（t≥1）の`opt.step()`の前の状態の`step`はt−1で、13-1の`klsoap_state_copy`のK（`step`＋1）はtになる。
### 1.2 Dangらの実装（`be3822d`）と#19の違い【照合済：コード】
- KL-SOAPの方向のεは1e-8で固定（`optimizers.py` 216行）。#19も1e-8。DangらのPDFの表はεを省く（F.3「The tables omit ϵ」）。
- 初期化の係数0.1（99行）、毎stepの前処理の更新と基底の作り直し（218〜219行）、1回目は状態を作るだけ（207〜209行）、HyperBallの写像（54〜62行）は#19と同じ形。
- 補助AdamWはeps 1e-10、fused（362〜371行）。HyperBallのrunは行列も補助もWDなし（PDF 67ページ「These configurations use no matrix or auxiliary weight decay」）。
- `protocol.yaml`の`H/klsoap`：行列のcooldownは学習全体（1.0）、warmupなし（行列・補助とも）。
- 違い（記録だけ。写しは#19の形のまま）：Dangらは行列を形ごとのgroupで1つのoptimizerにまとめ、`precision: bfloat16`・`gpus_per_case: 8`。#19は種類ごとに4つのoptimizer。1枚のGPUでは行列ごとの計算は独立で、順序は結果に効かない【推論】。
### 1.3 共有の部品（変えずにimportする）
- `scripts/track3_sweep_common.py`（`a2b14eda…31a3a`）：`load_config`（`SWEEP_*`、未知はSystemExit）、`shard_plan`、`data_position`、`eval_steps`・`record_steps`、`Recorder`（eval・lr・grad・saveの行、`save`はmodelとすべてのoptimizerの`state_dict`を書く＝すべての状態）、`sha256_file`、`now_text`。
- `scripts/track3_cbs_estimators.py`（`ca8270a9…8551`）：`KLSums`（179〜210行。Qをfloat64で写し、回転した勾配の和とずらしつきの2乗和を持つ。塊ごとの和は持たない）、`klsoap_state_copy`（212〜218行。状態が空ならNone）、`GroupCollector(method="klsoap_h")`（237〜318行）、`klsoap_estimates`（487〜505行。行列ごとのnum・sig・num_I・sig_I・num_E・sig_E）、`klsoap_composite`（508〜525行。重みなしの和）、`kappa_ema`・`kappa_ema_stationary`、`seq_tok`、`Alg1Tracker`、`KLSOAP_KEYS`。注：`klsoap_state_copies`（221〜234行）は`opt.state[p]`と書くので、`opt.state`（defaultdict）に空の項目を作りうる。流れKは使わない（6.5）。
- `scripts/track3_cbs_probe.py`（`70503978…1881`）：`probe_grads`（302〜339行）、`feed`、`probe_data`、`read_block`、`reserved_shards`、`probe_blocks`、`check_no_overlap`、`assert_not_reserved`、`estimate_due`、`header_tokens`、`EVAL_INTERVAL_TOKENS`＝65,536,000、`PROBE_SEQS`＝8,192、`PROBE_MB_SEQ`＝8。`ProbeRecorder.record_probe`・`record_train`はMuonHの計算なので使わない。
- `KLSums`は`feed`にそのまま渡せる（`R`・`b`・`count`・`add_group`を持つ）【照合済：コード】。
### 1.4 データ
- trainのshardは103個（名前の順で0〜102番）。予約は流れMと同じ95〜102番（83区画）。流れKの学習が使えるのは0〜94番（流れKの決定4の1、2つの流れのあいだの決まり8）。

## 2. 変えてはいけないもの【決定】
- 共有の3つのファイル（`scripts/track3_cbs_estimators.py`、`scripts/track3_cbs_probe.py`、`scripts/track3_sweep_common.py`。2つの流れのあいだの決まり3、11/7ごろまで）。
- 流れMのファイルすべて（`scripts/track3_sweep37_*.py`、`scripts/track3_muonh_*.py`、`tests/test_sweep37.py`、`tests/test_todo9_*.py`、`experiments/exp03_track3_baseline/todo9*`など）。
- `third_party/`の全体、ほかの既存のscripts・sbatch・tests（変えずに全部通る）、既存のledger・保存ファイル・W&Bのrun・結果のファイル。
- 写しの中の、#19のモデル（59〜156行）、optimizerの関数とclass（171〜303行。例外は4節のD3の1行）、初期化（365〜381行）、`set_hparams`の本体、seedの行（338〜341行）、学習の部分の順序（forward、backward、`all_reduce`、`set_hparams`、`opt.step()`、`zero_grad`）。4節の差のほかは#19と1バイトも違わない。

## 3. 設定の表：`scripts/track3_klsoap_hparams.py`（データだけ、標準ライブラリだけ）
- 流れMの`track3_muonh_hparams.py`と同じ形。`Hparams`（NamedTuple）：`matrix_lr`、`matrix_beta1`、`matrix_beta2`、`shampoo_beta`、`matrix_eps`、`adam_lr_embed`、`adam_lr_head`、`adam_lr_scalar`、`adam_beta1`、`adam_beta2`、`adam_eps`、`adam_wd`、`aux_cooldown_frac`、`matrix_cooldown_frac`、`ref_steps`、`ref_val_loss`、`ref_val_loss_alt`。
- 値は下の表の桁のまま書き、ここで計算しない。行ごとのコメントに出所を書く。`precondition_frequency`は表に入れない（#19の既定1のまま。Dangらも毎step）。
- `TABLE`（Dangらの値と#19の値）：

| setting | batch tokens | matrix_lr | matrix_beta1 | matrix_beta2 | shampoo_beta | matrix_eps | adam_lr embed／head／scalar | adam_beta1 | adam_beta2 | adam_eps | adam_wd | aux_cooldown | matrix_cooldown | ref_steps | ref_val_loss | ref_val_loss_alt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dang | 131072 | 0.009 | 0.9292893218813453 | 0.974 | 0.94801 | 1e-8 | 0.3／0.003125／0.01 | 0.43431 | 0.99363 | 1e-10 | 0.0 | 0.4 | 1.0 | 13000 | 3.2585 | 3.25728 |
| dang | 524288 | 0.018 | 0.9292893218813453 | 0.85858 | 0.9 | 1e-8 | 0.6／0.00625／0.02 | 0.8 | 0.975 | 1e-10 | 0.0 | 0.8 | 1.0 | 3250 | 3.2707 | 3.26964 |
| dang | 1048576 | 0.0254558 | 0.9292893218813453 | 0.86565 | 0.86565 | 1e-8 | 0.6／0.00625／0.02 | 0.8 | 0.95125 | 1e-10 | 0.0 | 0.6 | 1.0 | 1625 | 3.2962 | 3.29536 |
| dang | 2097152 | 0.036 | 0.9292893218813453 | 0.6561 | 0.87841 | 1e-8 | 0.6／0.00625／0.02 | 0.8 | 0.90725 | 1e-10 | 0.0 | 0.6 | 1.0 | 813 | 3.3505 | 3.35062 |
| rec19 | 524288 | 0.018 | 0.95 | 0.9 | 0.9 | 1e-8 | 0.3／0.003125／0.01 | 0.8 | 0.95 | 1e-10 | 0.0 | 0.4 | 1.0 | 3125 | 3.2780033 | None |

- `INTERP`（私たちが作った行。Dangらの値ではない。`ref_val_loss`・`ref_val_loss_alt`はNone）【決定2の値、置き場所は【決定 2026-10-30 04:27 EDT、ユーザー】】：

| setting | batch tokens | matrix_lr | matrix_beta1 | matrix_beta2 | shampoo_beta | matrix_eps | adam_lr embed／head／scalar | adam_beta1 | adam_beta2 | adam_eps | adam_wd | aux_cooldown | matrix_cooldown | ref_steps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dang_interp | 262144 | 0.0127279 | 0.9292893218813453 | 0.939362 | 0.927896 | 1e-8 | 0.424264／0.00441942／0.0141421 | 0.663640 | 0.987381 | 1e-10 | 0.0 | 0.6 | 1.0 | 6500 |

- 出所：
  - dang：Dangら arXiv 2610.08975v2のTable 19〜22の中心の行（5桁、`matrix_beta2`・`shampoo_beta`・`adam_beta1`・`adam_beta2`・`adam_lr_embed`・`aux_cooldown_frac`。流れKの決定1）、Table 14（head・scalarのLR、3桁）、`ref_val_loss`はTable 13（4桁）、`ref_val_loss_alt`はTable 19〜22の中心の行。head・scalarの1/4×の0.003125・0.01は、embedと同じ倍率0.5で復元（Table 14の0.00313・0.01と表示の桁で一致。流れMと同じ）。`matrix_beta1`は1−0.05√2の正確な値（流れKの決定3。Dangらの表示0.92929）。`matrix_lr`の1Mは0.018×√2を7桁で書いた値【決定 2026-10-30 04:27 EDT、ユーザー：表示の0.025456ではなく、流れMの表と同じ√κの値。差は相対8×10⁻⁵】、2Mの0.036は0.018×2。`matrix_eps`はDangらのコード（`optimizers.py` 216行）と#19。`adam_eps`はDangらのコード（369行）と#19。`adam_wd`・WDなしはPDF 67ページ。`matrix_cooldown_frac`は`protocol.yaml`の`H/klsoap`。`ref_steps`はDangらのceil(1,703,936,000/B)（`protocol.yaml`の`token_horizon`）。
  - rec19：#19のコード（392〜412行。`adam_lr_head`の0.003125は1/320）。`ref_val_loss`は公開の6本のstep 3,125の平均3.2780033（丸めない値、`experiments/archive_2026-10/todo5.md` 25行、logから計算）。
  - dang_interp：流れKの決定2（Dangらの1/4×と1×の行の対数の中点、係数は1−βの対数の中点、補助のcooldownだけ算術の中点）。6桁で書く【決定 2026-10-30 04:27 EDT、ユーザー：流れMの`dang_interp`と同じ桁】。表の値は、2026-10-30 04:1x EDTにチャットのClaudeが式から計算し直し、決定2の表とすべて一致した。
- 段階2の水準（β1の0.9・1−0.05/√2）とLRの3点は、段階2のspecで新しいsettingとして足す（この表と写しは変えない）。
- `hparams(setting, batch_tokens)`：`TABLE`、次に`INTERP`を読む。settingかbatchがなければSystemExit（何も作る前に止まる）。
- `save_steps(K)`：ceil(K×j/8)（j＝1〜8、整数で）。`track3_tuned_hparams.save_steps`・`track3_muonh_hparams.save_steps`と同じ値になること（テスト）。

## 4. 学習の写し：`scripts/track3_sweep19_tuned.py`
- `third_party/modded_nanogpt/track3_19_klsoap_h.py`の写しに、次の差だけを入れる。docstringの先頭に、この写しがどのspecのものか、#19とどこが違うかを書き足してよい（足すだけ）。
  - D1（imports）：`import json`。`sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))`、`import track3_sweep_common as sweep`、`import track3_klsoap_hparams`、`import track3_sweep19_cbs as cbs`。
  - D2（data loader、43行）：`file_iter = iter(files)`を`file_iter = iter(cbs.guard_train_files(files))`にする（6.2）。data loaderのほかの行と`_load_data_shard`は変えない。
  - D3（`scale_invariant_update_`、166行の後に1行）：`cbs.UNORM.add(param, p_norm, u_norm)`。`UNORM`が記録の点でないときは何もしない（6.6）。ほかの行は変えない。
  - D4（設定、343行の前）：`cfg = sweep.load_config()`、`kcfg = cbs.load_config()`、`hp = track3_klsoap_hparams.hparams(kcfg.setting, cfg.batch_tokens)`、`print0(sweep.config_line(cfg))`、`print0(cbs.config_line(kcfg))`。
  - D5（batch、344行）：`batch_size = cfg.batch_tokens`。`mbs`の行の後に`plan = sweep.shard_plan("data/fineweb10B/fineweb_train_*.bin", batch_size, cfg.train_steps)`と`res = cbs.reserved(plan)`（valのデータを読む前、modelを作る前に止まる）。
  - D6（362〜363行）：`train_steps = cfg.train_steps`。363行の表示を、実際の値（setting、batch、K、表の行の全欄）を1行で出す`print0`にする。
  - D7（392〜399行）：補助AdamWのlr・betas・eps・weight_decayを表の値に、4つの`KLSOAPH(..., lr=hp.matrix_lr, beta1=hp.matrix_beta1, beta2=hp.matrix_beta2, shampoo_beta=hp.shampoo_beta, eps=hp.matrix_eps)`にする。groupの作り方・paramsの集め方・`fused=True`・`precondition_frequency`（既定1）は変えない。
  - D8（408〜412行）：KLSOAPHのgroupの`cooldown_frac`を`hp.matrix_cooldown_frac`、補助のgroupを`hp.aux_cooldown_frac`にする。
  - D9（`set_hparams`の後）：流れMの写しと同じ`eval_steps`・`record_steps`・`rec = sweep.Recorder(...)`・`save_steps = sweep.save_steps(cfg, train_steps)`。`val_steps = sorted(set(eval_steps) | save_steps)`【決定 2026-10-30 04:27 EDT、ユーザー：保存点でval lossを計算する。R8】。`hparams.json`（setting、表の行、表のファイルとSHA-256、`track3_sweep19_cbs.py`と`track3_klsoap_composite.py`のSHA-256、`KLSOAPH_*`の設定、optimizerごと・groupごとのlr・initial_lr・weight_decay・betas・eps・beta1・beta2・shampoo_beta・precondition_frequency・cooldown_frac）。続けて`hooks = cbs.Hooks(kcfg, model, optimizers, batch_size, train_steps, eval_steps, save_steps, plan, res, out=cfg.out, save_dir=cfg.save_dir, print0=print0, load_shard=_load_data_shard)`（6節。点が区画より多いなどの誤りは、学習の前にSystemExit）。
  - D10（442〜443行）：評価の条件を`if step in val_steps:`にし（`val_step_freq`の行は消す）、`print0`の後に`rec.eval(step, val_loss, training_time)`。
  - D11（評価の部分の後、`if step == train_steps: break`の前）：`if step in save_steps:`で、`torch.cuda.synchronize()`、`ts = time.perf_counter()`、`hooks.save(step, rec)`（6.7。`KLSOAPH_SAVE`で最小の組・すべての状態・両方を書く）、`torch.cuda.synchronize()`、`t0 += time.perf_counter() - ts`（保存のあいだ時計を止める）。
  - D12（`break`の後、`next(train_loader)`の前）：`hooks.before_step(step)`（probeの点ならprobe。6.4）。
  - D13（学習の部分）：`log_this = step in record_steps`。`hooks.begin_microbatches(step, len(inputs) // mbs, inputs, targets)`。microbatchのloopを`loss = model(...)`、`loss.backward()`、`if log_this: rec.microbatch(i, loss)`、`hooks.after_microbatch(i)`にする。`all_reduce`の後に`if log_this: rec.full_batch(step)`と`hooks.before_opt_step(step)`。`set_hparams(step)`の後に`rec.lr(step)`。optimizerのloopの後に`hooks.after_opt_step(step)`と`if log_this: rec.after_step(step)`。
  - D14（loopの後、`dist.destroy_process_group()`の前）：`rec.finish()`と`hooks.finish()`。
- 確かめ（9節のテスト）：#19との差の行が、上のD1〜D14（とdocstringへの書き足し）だけであること。

## 5. 決定8の合成と保存点からのprobeの部品：`scripts/track3_klsoap_composite.py`（torchと標準ライブラリ、`track3_cbs_estimators`だけをimport）
### 5.1 c_lと重み（流れKの決定8、改定3〜6）
- `c_l = p_norm_l / max(u_norm_l, 1e-10)`。p_normとu_normは、点の状態を使う最初の`opt.step()`で写しの`scale_invariant_update_`が計算した値そのもの（6.6で記録したfloat32の値をfloat64にしたもの）。分母の1e-10は#19の`torch.clamp(u_norm, min=eps)`（eps＝1e-10）と同じで、c_lは実際の1歩の倍率に一致する【決定 2026-10-30 04:27 EDT、ユーザー】。
- 重みw_l：主はc_l²。記述の変種は`R_l/‖U_l‖_F²`（R_l＝p_norm_l）。重みなし（全部1）は13-1の`klsoap_composite`と同じ値になる。
### 5.2 `weighted_composite(mats, weights, R, b)`
- 入力：13-1の`klsoap_estimates`の`matrices`（72行列、行列ごとの`num`・`sig`・`num_I`・`sig_I`・`num_E`・`sig_E`・`step`・`beta1`）と、同じ順のw_l。
- 変種P・I・E（H＝P、H＝I、H＝P²）ごとに：num＝Σw_l·num_l、sig＝Σw_l·sig_l、m＝sig−num/B（B＝R·b、系列）、𝔅＝num/m（m≤0ならNoneと、流れMの決定70の扱いのための印`signal <= 0`）、K1＝κ₁·𝔅。κ₁は`kappa_ema(beta1, K)`（有限K、K＝`step`＋1）と`kappa_ema_stationary(beta1)`の両方で出す。単位は系列とtoken（`seq_tok`）。
- Algorithm 1の項（流れKの決定8の「段階3のAlgorithm 1の入力」）：`klsoap_K1`はn＝κ₁·Σw_l·num_l、m＝上のm（Pの変種）。`klsoap_PP`はn＝Σw_l·num_l、m＝同じ。`Alg1Tracker`に渡す形（13-1の`alg1_terms`と同じ）。
- 72行列でないとき、行列のあいだでβ1かstepが違うときはinvalidと理由（13-1と同じ）。補助のAdamWのparameterは入れない（改定4）。
### 5.3 記述（判定に使わない。決定8の(A)・(C)、改定6）
- `describe_weights(names, c)`：c_lの最大÷最小、行列の種類（`attn.q`・`attn.k`・`attn.v`・`attn.proj`・`mlp.fc`・`mlp.proj`）ごとの中央値。
- `radial_terms(sums, states, weights_W)`（probeと学習の小分けの計算の中で呼ぶ）：行列ごとに、Ŵ_l＝W_l/‖W_l‖_F（float64）を回転した基底へ移したŴ_rot＝Q_LᵀŴ_lQ_R（Qは`KLSums`のfloat64の写し）、h̄＝`sum_h`/R、d＝√v̄＋eps（`klsoap_estimates`と同じ）から、`ip_g`＝⟨Ŵ_rot, h̄⟩（＝⟨Ŵ_l, ḡ_l⟩）と`ip_pg`＝⟨Ŵ_rot, h̄/d⟩（＝⟨Ŵ_l, P_l⁻¹ḡ_l⟩）。生の値を記録し、比`ip_g·ip_pg/sig_l`も並べる【決定 2026-10-30 04:27 EDT、ユーザー：決定8の「信号の項との比」の具体の形。生の値があるので後で別の比も計算できる】。W_lは点の重み（probeではstep tの始め、学習の小分けでは`opt.step()`の前で、どちらもまだ動いていない）。
### 5.4 塊ごとの和（保存点からのprobeの16塊のjackknife。改定R6）【決定 2026-10-30 04:27 EDT、ユーザー：作り方をこのspecで決め、CPUのテストまで。jobは保存点からのprobeのspec】
- `KLBlockSums(states, R, b, n_blocks)`：Qの写し（float64）は1つを共有する。ずらしは全体で1つ（最初の小分けのh_0）にし、塊ごとに`sum_h`と`sq_h`（そのずらしからの2乗和）だけを持つ。小分けjは塊⌊j/(R/n_blocks)⌋に入る（R＝1,024、n_blocks＝16なら塊ごとに64の小分け）。
- `merged()`：全体の`KLSums`と同じ形（`sum_h`＝Σ塊、`sq_h`＝Σ塊、`shift`、`count`＝R）を返す。ずらしが共通なので、2乗和は足すだけで正確に合う。
- `leave_out(k)`：塊kを除いた`KLSums`と同じ形（R′＝R−R/n_blocks、`sum_h`・`sq_h`は全体から塊kを引く）。`klsoap_estimates`にそのまま渡せる。
- メモリの目安【計算：72行列のparameter数84,934,656、float64】：共有のQ 2.38 GB、ずらし0.68 GB、塊ごとに1.36 GB×16＝21.7 GB、合わせて約24.8 GB（塊ごとにずらしも持つ形の約33 GBより小さい）。
- 理由：`KLSums`は塊ごとの和を持たず、共有のファイルは変えられない（2つの流れのあいだの決まり3）。塊を別々の`KLSums`にするとずらしが塊ごとに違い、合わせるにはずらしの補正が要る。共通のずらしなら合わせ方が足し算だけになり、テストで正確に確かめられる。

## 6. 学習の中の記録の部品：`scripts/track3_sweep19_cbs.py`
- torchと標準ライブラリ、`track3_cbs_probe`、`track3_cbs_estimators`、`track3_sweep_common`、`track3_klsoap_composite`だけをimportする（学習のコードはimportしない）。どの関数も学習の状態を変えない（`p.grad`・parameter・optimizerの状態は読むだけ、乱数を使わない、`opt.state`は`.get`で読む）。例外は記録して学習を続ける（設定の誤りだけは学習の前にSystemExit）。
### 6.1 設定（環境変数、接頭`KLSOAPH_`）【決定 2026-10-30 04:27 EDT、ユーザー：#19の`KL_SOAP_SEED`と区別するため`KL_SOAP_`にしない】
- 未知の`KLSOAPH_*`はSystemExit。
  - `KLSOAPH_SETTING`（必須）：表のsettingの名前（`dang`、`dang_interp`、`rec19`）。
  - `KLSOAPH_PROBE`：`off`（既定）、`grid`、`steps`。8,192系列のprobe。
  - `KLSOAPH_TRAIN_CBS`：`off`（既定）、`grid`、`steps`。学習の小分けの記録。
  - `KLSOAPH_CBS_STEPS`：コンマ区切りの昇順の正の整数（上の2つのどちらかが`steps`のとき必須、そうでなければ拒む）。各値は1〜K−1。
  - `KLSOAPH_CBS_DETERMINISM`：`keep`（既定）、`off_during_cbs`（流れMの`MUONH_CBS_DETERMINISM`と同じ意味）。
  - `KLSOAPH_SAVE`：`min`（既定）、`full`、`both`。`SWEEP_SAVE_STEPS`の各stepで書くもの（6.7）。`SWEEP_SAVE_STEPS`がないときに与えたらSystemExit。
- `config_line(kcfg)`：設定、このファイル・表・`track3_klsoap_composite.py`のSHA-256、予約shardの数を1行のJSONで。
### 6.2 予約したshard（流れKの決定4の1、2つの流れのあいだの決まり8）
- 定数`RESERVED_SHARDS`＝8、`EXPECTED_TRAIN_SHARDS`＝103、`EXPECTED_BLOCKS`＝83（流れMと同じ値。この3つは流れKのすべてのrunで変えない）。
- `reserved(plan)`・`guard_train_files(files)`：流れMの`track3_sweep37_cbs.py`の同名の関数（133〜173行）と同じ動作を、13-2の`reserved_shards(files, n=RESERVED_SHARDS)`（nを必ず渡す）・`check_no_overlap`・`probe_blocks`・`assert_not_reserved`・`header_tokens`で、このファイルの中に書く。流れMのファイルはimportしない（流れMの変更が流れKに入らないように）。
### 6.3 点の決め方（probe・学習の小分けで同じ）
- `grid`（学習の小分けもprobeと同じ格子、k＝1【決定 2026-10-30 04:27 EDT、ユーザー】）：s＝1〜K−1で`estimate_due((s−1)·B, s·B, EVAL_INTERVAL_TOKENS)`がNoneでないsが点。mはj（区画j−1）。この一覧が`eval_steps`から0とKを除いたものと等しいこと（違えばSystemExit）。
- `steps`：`KLSOAPH_CBS_STEPS`のs。mは1から順の番号。
- 各点で、LRの倍率＝KLSOAPHのgroupの、step sでの`set_hparams`の倍率（#19の414〜424行と同じ式・同じ順）。K（κ₁のK）は状態の`step`＋1（13-1の決まり。loopのstep sではs）。
- probeが`off`でなければ、mの最大が区画の数以下であること。推定のどれかが`off`でなければ、world sizeが1であること。学習の小分けが`off`でなければ、microbatchの数（batchの系列数÷64）が2以上であること（13-1の`GroupCollector`はR＜2でtryの外のValueErrorを出す〔`track3_cbs_estimators.py` 248〜251行〕ので、学習の前に止める）。違えばSystemExit。
- `u_norm`の点（6.6）：probeの点、学習の小分けの点、`SWEEP_SAVE_STEPS`のうちK未満の点の和集合。
### 6.4 `Hooks`
- テストのため、seq_len・probeの系列数・microbatchの大きさを引数で変えられるようにする（既定は1,024・8,192・8・64）。
- 構築：72行列＝`[(n, p) for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]`（modelの順）。72個であることと、4つの`KLSOAPH`（`type(o).__name__ == "KLSOAPH"`）のparamsの和集合と等しく、各KLSOAPHのgroupが1つであることを確かめる。行列ごとに、そのoptimizerとgroupを覚える。`Alg1Tracker(KLSOAP_KEYS)`をprobe用と学習の小分け用に1つずつ。記録のファイル（6.8）を排他的に作る。構築のときに、72行列の名前・形・‖W_l‖_F（float64）を`cbs_events`に1行（kind "radius"）。
- 状態の写し：`klsoap_state_copy(opt.state.get(p, {}), group)`を72行列で（`.get`で読む。13-1の`klsoap_state_copies`は使わない）。状態が空ならNone（loopのstep 0）。
- `before_step(s)`（stepの始め、すべての`p.grad`がNone）：sがprobeの点なら、`probe_data(load_shard, blocks, m)`、（決定論の設定）、状態の写し、`KLSums(states, R=8,192/8, b=8)`、`feed(sums, probe_grads(model, params, inputs, targets, mb_seq=8, names), k=1, mb_seq=8)`、`klsoap_estimates(sums, states, names)`（重みなしの合成を含む）、`radial_terms`（5.3）。結果を`cbs_probe`に1行（kind "cbs_probe"、step、tokens、m、区画、R、b、LRの倍率、β1、K、状態のstep、行列ごとの値、重みなしの合成、radial、秒、first_call、status）。点の行（`cbs_events`、kind "probe_step"：step、m、区画、status、秒、決定論の設定の前後、72行列の‖W_l‖_F、GPUメモリ〔`torch.cuda.memory_allocated()`の前後と`max_memory_allocated()`。リセットはしない〕）。状態が空、区画の誤り、例外はinvalidと理由。合成（重みつき）は`after_opt_step(s)`で計算する（c_lはこのstepの`opt.step()`で決まるため）。
- `begin_microbatches(s, n_mb, inputs, targets)`：sが学習の小分けの点なら、状態の写しを読み（`opt.step()`の前で、このstepの間は変わらない）、`GroupCollector(params, n_mb, k=1, mb_seq=64, names, method="klsoap_h", klsoap_states=states, jackknife=False)`を作る。学習batchのtoken列のSHA-256と`sweep.data_position(plan, s)`を`cbs_events`に1行（流れMと同じ決まり）。
- `after_microbatch(i)`：collectorがあれば、`torch.cuda.synchronize()`の後に`collector.after_microbatch(i)`（CUDAがなければ同期しない）。
- `before_opt_step(s)`：collectorがあれば、（決定論の設定）、`klsoap_estimates(collector.sums, states, names)`と`radial_terms`を計算して覚える（書くのは`after_opt_step`）。sが`u_norm`の点なら`UNORM.arm(s, params, names)`（6.6）。
- `after_opt_step(s)`：`UNORM.collect()`で72行列のp_norm・u_normを受け取り（数が72でなければinvalid）、`cbs_unorm`に1行（kind "unorm"、step、行列ごとの名前・p_norm・u_norm・c_l、status）。sがprobeの点か学習の小分けの点なら、そのstepの`klsoap_estimates`の`matrices`とc_lから`weighted_composite`（主：c_l²、記述：R_l/‖U_l‖²、重みなし）と`describe_weights`を計算し、`cbs_composite`に1行（kind "composite"、source "probe"か"train"、step、主の値、変種、記述）。主の`klsoap_K1`・`klsoap_PP`の項で、そのsourceの`Alg1Tracker`を更新する（行に`alg1`を書く）。例外は記録する。
- `save(step, rec)`：6.7。
- logとconsoleには推定値を出さない（status、点、区画の番号、秒だけ）。
- `finish()`：記録のファイルを閉じ、`cbs_summary.json`（設定、予約したshard、区画の数、計画した点の一覧、kindごと・statusごとの点の数、probeの秒の中央値〔first_callを除く〕と1回目の秒、学習の小分けの秒の中央値、GPUメモリの最大、‖W_l‖_Fの最初と最後の相対差の最大、保存の一覧〔step、種類、path、bytes、SHA-256、秒〕）を書く。atexitでも、書けるところまで書く。推定値・p_norm・u_norm・c_lは`cbs_summary.json`に書かない。
- 置く位置の理由：probeはstep sの始め（評価・保存の後、学習のmicrobatchの前）で、状態はs回の`opt.step()`の後＝step sの`opt.step()`の前と同じ（流れKの決定4の1）。学習の小分けは`opt.step()`の前（状態の写しを先に読む）。c_lはstep sの`opt.step()`の中でしか決まらない。
### 6.5 `opt.state`の読み方
- 72行列の状態は`opt.state.get(p)`で読む。`opt.state[p]`と書かない（defaultdictに空の項目ができ、`len(opt.state)`と`state_dict()`が変わる）。
### 6.6 `UNORM`（流れKの決定8の改定3：`scale_invariant_update_`の中の`u_norm`をそのまま記録）【決定 2026-10-30 04:27 EDT、ユーザー：記録の形】
- このファイルのmodule変数`UNORM`（classの1つの実体）。`add(param, p_norm, u_norm)`：armされていなければ何もしない（属性を1つ読むだけ）。armされていれば、paramが72行列のどれかを確かめ、`(名前, p_norm, u_norm)`のtensorの参照を覚える（`.item()`や`.clone()`をしない。同期もしない。p_norm・u_normはこの呼び出しの中で新しく作られたtensorで、後で書き換えられない【照合済：#19 165〜168行】）。
- `arm(s, params, names)`は`before_opt_step(s)`で、`collect()`は`after_opt_step(s)`で呼ぶ（そこでfloat64の数にする）。armしたstepの外で`add`が記録しないこと、armしたstepで72個が1回ずつ記録されることをテストする。
- 理由：`opt.step()`の後の状態から計算し直すと、基底の作り直しでexp_avgが新しい基底に移るので、実際の更新のノルムと合わない（改定3）。`scale_invariant_update_`はcompileされていない（#19ではmodelだけをcompile、349行）ので、Pythonの1行を足しても計算は変わらない【推論。9節の10でビット単位で確かめる】。
### 6.7 保存（流れKの決定5の2、改定R8）
- `KLSOAPH_SAVE=min`：`<SWEEP_SAVE_DIR>/step%06d_min.pt`に、`model.state_dict()`（すべての重み）、72行列それぞれの名前・`Q`（左右）・`exp_avg_sq`・状態の`step`・groupの`eps`・`beta1`（`klsoap_state_copy`の形）、`data_position`、`batch_tokens`、`train_steps`、setting、表の行、写し・部品・表のSHA-256、torchの版、保存の時刻。一時ファイルに書いてから名前を変える（`Recorder.save`と同じ）。既にあれば止める。行を`metrics.jsonl`ではなく`cbs_events`に書く（kind "save_min"、step、path、bytes、SHA-256、秒）。
- `full`：`rec.save(step, model)`（共有の`Recorder.save`。modelとすべてのoptimizerの`state_dict`＝すべての状態）。
- `both`：fullの後にmin。段階0のrun 3（det-copy）で使い、最小の組から計算した値とすべての状態から計算した値が同じになることを12-2のつながりで確かめる（流れKの決定5の2、決定6）。
- 保存点のval loss（R8）：保存点のstepは`val_steps`に入るので、学習の中で同じ計算でval lossが出る（D9・D10）。
- 大きさの目安【計算：流れKの決定5】：最小の組は1回2.10 GB、すべての状態は約4.1〜4.25 GB。実際の値は段階0で測る。
### 6.8 記録のファイルと、開く・閉じるの区別（流れKの決定7、改定R1・R2）
| ファイル（`SWEEP_OUT`の下） | 中身 | 区別 |
|---|---|---|
| `cbs_probe.jsonl` | probeの行列ごとの値、重みなしの合成、radial、Algorithm 1の行なし | 閉じる |
| `cbs_train.jsonl` | 学習の小分けの同じ値 | 閉じる |
| `cbs_unorm.jsonl` | p_norm・u_norm・c_l | 閉じる（改定R2） |
| `cbs_composite.jsonl` | 決定8の合成、変種、記述、`alg1` | 閉じる |
| `metrics.jsonl` | eval・lr・saveの行（開いてよい）と、gradの行（`first_mb_sqsum`・`batch_sqsum`は閉じる〔R1〕。`update_norm`は閉じる【決定 2026-10-30 04:27 EDT、ユーザー：決定7の「開いてよいもの」に入っていない】。train lossは開いてよい） | ファイル全体を閉じ、開いてよい欄だけの写しを12-2の道具で作る |
| `cbs_events.jsonl` | 点・区画・status・秒・GPUメモリ・‖W_l‖_F・学習batchのSHA-256・保存の行（例外の本文を含みうる） | 開いてよい（例外の本文は12-2の道具で種類だけを出す） |
| `cbs_summary.json`、`hparams.json`、`summary.json`、Track 3のlog | 推定値を含まない | 開いてよい |
- このspecでは、閉じるファイル以外（log、console、`cbs_events`、`cbs_summary.json`、`hparams.json`）に推定値・p_norm・u_norm・c_l・勾配の2乗和が出ないことを、目印の数値を使ったテストで確かめる（9節の17）。`closed.tgz`とW&B・ledgerへの送り方は12-2。

## 7. 時計
- 評価のあいだは止める（#19のまま）。保存のあいだも止める（D11）。probe、学習の小分けの記録、合成の計算は止めない（学習の時間に入る。流れMと同じ）。部品の秒はそれぞれの記録に残る。RQ3の実時間はAnvilで測る（2つの流れのあいだの決まり7）ので、Bridges-2の秒は費用とjobの時間上限にだけ使う。

## 8. しないこと
- 2節のファイルの変更。jobのファイル・ledger・W&B・判定・閉じたまま確かめる道具の作成（12-2）。ジョブの投入。Bridges-2への接続。CLAUDE.mdとtodo10の変更。
- 決定の記録にない推定量・点・設定の追加。必要と思ったら報告に書く（CLAUDE.md 3節）。

## 9. テスト：`tests/test_sweep19.py`（CPU、GPUなし、ネットワークなし）
- 決まり（流れMの教訓）：テストがspecやtodoなどの文書を読むときは、決まったcommitの版（テストの中に期待値を書く）か、見出しで切った部分だけを読む。本物のリポジトリでネットワークにつながるgitの命令（fetch、pull、push、ls-remote）を走らせない。gitの書き込みもしない。
1. 表：3節の表の値と一致（期待値をテストに直接書く）。`matrix_beta1`が1−0.05√2と1e-15以内。`dang_interp`の各値が決定2の式（対数の中点、1−βの対数の中点、cooldownの算術の中点、LRの×√(1/2)）と相対5×10⁻⁶以内。`dang`に262144がない、`rec19`は524288だけ、表にないsetting・batchでSystemExit。torchをimportしない。`save_steps`が`track3_tuned_hparams.save_steps`と同じ値。
2. #19との差：`difflib`で、削った行と足した行がD1〜D14（とdocstringへの書き足し）の一覧と一致する（`tests/test_sweep37.py`の`test_the_copy_differs_from_37_only_by_d1_to_d13`と同じ形）。2節の関数・class（D3の1行を除く）が#19と同じ文字列。
3. rec19の1×が#19のoptimizerを作る：小さなmodelで、写しのoptimizerの部分と#19のoptimizerの部分をそれぞれ実行し、5つのoptimizerのparam_groupsの全key（params以外）とparamsの並びが一致する。K＝3,125の全stepで、`set_hparams`のlrが#19と`==`で一致する。
4. dangとdang_interpの各行：作られるgroupの値が表と一致し、lrのscheduleが`(1−progress)/cooldown_frac`の式と一致する。
5. 評価点：1×・K＝3,125の`eval_steps`が0、125、…、3,125。`val_steps`が`eval_steps`と`save_steps`の和集合（K＝3,250の`save_steps(3250)`で407、813、…を含む）。
6. 点：1/4×・1/2×・1×・2×・4×とDangらの長さで、`grid`の点が`eval_steps`から0とKを除いたものと等しく、mが格子の番号、区画がm−1、`initial_lr × LRの倍率`が`set_hparams(s)`の後のKLSOAPHのgroupのlrと`==`で一致、Kが状態の`step`＋1。`steps`のmが1からの順。`KLSOAPH_CBS_STEPS`の誤りでSystemExit。`u_norm`の点が6.3の和集合。
7. 予約したshard：作り物のshard（ヘッダだけの疎なファイル、最後の8個を流れMのspec 11-1 1.3節のtoken数に）で、流れMの`tests/test_sweep37.py`の予約のテスト（729〜856行）と同じ項目。加えて、同じ作り物のshardで、このファイルの`reserved()`の返す値が流れMの`track3_sweep37_cbs.reserved()`の返す値と等しいこと（テストの中だけでimportする）。
8. 学習batchのSHA-256：流れMと同じ決まりで一致。
9. 状態の写し：`opt.state.get`で読み、step 0の前後で`len(opt.state)`がHooksありとなしで同じ。状態が空の点はinvalid（例外を出さない）。
10. 学習を変えないこと：小さなmodelと、写しから取り出した#19の`KLSOAPH`・`scale_invariant_update_`（D3の行を含む）で数stepの学習を、Hooksあり（probe・学習の小分け・`UNORM`・合成・最小の組とすべての状態の保存をいくつかのstepで。seq_lenと区画は小さくしてよい）となしで走らせ、parameterとoptimizerの状態（`Q`、`GG`、`eigen_sqrt_inv`、`exp_avg`、`exp_avg_sq`、`step`）がビット単位で同じ。probeの前に`p.grad`がすべてNone。`dist`はgloo・world size 1か、テストの中で置き換える。
11. `UNORM`：armしたstepで、記録したu_normが、そのstepの前の状態の深い写しから`klsoap_direction`で作った更新の`norm()`と`==`で一致し、p_normが`param.norm()`と一致する。72（小さなmodelでは行列の数）個が1回ずつ。armしないstepでは何も記録しない。
12. 合成（5.2）：手計算（2〜3行列、乱数）とc_l²の重みで1e-12の相対差。c_lがすべて同じなら13-1の`klsoap_composite`と同じ値（1e-12）。I・Eの変種、R_l/‖U_l‖²の変種。分母が0以下ならNoneと印（決定70の扱いの材料）。K1＝κ₁·𝔅を有限Kと定常値で。系列とtokenの単位。Algorithm 1の項。
13. radial（5.3）：回転した基底で計算した⟨Ŵ,ḡ⟩・⟨Ŵ,P⁻¹ḡ⟩が、元の座標で直接計算した値（ḡ＝Q_L h̄ Q_Rᵀ、P⁻¹ḡ＝Q_L(h̄/d)Q_Rᵀ）と1e-12で一致。
14. 塊ごとの和（5.4）：16塊（テストでは小さいRでもよい）の`merged()`が、同じ小分けを1つの`KLSums`に入れた`sum_h`・`sq_h`・`shift`と1e-12で一致し、`klsoap_estimates`の値も一致。`leave_out(k)`が、塊kを除いた小分けで作った`KLSums`（同じずらし）と一致し、ずらしの違う`KLSums`とも`klsoap_estimates`の値が1e-10で一致。
15. 最小の組の保存：中身のkeyが6.7のとおりで、値がmodelとoptimizerの状態とビット単位で同じ。同じprobeのデータで、最小の組から計算した`klsoap_estimates`と、すべての状態（`Recorder.save`の保存）から計算した値が`==`で一致。
16. 保存点のval loss：`val_steps`の各stepで`metrics.jsonl`にevalの行がある。
17. 閉じる量が外に出ないこと：作り物の記録で、行列ごとの値・u_norm・勾配の2乗和に目印の数値を置き、log・console・`cbs_events.jsonl`・`cbs_summary.json`・`hparams.json`にその数値が現れず、閉じるファイルには現れることを確かめる。
18. 時計：D11の形で、保存にかかった秒だけt0が後ろにずれる。
19. 設定：未知の`KLSOAPH_*`でSystemExit。`KLSOAPH_SETTING`がないとSystemExit。`KLSOAPH_SAVE`を`SWEEP_SAVE_STEPS`なしで与えるとSystemExit。`SWEEP_*`の扱いが`track3_sweep_common`のまま。
20. 決定論の切り替え：`KLSOAPH_CBS_DETERMINISM=off_during_cbs`で、probe・学習の小分けの推定のあいだだけ`torch.are_deterministic_algorithms_enabled()`がFalseになり、後で元の値（warn_onlyを含む）に戻る。
21. 2節のファイルのSHA-256が変わっていない（共有の3つは1.3節の値）。既存のテストが変えずに全部通る。

## 10. 報告（チャットに出す）
1. 変えたファイルの一覧（パスと行数の増減）。
2. `pytest`の出力の全文（新しいテストと既存のテスト全体）。
3. 2節のファイルのSHA-256（`sha256sum`）と、`git diff 456a475 -- <2節のファイル>`が空であること。
4. 写しと#19の`diff`の全文。`scripts/track3_sweep19_cbs.py`と`scripts/track3_klsoap_composite.py`の全文。
5. 静的な確かめ（実装はしない）：probe・学習の小分け・合成の経路で使うtorchの演算のうち、`torch.use_deterministic_algorithms(True)`のときにCUDAで例外になると文書に書かれているもの（PyTorch 2.14の文書で）。あわせて、#19の学習そのものが使う`torch.linalg.qr`・`torch.linalg.eigh`について、文書の決定論の記載（改定R5の材料）。なければ「なし」。
6. specと違う実装にした点、spec外で判断した点（なければ「なし」）。
7. CPUのテストでは確かめられないこと（GPUでの時間とメモリ、8系列のmicrobatchでのcompileのやり直し、`KLSums`のfloat64の行列積の時間、bf16のembed、決定論モードでの動作、予約したshardの実物など）。
8. `git status`と`git diff --stat 456a475`。

## 11. 作業の順序と受け入れ条件
1. 作業ツリー`~/Documents/soap-cbs-klsoap`で`git status`が空であることを確かめ（空でなければ止めて報告）、`git fetch origin`の後に`git switch -c feat/12-1-klsoap-copy origin/main`。`origin/main`が`456a475`でなければ止めて報告する。このspecのファイルは作業ツリーに置いてある（まだcommitされていない）ので、そのまま含める。
2. 3→5→6→4の順に実装し、9節のテストを書く。
3. 受け入れ条件：テストがすべて通る。2節のファイルが変わっていない。既存のテストが変えずに通る。10節の報告。
4. commit・merge・pushはしない（チャットのレビューの後に、ユーザーが行う）。

## 改定1（2026-10-30 04:4x EDT、チャットのClaude。実装を始めたClaude Codeの質問への答え。ユーザーの承認は下の答えの送信をもって）
- 食い違い：11節の1は「`origin/main`が`456a475`でなければ止めて報告する」。2026-10-30 04:3x EDTの`git fetch`で`origin/main`は`5544a46`（`456a475`に流れMのspec 11-3bの改定3・4〔`ca51332`・`60b49b9`〕を合わせたmerge）。`456a475`から作ると、流れMの`tests/test_todo9_s2.py`のtest_7が落ち、11節の3の「既存のテストが変えずに通る」を満たせない。
- 確かめ（チャットのClaude、`git log`・`git diff --stat`・`git diff --quiet`だけ。流れMのファイルの中身は読んでいない）：`456a475..5544a46`で変わったのは`experiments/exp03_track3_baseline/todo9_s2_submit.sh`・`specs/exp03/11-3b_muonh_stage2.md`・`tests/test_todo9_s2.py`の3つだけ。1.1・1.3節の前提のファイル（#19、共有の3つ）と流れMの`scripts/track3_sweep37_cbs.py`は同じ。
- 改める：ブランチ`feat/12-1-klsoap-copy`は`origin/main` `5544a46`から作る。11節の1の「`456a475`でなければ」は「`5544a46`でなければ」と読む。1節の照合の値（SHA-256と行番号）はそのまま有効。10節の3・8の比較は`456a475`に対して行い、あわせて`git diff 5544a46 -- <2節のファイル>`も空であることを報告する。上の3つのファイルは2節（流れMのファイル）に入り、変えない。

## 改定2（2026-10-30 08:3x EDT。実装〔`d4d0a5a`、merge `df3e753`〕の独立レビュー〔確認役A agentId a9bba164446c41d89：specと決定の反映、確認役B agentId a48dcc40ba400cef3：学習の安全と盲検〕の指摘を、チャットのClaudeがコードで確かめ、ユーザーが08:27 EDTに(a)〜(e)を承認）
- レビューの結果：学習の数値を変える誤りとspecからの外れは、どちらの確認役も見つけていない。直すのは、盲検の決まりの弱い所1つ、テストの穴、小さな頑健さの3つ。
- ブランチ：`fix/12-1-review`（`origin/main` `df3e753`から）。変えてよいファイル：`scripts/track3_sweep19_cbs.py`、`tests/test_sweep19.py`、このspec（この節を含む。チャットのClaudeが書いたもので、Claude Codeは変えない）。ほかのファイル（2節のファイル、`scripts/track3_sweep19_tuned.py`、`scripts/track3_klsoap_hparams.py`、`scripts/track3_klsoap_composite.py`）は変えない。
1. (a) 合成のstatusを、開いた側では粗くする【決定 2026-10-30 08:27 EDT、ユーザー。流れKの決定7の2（statusは開いてよい）の改定】
   - 事実【照合済：`track3_sweep19_cbs.py` 768〜775行、`track3_cbs_estimators.py` 565〜597行】：`_record_composite`のstatusは、`Alg1Tracker.update`の全keyが`no_estimate`なら`no_estimate`になる。LRの倍率が0.1以上の点では、これは「主の分母Σc_l²(sig−num/B)が0以下（またはnが有限でない）」と同じ意味で、決定70の「界なし」にあたる。このstatusが、開いてよいlog・console（`_say`）、`cbs_events`のkind `composite_step`、`cbs_summary.json`の`counts`に出ている。
   - 改める：開いてよい出力（log、console、`cbs_events.jsonl`、`cbs_summary.json`）では、合成の点のstatusを`open_status`にする：例外なら`error`、invalidなら`invalid`、それ以外（`ok`と`no_estimate`）は`done`。閉じた`cbs_composite.jsonl`の行は、今のとおり詳しいstatus（`ok`・`no_estimate`・`invalid`）と`alg1`を持つ。`cbs_summary.json`の`counts`の`cbs_composite`は`open_status`で数える。
   - あわせて：開いてよい出力のすべての欄（status、reason、件数、秒、印）を見直し、値の意味が推定量の符号や大きさで変わるもの（上と同じ種類のもの）がほかにないかを探し、報告に一覧で書く（見つけたら、直す前に報告して止める）。
2. (b) テスト17（閉じる量が外に出ないこと）を強める【決定 同上】
   - 開いてよい出力の欄を許可リストで確かめる：`cbs_events.jsonl`のkindごとのkeyの集合、`cbs_summary.json`のkeyの集合（入れ子の`counts`などを含む）、`hparams.json`のkeyの集合、hooksがlog・consoleに出す行（接頭`klsoaph_cbs:`）の形。許可リストはテストの中に書く。開いた出力のstatusの値は`ok`・`done`・`invalid`・`error`のどれかで、合成の点では`ok`と`no_estimate`が出ないこと。
   - 目印を量ごとに置く：行列ごとのnum・sig、u_norm、c_l（u_normを、c_lが決めた目印の値になるように置く）、合成の主のnum・sig・𝔅・K1、radialの`ip_g`・`ip_pg`、Algorithm 1のN・M、勾配の2乗和。それぞれ別の数字列にし、開いた出力のどこにも現れず、閉じたファイルには現れることを確かめる。
   - テストが守りとして働くことを確かめる（実装の報告の「壊して戻す」と同じ形）：c_lを`cbs_events`に書く、合成の`no_estimate`をlogに出す、の2通りで、このテストが落ちること。
3. (c) 失敗の経路【決定 同上】
   - try の外にある呼び出し（`_gpu_memory`・`_gpu_after`〔522・529・653行付近〕、`_record_composite`の`self.tracker[source].update`〔768行〕）をtryで包み、例外は`self.errors`に記録して学習を続ける。
   - テストを足す：(i) probeの`probe_grads`が数microbatchの後に例外を出す（monkeypatch）と、probeの行はinvalid、合成の行はinvalid、その後すべての`p.grad`がNoneで、学習のparameterとoptimizerの状態が#19とビット単位で同じ。(ii) `_gpu_memory`と`tracker.update`が例外を出しても、学習が続き、#19とビット単位で同じ。
4. (d) コードのSHA-256【決定 同上】
   - 写し（`sys.argv[0]`）、`track3_sweep_common.py`、`track3_sweep19_cbs.py`、`track3_klsoap_composite.py`、`track3_klsoap_hparams.py`のSHA-256を`Hooks`を作るときに1回だけ計算し、最小の組の保存と`cbs_summary.json`はその値を使う（今は保存のとき・終わりのときに計算し直している：813・815・847行付近）。テスト：`Hooks`を作った後にファイルを変えても、保存とsummaryのSHA-256が作ったときの値であること。
5. (e) specの文の補い（チャットのClaudeがこの節で書く。本文は書き換えない）【決定 同上】
   - 6.8の表に足す：保存ファイル（`<SWEEP_SAVE_DIR>/step%06d.pt`〔すべての状態〕と`step%06d_min.pt`〔最小の組〕）は閉じる。理由：Q・exp_avg_sq（とすべての状態のexp_avg）から、u_norm・c_l・推定値を計算できる。Oceanに置き、W&B・ledgerにファイルとしても値としても送らない。読むのは、後のspecで決める道具とjob（保存点からのprobe、つながりの計算し直し）だけ。
   - 3節の`matrix_lr`の1Mの注の「差は相対8×10⁻⁵」は誤りで、正しくは相対7.9×10⁻⁶（0.025456と0.0254558の差）【計算】。値（0.0254558）は変えない。
   - 5.2のκ₁：学習の中の`k1`と`alg1`（`klsoap_K1`のn）は、13-1の決まりどおり有限Kのκ₁を使う。定常値は`k1_stationary`に並べて記録する。段階2の判定の値は流れW 5.6の2の規則（定常値、窓の最初の点がK＜5/(1−β)なら有限K）で、保存点からのprobeのspecが記録から計算する。段階3のAlgorithm 1の入力にどちらを使うかは、段階3の事前登録で決める。最初の格子点での有限K÷定常値は、基準の水準で1×（s＝125）1.0002、2×（s＝63）1.020、4×（s＝32）1.212【計算】。
6. 12-2に回すもの（このブランチでは実装しない）：学習の小分けの点のGPUメモリの上乗せ（約6.3 GB【計算、確認役B】）の実測と、OOMのときの扱い（段階0のrun 4で、学習の小分けをonにしてピークを測る）。時間切れ（SIGTERM・SIGKILL）のときの`cbs_summary.json`。塊ごとの和の`merged()`・`leave_out`の上乗せ（約1.36 GB）。p_normは閉じたファイルにあるが、開いてよい‖W_l‖_Fとfloat32の丸めの差しかない（情報は増えない。そのままにする）。
7. 受け入れ条件と報告：
   - テストがすべて通る（新しいテストと既存のテスト全体）。`git diff df3e753`が、`scripts/track3_sweep19_cbs.py`・`tests/test_sweep19.py`・このspecの3つだけ。
   - 報告：変えたファイルの`git diff df3e753`の全文、`pytest`の出力の全文、1の見直しの一覧、2の許可リストの全文と「壊して戻す」の結果、spec外で判断した点（なければ「なし」）、`git status`。
   - commit・merge・pushはしない（チャットのレビューの後に、ユーザーが行う）。
8. 改定2の補い（2026-10-30 08:5x EDT。実装の前にClaude Codeが1の見直しで止めた件。チャットのClaudeの推薦、ユーザーの承認は下の答えの送信をもって）
   - 見つかったもの【Claude Codeの測定：Mac CPU、torch 2.14.0、72行列の作り物】：`_record_composite`の秒には、主の信号の項mが0以下のときにだけ走る文字列づくり（`track3_klsoap_composite.py` 78行のnote、`track3_cbs_estimators.py` 582〜583行の理由）が入る。m＞0で中央値約98〜100 µs、m＜0で約100〜104 µs。1点から符号を当てる率は0.608（偶然なら0.5）。この秒が`cbs_events`の`composite_step`とlog（小数3桁）に出ていた。
   - 改める（案A）：開いてよい出力から合成の秒を外す。`composite_step`の行はkind・step・source・statusだけにし、logの合成の行からも秒を除く。秒は閉じた`cbs_composite.jsonl`に今のまま残す。理由：合成の秒（約0.1 ms）は費用と時間上限に効かない。
   - probe（`probe_step`）と学習の小分け（`train_step`）の秒は残す。符号による差（重みなしの合成の文字列で約1 µs【推論】）は、秒の桁のGPUの計算の揺れに埋もれる【推論】。秒は費用と時間上限に要る。
   - 例外の読み方：内側のtryで捕まえた例外は今のままinvalid。新しくtryで包む`tracker.update`の例外だけを`error`にし、そのとき閉じた行のstatusも`error`、`alg1`はNone。
   - (d)のSHA-256：`cbs_summary.json`にも、写しと`track3_sweep_common.py`のSHA-256とパスを足す（最小の組と同じ5つにそろえる）。
   - (b)の目印：合成の主の値・radial・Algorithm 1のN・Mは、テストの中でそれぞれの関数の返り値を目印に置き換えて同じ経路に流す。u_normは実のp_normから「p_norm÷目印」とし、c_lが目印になるようにする（u_norm自身の72個の値でも探す）。合成のstatusは、片方の点のmを負にして、閉じた側に`ok`と`no_estimate`の両方が出て、開いた側では`done`だけになることを確かめる。
   - テストのPython：作業ツリーに`.venv`がないので、`~/Documents/soap-cbs/.venv/bin/python`を`PYTHONDONTWRITEBYTECODE=1`と`-p no:cacheprovider`で、何も書き込まない形で使ってよい。
   - 12-2に回す：`cbs_summary.json`の`errors`（例外の本文）も、`cbs_events`の例外の本文と同じく、12-2の道具で種類だけを出す。
