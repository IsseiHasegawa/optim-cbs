# spec 11-1：流れM（MuonH）の学習の写し（#37の取り込み、batch別の写し、設定の表、学習の中の推定の組み込み）

- 作成：2026-10-28（流れMのチャットのClaude）。下書き2（11:3x EDT）：独立確認（`claude/streamM_review_2026-10-28.md`）の指摘と、ユーザーの決定（11:25 EDT：予約shard 8つ、分子のずれは(A)、ほか2水準はNSの記録だけ）を入れた。下書き3（11:5x EDT）：2回目の確認（同じ確認役A・B）の指摘（予約の後のK_max、上限の書き方、logに推定値を出さないこと、名前の書き方、テストの作り物のshard）を入れた。下書き4（12:0x EDT）：全体の確かめ直しで、6.2節のK_maxに、TODO3の定義（25に切り捨て）の値を併記した。下書き5（12:1x EDT）：このspecの【提案】5つ（部品を別のファイルにすること、接頭`MUONH_`、`EXPECTED_TRAIN_SHARDS`、`cbs_ns`の行の形、CLAUDE.mdの文）をユーザーが承認し（12:10 EDT）、【決定】にした。
- 読んだもの：soap-cbs main `5966575`、Modded-NanoGPT `4ea6b937337a4889b8cfe3f38a93d120048d8f71`（#37のコードと10本のlog）、Dangら `dangxingyu/batch-size-scaling` `be3822d`（`llm/configs/protocol.yaml`、`llm/src/bsz_lm/recipes.py`・`optimizers.py`・`model.py`）。
- 決めたことの記録（claude.aiのプロジェクトの資料）：`claude/streamM_decisions_2026-10-28.md`（2節の2〜11）、`claude/streamM_review_2026-10-28.md`、`claude/prepB2_decisions_2026-10-28.md`（2節の2・3。流れMの決定6・8で改めた）、`claude/q4_muonh_estimator_bias_2026-10-27.md`（8.7節）、`claude/muonh_step1_settings_2026-10-27.md`（2・3節）。
- ブランチ：`feat/11-1-muonh-copy`（main `5966575`から。`5966575`はarchive_2026-10のmerge）。
- このspecと決定の記録・計画・CLAUDE.mdが食い違ったら、実装を止めてチャットで聞く（CLAUDE.md 1節）。
- ラベル：CLAUDE.md 4.3。【決定】はユーザーが承認したもの。【提案】はこのspecでの提案で、ユーザーがこのspecを承認するまで決まっていない。

## 0. 目的と範囲
- 目的：MuonH（Track 3の記録#37）を、batchと設定を変えて走らせ、決めたrunでは学習の中で8,192系列のprobe、学習の小分けの記録、Newton–Schulzの入力の特異値の記録（以下、NSの記録）をとる、学習の写しを作る。段階0と段階2の固定batchのrunは、すべてこの写しで走らせる。
- 作るもの：
  1. `third_party/modded_nanogpt/track3_37_muonh.py`（#37を1バイトも変えない）と、`scripts/extract_track3_code.py`の`--add-37`（3節）。
  2. 設定の表`scripts/track3_muonh_hparams.py`（4節）。
  3. 学習の中の推定の部品`scripts/track3_sweep37_cbs.py`（6節）。写しと別のファイルにする理由：写しの差を小さくし、CPUでテストできるようにする【決定 2026-10-28 12:10 EDT、ユーザー】。
  4. 学習の写し`scripts/track3_sweep37_tuned.py`（5節）。
  5. CPUのテスト`tests/test_sweep37.py`（9節）。
  6. CLAUDE.md 5節・10節への書き足し（8節）。
- 範囲に入らないもの：jobのsbatch・submit・ledger・W&B・判定、決定論モードの照合（段階0のrun 3）と保存点からの計算し直しのjob、時間の専用job、todo9（以上は11-2）。段階2の水準とLRの行（11-3で表に足す）。適応batch（11-4）。1/2×の値（未決）。72行列の合成の重みの見直し（段階2の事前登録の前に、導出とレビュー）。共有のコードの変更。ジョブの投入。

## 1. 前提とする事実【照合済 2026-10-28】
### 1.1 #37
- path：`records/track_3_optimization/results/20260611_muonh_tuned_aux_3250/train_gpt_simple_muonh_tuned_aux_3250.py`。410行、SHA-256 `0e6bec478444692ce83f3c94f98f3ea1b09a899310bd38360f0637d0f7958403`。
- 同じフォルダの10個の`.txt`：どれもコードの部分（最初の`====`で始まる行の前の411行）が「上のファイル＋改行1つ」（SHA-256 `f612c7c32a219c95c2cf52d3d1d6bb9f063392257c96ed3010481d711c622681`）と一致する。step 3,250のval lossは3.27796、3.27833、3.27826、3.27747、3.28087、3.27716、3.28056、3.27945、3.27802、3.27827（平均3.278635）。どのlogも`Running PyTorch 2.11.0+cu130`。
- コードの形（行番号は#37）：17〜18行で自分を読む。46〜59行のdata loader（50行`file_iter = iter(files)`、53〜54行でshardの残りを捨てて次を読む）。151行でembedだけbf16、ほかのparameterはfloat32。163行でlossは和。170〜187行のNewton–Schulz（12回、(2, −1.5, 0.5)）。189〜195行の`muon_update`（`@torch.compile`。192行`grad.lerp_`で`p.grad`をNesterovで混ぜた値に上書きする。194行で`max(1, 行/列)^0.5`を掛ける）。197〜206行のHyperBallの写像（更新を‖update‖で割り、lr×‖p‖の長さで動かして‖p‖に戻すので、194行の倍率は打ち消される）。208〜233行の`MuonH`（214行でparamsを大きさの降順に並べ替える。既定値lr＝0.014、mu＝0.95）。268〜270行`val_tokens`・`batch_size`・`mbs`。273〜274行`model.compile(dynamic=False)`。277行`num_trials`。287行`train_steps = 3250`。296〜314行の初期化。321〜325行のoptimizer（補助AdamW lr 0.910・0.0064・0.0195、betas (0.8, 0.95)、eps 1e-10、wd 0.001、fused。MuonH lr 0.018、muは既定）。332〜335行のcooldown_frac（補助0.85、MuonH 1.0）。340〜349行`set_hparams`（groupごとの`cooldown_frac`）。359〜363行で時計を始める。367行の評価（125 stepごとと最後）。369〜387行で評価のあいだ時計を止める。393〜405行の学習の部分（405行`model.zero_grad(set_to_none=True)`）。
### 1.2 Dangらの設定（MuonH）
- 値は`claude/muonh_step1_settings_2026-10-27.md` 2節（DangらのPDF 67〜70ページで照合済み。独立の確認役はarXivに届かず、PDFとの照合は独立には【未確認】。投入の前にチャットのClaudeがもう一度照合する）。4節の表に写した。256K（1/2×）のMuonHの値は論文にない（Dangらのコードの探索のbatchも128K〜2M）。
- コード（be3822d）：補助AdamWはeps 1e-10、fused（`optimizers.py` 362〜371行）。groupはembed・head（`model.proj.weight`）・ndim<2のparameter（`model.py` 171〜184行）で、#37と同じ分け方。scheduleは#37と同じ形（`optimizers.py` 403〜440行、cooldownの区間で(1−progress)/cooldown）。HyperBallの行列はcooldownが学習全体、warmupなし（`protocol.yaml`のH/muon）。HyperBallはWDを使わない（`recipes.py` 107〜109行）。
### 1.3 MuonWの写しと共有の部品
- `scripts/track3_sweep36_tuned.py`は#36に次を足したもの：`track3_sweep_common`の設定（`SWEEP_*`）、表、`shard_plan`、token基準の評価点（`eval_steps`）と記録点、`Recorder`（評価・勾配の記録・保存・summary）、`hparams.json`、保存点。差の一覧と確かめ方は`tests/test_todo8_sweep.py`（123行〜）。
- `track3_sweep_common.load_config`は、`SWEEP_`で始まる未知の環境変数を拒む（`KNOWN`）。`Recorder.save`は保存の秒を記録する（`seconds`。TODO2の実測で1回2.8〜3.8秒）。`data_position(plan, step)`。
- spec 13-2の`scripts/track3_cbs_probe.py`：`probe_data(load_shard, blocks, m)`は区画m−1を読む（CPUのtensor）。`ProbeRecorder.record_probe(model, params, names, tracker, data, *, step, tokens, m, lr_mult, weights, beta, K, mb_seq, k=1)`は区画の番号がm−1であることを確かめ、例外を出さない。`collector_v2(params, n_microbatches, k=1, mb_seq=64, names)`、`record_train(collector, tracker, *, step, tokens, lr_mult, weights, beta, K, ns_sources, ns_fn)`。`probe_grads`は、すべての`p.grad`がNoneのときだけ走り、microbatchをmodelのdeviceに移す。`estimate_due`、`reserved_shards(files, n)`（既定n＝2。流れMは必ずnを渡す）、`probe_blocks(reserved)`（区画の数は(token数−1)÷8,388,608の切り捨て）、`check_no_overlap`、`assert_not_reserved`、`PROBE_KEYS`、`EVAL_INTERVAL_TOKENS`＝65,536,000。
- spec 13-1の`scripts/track3_cbs_estimators.py`：`Alg1Tracker(keys)`、`ns_stats_all(sources, mu, ns_fn)`（sourcesは`opt.step()`の前に読んだ(grad, momentum)の組。`nesterov_input`は`muon_update`の2つの`lerp_`を写しに当てたもの）。`GroupCollector.after_microbatch`は最後に同期する（283〜307行）ので、呼ぶ前の非同期のbackwardの残りも、その秒に入る。
- 観測のコード`scripts/track3_probe.py`：`PROBE_TARGET`のコードを`runpy`で`sys.argv = [code]`として走らせ、`PROBE_STEPS`の各sで、最初のoptimizerのstepの直前にすべてのparameterとoptimizerの状態を保存する（11-2のrun 3で使う）。
- データ【照合済：2026-10-28 11:24 EDT、ユーザーがBridges-2でヘッダを読んだ出力】：trainのshardは103個（`fineweb_train_000001.bin`〜`000103.bin`、名前の順で0〜102番）。`000096`〜`000102`は100,000,000 tokens（11区画）、`000103`は55,324,043 tokens（6区画）。最初の102個がすべて1億tokensでこの値なら、TODO3のK_max（1/4×〜4×で78,125／39,050／19,475／9,725／4,800）がすべて再現できる【計算】。

## 2. 変えてはいけないもの【決定】
- 次のファイル（SHA-256、main `5966575`）：`scripts/track3_sweep36.py` `53c7dc98…0e59`、`scripts/track3_sweep36_tuned.py` `4276e1a6…79bf`、`scripts/track3_sweep_common.py` `a2b14eda…31a3a`、`scripts/track3_tuned_hparams.py` `47c8b04b…24c2`、`scripts/track3_gns_probe.py` `bb4983e0…4215`、`scripts/track3_cbs_estimators.py` `ca8270a9…8551`、`scripts/track3_cbs_probe.py` `70503978…1881`、`scripts/track3_cbs_check42.py` `45696b67…7bdc`、`scripts/track3_probe.py` `a7559b48…19ca0`、`scripts/track3_probe_compare.py` `cfe97c4b…50b4`、`tests/test_cbs_estimators.py` `4856028f…dc85`、`tests/test_cbs_probe.py` `0b1b9ee5…bf0`、`third_party/modded_nanogpt/`の既存の5ファイル（`track3_12_muonw.py`、`track3_19_klsoap_h.py`、`track3_36_muon.py`、`cached_fineweb10B.py`、`LICENSE`）。完全な値は`sha256sum`で報告に書く。
- `third_party/modded_nanogpt/SHA256SUMS`と`SOURCE.md`は、末尾に足すだけ（既存の行は1バイトも変えない）。`scripts/extract_track3_code.py`は`--add-37`を足すだけ（既存の動作を変えない）。
- 既存のテスト（変えずに全部通る）、既存のledger・保存ファイル・W&Bのrun・結果のファイル。
- 写しの中の、#37のモデル（66〜163行）、Newton–Schulz、`muon_update`、`scale_invariant_update_`、`MuonH`、初期化、`set_hparams`の本体、学習の部分の順序（forward、backward、`all_reduce`、`set_hparams`、`opt.step()`、`zero_grad`）。5節の差のほかは#37と1バイトも違わない。

## 3. #37の取り込み：`scripts/extract_track3_code.py --add-37`（Mac、標準ライブラリだけ）
- `--add-36`と同じ形で足す：`git show 4ea6b93:<1.1のpath>`のバイト列を`third_party/modded_nanogpt/track3_37_muonh.py`として置く。
- 次を確かめ、どれか1つでも違えば何も書かずに止める：cloneの`HEAD`が`4ea6b937…`である。410行で、SHA-256が1.1の値である。同じフォルダがちょうど11項目（`.py`1つと`.txt`10個）で、10個の`.txt`のコードの部分が、すべて「このファイル＋改行1つ」と一致する。既に`track3_37_muonh.py`があれば止める。
- `SHA256SUMS`に1行足し、`SOURCE.md`に1節（元のpath、commit、行数、SHA-256、10個のlogとの照合と各logのSHA-256、取り込みの日時、「1文字も変えていない」）を足す。
- 実際の取り込み（cloneを使う実行）は、Claude CodeがMacで行い、出力を報告に書く。cloneの場所はTODO1と同じ（`~/Documents/modded-nanogpt-4ea6b93`。違えば報告して止める）。

## 4. 設定の表：`scripts/track3_muonh_hparams.py`（データだけ、標準ライブラリだけ）
- `track3_tuned_hparams.py`と同じ形。`Hparams`（NamedTuple）：`muon_lr`、`muon_mu`、`adam_lr_embed`、`adam_lr_head`、`adam_lr_scalar`、`adam_beta1`、`adam_beta2`、`adam_eps`、`adam_wd`、`aux_cooldown_frac`、`matrix_cooldown_frac`、`ref_steps`（照合に使う元のrunの長さ）、`ref_val_loss`（照合の基準）、`ref_val_loss_alt`（並べて記録するだけの値、なければNone）。
- `TABLE[setting][batch_tokens]`。値は下の表の桁のまま書き、ここで計算しない。行ごとのコメントに出所と、復元した値を書く（`claude/muonh_step1_settings_2026-10-27.md` 2節）。

| setting | batch tokens | muon_lr | muon_mu | adam_lr embed／head／scalar | adam_beta1 | adam_beta2 | adam_eps | adam_wd | aux_cooldown | matrix_cooldown | ref_steps | ref_val_loss | ref_val_loss_alt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dang | 131072 | 0.009 | 0.95 | 0.3／0.003125／0.01 | 0.8 | 0.993629 | 1e-10 | 0.0 | 0.4 | 1.0 | 13000 | 3.2629 | 3.26346 |
| dang | 524288 | 0.018 | 0.95 | 0.6／0.00625／0.02 | 0.858579 | 0.975 | 1e-10 | 0.0 | 0.4 | 1.0 | 3250 | 3.2772 | 3.27768 |
| dang | 1048576 | 0.0254558 | 0.95 | 0.6／0.00625／0.02 | 0.9 | 0.95125 | 1e-10 | 0.0 | 0.4 | 1.0 | 1625 | 3.3074 | 3.30679 |
| dang | 2097152 | 0.036 | 0.95 | 0.6／0.00625／0.02 | 0.9 | 0.934418 | 1e-10 | 0.0 | 0.4 | 1.0 | 813 | 3.3715 | 3.37098 |
| rec37 | 524288 | 0.018 | 0.95 | 0.910／0.0064／0.0195 | 0.8 | 0.95 | 1e-10 | 0.001 | 0.85 | 1.0 | 3250 | 3.278635 | None |

- 出所：dangはDangら arXiv 2610.08975v2のTable 13・14とF.7.1の各表の1行目（ref_val_lossはTable 13、ref_val_loss_altはF.7.1の1行目）。復元した値（muonh_step1 2節）：muon_lrの0.0254558と0.036（0.018×√κ）、head・scalarのLRの1/4×の0.003125（embedと同じ倍率）、adam_beta1の0.858579（1−0.2/√2）、adam_beta2の4つ（0.95をq^κで移した値の1−qに1/2または1/(2√2)を掛けた値。表示のすべての桁と一致）。rec37は#37のコード（321〜335行）、ref_val_lossは公開の10本の平均（1.1）。ref_stepsはDangらのコードのceil(1,703,936,000/B)（`recipes.py` 100行）と一致する。
- 262144（1/2×）は入れない（未決。決まったら11-3で足す）。段階2の水準（muの0.929・0.975）とLRの3点は11-3で新しいsettingとして足す（写しは変えない）。
- `hparams(setting, batch_tokens)`：その行を返す。settingかbatchが表になければSystemExit（何も作る前に止まる）。
- `save_steps(K)`：K×j/8の切り上げ（j＝1〜8、整数で）。`track3_tuned_hparams.save_steps`と同じ値になること（テスト）。

## 5. 学習の写し：`scripts/track3_sweep37_tuned.py`
- `third_party/modded_nanogpt/track3_37_muonh.py`の写しに、次の差だけを入れる（MuonWの写しと同じ差＋流れMの差）。docstringの先頭に、この写しがどのspecのものか、#37とどこが違うかを書き足してよい（足すだけ）。
  - D1（imports）：`import json`。`sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))`、`import track3_sweep_common as sweep`、`import track3_muonh_hparams`、`import track3_sweep37_cbs as cbs`。
  - D2（data loader、50行）：`file_iter = iter(files)`を`file_iter = iter(cbs.guard_train_files(files))`にする（予約したshardを開こうとしたら例外。6.2）。data loaderのほかの行と`_load_data_shard`は変えない。
  - D3（設定、266行の後）：`cfg = sweep.load_config()`、`ccfg = cbs.load_config()`、`hp = track3_muonh_hparams.hparams(ccfg.setting, cfg.batch_tokens)`、`print0(sweep.config_line(cfg))`、`print0(cbs.config_line(ccfg))`。
  - D4（batch、269行）：`batch_size = cfg.batch_tokens`。`mbs`の行の後に`plan = sweep.shard_plan("data/fineweb10B/fineweb_train_*.bin", batch_size, cfg.train_steps)`と`res = cbs.reserved(plan)`（6.2。modelを作る前、valのデータを読む前に止まる）。
  - D5（287行）：`train_steps = cfg.train_steps`。
  - D6（321〜325行）：補助AdamWのlr・betas・eps・weight_decayを表の値に、`MuonH(..., lr=hp.muon_lr, mu=hp.muon_mu)`にする。groupの作り方・`fused=True`は変えない。
  - D7（332〜335行）：補助のgroupの`cooldown_frac`を`hp.aux_cooldown_frac`、MuonHのgroupを`hp.matrix_cooldown_frac`にする。
  - D8（`set_hparams`の後）：MuonWの写しと同じ`eval_steps`・`record_steps`・`rec = sweep.Recorder(...)`・`hparams.json`（setting、表の行、表のファイルとSHA-256、`track3_sweep37_cbs.py`のSHA-256、`MUONH_*`の設定、groupごとのlr・initial_lr・weight_decay・betas・eps・mu・cooldown_frac）・`save_steps`。続けて`hooks = cbs.Hooks(ccfg, model, optimizers, batch_size, train_steps, eval_steps, plan, res, out=cfg.out, print0=print0, load_shard=_load_data_shard, ns_fn=zeropower_via_newtonschulz5)`（6節。点が区画より多いなどの誤りは、学習の前にSystemExit）。
  - D9（367行）：評価の条件を`if step in eval_steps:`にし、`print0`の後に`rec.eval(step, val_loss, training_time)`。
  - D10（評価の部分の後、`if step == train_steps: break`の前）：`if step in save_steps:`で、`torch.cuda.synchronize()`、`ts = time.perf_counter()`、`rec.save(step, model)`、`torch.cuda.synchronize()`、`t0 += time.perf_counter() - ts`（保存のあいだ時計を止める。決定5）。
  - D11（`break`の後、`next(train_loader)`の前）：`hooks.before_step(step)`（probeの点ならprobe。6.4）。
  - D12（学習の部分）：`log_this = step in record_steps`。`hooks.begin_microbatches(step, len(inputs) // mbs, inputs, targets)`。microbatchのloopを`loss = model(...)`、`loss.backward()`、`if log_this: rec.microbatch(i, loss)`、`hooks.after_microbatch(i)`にする。`all_reduce`の後に`if log_this: rec.full_batch(step)`と`hooks.before_opt_step(step)`。`set_hparams(step)`の後に`rec.lr(step)`。`opt.step()`の後に`if log_this: rec.after_step(step)`。
  - D13（loopの後）：`rec.finish()`と`hooks.finish()`。
- 確かめ（9節のテスト）：#37との差の行が、上のD1〜D13（とdocstringへの書き足し）だけであること。

## 6. 学習の中の推定の部品：`scripts/track3_sweep37_cbs.py`
- torchと標準ライブラリ、`track3_cbs_probe`、`track3_cbs_estimators`、`track3_sweep_common`だけをimportする（学習のコードはimportしない。model・optimizer・関数は渡される）。どの関数も学習の状態を変えない（`p.grad`・parameter・optimizerの状態は読むだけ、乱数を使わない）。
### 6.1 設定（環境変数、接頭`MUONH_`）【決定 2026-10-28 12:10 EDT、ユーザー】
- `track3_sweep_common.load_config`は`SWEEP_*`の未知の変数を拒むので、流れMの設定は`MUONH_*`にする。未知の`MUONH_*`はSystemExit。
  - `MUONH_SETTING`（必須）：表のsettingの名前（`dang`、`rec37`）。
  - `MUONH_PROBE`：`off`（既定）、`grid`、`steps`。8,192系列のprobe。
  - `MUONH_TRAIN_CBS`：`off`（既定）、`grid`、`steps`。学習の小分けの記録（`collector_v2`と`record_train`）。NSの記録も`record_train`の中で行う。
  - `MUONH_NS`：`off`（既定）、`grid`、`steps`。学習の小分けの記録なしのNSの記録だけ（決定10：ほか2水準の1×の6本で使う）。`MUONH_TRAIN_CBS`が`off`でないときに`off`以外を与えたらSystemExit（同じ点でNSの記録が2回にならないように）。
  - `MUONH_CBS_STEPS`：コンマ区切りの昇順の正の整数（上の3つのどれかが`steps`のとき必須、そうでなければ拒む）。各値は1〜K−1（Hooksで確かめる）。
  - `MUONH_CBS_DETERMINISM`：`keep`（既定）、`off_during_cbs`（決定論モードのとき、probe・`record_train`・NSの記録の計算のあいだだけ`torch.use_deterministic_algorithms(False)`にし、後で元の設定〔warn_onlyを含む〕に戻す。学習のmicrobatchのforward・backwardと、collectorのmicrobatchごとの足し込みには効かない。決定論モードでなければ何もしない）。
- `config_line(ccfg)`：設定、このファイルと表のSHA-256、予約shardの数を1行のJSONで。
### 6.2 予約したshard
- 定数`RESERVED_SHARDS`＝8【決定 2026-10-28 11:25 EDT、ユーザー。10:47の決定（4つ）を改めた。名前の順で95〜102番＝`fineweb_train_000096.bin`〜`000103.bin`。区画は1.3節のヘッダから11×7＋6＝83、推定点は65,536,000 tokensの格子の83番目（5,439,488,000 tokens）まで置ける】。`EXPECTED_TRAIN_SHARDS`＝103【決定 2026-10-28 12:10 EDT、ユーザー】。
- 理由：区画の決まり（65,536,000 tokensの格子のj番目の点は区画j−1、決定6）が流れMのすべてのrunで同じになるには、予約するshardの組が変わってはいけない（`reserved_shards`は最後のn個を名前の順に並べ、区画は最初の予約shardの先頭から数えるので、nやshardの数が変わると区画の位置がずれる）。後から増やせないので余裕を大きくとった：段階0・2で要る区画は最大33、段階3のtoken予算は未決（MuonWで3.28に届いたtokenは最大2.684Bで、8つならその2倍の5.37Bまで覆う）。段階3の上限5,439,488,000 tokensのrunでも、学習が使うのは55〜56 shardで、予約した95番より下。予約の後に流れMの学習で使えるのは0〜94番の95 shardで、そこに収まる最大のKは1/4×〜4×で72,390／36,195／18,050／9,025／4,465、TODO3の定義（25に切り捨て）のK_maxでは72,375／36,175／18,050／9,025／4,450【計算：`shard_plan`の規則で、1億tokensのshard 1つに762／381／190／95／47 batch】。段階2・3でどちらを上限に使うかは11-3・11-4で決める（このspecのコードはK_maxを使わない）。段階3の事前登録に「runの消費token（K×B）は5,439,488,000以下」と書く（11-4。厳密に要るのは、最後の推定点が84×65,536,000＝5,505,024,000に届かないこと）。
- `reserved(plan)`：trainのshard（`sorted(Path.cwd().glob("data/fineweb10B/fineweb_train_*.bin"))`、data loaderと同じ並び）がちょうど`EXPECTED_TRAIN_SHARDS`個であることを確かめ、`reserved_shards(files, n=RESERVED_SHARDS)`、`check_no_overlap(plan["shards_used"], 最初の予約shardの番号)`、`probe_blocks(reserved)`を返す。区画の数が83でなければSystemExit（ヘッダが1.3節と違う）。どれかが通らなければSystemExit。
- `guard_train_files(files)`：filesを1つずつ返すgenerator。予約したshard（`reserved`で決めたもの）を返す前に`assert_not_reserved`で例外（遅延して、data loaderが実際に開こうとしたときだけ）。予約したshardの一覧は`reserved`を呼んだときに決まる。写しでは、data loaderを初めて使う前（valのデータを読む前、D4）に`reserved`を呼ぶ。`reserved`より前にguardが使われたらRuntimeError。valのファイルは予約されていないので通る。
### 6.3 点の決め方（`Hooks`の中。probe・学習の小分けの記録・NSの記録で同じ）
- `grid`：s＝1〜K−1で`j = estimate_due((s−1)·B, s·B, EVAL_INTERVAL_TOKENS)`がNoneでないsが点。点のmはj（区画j−1）。この点の一覧は`eval_steps`から0とKを除いたものと等しい（違えばSystemExit）。
- `steps`：`MUONH_CBS_STEPS`のsが点。mは1から順の番号（区画0、1、…）。
- 各点で、K＝s＋1、LRの倍率＝MuonHのgroupの、step sでの`set_hparams`の倍率eta（#37の340〜349行と同じ式・同じ計算の順：progress＝s/K_train、progress＜1−cooldown_fracなら1.0、そうでなければ(1−progress)/cooldown_frac）。β＝MuonHのgroupの`mu`。
- probeが`off`でなければ、点のmの最大が区画の数以下であること（違えばSystemExit。学習の前に止まる）。
- `MUONH_PROBE`・`MUONH_TRAIN_CBS`・`MUONH_NS`のどれかが`off`でないとき、`dist.get_world_size()`が1であること（違えばSystemExit）。
### 6.4 `Hooks`
- テストのため、seq_len・probeの系列数・probeと学習の小分けのmicrobatchの大きさを引数で変えられるようにする（既定は1,024・8,192・8・64。写しは既定で呼ぶ）。
- probeの形【決定 2026-10-28 11:25 EDT、ユーザー：分子のずれの扱いは(A)】：8系列×1,024（mb_seq＝8、k＝1）だけ。8系列の小分けで分子が64系列の水準より小さく出ること（TODO11で𝔅の分子の分が0.85〜0.94倍）は、既知の偏りとしてtodo9に書く。64系列の組の記録は足さない。
- 構築：72行列＝`[(n, p) for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]`（modelの順）。72個であることと、MuonHのparamsの集合と等しいことを確かめる。`Alg1Tracker(PROBE_KEYS)`をprobe用と学習の小分け用に1つずつ。`ProbeRecorder(out, "cbs_probe")`・`ProbeRecorder(out, "cbs_train")`・`ProbeRecorder(out, "cbs_ns")`（使うときだけ作る）。`<out>/cbs_events.jsonl`（排他的に作る）。構築のときに、72行列の名前・形・‖W_l‖_F（float64で計算）を`cbs_events`に1行（kind "radius"、step 0の前）。
- 72行列の‖W_l‖_Fの記録の理由：HyperBallでは194行の倍率が打ち消され、共通のlrでの1歩は行列ごとにlr×‖W_l‖_Fの長さになる（1.1）。今の合成（13-1・13-2のc_l＝√max(1, m/n)の重み）は、段階2の事前登録の前に導出とレビューで見直す（計画3節2・4節）。そのとき、記録した行列ごとの値から合成を計算し直せるように、‖W_l‖_Fを残す。
- `before_step(s)`：sがprobeの点なら、`probe_data(load_shard, blocks, m)`、（6.1の決定論の設定）、`record_probe(model, params, names, tracker, data, step=s, tokens=s·B, m=m, lr_mult=…, weights=params, beta=mu, K=s+1, mb_seq=8, k=1)`。cbs_eventsに1行（kind "probe_step"、step、m、決定論の設定の前後、時計で測った秒、72行列の‖W_l‖_F）。例外を出さない（記録して学習を続ける）。
- `begin_microbatches(s, n_mb, inputs, targets)`：sが学習の小分けの記録の点（`MUONH_TRAIN_CBS`）なら、`collector_v2(params, n_mb, k=1, mb_seq=64, names=names)`を作る。あわせて学習batchのtoken列のSHA-256（inputsの全部と、targetsの最後の1 token＝bufのB＋1個を、uint16のlittle-endianのbytesにしたもの。`read_block`のSHA-256と同じ決まり）と`sweep.data_position(plan, s)`を、cbs_eventsに1行（kind "train_batch"）。
- `after_microbatch(i)`：collectorがあれば、`torch.cuda.synchronize()`の後に`collector.after_microbatch(i)`（backwardの残りを記録の秒に入れないため。同期にかかった秒はcbs_eventsの点の行に別に書く）。CUDAがなければ同期しない。
- `before_opt_step(s)`：MuonHの状態は`opt.state.get(p)`で読む（`opt.state`はdefaultdictなので、`opt.state[p]`と書くと空の項目ができる）。`ns_sources = [(p.grad, 状態の"momentum"があればそれ、なければtorch.zeros_like(p)) for p in params]`。
  - collectorがあれば、（6.1の決定論の設定）、`record_train(collector, tracker, step=s, tokens=s·B, lr_mult=…, weights=params, beta=mu, K=s+1, ns_sources=ns_sources, ns_fn=ns_fn)`。終わったらcollectorを捨てる。
  - sが`MUONH_NS`の点なら、（6.1の決定論の設定）、`E.ns_stats_all(ns_sources, mu, ns_fn, timer)`を`cbs_ns`に1行【決定 2026-10-28 12:10 EDT、ユーザー】（kind "cbs_ns"、step、tokens、lr_mult、β、K、行列ごとの名前と値、秒、例外のときはinvalidと理由）。
  - どちらも例外を出さない。点の行に72行列の‖W_l‖_Fを書く（cbs_eventsの1行、kind "train_step"）。
- logとconsoleには推定値を出さない（status、点、区画の番号、秒だけ）。推定値は`cbs_*.jsonl`のファイルにだけ書く（推定値を開かない決まりは11-2のtodo9で決める。決定11）。
- `finish()`：記録のファイルを閉じ、`<out>/cbs_summary.json`（設定、予約したshardの番号・ファイル・ヘッダのtoken数、区画の数、計画した点の一覧、kindごと・statusごとの点の数、probeの秒の中央値〔first_callを除く〕と1回目の秒、学習の小分けの記録とNSの記録の秒の中央値、‖W_l‖_Fの最初と最後の相対差の最大）を書く。atexitでも、書けるところまで書く（MuonWの`Recorder`と同じ扱い）。
- 置く位置の理由：probeはstep sの始め（評価・保存の後、学習のmicrobatchの前）。このとき`p.grad`はすべてNone（前のstepの`zero_grad(set_to_none=True)`の後）。NSの記録と学習の小分けの記録は、`opt.step()`の前（`muon_update`が`p.grad`を上書きする前）。

## 7. 時計【決定5】
- 評価のあいだは止める（#37のまま）。保存のあいだも止める（D10）。probe、学習の小分けの記録、NSの記録は止めない（学習の時間に入る）。部品の秒はそれぞれの記録に残る（probe：`cbs_probe`の`seconds`、学習の小分け：`cbs_train`の`seconds`、NS：`cbs_ns`の`seconds`、同期：`cbs_events`、保存：`metrics.jsonl`の`save`の`seconds`）。RQ3の実時間の定義は11-2（todo9）で決める。

## 8. CLAUDE.mdへの書き足し【決定 2026-10-28 12:10 EDT、ユーザー】
- 10節：`~/soap-cbs-repro`の文の後に「It was never created: TODO4 and TODO5 stage (a) were moved unrun to `experiments/archive_2026-10/` (2026-10-28).」を足す（元の文は消さない）。続けて新しい項目「A fourth working tree on Bridges-2, `~/soap-cbs-muonh` (pull only), is for the stream M (MuonH, specs 11-x, todo9) jobs, both training and save-reading jobs. While a stream M job is running or waiting, do not pull in it (decided 2026-10-28, spec 11-1).」を足す。
- 5節：最後の例外の後に「Exception for stream M (MuonH, todo9, decided 2026-10-28, spec 11-1): the W&B group is `exp03-step5-muonh-s<stage>` (s0, s2, s3); runs are named `exp03-step5-muonh-s<stage>_<role>_B<batch tokens>_K<steps>_j<jobid>`. Stage 0 roles: `dang`, `rec37`, `det-orig`, `det-copy`, `recheck`, `timing`. `job_type` and the ledger role are `step5_muonh_s0` for the training runs (`dang`, `rec37`) and `step5_muonh_s0_<role>` with `-` written as `_` for the others (e.g. `step5_muonh_s0_det_orig`); ledger `method` is `muonh_dang_tuned` (Dang et al.'s settings) or `muonh37` (the #37 record's settings). Later stages fix theirs in their spec.」を足す。
- ほかの節は変えない。

## 9. テスト：`tests/test_sweep37.py`（CPU、GPUなし、ネットワークなし）
1. 取り込み：`track3_37_muonh.py`が410行でSHA-256が1.1の値。`SHA256SUMS`の最後の行がそのファイルの行で、それより前の行が変わっていない。`SOURCE.md`の前の部分が変わっていない。`--add-37`の確かめの関数が、行数・SHA-256・logの数・logのコードの部分・既にあるファイルの、それぞれの違いで止まること（作り物の入力で）。
2. 表：4節の表の値と一致（期待値をテストに直接書く）。dangに262144がない、rec37は524288だけ、表にないsetting・batchでSystemExit。torchをimportしない。`save_steps`が`track3_tuned_hparams.save_steps`と同じ値（Kを1〜20,000の範囲のいくつかで）。
3. #37との差：`difflib`で、削った行と足した行がD1〜D13（とdocstringへの書き足し）の一覧と一致する（`test_todo8_sweep.py`の`test_the_copy_differs_from_36_only_by_sec_4`と同じ形）。2節の関数・classが#37と同じ文字列。
4. rec37の1×が#37のoptimizerを作る：小さなmodel（`test_todo8_sweep.py`の`Tiny`と同じ考え方）で、写しのoptimizerの部分と#37のoptimizerの部分をそれぞれ実行し、param_groupsの全key（params以外）とparamsの並びが一致する。K＝3,250の全stepで、`set_hparams`のlrが#37と`==`で一致する。
5. dangの各行：作られるgroupの値が表と一致し、lrのscheduleが`(1−progress)/cooldown_frac`の式と一致する。
6. 評価点：1×・K＝3,250の`eval_steps`が#37の評価点（0、125、…、3,250）と一致する。
7. 点：1/4×・1×・2×・4×と、Dangらの長さとその1.3倍のKで、`grid`の点が`eval_steps`から0とKを除いたものと等しく、mが格子の番号、区画がm−1、K＝s＋1、`initial_lr × LRの倍率`が`set_hparams(s)`の後のMuonHのgroupのlrと`==`で一致する。`steps`のmが1からの順。`MUONH_CBS_STEPS`の誤り（K以上、重複、昇順でない、`steps`でないのに与えた）でSystemExit。
8. 予約したshard：作り物のshard（ヘッダは学習と同じ形、最後の8個を1.3節のtoken数にする。1億tokensの中身は作らず、ヘッダだけを書いた疎なファイルにする。9のSHA-256のテストは小さいshardでよい）で、103個でないとSystemExit、予約は名前の順の最後の8個、区画が83、区画の数が83でないとSystemExit、`check_no_overlap`、`guard_train_files`が予約したshardに来たときだけ例外を出しそれより前のファイルは返すこと、valのファイルは通すこと、点が区画より多いとSystemExit、world_sizeが1でないとSystemExit（推定のどれかが`off`でないとき）。
9. 学習batchのSHA-256：作り物のshardで、`begin_microbatches`のSHA-256が同じ位置の`read_block`の決まりのSHA-256（buf＝tokens[pos:pos+B+1]のuint16のbytes）と一致する。
10. 学習を変えないこと：小さなmodelと、#37の`MuonH`・`muon_update`（写しから取り出す。`dist`はgloo・world_size 1か、テストの中で置き換える。`@torch.compile`がCPUで動かなければテストの中だけ外してよく、そのことを報告に書く）で数stepの学習を、Hooksあり（probe・学習の小分けの記録・NSの記録をいくつかのstepで、seq_lenと区画の大きさは小さくしてよい）となしで走らせ、parameterとoptimizerの状態がビット単位で同じ。probeの前に`p.grad`がすべてNone。記録の行のstatusがok、学習の小分けの行に`ns`がある。step 0の前後で`len(opt.state)`がHooksありとなしで同じ（`.get`で読んでいる）。
11. 時計：D10の形で、保存にかかった秒だけt0が後ろにずれる（保存を作り物の遅い関数に置き換えて）。
12. 設定：未知の`MUONH_*`でSystemExit。`MUONH_SETTING`がないとSystemExit。`MUONH_TRAIN_CBS`と`MUONH_NS`を両方`off`以外にするとSystemExit。`SWEEP_*`の扱いが`track3_sweep_common`のまま（未知の`SWEEP_*`は拒まれる）。
13. NSの記録だけ：`MUONH_NS=grid`で、`cbs_ns`の行が点ごとに1行、72行列の値があり、collectorが作られない。
14. ‖W_l‖_F：構築時と各点の行に72個あり、HyperBallで学習した小さなmodelでは相対差が1e-6以下で一定。
15. 決定論の切り替え：`MUONH_CBS_DETERMINISM=off_during_cbs`で、probe・`record_train`・NSの記録のあいだだけ`torch.are_deterministic_algorithms_enabled()`がFalseになり、後で元の値（warn_onlyを含む）に戻る（CPUで、作り物の計算で）。
16. 2節のファイルのSHA-256が変わっていない。既存のテストが変えずに全部通る。

## 10. しないこと
- 2節のファイル・既存の`third_party/`のファイルの変更。jobのファイル・ledger・W&B・判定の作成（11-2）。ジョブの投入。Bridges-2への接続。
- 決定の記録にない推定量・点・設定の追加。必要と思ったら報告に書く（CLAUDE.md 3節）。

## 11. 報告（チャットに出す）
1. 変えたファイルの一覧（パスと行数の増減）。
2. `pytest`の出力の全文。
3. 2節のファイルのSHA-256（`sha256sum`）と、`git diff 5966575 -- <2節のファイル>`が空であること。`third_party/`の差が`track3_37_muonh.py`の追加と、`SHA256SUMS`・`SOURCE.md`の末尾への追加だけであること。
4. `--add-37`の実行の出力（cloneのpath、HEAD、書いたファイルのSHA-256）。
5. 写しと#37の`diff`の全文。`scripts/track3_sweep37_cbs.py`の全文。
6. 静的な確かめ（実装はしない）：probe・学習の小分けの記録・NSの記録の経路（13-1・13-2の関数を含む）で使うtorchの演算のうち、`torch.use_deterministic_algorithms(True)`のときにCUDAで例外になると文書に書かれているもの（PyTorch 2.14の文書で）。なければ「なし」。11-2のrun 3で`MUONH_CBS_DETERMINISM`をどちらにするかを決める材料にする。
7. specと違う実装にした点、spec外で判断した点（なければ「なし」）。
8. CPUのテストでは確かめられないこと（GPUでの時間とメモリ、8系列のmicrobatchでのcompileのやり直し、bf16の勾配、決定論モードでの動作、予約したshardの実物など）。
9. `git status`と`git diff --stat main`。

## 12. 作業の順序と受け入れ条件
1. ブランチ`feat/11-1-muonh-copy`をmain（`5966575`）から作る。このspecは作業ツリーに置いてある（まだcommitされていない）ので、そのまま含める。
2. 3→4→6→5→8の順に実装し、9節のテストを書く。
3. 受け入れ条件：テストがすべて通る。2節のファイルが変わっていない。既存のテストが変えずに通る。11節の報告。
4. commit・merge・pushはしない（チャットのレビューの後に、ユーザーが行う）。
- 運用（ユーザーが行う。実装しない）：mergeの後、Bridges-2に`~/soap-cbs-muonh`を作るのは11-2の手順で行う。

## 改定1（2026-10-28 12:3x EDT、チャットのClaude。実装中のClaude Codeの質問への答え。ユーザー承認 12:37 EDT）
- 食い違い：3節（`SHA256SUMS`に#37の1行を足す）と、2節・12節（既存のテストを変えずに全部通す）がぶつかる。既存の`tests/test_todo1_track3.py`の`test_third_party_files_have_the_spec_sha256`（208〜221行）は、`SHA256SUMS`に並ぶファイルがちょうど5つ（#12・#19・dataのscript・`LICENSE`・#36）で、この順であることを確かめる。#36を足したspec 10-1の改定1（commit `8101eda`）でも、このテストを直していた。
- 改める：2節の「既存のテスト（変えずに全部通る）」の例外として、この1つのテスト関数だけを直す。直し方：#36のときと同じく、最初のloop（`X.CODES + [X.CODE_36]`のSHA-256の照合）と名前の一覧の末尾に`X.CODE_37`を足し、docstringを「#36の行の次に#37の行が最後」に改める。ほかのassertと、ほかのテストは変えない。`SHA256SUMS`の既存の5行は1バイトも変えず、末尾に#37の1行だけを足す。
- 確かめ：11節の報告の3で、`git diff 5966575 -- tests/`はこの1関数の差だけになる。その差の全文を報告に入れる。既存のsbatchは`sha256sum -c third_party/modded_nanogpt/SHA256SUMS`で照合するだけなので、行が増えても既存のファイルの照合は変わらない。`SHA256SUMS`自体のSHA-256を固定しているスクリプト・テストはない（2026-10-28 12:3x EDT、`scripts/`・`experiments/`・`tests/`を検索して確かめた）。
