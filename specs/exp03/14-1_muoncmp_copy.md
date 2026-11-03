# spec 14-1：TODO12 段階1 Muon1とMuon2の写し、設定の表、行列ごとの記録、段階1のテストのjob

- 作成：2026-11-02（チャットのClaude）。状態：2026-11-02 21:52 ESTユーザー承認（独立レビュー1回の指摘を反映済み）。改定1（2026-11-02 23:16 ESTユーザー承認、GPUのrunの前）と改定2（2026-11-03 00:32 ESTユーザー承認、段階1の基準の確定、GPUのrunの前）を末尾に記録し、本文に反映した。
- 事前登録：`experiments/exp03_track3_baseline/todo/todo12.md`の「段階1」（このspecと同じcommitで入る）。
- 決めたこと：todo12.mdの「決めたこと」S1〜S10（2026-11-02、ユーザー）と「提案」P1〜P7（2026-11-02 21:52 ESTにすべて承認）。全体の計画：Claude Docs「MuonW・MuonH・Muonの比較実験計画書」（rev 99）。
- このspecとtodo12.mdが食い違ったら、実装を止めてチャットで聞く（CLAUDE.md 1節）。
- 流れM・流れKの結果を開かない（16節）。

## 0. 目的と範囲
- Muon1（MuonWから行列のWDだけを外す）とMuon2（MuonHからHyperballの処理だけを外し、LRを別に持つ）を、比較相手と同じファイルの中の1か所の違いとして作る。
- 4手法に、seed、72行列のノルムと回転角の毎stepの記録、予約shardの仕組み、この計画専用の設定の表を入れる。段階2・3が渡す設定（公開記録とDangらの設定、全バッチ、βの上書き、LRの倍率、seed、保存、記録）は、このspecのコードですべて受け取れるようにする（段階1でテストした学習のコードを、段階2・3でそのまま使うため）。設定の表に後で行を足すときは、表のSHA-256だけが変わり、A2だけをやり直す。
- 段階1のテスト（todo12.mdのA1〜A7、B0〜B7、ctl）を実装する。GPUのテストは1つのjobにまとめる。
- ジョブは投入しない（CLAUDE.md 2節）。commit・merge・pushはしない（15節）。

## 1. 前提とする事実【照合済、origin/main `45acd02`、2026-11-02】
| ファイル | 最後に変わったcommit | SHA-256 |
|---|---|---|
| `scripts/track3_sweep36_tuned.py` | `701ed35` | `4276e1a6d9a325157d9afb27be25ee704eb5db3920e29b678d8a278f6c2b79bf` |
| `scripts/track3_sweep37_tuned.py` | `456ac2a` | `82e25267bf0fc4a1d329c8a9a28bd7eeb9d28a30be5065c1204fd099b964acc2` |
| `scripts/track3_sweep_common.py` | `b525d07` | `a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a` |
| `scripts/track3_cbs_estimators.py` | `93e96b0` | `ca8270a9005133c328791791cd803d5a6bc7b55e2f50f1b4eb6609bf0a698551` |
| `scripts/track3_cbs_probe.py` | `caa4771` | `70503978f486d5286e4ff9b2c1cf641d767c39f13aa8fe4f6ea7071b0f161881` |
| `scripts/track3_probe.py` | `e42724c` | `a7559b4830dc07681fda9c1e93ae5dd12c482820637a9ca6e8e08a661f319ca0` |
| `scripts/track3_probe_compare.py` | `b525d07` | `cfe97c4b249abd1d7c668888663e082ca0312602c2bf834816156739429c50b4` |
| `scripts/track3_tuned_hparams.py` | `701ed35` | `47c8b04b1c17e5ecc7908d9f115f39bc8917dbfc5981cb1f35d21e2a279d24c2` |
| `third_party/modded_nanogpt/track3_36_muon.py` | `8101eda` | `d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec` |
| `third_party/modded_nanogpt/track3_37_muonh.py` | `456ac2a` | `0e6bec478444692ce83f3c94f98f3ea1b09a899310bd38360f0637d0f7958403` |

- `track3_sweep36_tuned.py`：`Muon.step`は`p.mul_(1 - group["lr"] * group["weight_decay"])`の後に`p.add_(update, alpha=-group["lr"])`。設定は`track3_tuned_hparams.hparams(cfg.batch_tokens)`から読み、cooldownの割合は全groupで1つ（`set_hparams(step, cooldown_frac=hp.cooldown_frac)`）。初期値は名前に`proj`を含む重みを0（281〜282行。72行列のうちattn.projとmlp.projの24行列は‖W₀‖＝0）、embedを`normal_()`、他を`normal_(std=0.33**0.5/fan_in**0.5)`。Muonは行列を大きさの順に安定ソートする（197行）。
- `track3_sweep37_tuned.py`：`MuonH.step`は`scale_invariant_update_(p, update, group["lr"])`（W−η‖W‖U/‖U‖を作り、元の‖W‖に戻す。214行の`lr*update*p_norm/u_norm`はbfloat16のまま計算される【推測：PyTorchの型昇格の規則】）。groupごとに`cooldown_frac`（補助は`hp.aux_cooldown_frac`、行列は`hp.matrix_cooldown_frac`）。初期値は全重みを`normal_`の後にattn.proj×1.25、mlp.proj×3.0、mlp.fc×1.5。data loaderは`cbs.guard_train_files(files)`を通す。学習中の推定（`cbs.Hooks`）を持つ。保存の時間は学習の時間から除く（`t0 += ...`）。冒頭の説明は流れMの写しとしての説明。
- 2つのファイルとも`muon_update`（Nesterov、Newton-Schulz 12回、`max(1, rows/cols)**0.5`）は同じ。学習で乱数を使うのは初期値の`normal_`だけ（dropout、shuffleなし。データはshardを名前順に頭から読む）。各層の行列は6つ（q、k、v、attn.proj、mlp.fc、mlp.proj）で12層、72行列。
- `track3_sweep_common.load_config`は`SWEEP_`で始まる知らない変数を拒否する。新しい設定は`SWEEP_`で渡さない。`Recorder.save`はモデル、optimizerの状態、データの位置を保存する。
- `track3_probe.py`（TODO2）：コードを変えずにrunpyで走らせ、更新回数sが`PROBE_STEPS`のとき、step直前の全パラメータとoptimizerの状態と各groupの設定を保存する（optimizer、group、パラメータの順。名前は持たない）。`PROBE_DETERMINISTIC`は`0`か`1`で必須（74〜76行）。`1`では`CUBLAS_WORKSPACE_CONFIG=:4096:8`が要り、`torch.use_deterministic_algorithms(True)`を呼ぶ。`PROBE_STEPS=0`を受け付ける（61〜68行）。`PROBE_STOP`は`PROBE_STEPS`の最大と等しい。`track3_probe_compare.py`は2つのrunの保存をビット単位で比べ、logを`track3_log`で読む。`track3_log`は`tuned_hparams: `で始まる行を飛ばし、それ以外で`val_loss`を含む形の違う行を`malformed`にする。
- TODO2の決定論モードのjob 49825460（250 stepのrun 2本、step 250までの8回の保存）は0:27:13で、seedを入れた別プロセスのrunがビット単位で一致した（todo2.md 145行・151行）。
- 共有の`track3_cbs_probe.py`：`reserved_shards(files, n)`（名前順の最後のn個）、`check_no_overlap`、`assert_not_reserved`、`probe_blocks`、`header_tokens`。推定量は𝔅_MuonH、S1、KL-SOAP-H用で、𝔅_Muonはない（spec 14-2）。
- 公開記録：Track 3のREADME（commit `4ea6b93`）93行：#36 3,250 step、3.2787（n＝10）。94行：#37 3,250 step、3.2786（n＝10）。

## 2. 変えてはいけないもの【決定】
- 共有の3つのファイル：`scripts/track3_cbs_estimators.py`、`scripts/track3_cbs_probe.py`、`scripts/track3_sweep_common.py`（流れKの引き継ぎの決まり）。
- 既存の学習のコードと表：`scripts/track3_sweep36.py`、`scripts/track3_sweep36_tuned.py`、`scripts/track3_sweep37_tuned.py`、`scripts/track3_tuned_hparams.py`、`scripts/track3_muonh_hparams.py`、`scripts/track3_sweep37_cbs.py`、`scripts/track3_probe.py`、`scripts/track3_probe_compare.py`、`scripts/track3_log.py`、`third_party/`。
- 既存のテストは変えずに全部通ること。既存のledger・W&Bのrun・結果のファイル・log（CLAUDE.md 3節）。
- data loader、モデル、初期値の式、lossの和、勾配の集約、評価の規則、optimizerの式（下の5節・6節の違いを除く）。

## 3. 設定の表：`scripts/track3_cmp_hparams.py`【決定 S3】
標準ライブラリだけ。データと、設定を決める関数`resolve`だけを置く。値は下の表の桁をそのまま書き、行ごとに出典をコメントで書く。

### 3.1 MuonWの組（pair `w`）
| setting | batch tokens | muon_lr | muon_wd | muon_mu | adam_lr_embed | adam_lr_head | adam_lr_scalar | adam_beta1 | adam_beta2 | adam_eps | adam_wd | cooldown_frac | ref_steps | ref_val_loss | 出典 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rec | 524288 | 0.025 | 0.05 | 0.95 | 0.7 | 0.004 | 0.015 | 0.8 | 0.95 | 1e-10 | 0.001 | 0.7 | 3250 | 3.2787 | #36の記録のコード287〜292行・301行（muは`Muon`の既定値）。ref：Track 3のREADME（`4ea6b93`）93行 |
| dang | 131072 | 0.0176777 | 0.025 | 0.95 | 0.494974 | 0.00282842 | 0.0106066 | 0.8 | 0.993629 | 1e-10 | 0.001 | 0.8 | 13000 | 3.2656 | `track3_tuned_hparams.py`（TODO8）の行と同じ値 |
| dang | 262144 | 0.0210224 | 0.05 | 0.95 | 0.588627 | 0.00336358 | 0.0126134 | 0.8 | 0.984992 | 1e-10 | 0.001 | 0.8 | 6500 | 3.2678 | 同上（Dangらの256Kの設定） |
| dang | 524288 | 0.025 | 0.05 | 0.95 | 0.7 | 0.004 | 0.015 | 0.8 | 0.964645 | 1e-10 | 0.001 | 0.7 | 3250 | 3.2774 | 同上 |
| dang | 1048576 | 0.025 | 0.1 | 0.95 | 0.989949 | 0.00565685 | 0.0212132 | 0.8 | 0.930539 | 1e-10 | 0.001 | 0.8 | 1625 | 3.3108 | 同上 |
| dang | 2097152 | 0.025 | 0.1 | 0.95 | 0.7 | 0.004 | 0.015 | 0.858579 | 0.907 | 1e-10 | 0.001 | 0.4 | 813 | 3.3659 | 同上 |

### 3.2 MuonHの組（pair `h`）
| setting | batch tokens | muon_lr | muon_mu | adam_lr_embed | adam_lr_head | adam_lr_scalar | adam_beta1 | adam_beta2 | adam_eps | adam_wd | aux_cooldown_frac | matrix_cooldown_frac | ref_steps | ref_val_loss | 出典 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rec | 524288 | 0.018 | 0.95 | 0.91 | 0.0064 | 0.0195 | 0.8 | 0.95 | 1e-10 | 0.001 | 0.85 | 1.0 | 3250 | 3.2786 | #37の記録のコード321〜335行（muは`MuonH`の既定値）。ref：Track 3のREADME（`4ea6b93`）94行 |
| dang | 131072 | 0.009 | 0.95 | 0.3 | 0.003125 | 0.01 | 0.8 | 0.99363 | 1e-10 | 0 | 0.4 | 1.0 | 13000 | 3.2629 | Dangら Table 13・14、Table 15の1行目（β2の5桁）。adam_lr_headとadam_lr_scalarは512Kの値×0.5【計算：F.7「3つの補助LRは同じ倍率で動く」、表示0.00313と一致】 |
| dang | 524288 | 0.018 | 0.95 | 0.6 | 0.00625 | 0.02 | 0.85858 | 0.975 | 1e-10 | 0 | 0.4 | 1.0 | 3250 | 3.2772 | Table 13・14、Table 16の1行目（β1の5桁） |
| dang | 1048576 | 0.025456 | 0.95 | 0.6 | 0.00625 | 0.02 | 0.9 | 0.95125 | 1e-10 | 0 | 0.4 | 1.0 | 1625 | 3.3074 | Table 13・14、Table 17の1行目（ηMとβ2の5桁） |
| dang | 2097152 | 0.036 | 0.95 | 0.6 | 0.00625 | 0.02 | 0.9 | 0.93442 | 1e-10 | 0 | 0.4 | 1.0 | 813 | 3.3715 | Table 13・14、Table 18の1行目（β2の5桁） |

- Dangらの公開コード（commit `be3822d`）：`llm/configs/protocol.yaml` 39行の`H/muon`は行列のcooldownが`full`（1.0）、`llm/src/bsz_lm/recipes.py` 106〜108行はHyperballの設定で行列と補助のWDを0に限る、補助Adamのepsは1e-10（`optimizers.py` 369行）【照合済】。
- 1/2×（262144）のdangの行は入れない【提案 P6】。段階3のspecで決める（両隣の幾何平均を、βそのものに取るか1−βに取るかが未決）。

### 3.3 Muon2の基準のLR【決定 S6、提案 P6】
- `MUON2_BASE_LR = {("rec", 524288): 0.025, ("dang", 524288): 0.025}`。他のバッチは入れない（段階3のspecで決める）。

### 3.4 `resolve(pair, cfg, batch_tokens)`
- `cfg`は4節の`CmpConfig`。戻り値はpairごとのNamedTuple（pair `w`は3.1の列のうち`setting`・出典を除いたもの、pair `h`は3.2の列＋`hyperball`）と、どの行を使い何を上書きしたかの`dict`。
- 行は`(cfg.setting, batch_tokens)`。表になければ`SystemExit`（学習の前）。
- pair `w`：`muonw`は行のまま。`muon1`は`muon_wd`を0にする。`muon1`で`cfg.restore`が真なら行の`muon_wd`のまま（B4用）。
- pair `h`：`muonh`は`hyperball=True`、`muon_lr`は行のまま。`muon2`は`hyperball=False`、`muon_lr`は`MUON2_BASE_LR[(setting, batch)]`（なければ`SystemExit`）。`muon2`で`cfg.restore`が真なら`hyperball=True`、`muon_lr`は行のまま（B4用）。
- `cfg.mu`があれば`muon_mu`を上書き（0≤μ＜1）。`cfg.lr_mult`（既定1.0）を行列の`muon_lr`に掛ける（補助のLRには掛けない）。
- `restore`は`muon1`・`muon2`だけで受け付ける（他は`SystemExit`）。

## 4. 共通の部品：`scripts/track3_cmp_common.py`
torchと標準ライブラリだけ。学習のコードは読み込まない。共有の`track3_cbs_probe.py`は読み込むだけで変えない。

### 4.1 設定：`load_config(pair, env=None)` → `CmpConfig`
| 変数 | 必須 | 値 |
|---|---|---|
| `CMP_METHOD` | 必須 | pair `w`：`muonw`・`muon1`、pair `h`：`muonh`・`muon2` |
| `CMP_SETTING` | 必須 | `rec`・`dang` |
| `CMP_SEED` | 必須 | 0以上の整数 |
| `CMP_MU` | 任意 | 0≤μ＜1の数 |
| `CMP_LR_MULT` | 任意（既定1） | 正の数 |
| `CMP_RECORD_MATRIX` | 任意（既定1） | `0`・`1` |
| `CMP_RESTORE` | 任意（既定0） | `0`・`1` |
- 知らない`CMP_`の変数、範囲外の値は`SystemExit`（学習の前）。`config_line(cfg)`でlogに1行（`cmp_config: `で始め、`val_loss`の文字を含めない）。

### 4.2 予約shard【決定 S4、提案 P4】
- 定数：`TRAIN_PATTERN = "data/fineweb10B/fineweb_train_*.bin"`、`EXPECTED_TRAIN_SHARDS = 103`、`RESERVED_SHARDS = 8`、`EXPECTED_BLOCKS = 83`、probeのblockの大きさは共有の`PROBE_SEQS`と`SEQ`。
- `reserved(plan)`：shardの数が103でなければ`SystemExit`。`P.reserved_shards(files, n=8)`で予約shardを決め、`P.check_no_overlap(plan["shards_used"], 最初の予約shardの番号)`で学習の計画が届かないことを確かめ、blockが83でなければ`SystemExit`。結果をmodule内に持ち、`dict`（shard、block数）を返す。
- `guard_train_files(files)`：`reserved`の前に呼ばれたら`RuntimeError`。1つずつ`P.assert_not_reserved`を通して返す。

### 4.3 seedと初期値のハッシュ【決定 S7】
- `seed(n)`：`torch.manual_seed(n)`を呼ぶだけ。
- `init_hash(model)`：パラメータを`model.named_parameters()`の順（改定1のR7）に、名前・dtype・形・CPUに移した値のバイト列でSHA-256にする。rank 0だけ。

### 4.4 72行列の記録：`MatrixRecorder`【決定 S8】
- 対象：`model.blocks`の2次元のパラメータ（72個、`named_parameters()`の順〔改定1のR7〕で固定し、72でなければ`SystemExit`）。
- `before_step()`：`torch.no_grad()`の中で、72行列をfloat32の作業用の領域に写す（領域は最初に1回だけ確保）。記録がオフなら何もしない。
- `after_step(step)`：`torch.no_grad()`の中で、行列ごとに、更新前の重みW_t（写したもの）と更新後の重みW_{t+1}をfloat64にして（行列1つずつ、作業用の領域は使い回す）、
  - ノルム：‖W_t‖＝√(Σ W_t²)。
  - 回転角：dot＝Σ W_t W_{t+1}、r＝dot/‖W_t‖、T＝W_{t+1}−(dot/‖W_t‖²)W_t、φ＝atan2(‖T‖, r)。Xiaoらの`stable_weight_step_angle`（`experiments/alignment/train.py`、commit `80b4741`）と同じ式で、要素の計算もfloat64で行う（Xiaoらの関数は呼ばない）。
  - ‖W_t‖＝0のとき（pair `w`のattn.projとmlp.projのstep 0とstep 1。step 0では出力層の重みが0なので72行列の勾配がすべて0になり、この24行列はstep 1でも0のまま。改定2のR9）は、ノルムを0、回転角をNaNにする（式が定義できないため。止めない）。
  - 値はGPUの上のfloat64の配列にためる（stepごとにCPUと同期しない、`.item()`を使わない）。
  - 自分の時間をCUDA eventで測り、ためる（読むのは`flush`のとき）。
- `flush()`：たまった行を`<SWEEP_OUT>/matrix_geometry.f64`（little-endianのfloat64、1行＝step、72のノルム、72の回転角の145値）に追記する。評価の後で時計が止まっている間（学習の時間に入らない位置）、`finish()`、プロセスの終わり（atexit）で呼ぶ。`matrix_geometry.json`に、行列の名前の順、列の意味、単位（ノルム：重みの単位、回転角：rad）、NaNの意味（‖W_t‖＝0）、行数、記録自身の時間の合計、式の出典を書く。
- 学習の値を書き換えない。乱数を使わない。記録がオフのとき、学習のloopで追加の計算をしない。

### 4.5 `hparams_extra(...)`
- `hparams.json`と`tuned_hparams: `の行に足す内容をまとめる：pair、method、setting、seed、`CMP_*`の全値、`resolve`の戻り値と上書きの`dict`、`init_sha256`、表と共通の部品のファイルのパスとSHA-256、予約shardの情報、記録の有無。

## 5. MuonWの組の写し：`scripts/track3_cmp_w.py`【決定 S2】
`scripts/track3_sweep36_tuned.py`を写し、違いは次だけにする（`git diff --no-index`をレビューに出す）。
1. 冒頭の説明の前に、このファイルの説明（TODO12、spec 14-1、muonwとmuon1を切り替えること）を数行足す。元の説明は変えない。
2. `import track3_tuned_hparams`を`import track3_cmp_hparams`と`import track3_cmp_common as cmp`に置き換える。
3. `cfg = sweep.load_config()`の後で、`ccfg = cmp.load_config("w")`、`hp, hp_src = track3_cmp_hparams.resolve("w", ccfg, cfg.batch_tokens)`、`print0(cmp.config_line(ccfg))`。
4. `plan = ...`の後で`res = cmp.reserved(plan)`。data loaderの`file_iter = iter(files)`を`iter(cmp.guard_train_files(files))`にする。
5. 初期値を作るloopの直前に`cmp.seed(ccfg.seed)`、loopの直後にrank 0で`init_sha = cmp.init_hash(model)`。
6. optimizerを作る行は変えない（`hp`の値が`resolve`の結果になる。muon1は`hp.muon_wd`が0）。
7. `hparams.json`と`tuned_hparams: `の行の中身を、表のファイルを`track3_cmp_hparams`にし、`cmp.hparams_extra(...)`を足したものにする。
8. `Recorder`を作った後に`mrec = cmp.MatrixRecorder(...)`。`for opt in optimizers: opt.step()`の直前に`mrec.before_step()`、直後に`mrec.after_step(step)`。評価の後で時計を再開する前に`mrec.flush()`、`rec.finish()`の後に`mrec.finish()`。
9. それ以外（モデル、初期値の式、data loaderの式、評価、勾配の記録、保存、時間の測り方）は変えない。新しく足す`print0`の行は、`tuned_hparams: `か`cmp_config: `で始め、それ以外に`val_loss`の文字を含めない。
- muonwとmuon1の違いは、`resolve`が返す`muon_wd`の値だけ。このファイルの中に手法で分かれるコードを置かない。

## 6. MuonHの組の写し：`scripts/track3_cmp_h.py`【決定 S2・S5】
`scripts/track3_sweep37_tuned.py`を写し、違いは次だけにする。
1. 冒頭の流れMの写しとしての説明（1〜5行）を、このファイルの説明（TODO12、spec 14-1、muonhとmuon2を切り替えること、元は37_tuned）に置き換える。#37の説明（`train_gpt_simple_muonh.py`以下）は変えない。
2. `import track3_muonh_hparams`と`import track3_sweep37_cbs as cbs`を外し、`import track3_cmp_hparams`と`import track3_cmp_common as cmp`を足す。
3. `ccfg = cbs.load_config()`と`hp = track3_muonh_hparams.hparams(...)`を、5節の3と同じ形（pair `h`）にする。`cbs.config_line`を`cmp.config_line`にする。
4. `res = cbs.reserved(plan)`を`res = cmp.reserved(plan)`に、`cbs.guard_train_files`を`cmp.guard_train_files`にする。
5. 5節の5と同じ（seedと初期値のハッシュ）。
6. `MuonH`に`hyperball`を足す：`__init__(self, params, lr=0.014, mu=0.95, hyperball=True)`、`defaults = dict(lr=lr, mu=mu, hyperball=hyperball)`。`step`の`scale_invariant_update_(p, update, group["lr"])`を、`if group["hyperball"]: scale_invariant_update_(p, update, group["lr"])`、`else: p.add_(update, alpha=-group["lr"])`にする（ペアの中の分岐はここだけ）。作る行に`hyperball=hp.hyperball`を渡す。
7. 学習中の推定を外す：`cbs.Hooks`を作る行と、`hooks.before_step`、`hooks.begin_microbatches`、`hooks.after_microbatch`、`hooks.before_opt_step`、`hooks.finish`の呼び出しを消す。`hparams.json`の`cbs_file`・`cbs_sha256`・`muonh_config`を消す。
8. 5節の7と同じ（`hparams.json`と`tuned_hparams: `の行）。groupの記録のkeyに`hyperball`を足す。
9. 5節の8と同じ（`MatrixRecorder`）。
10. それ以外（初期値の倍率、groupごとのcooldown、保存の時間を除く測り方を含む）は変えない。5節の9の`print0`の決まりも同じ。

## 7. ledger：`scripts/track3_cmp_ledger.py`（標準ライブラリだけ）
- 1 run＝1ファイル（`$PROJECT/ledger/runs/<run_id>.json`、CLAUDE.md 6節）。`start`（投入前の確かめと、空欄のない必須の項目）、`finish`（runの後の値）、`invalidate`（理由を書いて印を付ける。消さない）。
- 必須の項目：`experiment=exp03`、`todo=todo12`、`stage`、`role`、`method`（`muonw_rec36`・`muon1_rec36`・`muonh_rec37`・`muon2_rec37`、段階3では`<手法>_dang`）、`wandb_group`、`run_id`、`job_id`、`job_name`、`cluster=bridges2`、hostname、GPUの名前、torch・CUDA・Tritonの版、`pip freeze`のSHA-256、manifestのSHA-256、git commit、作業ツリーがきれいか、コードのSHA-256（写し、共通の部品、表、`track3_sweep_common.py`、`track3_cbs_probe.py`、`track3_cbs_estimators.py`、`track3_probe.py`、`track3_probe_compare.py`、`track3_log.py`）、`SWEEP_*`・`CMP_*`・`PROBE_*`の値、決定論モードか、`hparams.json`の中身、`init_sha256`、記録の行数、cacheの場所、CAP_H、retryの元のjob、torchrunのexit、時間切れの印、終わり方（完了・失敗）、時刻と経過時間。`finish`で空欄があれば止める（protocol 13.2）。
- run_id【提案 P7】：段階1のテストのjobでは`exp03-step6-muoncmp-s1_check_<sub-run>_j<jobid>`（流れMの段階3のcheck jobと同じ形。B、K、seedはledgerに書く）。段階2以降の学習のrunは`exp03-step6-muoncmp-s<段階>_<テスト>_<手法>_B<batch tokens>_K<steps>_s<seed>_j<jobid>`で、`<テスト>`は7文字以内（改定1のR3）。どちらも64文字を超えたら止める。

## 8. 段階1のテストのjob：`experiments/exp03_track3_baseline/todo12_s1_check.sbatch`
- 見出し：GPU-shared、`--gpus=h100-80:1`、`--time`＝CAP_H、`--no-requeue`、`--signal=B:USR1@300`（改定1のR4。`todo2_det.sbatch`と同じく、時間切れの300秒前にtorchrunの子にSIGTERMを送り、残りのsub-runを始めない）。
- job名`exp03-todo12-s1-check`。作業ディレクトリ`$PROJECT/runs/exp03/exp03-todo12-s1-check_j<jobid>/<sub-run>/`（dataへのlink、cacheはsub-runの中、`todo2_det.sbatch`と同じ形）。Bridges-2の作業ツリーは`~/soap-cbs-muoncmp`。
- 走らせる前の確かめ：作業ツリーがきれい、`third_party`のSHA256SUMS、manifest、同じツリーから走っているjobがない（`squeue`）、時間の上限がCAP_Hと一致、Oceanの空き（`df -Pk $PROJECT`のファイルシステムの空きが14節の約57 GBより大きい。プロジェクトの割り当ての残りは、投入の前にユーザーが`projects`で確かめる。改定1のR5）。外から来た`SWEEP_*`・`PROBE_*`・`CMP_*`・`CUBLAS_WORKSPACE_CONFIG`は消す。
- B0：最初に、段階3-1で使う全条件（pair `w`のmuonw・muon1、pair `h`のmuonh・muon2、各pairの表のバッチ、Kは`ref_steps`の1倍・2倍・4倍）で、`sweep.shard_plan`と`cmp.reserved`の確かめが通るかを、GPUを使わずに調べて記録する。
- 全sub-runの共通：1×、`CMP_SETTING=rec`、`SWEEP_BATCH_TOKENS=524288`、`SWEEP_TRAIN_STEPS=3250`、`SWEEP_RECORD=1`、`SWEEP_RECORD_TOKENS=13107200`、`track3_probe.py`を通して走らせ、`PROBE_STOP`は`PROBE_STEPS`の最大。決定論モードは`PROBE_DETERMINISTIC=1`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`PROBE_SEED`＝`CMP_SEED`、`SWEEP_EVAL_TOKENS=13107200`（25 stepごとに評価し、記録の`flush`も通す）。通常のモードは`PROBE_DETERMINISTIC=0`、`CUBLAS_WORKSPACE_CONFIG`なし（段階2・3の本番と同じ条件で時間を測るため）、`SWEEP_EVAL_TOKENS=65536000`。保存するsub-runは`SWEEP_SAVE_STEPS=250`、`SWEEP_SAVE_DIR=$PROJECT/checkpoints/<run_id>/`。

| sub-run | 手法 | モード | seed | 記録 | 戻す | `PROBE_STEPS` | 保存 | 使うテスト |
|---|---|---|---|---|---|---|---|---|
| det-muonw | muonw | 決定論 | 0 | あり | なし | 0,1,50 | なし | ctl、B1、B2、B3、B4、B5 |
| det2-muonw | muonw | 決定論 | 0 | あり | なし | 0,1,50 | なし | ctl |
| det-muon1 | muon1 | 決定論 | 0 | あり | なし | 0,1,50 | なし | B1、B2、B3 |
| det-muonh | muonh | 決定論 | 0 | あり | なし | 0,1,50 | なし | ctl、B1、B2、B3、B4、B5 |
| det2-muonh | muonh | 決定論 | 0 | あり | なし | 0,1,50 | なし | ctl |
| det-muon2 | muon2 | 決定論 | 0 | あり | なし | 0,1,50 | なし | B1、B2、B3 |
| rst-muon1 | muon1 | 決定論 | 0 | あり | あり | 0,1,50 | なし | B4 |
| rst-muon2 | muon2 | 決定論 | 0 | あり | あり | 0,1,50 | なし | B4 |
| norec-muonw | muonw | 決定論 | 0 | なし | なし | 0,1,50 | なし | B5 |
| norec-muonh | muonh | 決定論 | 0 | なし | なし | 0,1,50 | なし | B5 |
| seed1-muonw | muonw | 決定論 | 1 | あり | なし | 0 | なし | B1 |
| short-muonw | muonw | 通常 | 0 | あり | なし | 250 | 250 | B6、B7、14-2の入力 |
| short-muon1 | muon1 | 通常 | 0 | あり | なし | 250 | 250 | B6、14-2の入力 |
| short-muonh | muonh | 通常 | 0 | あり | なし | 250 | 250 | B6、B7、14-2の入力 |
| short-muon2 | muon2 | 通常 | 0 | あり | なし | 250 | 250 | B6、14-2の入力 |
| shortnorec-muonw | muonw | 通常 | 0 | なし | なし | 250 | なし | B7 |
| shortnorec-muonh | muonh | 通常 | 0 | なし | なし | 250 | なし | B7 |

- 1つのsub-runが失敗しても、残りのsub-runは走らせる（同じjobで多くの情報を得るため。失敗はledgerに残す）。ただし時間切れの300秒前からは新しいsub-runを始めない。NaN・Infが出たsub-runはそこで止まってよい。
- 全sub-runの後：各sub-runのledgerの`finish`、9節の解析、10節のW&Bへの書き出し。exit 0は全sub-runが完了し解析が終わったときだけ（合否はexitに使わない）。
- `experiments/exp03_track3_baseline/todo12_s1_submit.sh`：`[DRY_RUN=1] bash …/todo12_s1_submit.sh`。表示して`yes`を求める（`echo yes |`で答えられる）。CAP_Hを表示する。有効な段階1のledgerがあれば止める（`retry <jobid>`は完了しなかったjobだけ）。解析の基準が未確定（`THRESHOLDS_CONFIRMED = False`）なら投入を拒み、`DRY_RUN=1`では拒むことを表示する（改定1のR6）。確定済みのときは、B7の上限に数値が入っていることも確かめ、入っていなければ拒む（改定2のR14）。`DRY_RUN=1`は何も作らない。
- 時間の上限：CAP_H＝6時間（改定3のR19。改定2までは4時間）【推測：14節。SUは実際の経過時間で数えるので、上限を長くしても使わなければ費用は増えない】。

## 9. 解析：`scripts/track3_cmp_s1_check.py`
- 入力：jobのディレクトリ。出力：`<jobのディレクトリ>/todo12_s1_check.json`（上書きしない）。各テストの測定値と、基準の値と、判定。基準の値はファイルの先頭の定数に置き、投入の直前にユーザーと確認した値でcommitする（todo12.mdにも同じ値を書く）。
- 保存の中の行列の名前：`track3_probe.py`の保存は名前を持たないので、`model.blocks`の2次元のパラメータを`named_parameters()`の順（改定1のR7）に並べ、Muon・MuonHと同じ安定ソート（`sorted(params, key=lambda x: x.size(), reverse=True)`）をかけた順で名前を戻す。補助AdamWのgroupも、作る行の順で名前を戻す。
- ctl・B4・B5：`track3_probe_compare.py`をそのまま呼び（変えない）、その出力を読む。ctlはmuonwとmuonhの2組。比べる前に、両方のrunが`PROBE_STOP`まで走り（`probe_meta.json`）、ledgerが完了であることを確かめ、そうでなければ「不一致」ではなく「欠け」にする（改定2のR13）。ctlが一致しないpairの扱いは改定2のR10。
- B1：各sub-runの`hparams.json`の`init_sha256`。pairごとに、seed 0の全sub-run（決定論モードと通常のモードのすべて）が一致し、seed1-muonwがdet-muonwと違う（改定2のR17）。
- B2（提案 P3）：s＝0とs＝1の保存から、
  - B2-0：s＝0の全groupの設定をkeyごとにペアで比べ、違うのが`resolve`で決めたkeyだけ（pair `w`：行列のgroupの`weight_decay`。pair `h`：行列のgroupの`lr`・`initial_lr`・`hyperball`）。加えて、各runのs＝0の全groupの設定の値が、そのsub-runの`CMP_*`で`resolve`が返す値（補助AdamWの3つのgroupと行列のgroup）と完全に一致する（改定2のR11）。
  - B2-1：s＝1のmomentum（行列の全部）がペアでビット単位で一致。
  - B2-w：‖W₀‖＞0の行列で、ref＝fl32(fl32(W₀×fl32(1−ηλ))＋(W₁(muon1)−W₀))を作り（CPU、float32、元のコードと同じ演算の順）、|W₁(muonw)−ref|を、要素ごとのmax(|W₀|,|ref|)のfloat32の目盛り（ulp）で割った値の最大（改定1のR1）。refの目盛りで割った値は、判定に使わない参考として残す。‖W₀‖＝0の24行列は、W₁がペアでビット単位で一致するか。pair `w`では、s＝1で72行列のmomentumがすべてちょうど0で、24行列のW₁がちょうど0であること（写しの初期値の確認。step 0の勾配が0なので、B2-1とB2-wはWDの掛け算だけを確かめる。改定2のR12。ペアが同じ更新の規則を使うことの根拠は改定3のR27）。
  - B2-h：行列ごとに、(i) ノルムの保存：|‖W₁(muonh)‖/‖W₀‖−1|（float64）、(ii) 回転角：W₀とW₁(muonh)の実際の角φ_realと、d＝W₀−W₁(muon2)（Muon2の更新の向き＝Uの向き）から作った予測φ_pred＝atan2(η_h·s, 1−η_h·c)（c＝cos(W₀, d)、s＝√(1−c²)。Xiaoらの`reconstructed_angle_muonh`と同じ式）の相対誤差|φ_real/φ_pred−1|。
  - それぞれ72行列の最大値と、最大となった行列の名前。
- B3：s＝1の補助AdamWのパラメータと状態（exp_avg、exp_avg_sq、step）が、ペアでビット単位で一致するか。
- B6：short-*の4本で、metricsの全val lossが有限か、`matrix_geometry`の値が有限か（除くのは、pair `w`の名前が`.attn.proj.weight`・`.mlp.proj.weight`の24行列の0行目と1行目の回転角で、その行のノルムがちょうど0のものだけ。2行目からは、この24行列のノルムが0より大きいこと。改定2のR9）、val lossがstep 0、125、250の順に下がるか、`matrix_geometry`の行数が250か。
- 記録の値（改定2のR16）：記録ありの決定論モードのrun（det-muonw、det-muon1、det-muonh、det-muon2）で、`matrix_geometry`の0行目のノルム（4本）と回転角（pair `h`の2本）が、s＝0とs＝1の保存から4.4の式（float64）で計算した値と、相対誤差で比べて基準以内か。
- 記録の行の番号（改定3のR21）：記録ありのsub-runのうちseed1-muonwを除く12本（det-muonw、det2-muonw、det-muon1、det-muonh、det2-muonh、det-muon2、rst-muon1、rst-muon2、short-*の4本）で、`matrix_geometry`の行数がそのsub-runの`PROBE_STOP`（決定論モード50、通常のモード250）とちょうど等しく、0列目（step）が0, 1, …, `PROBE_STOP`−1とちょうど一致するか。ファイルがないとき、またはrunが`PROBE_STOP`まで走っていない・ledgerが完了でないとき（改定2のR13と同じ）は「欠け」。
- 記録だけ（判定に入れない。改定3のR22）：Hyperballありの4本（det-muonh、det2-muonh、rst-muon2、short-muonh）で、記録のノルムの列から、1行目以降の全行・72行列の|‖W_t‖/‖W₀‖−1|の最大と、その行と行列の名前。`todo12_s1_check.json`の判定の木（`verdicts`）の外に置き、段階1の判定に数えない。
- B7：short-muonwとshortnorec-muonw、short-muonhとshortnorec-muonhで、評価のstep 125と250の`train_time`の差÷125（1 stepあたりの秒）と、その差と比。あわせて、`matrix_geometry.json`の記録自身の時間（CUDA event）÷step数。判定はpairごとに r＝(記録ありのrunの`record_seconds.total`÷行数)÷(記録なしのrunの(train_time₂₅₀−train_time₁₂₅)÷125) が上限以下か。値が欠ければ「欠け」。記録あり・なしのrunの時間の比は記録だけ（改定2のR14）。
- B0：8節のB0の記録を写す。
- 解析はGPUを使わない（保存はCPUに読む）。

## 10. W&B：`scripts/upload_track3_cmp_wandb.py`
- group `exp03-step6-muoncmp-s1`、name＝run_id、`job_type`＝ledgerのrole。val loss、学習の時間、72行列のノルムと回転角の平均（stepごと、NaNを除いた平均と、平均に入れた行列の数）、`hparams.json`、ledgerの値。72行列の配列そのものはOceanに置き、W&Bには送らない。既存のrunは変えない。

## 11. CPUのテスト：`tests/test_cmp_s1.py`（CPU、ネットワークなし、GPUなし）
1. A1：`track3_cmp_w.py`と`track3_sweep36_tuned.py`、`track3_cmp_h.py`と`track3_sweep37_tuned.py`の差が、5節・6節の項目だけ。`tests/test_sweep37.py` 357〜368行と同じく、消した行と足した行の中身と位置をテストに書いて比べる。`track3_cmp_w.py`に手法で分かれるコードがない。`track3_cmp_h.py`の手法の分岐は`MuonH.step`の1か所だけ。
2. A2：3.1・3.2の表の値（テストに期待値を書く）。pair `w`のdangの行が`track3_tuned_hparams.TABLE`と全列一致。recの行が`third_party`の記録のコードの値と一致（記録のコードから値を読む形でもよい）。2 pair×2手法×2設定×5バッチ×`restore`の有無の全組み合わせで、`resolve`の戻り値が3.4の規則どおり（表にない組み合わせは`SystemExit`）。`mu`と`lr_mult`の上書き。
3. A3：小さな行列で、muon1・muon2の更新がW−ηU、muonw・muonhが元の関数と一致（`muon_update`のcompileを外して比べる形でよい。学習の写しの計算は変えない）。`hyperball=True`の分岐が`scale_invariant_update_`と同じ。
4. A4：乱数の行列（72行列の形を含む）とゼロ行列で、`MatrixRecorder`の値が、Xiaoらの式をfloat64で直接書いた値と一致（相対誤差1e-12以下。ゼロ行列ではノルム0、回転角NaN）。記録がオフのとき追加の計算がない。`flush`のファイルの形。
5. A5：予約shardに届く計画で`SystemExit`。`guard_train_files`が予約shardで止まる。`reserved`の前の`guard_train_files`で`RuntimeError`。
6. A6：2つの写しが`track3_sweep37_cbs`と`track3_muonh_hparams`を読み込まない（importの静的な確認）。
7. A7：2つの写しがstep 0より前に出す行をすべて含む合成のlogを、`track3_log.read`が誤りなく読み、`malformed`が空。
8. 設定：`load_config`の全変数の正常・異常。
9. ledger：段階1のrun_idの最長と、段階2・3のrun_idの最長（`B131072`・`B2097152`、Kは`ref_steps`の4倍、テストの名前は7文字〔改定1のR3〕、8桁のjob id）が64文字以内。8文字のテストの名前は止まる。必須の項目に空欄があると止まる。`invalidate`。
10. 解析：合成した保存（小さな行列、float32とbfloat16の丸めを含む）で、正しい実装の例がB2-w・B2-hの候補の基準に合格し、誤りの例（WDを掛けない、LRを取り違える、再正規化を抜く）が不合格になる。B2-0、B3、B6のNaNの扱い、B7の時間の読み方。名前を戻す規則。記録の行の番号（改定3のR21。正しい例が合格し、行の重複・抜け・順の入れ替え・行数の違いが不合格。seed1-muonwを含めない。ファイルがないと「欠け」）。記録だけの値（R22）が段階1の判定を変えない。
11. jobと投入：`DRY_RUN=1`の表示（17のsub-runの環境変数、決定論モードだけ`CUBLAS_WORKSPACE_CONFIG`、通常のモードの`PROBE_DETERMINISTIC=0`、job名、`--time`、CAP_H〔改定3のR19で6〕）、既存のledgerがあるときの拒否。
12. W&B：group、name、`job_type`。

## 12. 文書（このブランチに含める）
- `experiments/exp03_track3_baseline/todo/todo12.md`：チャットの下書きのまま入れる（中身を変えない。誤りを見つけたら変えずに報告する）。
- `experiments/exp03_track3_baseline/README.md`：TODOの一覧に「- [ ] 12. MuonW・MuonH・Muonの比較（WD、Hyperball、momentum）。段階1〜4。事前登録：[todo/todo12.md](todo/todo12.md)」を足す。「名前」の節にTODO12の名前を足す。
- `CLAUDE.md`：改定1のR2で後に回す（このブランチでは変えない）。流れMのテストが緩められてmergeされた後に、次の内容を別のcommitで足す。足す位置は改定2のR18。5節：TODO12の名前の例外（W&B group `exp03-step6-muoncmp-s<段階>`、段階1のテストのjobのrun `exp03-step6-muoncmp-s1_check_<sub-run>_j<jobid>`、学習のrun `exp03-step6-muoncmp-s<段階>_<テスト>_<手法>_B<batch tokens>_K<steps>_s<seed>_j<jobid>`、`job_type`・ledgerのrole `step6_muoncmp_s<段階>_<テスト>`、ledgerのmethod `<手法>_rec36`・`<手法>_rec37`・`<手法>_dang`、job名`exp03-todo12-s<段階>-<テスト>`、spec 14-1、2026-11-02決定）。10節：Bridges-2の作業ツリー`~/soap-cbs-muoncmp`（別のclone、pullだけ。TODO12のjobが走っている・待っている間はpullしない、2026-11-02決定）。
- notebook：commitの日の`notebook/YYYY-MM-DD.md`（2026-11-03にcommitする見込みなので`notebook/2026-11-03.md`。改定1のR8）に「TODO12 段階1: setup」の節（目的、変える変数、固定する条件、指標、完成の条件、費用、todo12.mdへのリンク）。

## 13. 報告（チャットに出す）
1. 変えたファイルの一覧（パスと行数の増減）。
2. `pytest`の出力の全文（既存のテストを含む全部）。
3. 2節のファイルのSHA-256が1節の表と同じこと。`git diff --no-index scripts/track3_sweep36_tuned.py scripts/track3_cmp_w.py`と`git diff --no-index scripts/track3_sweep37_tuned.py scripts/track3_cmp_h.py`の全文。`track3_cmp_hparams.py`の全文。
4. `DRY_RUN=1`の表示。
5. specと違う実装にした点、spec外で判断した点（なければ「なし」）。
6. CPUのテストでは確かめられないこと（決定論モードでの一致、時間、bfloat16の丸めがGPUとCPUで同じか、Bridges-2の`squeue`・`sacct`の形など）。
7. `git status`と`git diff --stat main`。

## 14. 費用【推測】
- 時間：決定論モード11本（step 50まで、seed1-muonwはs＝0まで）は、1本あたりcompile約3分＋50 step×約2.5秒＋保存3回で約6分【計算：TODO2のjob 49825460が250 stepの2本と保存8回ずつで27分13秒】、計約65分。通常のモード6本（step 250まで）は、1本あたりcompile約3分＋250 step×約1.4秒（MuonHは約1.3倍、計画書の推測）＋保存で約9〜11分【計算：1.4秒はTODO8の実績25.47 SU／10本、1本3,250 stepから】、計約60分。B0と解析（保存の読み込み約45回）で約15分。合計約2.3時間、約5 SU。17本のW&Bのuploadの時間はこの見積もりに入っていない（3回目のレビューの見積もりは約2.5〜3時間【推測】）。CAP_Hは6時間（使い切っても12 SU。改定3のR19）。
- Ocean：`track3_probe.py`の保存（1回約1.4 GB【推測】）が決定論モードで10本×3回＋seed1-muonwの1回、通常のモードで6本×1回、`Recorder`の保存が4回。合計約57 GB【計算：(30＋1＋6＋4)×1.4 GB】。解析の後に`track3_probe.py`の保存を消してよいかは、結果の後にユーザーが決める。

## 15. 作業の順序と受け入れ条件
1. Macの作業ツリー`~/Documents/soap-cbs-muoncmp`（ユーザーが`main` `45acd02`から作る）で、ブランチ`feat/14-1-muoncmp-copy`を使う。todo12.mdとこのspecは作業ツリーに置いてある（まだcommitされていない）ので、そのまま含める。
2. 3→4→5→6→7→9→8→10→12の順に実装し、11のテストを書く。
3. 受け入れ条件：テストがすべて通る。2節のファイルが1節のSHA-256のまま。写しの差が5節・6節の範囲だけ。13節の報告。
4. commit・merge・pushはしない（チャットのレビューの後に、ユーザーが行う）。

## 16. 開かないもの（流れM・流れKの結果）
- `scripts/track3_muonh_hparams.py`（流れMの表。値を読まない）、`notebook/`の流れM・流れKの節、`todo/todo9.md`・`todo/todo10.md`の結果の節、`todo9_s2_streamW_sec5.md`・`todo10_s2_streamW_sec5.md`、流れM・流れKのledger・W&B・`logs/`・`results/`、claude.aiのプロジェクトの`claude/streamM_*`・`claude/streamK_*`・`claude/note_streamM_*`。
- `track3_sweep37_tuned.py`と`track3_sweep37_cbs.py`はコードとして読んでよい（値を持たない）。

## 改定1（2026-11-02 23:16 EST、ユーザー承認、GPUのrunの前・結果を見る前）
実装の報告（Claude Code、2026-11-02 22:58）とチャットのレビューで見つかった点。GPUのjobはまだ投入していない。
- R1（B2-wの判定の量）：|W₁(muonw)−ref|を、refの目盛りではなく、要素ごとのmax(|W₀|,|ref|)のfloat32の目盛りで割る。理由：W₀と更新がほぼ打ち消し合う要素ではrefの目盛りが小さく、W₀の目盛りの丸めが入るので、正しい実装でも元の量は大きくなる（Claude CodeのCPUでの計算：写しのMuon、#36の初期値の式、lr 0.025、WD 0.05で、元の量は768×768で7,232、3072×768で925,696。新しい量は2.00）。WDを掛け忘れた場合は約1〜2万目盛り【計算：ηλ≈1.25e-3を2⁻²³〜2⁻²⁴で割った値】なので、新しい量で区別できる。候補の基準（4目盛り）は変えない。基準の確定は投入の直前。元の量は参考として残す。この誤りは、チャットのClaudeが書いたspecの誤り。
- R2（CLAUDE.md）：このブランチではCLAUDE.mdを変えない。流れMの`tests/test_muonh_s3.py::test_claude_md_gains_the_two_lines_of_sec_9_where_sec_10_m_puts_them`は、CLAUDE.mdがcommit `22541a1`よりちょうど2行長いことを求めるので、1行足すだけで落ちる。流れMはそのテストファイルをcommitせずに編集中なので、こちらでは書き換えない。流れMのチャットにテストを緩めてもらい、mergeされた後に12節の内容を別のcommitで足す。それまでの名前の例外は、このspec、todo12.md、READMEの「名前」の節に書いてある。
- R3（run名の長さ）：段階2以降の学習のrunの`<テスト>`は7文字以内。最長（`B131072_K52000`または`B2097152_K3252`、seed 1桁、8桁のjob id）で64文字。
- R4（`--signal`）：`--signal=B:USR1@300`。jobのシェルのtrapに届くのは`B:`のほう（`todo2_det.sbatch`と同じ）。specの書き間違い。
- R5（Oceanの空き）：jobの中では`df -Pk $PROJECT`（ファイルシステムの空き）で14節の約57 GBと比べる。プロジェクトの割り当ての残りは、投入の前にユーザーが`projects`で確かめる。
- R6（基準の見張り）：`scripts/track3_cmp_s1_check.py`の`THRESHOLDS_CONFIRMED`が`False`なら、`todo12_s1_submit.sh`は投入を拒む（`DRY_RUN=1`では拒むことを表示する）。基準を投入の直前に確認するという決まりを、コードで守るため（Claude Codeの提案）。
- R7（「名前順」の読み方）：4.3・4.4・9節の「名前順」は`model.named_parameters()`の順（モジュールを登録した順）。アルファベット順では、9節の名前の戻し方が誤る（q・k・v・attn.projは同じ形で、`blocks.10`が`blocks.2`より前に来る）。実装もこの順。
- R8（notebookの日付）：notebookのファイルはcommitの日の名前にする（`notebook/2026-11-03.md`の見込み）。
- 実装で判断した点のうち、次をそのまま認める（報告の5節）：`hparams.json`の`cmp`のkeyの下に`hparams_extra`を入れ、全パラメータの名前・形・dtypeを足すこと。ledgerの`finish`を各sub-runの直後に呼ぶこと。runが作らなかった出力は`status=failed`と`missing_outputs`に書くこと。17本のsub-runの表を`track3_cmp_ledger.py s1-env`の1か所に置くこと。通常のモードに`PROBE_SEED`を入れないこと。`CMP_SEED`が先頭の0を拒むこと。`MatrixRecorder`がrank 0だけで動き、記録がオフのときファイルを作らないこと。解析でctlが一致しないpairの判定を保留にすること、B6で除くNaNを24個ちょうどに限ること。

## 改定2（2026-11-03 00:32 EST、ユーザー承認、段階1の基準の確定、GPUのrunの前・結果を見る前）
基準の案に独立レビュー（2026-11-03、経緯を渡さずコード・spec・CPUの値を読ませた）をかけ、その指摘を反映して確定した。確定した値はtodo12.mdの「確定した基準」の節。
- R9（B6のNaN）：#36の写しは出力層も0で始めるので、step 0では72行列の勾配がすべて0になる【照合済：`track3_sweep36_tuned.py` 150行・281〜282行】。attn.projとmlp.projの24行列はstep 1でも0のままで、記録の0行目と1行目の回転角がNaNになる。B6で除くのは、この48個（pair `w`、名前、行0・1、ノルムがちょうど0）だけ。2行目からは、この24行列のノルムが0より大きいことを求める。val lossがstep 0、125、250の順に下がることも求める。
- R10（ctlが一致しないとき）：保留した判定は合格に数えない。そのpairの段階1は未完了とし、原因を調べてから走らせ直す。差の大きさとctlの差の比較は記録だけ。ctlがs＝0と1で一致し、s＝50で初めて違うときは、s≤1だけを使う判定（B2-0、B2-1、B3）は普通に判定する。
- R11（B2-0の値）：設定のkeyに加えて値も、`resolve`の戻り値と完全一致で確かめる。
- R12（pair `w`のB2）：s＝1で72行列のmomentumがすべてちょうど0、24行列のW₁がちょうど0（写しの初期値の確認）。pair `w`のB2-1とB2-wはWDの掛け算だけを確かめる（GPUでの期待値は0目盛り）。ペアが同じ更新Uを使うことはB4が確かめる。
- R13（途中で止まったsub-run）：両方のrunが`PROBE_STOP`まで走り、ledgerが完了のときだけ比べる。そうでなければ「欠け」。
- R14（B7の判定）：9節の式。上限はtodo12.mdの確定値。投入の見張りは、確定済みのときB7の上限に数値が入っていることも確かめる。
- R15（B2-hの回転角）：上限を1e-2から2e-2に広げる。bfloat16の歩幅の丸めの上限は約7.6e-3【計算：レビュー役の模擬】で、1e-2では余裕が小さい。LRの取り違えは数十%の差なので、2e-2でも見逃さない。
- R16（記録の値）：9節の照合を足す。列の順や、更新の前後の取り違えを拾う。pair `w`の0行目の回転角は、更新Uが0なので0かそれに近く、相対誤差では比べられないので照合しない。
- R17（B1の範囲）：pairごとにseed 0の全sub-runの初期値のハッシュの一致を確かめる。
- R18（CLAUDE.mdに行を足す位置。流れMのチャットからの連絡、2026-11-02）：既存の行を消さず、動かさず、書き換えない。5節の行は`Stream M's stage 3`の行より後（5節の末尾）に置く。10節の行は`- A sixth working tree …`の行の後、`- Charging:`の行の前に置く。流れMのテストを緩めたmergeのcommitのhashが届いてから足す。

## 改定3（2026-11-03 02:10 EST、ユーザー承認、GPUのrunの前・結果を見る前）
投入の前の独立レビュー（3回目、2026-11-03。経緯を渡さず、mainの`22c0e10`の写し・計画書・一次資料を読ませた。結果はclaude.aiのプロジェクトの`claude/14-1_review3_pre-submission_2026-11-03.md`）の指摘を、チャットのClaudeがコードで照合し、ユーザーが推薦どおりに決めた（D1〜D4）。must-fixはなかった。学習の写し（`track3_cmp_w.py`、`track3_cmp_h.py`）、設定の表、`MatrixRecorder`は変えない。
- R19（時間の上限、D1）：CAP_Hを4時間から6時間にする。理由：(1) 14節の見積もり約2.3時間には17本のW&Bのuploadの時間が入っておらず、レビューの見積もりは約2.5〜3時間【推測】で、4時間に対する余裕は約1.3〜1.7倍。(2) 時間切れのときは最後に走る短いrun（B6、B7、spec 14-2の入力）が欠け、走らせ直しは17本すべてになる（jobは完了したsub-runも飛ばさない。解析は1つのjobのディレクトリだけを読む）。待ち時間（流れKの段階0で約38時間、todo12.mdのP2）も重なる。(3) SUは実際の経過時間で数えるので、使わなければ費用は増えない。使い切っても12 SU。6時間は見積もりの上の方（3時間）の約2倍。上限を長くすると待ち時間が延びるかは未確認。
- R20（pair `w`の保存の時間、D2）：学習の写しは変えない。`track3_cmp_w.py`は`track3_sweep36_tuned.py`と同じく、保存（`Recorder.save`）の時間を学習の時間（`train_time`）に含める（387行）。`track3_cmp_h.py`は`track3_sweep37_tuned.py`と同じく除く（432〜437行）。この違いは元のコードから引き継いだもので、写しの誤りではない【照合済：`track3_sweep36_tuned.py` 374行、`track3_sweep37_tuned.py` 425〜430行】。ペアの2手法は同じコードなので、ペアの中の比較には影響しない。pairをまたいで実際の時間を比べるとき（例：Q3でMuonWとMuonH）は、pair `w`の各評価の`train_time`から、その評価のstepより前のstepの保存の行（`metrics.jsonl`の`kind="save"`、`track3_sweep_common.py` 392〜396行）の`seconds`の合計を引いた値を使う。段階1のB7は影響を受けない（shortnorec-*は保存しない。short-muonwの保存はstep 250の評価の後）。
- R21（記録の行の番号、D3の(i)）：9節の「記録の行の番号」を判定に足す。理由：0行目以外の値は、今の保存（s＝0、1、50）からは照合できない（行tの値はW_tとW_{t+1}を要る）。2回目以降の`flush`で書いた行の順・重複・抜けを確かめる判定がほかにない。正しい実装ではstepは整数でちょうど一致するので、正しい実装が不合格になることはない。行数は`PROBE_STOP`と等しい【照合済：`track3_probe.py` 141〜153行・174〜178行は、s＝`PROBE_STOP`の最初のoptimizerの`step`の直前で止まるので、そのstepの`MatrixRecorder.after_step`は呼ばれない。残りの行は`atexit`の`flush`が書く（`track3_cmp_common.py` 403〜407行）】。seed1-muonwは行が0で、B1にしか使わないので含めない。
- R22（muonhのノルムの保存、D3の(ii)）：9節の「記録だけ」の値を足す。基準を確かめていないので判定に入れない。`verdicts`の外に置く（`stage1_verdict`は`verdicts`の葉をすべて数えるので、中に置くと段階1が「未完了」になる）。
- R23（判定の読み方、D4）：`stage1_verdict`は、欠け・保留が1つでもあると、不合格があっても「未完了」を返す（コードは変えない）。`failed`に1つでも項目があれば、全体の判定が「未完了」でも、その項目はtodo12.mdの「合格しなかったとき」の手順に進む。
- R24（走らせ直しの手順、D4）：
  - コードを変えずに、完了しなかったsub-runがあるjob（時間切れ、ノードの故障など）を走らせ直す：`todo12_s1_submit.sh retry <jobid>`。
  - コードを直した後、または全sub-runが完了したjobを走らせ直す（`s1-precheck`は全sub-runが完了したjobのretryを拒む）：Bridges-2の`~/soap-cbs-muoncmp`で`$PROJECT/envs/soap/bin/python scripts/track3_cmp_ledger.py invalidate --job <jobid> --reason "<理由>"`を実行してから、新しく投入する。理由には、段階1の判定、不合格・欠け・保留の項目、分かっていれば原因、直したcommit（コードを変えないときは「コードの変更なし」）を書く。記録は消さない。
- R25（B0が不合格のとき、D4）：写しの誤りではなく、段階3-1の条件（バッチとK）の制約として扱う。B0だけが不合格のとき、段階1の実装の判定はB0以外の判定で読む。予約shardに届く段階3-1の条件は、段階3-1の事前登録で、runの前に直す。
- R26（B7の使い方、D4）：rは1×の比。記録の1行あたりの秒数はバッチによらずほぼ一定【推測：記録は72行列だけを読む】なので、1 stepの時間が短い小さなバッチでは比が大きくなる（1/4×で約4倍【推測】）。段階3の費用は、B7の「1行あたりの秒数」×step数を、各バッチの学習の時間に足して見積もる。段階3で全runに記録を入れるかは、その見積もりで段階3の事前登録のときに決める。
- R27（結果から言えることの書き方、D4）：
  - pair `w`：s＝1では更新Uが0なので、B2-1とB2-wはWDの掛け算だけを確かめる。muonwとmuon1が同じ更新の規則（違うのは行列のWDの掛け算だけ）を使うことは、A1（`track3_cmp_w.py`に手法で分かれるコードがなく、違うのは`resolve`が返す`muon_wd`の値だけ）、B2-0（設定の値）、A3（CPUでmuon1の更新がW−ηU）から言う。B4（rst-muon1は`restore`で設定がmuonwと同じになる。3.4節）が示すのは、手法の名前と`restore`が学習のプログラムを変えないこと。改定2のR12の「ペアが同じ更新Uを使うことはB4が確かめる」は、この書き方に改める。
  - pair `h`：B2-hの(ii)はmuon2の更新の向きだけを使う（`track3_cmp_s1_check.py`の`hyperball_errors`。`22c0e10`では297〜300行、改定3の後は303〜306行）。muon2の歩幅の大きさ（LR 0.025）は、B2-0とA1から言う。
  - #37の写しの出力層は0で始まらない（`track3_cmp_h.py` 319〜331行。316〜317行のコメント「出力層を0にする」は#37の294行のままで、コードと合わない。写しの規則に従いそのままにする）。pair `h`のs＝1で更新Uは0ではないので、B2-hの比較には意味がある。改定2のR9でNaNを除くのをpair `w`だけにしたことと合う。
- R28（細かい点）：todo12.mdの「A1〜A6」を「A1〜A7」に直す（S10と「完成の条件」）。`todo12_s1_submit.sh`の古い注意書き（`REMINDER: confirm the thresholds of B0-B7 with the user and commit them before submitting (todo12.md)`）を消す。費用の行の上限（時間とSU）をCAP_Hから出し、見積もりを「about 2.3-3 h」にする。
- 改定3で変えるファイル：`scripts/track3_cmp_ledger.py`（CAP_H）、`experiments/exp03_track3_baseline/todo12_s1_check.sbatch`（`#SBATCH --time`）、`todo12_s1_submit.sh`（R28）、`scripts/track3_cmp_s1_check.py`（R21、R22）、`tests/test_cmp_s1.py`、このspec、todo12.md、`notebook/2026-11-03.md`。
- レビューで任意とした点のうち、採らないもの：時間切れのときに解析とW&Bをjobの中で行わない形（CAP_Hを6時間にするので）、muon2の歩幅の大きさの記録、`metrics.jsonl`のlrの行のペアの比較（A1とB2-0で足りる）、sbatch 280行の`set -e`（同じsub-runの`run_settings`はその前に成功しているので）。
