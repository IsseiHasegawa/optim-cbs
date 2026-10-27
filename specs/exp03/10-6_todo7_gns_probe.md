# spec 10-6：TODO7 調整後のMuonWのrunでのCBSの推定量：probe、集計、ジョブ

- 作成：2026-10-26（チャットのClaude。決めごとはQ1、決めること1〜7、R1〜R4、草稿の4つの値、累積の定義の記録。2026-10-26 15:11〜17:51 EDT、ユーザー承認。独立レビュー1回 agentId a60ffe7e1cf3b19c8）
- 事前登録：`experiments/exp03_track3_baseline/todo/todo7.md`（このspecと同じcommitで入る）
- 決めたことの記録：`claude/step3_decisions_2026-10-26.md`（claude.aiのプロジェクトの資料）
- このspecとtodo7.mdが食い違ったら、実装を止めてチャットで聞く（CLAUDE.md 1節）

## 0. 目的と範囲
- TODO8の1回目の5本が保存した途中経過（重み）を読み込み、各点で核ノルムのGNS（長沼ら arXiv 2602.03001v2、式21・22、Algorithm 3）と普通のGNS（McCandlishら arXiv 1812.06162）を測るprobeと、todo7.mdの比べ方を計算する集計を作る。
- 新しいファイルだけで作る。学習・TODO8の仕組みのファイルは変えない（2節）。
- ジョブは投入しない（CLAUDE.md 2節）。

## 1. 前提とする事実【照合済、2026-10-26】
- TODO8の学習のコードのSHA-256（`ccd2698`と作業ツリーで同じ）：`scripts/track3_sweep36_tuned.py` `4276e1a6d9a325157d9afb27be25ee704eb5db3920e29b678d8a278f6c2b79bf`、`scripts/track3_sweep_common.py` `a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a`、`scripts/track3_tuned_hparams.py` `47c8b04b1c17e5ecc7908d9f115f39bc8917dbfc5981cb1f35d21e2a279d24c2`。
- `track3_sweep36_tuned.py`：data loader（31〜56行、`_load_data_shard`と`distributed_data_generator`）、モデルの定義（63〜160行、`RMSNorm`〜`GPT`）。`GPT(vocab_size=50304, num_layers=12, model_dim=768)`（261行）、`model.compile(dynamic=False)`（262行）。lossは`reduction="sum"`（160行）。embedはbfloat16（148行）、`Linear.forward`は重みを入力の型にそろえる（75行）ので、forwardはbf16で動く。評価：`val_tokens = 20 * 524288`、valの最初のbatch、64系列ずつの和÷val_tokens（255〜259、352〜364行）。学習のmicrobatchは64系列（257行）。Muonのparameterは`[p for p in model.blocks.parameters() if p.ndim >= 2]`（299行）＝72行列（12層×q・k・v・attn.proj・mlp.fc・mlp.proj）。
- 保存（`track3_sweep_common.py` 365〜397行）：`step%06d.pt`に`dict(step, model=model.state_dict(), optimizers, data_position, config, batch_tokens, train_steps, code_sha256, common_sha256, torch, saved_at)`。保存はそのstepの評価の後・学習の前。ledgerの`save`の行に`path`・`bytes`・`sha256`。
- shardの計画：`track3_sweep_common.shard_plan(pattern, B, K)`（218〜254行、torchを使わない）が`shards_used`（使うshardの数、最後に途中まで使うshardを含む）を返す。
- TODO8の1回目（保存あり）：(131072, 13000) job 49883650、(262144, 6500) job 49883651、(524288, 3250) job 49883652、(1048576, 1625) job 49883653、(2097152, 813) job 49883655。保存点はceil(K×j/8)、j＝1〜8（`track3_tuned_hparams.save_steps`）。保存先`$PROJECT/checkpoints/<run_id>/`。

## 2. 変えてはいけないもの【決定】
- `scripts/track3_sweep36_tuned.py`、`scripts/track3_sweep_common.py`、`scripts/track3_tuned_hparams.py`（3つのSHA-256を変えない）、`third_party/`。
- TODO1〜3・TODO8の仕組みと挙動：`track3_sweep36.py`、`track3_sweep_plan.py`、`track3_sweep_fit.py`、`track3_sweep_ledger.py`、`track3_sweep_check.py`、`track3_log.py`、W&Bへの書き出しの既存のスクリプト（`upload_track3_sweep_wandb.py`など）、`todo*_run.sbatch`、`todo*_submit.sh`。既存のテストは変えずに全部通ること。
- 既存のledger・保存ファイル・W&Bのrun・結果のファイル（CLAUDE.md 3節）。probeは保存ファイルを読むだけ。

## 3. probe：`scripts/track3_gns_probe.py`
### 3.1 写すもの
- `track3_sweep36_tuned.py`の31〜56行と63〜160行を、そのまま（1文字も変えずに）写す。写した範囲の前後に、出所（ファイル、行、SHA-256）を書いたコメントを置く。テストで文字単位の一致を確かめる（10節の1）。
- 推定量の計算は、optimizerごとの関数として分ける（`estimators_muon(...)`など。今回はMuonの72行列だけ。後でMuonH・KL-SOAP-Hを足せる形）。

### 3.2 起動と入力
- `torchrun --standalone --nproc_per_node=1 scripts/track3_gns_probe.py`。学習と同じように`dist.init_process_group(backend="nccl")`（写したdata loaderが`dist`を使うため）。
- 環境変数（`GNS_`で始まる。知らない`GNS_`の変数は拒否）：`GNS_MODE`（`pilot`または`run`）、`GNS_PARENT_RUN_ID`、`GNS_CKPT_DIR`、`GNS_STEPS`（カンマ区切り。`pilot`は1つ）、`GNS_OUT`。データの場所は、写したdata loaderと`shard_plan`が`Path.cwd()`を使う（学習コード44行、`track3_sweep_common.py` 222行）ので、作業ディレクトリ（cwd）に`data/fineweb10B`があることで決まる（ジョブはTODO8と同じ方法でcwdにdataを置く）。`pilot`では`GNS_VAL_REPEAT=2`と`GNS_FP32=1`を必須にする。

### 3.3 データ【決定 決めること3、todo7.md】
- 勾配の区間：trainのshard（`data/fineweb10B/fineweb_train_*.bin`、名前の順）のうち、1節の5本の(B,K)それぞれの`shard_plan`の`shards_used`の最大をuとして、名前の順でu番目（0から数える）のshard、つまりどの1回目のrunも使わない最初のshardの、先頭から65,536×1024＋1 tokens。写した`_load_data_shard`で読み、`buf[:-1]`をinputs、`buf[1:]`をtargetsにして`view(-1, 1024)`（学習の作り方と同じ）。shardが短ければ止める。5本それぞれの`shards_used`と、選んだshardの番号がそのどれ以上であること（1回目のrunとの重なりがないこと）を確かめて記録し、満たさなければ止める。ファイル名、先頭の位置（0）、token数、読んだtoken列のSHA-256を結果に書く。40点で同じ区間・同じ順。注：TODO8の2回目以降のrun（Kを伸ばしたrun）はこのshardを読みうるが、probeは1回目のrunの保存点だけを使うので推定には影響しない。
- microbatch：連続した64系列ずつ、j＝0〜1023。塊：連続した64個のmicrobatchずつ、k＝0〜15。
- val：写した`distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", 20 * 524288)`の最初のbatch（学習と同じ）。

### 3.4 1点の手順
1. 保存ファイルを読む（`torch.load(..., map_location="cpu", weights_only=True)`。読めなければ止めて報告）。使うのは`model`だけで、optimizerの状態はすぐに捨てる。payloadの`code_sha256`・`common_sha256`が1節の値と同じか、ファイルのSHA-256がTODO8のledgerの`save`の行と同じかを確かめる（違えば止める）。
2. `GPT(50304, 12, 768).cuda()`に`load_state_dict(payload["model"], strict=True)`、`model.compile(dynamic=False)`（学習と同じ）。
3. val loss：`model.eval()`、`torch.no_grad()`、学習と同じ式（64系列ずつの和÷`val_tokens`）。`pilot`では2回測り、両方と差を書く（2回目は時間の合計に入れない）。そのstepが評価のstep（`sweep.eval_steps(B, K, 65536000)`）に入る点では、親runの記録（`metrics.jsonl`のevalの行。場所は親のTODO8 ledgerから求める。実装で確かめて報告）のval lossとの差の絶対値が5×10⁻⁴以下であることを確かめ、超えたら止める（todo7.md）。評価のstepと重なる点は各runに2点（1/4× 6500・13000、1/2× 3250・6500、1× 1625・3250、2× 813・1625、4× 407・813）。
4. 勾配：`model.train()`。microbatch jごとに、loss（和）を`backward`し、72行列の`p.grad`を64で割った値（1系列あたりの平均）をfloat64にしてg_j,lとし、すぐに`zero_grad(set_to_none=True)`。momentumは使わない。embed・head・スカラーの勾配は使わない（計算されてもよい）。
5. 行列の向き：g_j,lの形が(out, in)でout＞inなら転置してm_l≤n_lにする（mlp.fcの3072×768が該当）。正方行列は転置しない（長沼ら Algorithm 3）。
6. 塊ごとに溜める（float64）：S1_k,l＝Σ_j g_j,l、S2_k,l＝Σ_j (g_j,l−s_l)(g_j,l−s_l)ᵀ（m_l×m_l）、Q_k,l＝Σ_j‖g_j,l−s_l‖_F²。ずらしs_lは最初のmicrobatchの勾配（g_0,l）。全体（R＝1024）だけ、反対側T_l＝Σ_j (g_j,l−s_l)ᵀ(g_j,l−s_l)（n_l×n_l）も溜める。メモリが足りなければ塊の和をCPUに置いてよい。
7. 推定（塊の集合Kの部分で、R＝64|K|、B＝64R系列）：Ḡ_l＝(1/R)Σ_{k∈K}S1_k,l。Ĉ_l＝(B/(R−1))·(1/R)·(Σ_{k∈K}S2_k,l −R(Ḡ_l−s_l)(Ḡ_l−s_l)ᵀ)（中心化した共分散と同じ値になること。10節の3で2通りの計算と比べる）。tr Σ̂＝Σ_l tr Ĉ_l。
   - 核ノルムのGNS（系列単位）：B_S1＝(Σ_l Σ_i √max(λ_i(Ĉ_l), 0))²／(Σ_l ‖Ḡ_l‖_S1)²。‖Ḡ_l‖_S1はḠ_lḠ_lᵀ（m_l×m_l）の固有値の平方根の和（長沼ら Algorithm 3の14行と同じ、float64）。固有値の計算は、同じ形の行列をまとめて行う（batched `eigh`）。
   - 普通のGNS：B_simple＝tr Σ̂／Σ_l‖Ḡ_l‖_F²。補正：B_simple,corr＝tr Σ̂／(Σ_l‖Ḡ_l‖_F²−tr Σ̂/B)（分母が0以下なら`null`と理由）。
   - tokens単位は×1024（両方とも書く）。
   - 負の固有値：計算したすべてのĈ（全体、Rの点検、jackknife、反対側）の各行列でmin(λ)/max(λ)を記録。−10⁻¹⁰より小さいものがあれば止める（todo7.md）。
8. 出す組（todo7.md、R2・R3）：
   - 主：K＝全16塊（R＝1024）。
   - Rの点検：K＝{0..3}（R＝256）、{0..7}（R＝512）、全部。分子（Σ_l tr Ĉ_l^{1/2}、tr Σ̂）と分母（Σ_l‖Ḡ_l‖_S1、Σ_l‖Ḡ_l‖_F²）を別々に。
   - jackknife：k＝0〜15について、塊kを抜いた15塊でB_S1・B_simple・B_simple,corrを計算した16個の値をそのまま書く（標準誤差は集計で計算する。40点で同じ塊を同時に抜くため）。
   - 分母の下側：A＝塊0〜7、B＝塊8〜15のḠ_A,l、Ḡ_B,lから、D_low＝½Σ_l(⟨Ḡ_A,l, polar(Ḡ_B,l)⟩＋⟨Ḡ_B,l, polar(Ḡ_A,l)⟩)（polar(X)＝UVᵀ、Xの特異値分解）。D_lowと、B_S1,low＝(分子)²/D_low²（D_low≤0なら`null`）。2つのB_S1の比も書く。
   - 反対側：全体だけで、Σ_l tr Ĉ_l,col^{1/2}（Ĉ_l,col＝(B/(R−1))·(1/R)·(T_l−R(Ḡ_l−s_l)ᵀ(Ḡ_l−s_l))）と、それを分子にしたB_S1。tr Ĉ_l,colとtr Ĉ_lが一致することを点検として記録する。
   - 分母の偏りのフラグ：B_S1,low／B_S1が2を超えた点（または分母の下側がない点）に`denominator_undetermined=true`（todo7.md「分母の偏りで決まらない」）。
   - 行列ごと（全体）：名前、形、向き（転置したか）、tr Ĉ_l^{1/2}、tr Ĉ_l、‖Ḡ_l‖_S1、‖Ḡ_l‖_F²、min(λ)/max(λ)。
9. `pilot`では、4〜8の結果を書いて主の溜め込みを解放した後、embedの重みをfloat32にした（`model.embed.float()`、写した定義は変えない）モデルで、最初の256個のmicrobatch（塊0〜3）だけのB_S1・B_simpleを計算し、bf16のR＝256の値と並べて書く（記録だけ。主は学習と同じbf16。todo7.md）。
10. 時間：読み込み、val loss（1回目）、勾配、固有値・特異値の計算と、その合計（主の時間、秒）。2回目のval lossとfp32は別に書く。主の時間が900秒を超えたら、結果は書いたうえで、表示とexit codeで知らせる（`pilot`ではexit 3）。

### 3.5 出力
- `<GNS_OUT>/point_step%06d.json`（1点に1つ。上の全部と、親のrun_id、batch tokens、K、step、j、保存ファイルのパスとSHA-256、データ区間、モード、精度、torchの版、GPU名、hostname、probeのコードのSHA-256）。単位をkey名に入れる（`_seq`、`_tokens`）。
- 止める条件（todo7.md）：NaN・Inf、SHA-256の不一致、評価のstepと重なる点でのval lossの不一致、負の固有値、データ区間の不足・1回目のrunとの重なり、読み込みの失敗。止めたときは、それまでの点のjsonを残し、理由を書いて0以外で終わる。

## 4. ledger：`scripts/track3_gns_ledger.py`（新しいファイル、標準ライブラリだけ）
- 1ジョブ＝1 ledger（`$PROJECT/ledger/runs/<run_id>.json`）。`start`・`finish`・`precheck`の形はTODO8のledgerに合わせる（関数を使い回してよいが、`track3_sweep_ledger.py`は変えない）。
- 値【決定 決めること6】：`experiment=exp03`、`role=step4_gns`、`method=muonw_dang_tuned`、`wandb_group=exp03-step4-todo7`、`todo=todo7`、`mode`（pilot／run）、`parent_run_id`、`parent_job_id`、`parent_batch_tokens`、`parent_train_steps`、`steps`、`ckpt_sha256`（step→SHA-256）、`code_sha256`（probe、ledger、集計、写しの元の3つ）、`data_region`、`pip_freeze_sha256`、`torch`、`gpu`、`host`、時間、`status`、`status_note`、`cap_h`、`results_dir`。
- run_id：`exp03-step4-todo7_gns_muonw_B<batch tokens>_K<親runのK>_j<jobid>`（pilotは末尾に`_pilot`を足す。64文字以内）。
- protocol 13.2の項目：TODO8のledgerと同じ扱いで、nullを残さずに埋める（`protocol_revision`＝commit、`horizon_ot`・`seed`などTODO8で値を入れている項目は同じ書き方、`seed_role`＝`probe`、`global_sequences`＝65,536〔probeのbatch、系列〕、`tokens_per_update`＝67,108,864、`parent_checkpoint`＝保存ファイルのパスの一覧、`data_manifest_hash`＝親のTODO8 ledgerと同じ値であることを確かめて書く、`hard_gpu_hour_cap`＝`--time`、`artifact_paths`＝結果のファイル）。CLAUDE.md 4.4の2。
- `precheck`：親runのTODO8 ledgerがあり`status=complete`（spec 10-5の改定2の`recheck8`の後の値）・無効でない・`is_round1`が真・`hparams_match`が真、manifestのSHA-256が親と同じ、保存点8つのファイルがあり、SHA-256がTODO8のledgerの`save`の行と同じ、写しの元の3つのSHA-256が1節の値と同じ、同じ親・同じモードの有効なTODO7 ledgerがない（retryを除く）。
- `invalidate`：TODO7のledgerに無効の印と理由を付ける（記録は消さない。TODO8の`invalidate`は変えない）。
- 状態：`complete`、`failed`、`timeout`（時間切れ。それまでの点のjsonは残すが、集計には`complete`のジョブの点だけを使う）。

## 5. ジョブ：`experiments/exp03_track3_baseline/todo7_probe.sbatch`と`todo7_submit.sh`
- sbatch：H100×1、GPU-shared、`--time`はpilot 1時間、runはpilotの主の時間T_pilot（秒）からceil((8×1.3×T_pilot＋900)/3,600)時間（todo7.md）。job名`exp03-todo7-B<batch tokens>`。作業ディレクトリ`$PROJECT/runs/exp03/<job名>_j<jobid>/`（CLAUDE.md 6節）、`data`はTODO8と同じ方法で参照する。走らせる前の確かめはTODO8のsbatchに合わせる（ツリーがきれい、`precheck`）。後に`finish`とW&Bへの書き出し（新しいスクリプト`scripts/upload_track3_gns_wandb.py`。既存の書き出しのスクリプトは変えない。group `exp03-step4-todo7`、`job_type=step4_gns`、name＝run_id、各点の値をsummaryと表に）。
- submit：`[DRY_RUN=1] bash experiments/exp03_track3_baseline/todo7_submit.sh pilot | run <親のjob id> | retry <jobid>`。表示して`yes`を求める（`echo yes |`で答えられる）。
  - `pilot`：親は1×（job 49883652）、step 3250、`GNS_VAL_REPEAT=2`、`GNS_FP32=1`。
  - `run <親のjob id>`：その親の8点。pilotのledgerが`complete`で、pilotの結果が次をすべて満たすときだけ投入する（満たさなければ理由を表示して止める）：val lossと親runの最終val loss（TODO8 ledgerの全桁）の差の絶対値が5×10⁻⁴以下、主の時間が900秒以下、止める条件なし。1×のstep 3250はpilotとrunの両方で測るが、集計にはrunの値を使い、pilotの値は記録だけ。
  - `retry <jobid>`：完了していないjob（時間切れ・nodeの故障）だけ。新しいrun_idで8点すべてを測り直し、前のledgerと紐づける。値を理由にしない。
  - 作業ツリー：`git rev-parse --show-toplevel`が`$HOME/soap-cbs-probe`でなければ止める【決定 決めること6】。テストでは`HOME`を差し替えて確かめる。本番でこの確かめを外す変数は作らない。
- 費用：投入のたびに「TODO7のジョブのsacctで使った量＋実行中のTODO7のジョブの上限＋今回投入するジョブの上限（本数×`--time`×2 SU）≤20 SU」を確かめ、超えるなら止める（todo7.md）。

## 6. 集計：`scripts/track3_gns_analysis.py`（GPUなし）
入力：probeのjson、TODO7・TODO8のledger、TODO8の当てはめの出力（`todo8_kstar.csv`、`todo8_border.json`）。todo7.mdの「実測との比べ方」1〜11をそのまま実装する。
1. 主の推定値：親は1×。各点のprobeのval lossで、j＝1から最初に3.28以下になるj*までの点を、stepで均等に平均（B_S1、B_simple、tokens）。1×が届かなければ1/2×、それもなければ1/4×、どれもなければ`null`と理由。
2. jackknife：塊kを抜いた値で同じ平均を作り（16個）、標準誤差＝√((15/16)Σ(θ_(k)−θ̄)²)。95%区間＝主の値±1.96×標準誤差。
3. 実測の折れ曲がり：`todo8_border.json`の`primary`の`first_above_0_6_status`が`determined`で、かつ1/4×→1/2×の組から主の組までのどの組の`primary.r[].interval`も0.6をまたがないときだけ「決まる」（todo7.md 比べ方の7）。B_knee＝主の組の小さいほうのbatch tokens。
4. c＝B_knee／主の推定値と区間。予想の範囲：B_simpleは(0.25, 0.5]、B_S1は(4.026143, 8.052286]（k＝0.25、4.026143…〔y＝√(N/B)として(1−y)²/(1−y/√2)²＝0.6を解いたB/N＝1/y²。コードでは定数を書かず、二分法などで解いて使う。テストで1e-6まで確かめる〕）。判定：範囲の中→「一致」、[k/2, k]または(2k, 4k]→「2倍以内」、それより外→「外れ」と向き・倍率。区間が範囲の端をまたぐときのフラグ。
5. 片側の場合（最初の組で既に＞0.6、どの組も＞0.6でない）：todo7.mdの6のとおり不等式と矛盾の有無。
6. 折れ曲がりが決まらない場合：各推定量の論文の式で予想したr(b)（B_simple：(2B＋N)/(2(B＋N))、B_S1：(1−√(N/B))²/(1−√(N/(2B)))²、B≤Nでは予想なし）が、実測のr(b)の95%区間（`todo8_border.json`の`primary.r[].interval`）に入る組の数。
7. どちらが近いか：片方が「一致」でもう片方が「外れ」のときだけ。
8. 感度（すべて）：各jの値、j＝8を除いた平均、cooldownの前の点（step≤(1−cooldown_frac)×K、cooldown_fracは表の値）だけの平均、重みw_j＝1/(1＋N̂_j/B_parent)の平均、1/4×・1/2×を親にした値、R＝256・512・1024、分母の下側、反対側、補正したB_simple、3.28での瞬間の値（3.28に届く親runごとに、val lossが3.28をはさむ2点の線形補間。はさめなければ`null`）。重みw_jのN̂_jはその推定量自身の値（tokens）、B_parentは親のbatch tokens（B_S1にも同じ式を形式的に使う記録）。
9. 記録だけ：逆の組み合わせ、TODO8のBcritとの比、379.7×B_S1、B_S1/0.36、Zhangらの累積の定義（基準1/4×：K*(b)／(K*(1/4)×(1/4)/b)が1.2を初めて超えるb。1/4×の比r(1/4)が0.5を大きく下回るときの注記）。
10. 出力：`experiments/exp03_track3_baseline/results/todo7_points.csv`（40点の各推定量、jackknifeの標準誤差と95%区間、val loss、`denominator_undetermined`、各点検の結果）、`todo7_summary.json`、図`figures/todo7_gns_vs_loss.png`（横軸val loss、縦軸GNS〔tokens、対数〕、batchごとの色、2つの推定量、軸の意味を図に書く）、`figures/todo7_ratio.png`（横軸batch tokens、縦軸r(b)、実測と区間、各推定量の予想）。図はコードでデータから作る。文字が重ならないことを確かめる。

## 7. 文書（このブランチに含める）
- `experiments/exp03_track3_baseline/todo/todo7.md`：作業ツリーの下書きをそのまま入れる（中身を変えない。誤りを見つけたら変えずに報告する）。
- `experiments/exp03_track3_baseline/README.md`：TODO7の行に「事前登録：[todo/todo7.md](todo/todo7.md)」を足す（元の文は消さない）。
- `CLAUDE.md` 5節：TODO7の名前の例外（W&B group `exp03-step4-todo7`、run `exp03-step4-todo7_gns_muonw_B<batch tokens>_K<親runのK>_j<jobid>`〔pilotは`_pilot`〕、`job_type`・ledgerのrole `step4_gns`、spec 10-6、2026-10-26決定）。10節：「3つ目の作業ツリー`~/soap-cbs-probe`（pullだけ）は、TODO7のprobeのジョブだけに使う。probeは保存ファイルを読むだけで、TODO8のジョブとは独立に投入してよい（2026-10-26決定、spec 10-6）」。
- notebook：commitの日の`notebook/YYYY-MM-DD.md`に「TODO7: setup」の節（目的、変える変数、固定する条件、指標、完成の条件、費用、todo7.mdへのリンク）。
- commitしていない`todo/todo4.md`・`todo/todo5.md`・`specs/exp03/10-4_repro37_19.md`は含めない。

## 8. しないこと
- 学習のコードの変更、TODO8の保存ファイル・ledgerの変更、ジョブの投入、W&Bの既存のrunの変更。
- todo7.mdにない推定量や比べ方の追加（必要と思ったら報告に書く）。

## 9. 費用【todo7.md】
約6〜7 SU（1点約4〜5分、40点）＋pilot。上限20 SU（5節の費用の確かめ）。固有値の分解は1点で約2,800回（19組×72行列、3072×3072が24回、特異値分解144回）になるので、まとめて計算しないと時間の見積もりを超えうる【レビューの指摘】。

## 10. テスト：`tests/test_todo7_gns.py`（CPU、GPUなし、ネットワークなし）
1. 写し：probeの写した2つの範囲が、`track3_sweep36_tuned.py`の31〜56行・63〜160行と文字単位で同じ。1節の3つのSHA-256が作業ツリーのファイルと同じ。
2. 小さなモデル（CPU、float64でよい）で、72行列の選び方が`[p for p in model.blocks.parameters() if p.ndim >= 2]`と同じ順・同じ集合（名前と形）であること（モデルの大きさを小さくした`GPT`で確かめてよい）。
3. 推定量（乱数の小さな行列、float64）：(a) R＝2で、Ĉ・B_S1・B_simpleが手計算（式をテストの中に直接書く）と一致。(b) ずらしを使った計算と、2回に分けた中心化の計算が1e-12の相対差で一致。(c) jackknifeの16個の値が、塊を抜いて最初から計算し直した値と一致。(d) 分母の下側が、AとBが同じ行列なら‖G‖_S1と一致、独立な雑音で期待値が‖G‖_S1以下（多数回の平均）。(e) 行列が転置されるのはout＞inのときだけ。(f) 負の固有値の判定が−10⁻¹⁰の境目で働く。(g) 倍率：既知の行列ΣとGから系列ごとの勾配を作り、64系列ずつまとめたmicrobatchの勾配からprobeの式でĈを作ると、Rを大きくしたときにΣ（とtr Σ^{1/2}、B_simple）に近づくこと（B＝64Rの64の誤りを捕まえる）。(h) 形の違う2つ以上の行列（転置する行列を含む）で、行列ごとの核ノルムを足してから2乗していること（行列ごとに2乗して足す誤りを捕まえる）。(i) tr Ĉ_l,colとtr Ĉ_lの一致。
4'. データ：作り物のshard（ヘッダは学習と同じ形）で、uの選び方と区間の切り出しが学習のdata loaderと同じ系列になること（CPUでは`pin_memory`が使えないので、テストの中で置き換えてよい。写した定義は変えない）。評価のstepと重なる点でのval lossの照合と止める条件。
4. 集計：(a) j*の選び方（1×が届く、届かず1/2×、どれも届かない）。(b) jackknifeの標準誤差の式。(c) cと判定の境目（k、2k、k/2、4k）、区間が端をまたぐフラグ、片側の場合。(d) 予想の範囲の4.026…が式から数値で解いた値と1e-6で一致。(e) 予想のr(b)の2つの式と、B≤Nで予想なし。(f) 「決まる」の規則（status、主の組までの区間が0.6をまたぐ例、主の組より後の区間がまたいでも決まる例）と、決まらない場合の組の数。(g) 「どちらが近い」の規則。(h) Zhangらの累積の定義（合成のK*で）。(i) 感度の各平均（cooldownの前の点の選び方を含む）。
5. ledger・submitの`DRY_RUN=1`：pilotの環境変数、`run`がpilotの合否で止まる例と通る例、作業ツリーの場所の確かめ（`HOME`の差し替え）、費用の累計の上限で止まる例、runの`--time`の式、run_idの長さ、TODO8のledgerとSHA-256・manifest・`is_round1`・`hparams_match`が違うときの拒否、protocol 13.2の項目にnullがないこと、`invalidate`。
6. 既存のテストがすべて通る（変えずに）。

## 11. 報告（チャットに出す）
1. 変えたファイルの一覧（パスと行数の増減）。
2. `pytest`の出力の全文。
3. 1節の3つのSHA-256が変わっていないこと（`sha256sum`）と、`git diff ccd2698 -- scripts/track3_sweep36_tuned.py scripts/track3_sweep_common.py scripts/track3_tuned_hparams.py`が空であること。
4. `scripts/track3_gns_probe.py`の推定の部分（3.4の4〜8）の全文。
5. `DRY_RUN=1`の`pilot`の表示。
6. specと違う実装にした点、spec外で判断した点（なければ「なし」）。
7. CPUのテストでは確かめられないこと（GPUでの時間とメモリ、`torch.load`の`weights_only=True`、compileしたモデルでの勾配、shardの実際の大きさなど）。
8. `git status`と`git diff --stat main`。

## 12. 作業の順序と受け入れ条件
1. ブランチ`feat/10-6-todo7-gns-probe`を`main`の最新から作る。todo7.mdとこのspecは作業ツリーに置いてある（まだcommitされていない）ので、そのまま含める。
2. 3→4→6→5→7の順に実装し、10のテストを書く。
3. 受け入れ条件：テストがすべて通る。1節の3つのファイルが変わっていない。既存のテストが変えずに通る。11の報告。
4. commit・merge・pushはしない（チャットのレビューの後に、ユーザーが行う）。変更はブランチの作業ツリーに置いたままにする。

## 改定1（2026-10-26 23:55 EDT、ユーザー承認。pilotのjob 49905399の失敗を受けて。主の値は一度も出ていない）：fp32の段階のメモリ不足と、主の結果が残らない順番
- 事実【照合済：job 49905399のlog、`gpu_memory.csv`】：probeは主の計算（1024回の勾配と推定）を終えた後、3.4の9のfp32の段階の`gradients`（`track3_gns_probe.py` 628行）のbackwardでCUDAのメモリ不足（12.28 GiB＝13,186,891,776 bytesの確保に失敗、空き10.45 GiB）で終了コード1になった。13,186,891,776＝65,536 tokens×50,304×4 bytes（1 microbatchのfloat32のlogits）【計算】。主の計算の間のGPUメモリは約55.8 GB。主の結果は、`point_step*.json`を書く前にプロセスが止まったので残っていない。
- 変えないもの：主（bf16）の計算の手順と式・64系列のmicrobatch・時間の数え方、推定量、合否の条件、`run`の挙動、学習コード3つ、TODO8に関わるもの。
- 変えるもの：
  1. 順番（`measure`と`main`）：主の結果を`point_step%06d.json`に書いてから、fp32の段階を行う。fp32の段階は、主の結果の後に別の関数で行う。
  2. fp32の結果は別のファイル`fp32_step%06d.json`に書く（名前を`point_step`で始めない。`track3_gns_ledger.py`の`finish7`〔230行〕と`pilot_gate`〔285行〕が`point_step*`を点として読むため）。中身：成功なら3.4の9の値（fp32のR＝256のB_S1・B_simple、bf16のR＝256の値、fp32の段階の時間〔compileのやり直しを含む〕、最小の固有値の比）、失敗なら`status=failed`と例外の型と文。
  3. fp32の段階の失敗の扱い：fp32の段階の中で起きた例外（メモリ不足を含む）は、その段階だけで捕まえ、2のファイルに書き、`torch.cuda.empty_cache()`の後に続ける。embedは`finally`でbfloat16に戻す。jobの終了コードとledgerの状態は主の結果だけで決める（fp32の失敗では変えない）。ledgerには`fp32_status`（ok／failed／none）とメモを足す。
  4. fp32の段階のメモリ：fp32の段階に限り、64系列のmicrobatchを32系列ずつ2回に分けてforwardとbackwardを行い、`p.grad`を足してから（間でzero_gradしない）、64で割る。lossは和なので、数学的に64系列の勾配と同じ量になる。主（bf16）の計算は64系列のまま変えない（`gradients`に分割の数の引数を足す場合、既定値は1で、主の呼び出しは変えない）。
  5. `pilot_gate`：判定は主の結果（val lossの差、主の時間、止める条件）だけで行い、fp32の結果を見ない（今のとおり）。表示にfp32の状態を足す。
- 運用（ユーザーが行う。実装しない）：mergeとpushの後、TODO7のジョブが動いていないことを確かめて`~/soap-cbs-probe`でpull。失敗したpilotのledgerに`invalidate`（`python scripts/track3_gns_ledger.py invalidate --job 49905399 --reason "<理由>" --ledger-dir $PROJECT/ledger/runs`、記録は消さない）→pilotを新しく投入（`retry`ではない。retryは時間切れ・nodeの故障だけの規則のため）。
- テスト（`tests/test_todo7_gns.py`に足す。CPU）：(a) 分割の数2で作った各microbatchの勾配が、分割なしと相対1e-12（float64の小さなモデル）で一致する。(b) 主の呼び出しが分割なし（64系列）のままであること。(c) fp32の段階で例外が起きる作り物で、`point_step*.json`が残り、`fp32_step*.json`に`failed`と理由が書かれ、終了コードが主の結果だけで決まること。(d) `finish7`と`pilot_gate`が`fp32_step*.json`を点として数えないこと。(e) embedが例外のあともbfloat16に戻ること。
- 受け入れ条件：テストがすべて通る。学習コード3つのSHA-256が変わらない。改定前のtodo7のテストが（この改定に合わせた変更を除いて）通る。

## 改定2（2026-10-27、結果を見たあと、表示だけ）：集計の図2枚の表示
- 変えないもの：規則・推定量・比べ方・合否の条件、集計の数値と出力（`todo7_points.csv`、`todo7_summary.json`）、probe・ledger・ジョブ。
- 変えるもの（`scripts/track3_gns_analysis.py`の`plot()`だけ）：
  1. `todo7_ratio.png`：ある推定量の予想r(b)がグリッドのどの点でも出ない（specSGD型でB≤N）とき、線を描かない。凡例には線のない文字だけの項目「Predicted from B_S1, specSGD form: none (B_S1 = <値>M tokens > every batch)」を出す（`ax.plot([], [], ls="none", label=...)`）。予想が出るときの表示は今のまま。
  2. `todo7_gns_vs_loss.png`：3.28の縦線に`label="Val loss 3.28 (target)"`を付ける。
- 理由：結果を見たあとの表示の修正で、規則・推定量・比べ方・合否の条件は変えない。
- テスト（`tests/test_todo7_gns.py`に足す、CPU）：(a) B_S1の予想が出ないsummaryで、ratio図の凡例に「none」の項目があり、B_S1の線のデータが0点であること（線として描かれていないこと）。(b) gns図の凡例に「Val loss 3.28 (target)」があること。

## 改定3（2026-10-27、結果を見たあと、表示だけ）：集計の図2枚のタイトル
- 変えないもの：規則・推定量・比べ方・合否の条件、集計の数値と出力（`todo7_points.csv`、`todo7_summary.json`）、凡例、軸の名前、probe・ledger・ジョブ。
- 変えるもの（`scripts/track3_gns_analysis.py`の`plot()`のタイトル2つだけ）：
  1. `todo7_gns_vs_loss.png`：「Gradient noise scale of the Muon matrices along the per-batch tuned MuonW runs」。
  2. `todo7_ratio.png`：「Measured r(b) (per-batch tuned MuonW) and r(b) predicted from the gradient noise scale」。
- 理由：図に作業の番号（TODO）を書かない（TODO8の図、spec 10-5 改定3と同じ扱い）。規則・推定量・比べ方・合否の条件は変えない。
- テスト（`tests/test_todo7_gns.py`に足す、CPU）：`plot()`で作った図2枚の、すべての文字（タイトル、軸の名前、目盛り、凡例）に「TODO」が含まれないこと。
