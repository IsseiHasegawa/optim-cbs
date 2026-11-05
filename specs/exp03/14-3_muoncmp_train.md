# spec 14-3：TODO12 学習のjob（1 job＝1 run）と、段階2（MuonWとMuonHの再現）の投入と判定

- 作成：2026-11-04（チャットのClaude）。状態：2026-11-04 17:18 ESTユーザー承認（独立レビュー1回を反映済み。記録はclaude.aiのプロジェクトの`claude/14-3_review1_2026-11-04.md`）。改定1（2026-11-04 21:00 ESTユーザー承認、GPUのrunの前）を末尾に記録し、本文に反映した。改定2（2026-11-04 22:17 ESTユーザー承認、GPUのrunの前）を末尾に記録し、本文に反映した。改定3（2026-11-04 23:09 ESTユーザー承認、GPUのrunの前）を末尾に記録し、本文に反映した。改定4（2026-11-05 00:13 ESTユーザー承認、GPUのrunの前）を末尾に記録し、本文に反映した。
- 事前登録：`experiments/exp03_track3_baseline/todo/todo12.md`の「段階2」（このspecと同じcommitで入る）。
- 決めたこと：todo12.mdの段階2の「段階2で判断すること」（J1〜J3）と「決めたこと」T1〜T18（2026-11-04、ユーザー）、判定の細部などの節（2026-11-04 17:18 ESTユーザー承認）。段階1の決定S1〜S10、P1〜P7。全体の計画：Claude Docs「MuonW・MuonH・Muonの比較実験計画書」（rev 103）。
- このspecとtodo12.mdが食い違ったら、実装を止めてチャットで聞く（CLAUDE.md 1節）。
- 流れM・流れKの結果を開かない（14節）。

## 0. 目的と範囲
- TODO12の学習のrunを、1 jobで1本ずつ走らせる汎用のjobを作る（T13）。段階2と段階3で同じjobを使う。
- 段階2の6本（muonw・muonh×seed 0・1・2、公開記録の設定、1×、K＝3,250）の投入と、手法ごとの判定を作る。
- 学習が読むコード7つ（1節）は変えない。jobは学習の前に、7つのSHA-256を1節の値と照合する。
- jobは段階3の設定（Dangらの設定、他のバッチ、LRの倍率、β、保存）も受け取れるようにする。ただし段階3の投入と判定は作らない（段階3のspecで作る）。
- jobは投入しない（CLAUDE.md 2節）。commit・merge・pushはしない（13節）。

## 1. 前提とする事実【照合済、main `5d17cbe`、2026-11-04】
| ファイル | SHA-256 | 出所 |
|---|---|---|
| `scripts/track3_cmp_w.py` | `fce8b6d80d8908ca49d852a2719b89f97d0953960511d425ede0e4345113a414` | 段階1でテストした値（todo12.mdの段階1「結果の使い道」） |
| `scripts/track3_cmp_h.py` | `965cd44233802e45d8f9a6a9124dc3ed6bc1edf44417056d1669b580522794aa` | 同上 |
| `scripts/track3_cmp_common.py` | `c9e88a13f83d820e7ae11c21dce356f0d23d8233bf6ab8ed8ea22cdd102d4ea3` | 同上 |
| `scripts/track3_cmp_hparams.py` | `4d8c38950c3142851ebe1645783d1a571229fe97cb238c0c16cd67d457eea67a` | 同上 |
| `scripts/track3_sweep_common.py` | `a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a` | 写しが読み込む共有の部品（spec 14-1の1節と同じ値） |
| `scripts/track3_cbs_probe.py` | `70503978f486d5286e4ff9b2c1cf641d767c39f13aa8fe4f6ea7071b0f161881` | `track3_cmp_common.py` 40行が読み込む（spec 14-1の1節と同じ値） |
| `scripts/track3_cbs_estimators.py` | `ca8270a9005133c328791791cd803d5a6bc7b55e2f50f1b4eb6609bf0a698551` | `track3_cbs_probe.py`が読み込む（spec 14-1の1節と同じ値） |

- 写しの学習のloopは`for step in range(train_steps + 1)`で、step Kの評価の後に止まる。`MatrixRecorder.after_step(step)`はstep 0〜K−1で呼ばれるので、最後まで走ったrunの72行列の記録はK行になる（`track3_cmp_w.py` 361・408〜411行、`track3_cmp_h.py` 406・458〜461行。独立レビューでも確認）。
- 評価の行は`step:{step}/{train_steps} val_loss:{val_loss:.5f} train_time:...`（`track3_cmp_w.py` 379行、`track3_cmp_h.py` 424行）。`track3_log.Point`は値をfloatでしか持たない（`track3_log.py` 31〜37行）ので、小数5桁の文字列は、logの行から直接読む。
- lrのスケジュール：pair wは全groupで1つの`cooldown_frac`（`track3_cmp_w.py` 321〜327行の`set_hparams`）。pair hはgroupごとに`cooldown_frac`（補助は`aux_cooldown_frac`、行列は`matrix_cooldown_frac`。`track3_cmp_h.py` 357〜360行で設定し、365〜374行の`set_hparams`で使う）。
- 評価のstepは`track3_sweep_common.eval_steps(B, K, I)`（184行）で決まり、step 0を含む。`track3_sweep_check.py` 55行に同じ計算がある。
- `summary.json`（`track3_sweep_common.py` 398〜408行）は`finished`、`final_val_loss`、`eval_steps`、`shard_plan`、`val_loss_all_finite`などを持つ。
- `scripts/track3_cmp_ledger.py`：`train_run_id(stage, test, method, batch, steps, seed, job)`、`method_name`、`group(stage)`がある。`start`・`finish`は段階1のsub-run専用（`S1_BY_NAME`、`SL.probe_status`）。`check_cmp_required`（245〜252行）はNoneと空のlist・dictを空欄として拒む。`invalidate`はTODO12の全ledgerに使える。
- `scripts/track3_ledger.py`：`gpu_memory(work_dir)`（195〜214行）は`gpu_memory.csv`の最大値を返し、読めないときは理由を返すだけで、runの状態を変えない。`REQUIRED_AT_START`（35行〜）に`hard_gpu_hour_cap`がある。
- `experiments/exp03_track3_baseline/todo8_run.sbatch`・`todo8_submit.sh`（TODO8、spec 10-5）：通常のモードで1 job＝1 runの学習job。写しを`torchrun --standalone --nproc_per_node=1 <code>`で引数なしに走らせ、`nvidia-smi`を30秒ごとに記録し、ledgerのstartとfinish、記録の確認、W&Bを行う。同じ作業ツリーから複数のjobが同時に走る形。
- `todo12_s1_check.sbatch`（97〜102行）は、同じ作業ツリーから別のjobが走っていれば止まる。段階2の6 jobは同じcommitから同時に走るので、学習のjobにはこの確認をそのままは入れない（3節・7節の`SUBMIT_COMMIT`と`--comment`で代える）。CLAUDE.md 4.4の1は投入の前に確かめる。
- `scripts/track3_sweep_check.py`は、lrを#36の式（`--ref-lr 36`）かTODO8の表（`--ref todo8`）とだけ照合する。pair hの写し（groupごとのcooldown）には使えない。
- `scripts/upload_track3_cmp_wandb.py`：ledgerの`wandb_group`・`role`・`sweep_out`からuploadする（段階1の形）。

## 2. 変えてはいけないもの【決定】
- 1節の7つのファイル。spec 14-1の2節の一覧。
- 段階1のjob・投入・解析（`todo12_s1_check.sbatch`、`todo12_s1_submit.sh`、`scripts/track3_cmp_s1_check.py`）と、`tests/test_cmp_s1.py`。
- `scripts/track3_cmp_ledger.py`と`scripts/upload_track3_cmp_wandb.py`は、足すだけにする。段階1の動作（`s1-*`、`start`、`finish`、`run-id`、`cap-h`）は変えない。`tests/test_cmp_s1.py`は変えずに全部通る。
- `scripts/track3_sweep_check.py`、`scripts/track3_ledger.py`、`scripts/track3_log.py`は読み込んで使うだけ（変えない）。
- 既存のテスト、ledger、W&Bのrun、結果のファイル、log（CLAUDE.md 3節）。CLAUDE.md（spec 14-1のR2・R18）。

## 3. 学習のjob：`experiments/exp03_track3_baseline/todo12_train.sbatch`
- 見出し：`--partition=GPU-shared`、`--gpus=h100-80:1`、`--output=logs/%x-%j.out`、`--no-requeue`、`--signal=B:USR1@300`。job名、`--time`、`--comment`は投入のスクリプトが渡す。
- 入力（`--export=ALL,...`で渡す。欠け、範囲の外、知らない値は、何も作る前に止まる）：

| 変数 | 値 |
|---|---|
| `T12_STAGE` | `2`または`3` |
| `T12_TEST` | `<テスト>`。英小文字と数字の1〜7文字 |
| `CMP_METHOD` | `muonw`・`muon1`（pair w）、`muonh`・`muon2`（pair h） |
| `CMP_SETTING` | `rec`・`dang` |
| `CMP_SEED` | 0以上の整数（spec 14-1の4.1と同じ規則） |
| `CMP_MU`、`CMP_LR_MULT` | 任意（spec 14-1の4.1）。`T12_STAGE=2`のときは、あれば止まる |
| `CMP_RECORD_MATRIX` | `0`・`1`（`T12_STAGE=2`は`1`だけ） |
| `T12_B` | batch tokens（65,536の正の倍数） |
| `T12_K` | step数（25以上） |
| `T12_SAVE_STEPS` | 任意。昇順のstep（1〜K）。あれば`SWEEP_SAVE_DIR=$PROJECT/checkpoints/<run_id>/`（存在してはいけない）とOceanの空き（保存の数×1.38 GBより多い、`df -Pk $PROJECT`）を確かめる。`T12_STAGE=2`のときは、あれば止まる |
| `CAP_MIN` | 時間の上限（分の整数）。`squeue -h -j $SLURM_JOB_ID -o %l`と一致しなければ止まる |
| `SUBMIT_COMMIT` | 投入したときの作業ツリーのHEAD（40桁） |
| `RETRY_OF` | 走らせ直す元のjob id、または空 |

- 写しの選び方：pair wは`scripts/track3_cmp_w.py`、pair hは`scripts/track3_cmp_h.py`。`torchrun --standalone --nproc_per_node=1 "$PWD/<写し>"`、写しの後に引数なし（`todo8_run.sbatch`と同じ）。
- 投入した側のshellから来た`SWEEP_*`・`PROBE_*`・`CUBLAS_WORKSPACE_CONFIG`と、上の表にない`CMP_*`は消す。引き継いだ環境に`TORCHDYNAMO_*`・`TORCH_COMPILE_*`・`TORCHINDUCTOR_*`・`NVIDIA_TF32_OVERRIDE`・`WANDB_MODE`・`PYTHONPATH`があれば、何も作る前に止まる（改定2のR7。jobが学習のプロセスに自分で渡すcacheの変数は、この確かめの後に設定するので対象外）。通常のモード（`track3_probe.py`を通さず、決定論モードにしない）。
- 学習の環境：`SWEEP_BATCH_TOKENS=$T12_B`、`SWEEP_TRAIN_STEPS=$T12_K`、`SWEEP_RECORD=1`、`SWEEP_EVAL_TOKENS`と`SWEEP_RECORD_TOKENS`は渡さない（既定の65,536,000と13,107,200）、上の表の`CMP_*`、`TORCHINDUCTOR_CACHE_DIR`と`TRITON_CACHE_DIR`はrunのディレクトリの中。
- 走らせる前の確かめ（何も作る前に）：
  1. 作業ツリーが`$HOME/soap-cbs-muoncmp`で、`git status --porcelain`が空。HEADが`SUBMIT_COMMIT`と同じ。
  2. `third_party/modded_nanogpt/SHA256SUMS`。`$PROJECT/data/track3/manifest_103.json`とdataのディレクトリがある。
  3. 1節の7つのファイルのSHA-256が、`track3_cmp_ledger.py`の`TRAIN_CODE_SHA256`と一致する。
  4. `track3_cmp_hparams.resolve`が、この`CMP_*`とBに設定を返す（表にない組み合わせは止まる）。`sweep.shard_plan`と`cmp.reserved`の確認が通る（予約shardに届かない）。GPUを使わずに行う。
  5. 時間の上限が`CAP_MIN`と一致する（`todo8_run.sbatch`と同じ形、分で比べる）。
  6. run_idが64文字以内（`train_run_id`）。4節の`train-precheck`が通る。`$PROJECT/ledger/runs/<run_id>.json`と作業ディレクトリがない。
- 作業ディレクトリ：`$PROJECT/runs/exp03/<job名>_j<jobid>/run/`（`logs/<uuid>.txt`、`data/fineweb10B`→`$PROJECT/data/track3/fineweb10B`、`sweep/`）。`pip freeze`は`<job名>_j<jobid>/pip_freeze.txt`。
- GPUメモリ（T10）：torchrunが走っている間、`nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 30`を`<run>/gpu_memory.csv`へ（`todo8_run.sbatch`と同じ）。
- 時間切れ：USR1（300秒前）でtorchrunの子にSIGTERMを送る（`todo8_run.sbatch`と同じ）。
- 学習の後（この順）：
  1. 作業ツリーのHEADが`SUBMIT_COMMIT`と同じか、`git status --porcelain`が空かをもう一度確かめる（HEADに加えて`git status`も見るのは改定2のR13）。`git --no-optional-locks status --porcelain`のstdoutだけを比べ、stderrはSlurmの出力に残すだけにする。exitが0でなければ、変わったとみなす（学習の前の確かめと同じ読み方。改定4のR17）。どちらかが違えば、後の処理は続けるが、ledgerに`tree_changed=true`、その時のHEAD、理由（`tree_changed_note`）を書く（4節。このrunは判定に使わない。走らせ直せるのは、step Kに届いていないときだけ。改定1のR1、改定2のR8）。
  2. 5節の記録の確認（`<job名>_j<jobid>/run_check.json`）。
  3. 4節の`train-finish`（記録の確認の結果を渡す）。
  4. 6節のW&B。失敗してもjobを失敗にしない（ledgerの`wandb_status`）。
- exit 0は、runが完了し、記録の確認が通り、`tree_changed`でないときだけ。
- `DRY_RUN=1 ... bash todo12_train.sbatch`：確かめを行い、走らせるコマンドと環境を表示し、ledgerもディレクトリも作らず、何も走らせない。
- Slurmの出力は`logs/<job名>-<job id>.out`（リポジトリの根から。見出しの`--output`）。`train-precheck`の走らせ直しの確かめが読む（4節、改定2のR8）。

## 4. ledger：`scripts/track3_cmp_ledger.py`に足す
- `TRAIN_CODE_SHA256`：1節の7つの値（`{パス: SHA-256}`）。段階3で設定の表に行を足すときは、段階3のspecで`track3_cmp_hparams.py`の値を改める。
- runの識別：`stage`、`test`、`cmp_method`、`setting`、`batch_tokens`、`train_steps`、`seed`、`mu`、`lr_mult`、`record_matrix`、`save_steps`。
- `train-precheck [--retry-of-job <job>]`：
  - `--retry-of-job`がないとき：同じ識別の有効なledgerがあれば止める。
  - あるとき（改定1のR1）：そのjobのledgerが、その識別の最新の有効なrunで、次をすべて満たすときだけ通す。(1) statusが`complete`でない。(2) step Kに届いていない：Track 3のlogにstep Kの評価の行がなく、ledgerの`final_step`がKでなく`final_val_loss_text`もなく、`<SWEEP_OUT>/metrics.jsonl`にstep Kの評価の行がなく、Slurmの出力（`logs/<job名>-<job id>.out`）にstep Kの評価の行もない（改定2のR8）。あるはずのもの（Slurmの出力はいつも。`metrics.jsonl`はTrack 3のlogに評価の行があるとき）が読めなければ通さない（ユーザーに諮る。値は見えていない）。(3) 発散していない（ledgerの`diverged`が真でなく、logの評価の行の値にNaN・Infがない。`train-finish`が走らなかったrunも、logを読んで確かめる）。(4) jobがqueueにない（`squeue -h -j <job>`が空）。(5) 同じ識別のrunが、有効・無効を問わず、全部で3本（最初の1本と走らせ直し2回）未満。その手法の新しい世代（step Kに届いたか発散した無効のrunの、いちばん遅い`invalidated_at`より後に始まったrun）では数え直す（todo12.mdの段階2「判定」、改定4のR19。`--retry-of-job`がないときも同じに数える）。理由（時間切れ、ノードの故障、学習の前にjobが止まった、学習の途中で作業ツリーのcommitが変わった）は表示と記録のためだけに使い、可否には使わない。値を理由にした走らせ直しはしない（T11）。step Kの行があるのに判定に使えないrun（学習の後に作業ツリーのcommitが変わった、`train-finish`が失敗した、出力が欠けたなど）は走らせ直さず、そのseedは「未完了」としてユーザーに諮る（事前登録の「判定」）。
- `train-start`：status running。必須の項目は、spec 14-1の7節の`REQUIRED_CMP`から段階1のもの（`sub_run`、`probe_steps`、`probe_stop_step`、`probe_out`）を除き、`test`、`pair`、`cmp_method`、`setting`、`seed`、`lr_mult`、`record_matrix`、`cap_min`、`submit_commit`、`gpu_memory_log`を足したもの。値がなくてよいkey（keyは必ず置く）：`mu`（null）、`retry_of`（null）、`save_steps`（空のlist）。protocolの`hard_gpu_hour_cap`は`CAP_MIN/60`（段階2は2.5）。`method`は`method_name`、`role`は`step6_muoncmp_s<stage>_<test>`、`wandb_group`は`group(stage)`、`run_id`は`train_run_id`、`job_name`は`exp03-todo12-s<stage>-<test>`、`cluster`は`SLURM_CLUSTER_NAME`の値（期待する値`bridges2`でなければ止まる。定数を書かない。期待する値は投入の前にBridges-2のログインノードの`scontrol show config | grep -i ClusterName`で確かめ、違えばspecを直す。改定2のR10）、`code_sha256`は1節の7つと、jobが読む他のファイル（spec 14-1の7節の一覧）。`SLURM_JOB_ID`と`SLURM_CLUSTER_NAME`を記録する（R10）。`env_snapshot`：名前が`TORCH`、`PYTORCH`、`NVIDIA`、`CUDA`、`LD_`、`PYTHON`、`OMP_`、`WANDB_`、`SLURM_`で始まる環境変数の名前と値。名前に`KEY`、`TOKEN`、`SECRET`、`PASSWORD`を含むものは、値を書かず名前だけ書く（R7）。空欄があれば止める（protocol 13.2）。
- `train-finish --run-id <id> --torchrun-exit <code> --run-check <json> [--stopped-cap] [--tree-changed <head> [--tree-note <理由>]]`：
  - `SLURM_JOB_ID`がledgerの`job_id`と違えば止まる（同じjobの中でしか書けない）。`SLURM_JOB_ID`と`SLURM_CLUSTER_NAME`を記録する（改定2のR10）。
  - 完了（`complete`）の条件：torchrunのexitが0。作業ディレクトリのTrack 3のlogが1つで、`step:<K>/<K> val_loss:`の行がある。logのval lossがすべて有限。`summary.json`の`finished`が真。記録がオンなら72行列の記録が`K`行。logに出たコードが写しと一致する（`code_in_log_matches`）。どれかを欠けばfailedにし、理由を`status_note`と`missing_outputs`に書く。NaN・Infは`diverged=true`も付ける。
  - 記録の確認の結果は`run_check_ok`（真・偽）と`run_check_path`に書く。statusは変えない（判定の側で使う）。
  - 実際に走った設定（改定2のR12）：`summary.json`の`config`（batch tokens、K、評価の間隔65,536,000、記録の間隔13,107,200、記録の有無、保存のstep）と、`hparams.json`の`cmp`の設定（method、setting、seed、mu、lr_mult、record_matrix）を、ledgerの識別と比べる。違えば`run_check_ok`を偽にし、理由を`run_check_note`に書く（判定では「止めた」：実装の不整合）。
  - `--tree-changed`があれば`tree_changed=true`と`head_after`と`tree_changed_note`（`--tree-note`）を書く。
  - 書く値：`final_step`、`final_val_loss_text`（logのstep Kの行の値の文字列のまま、小数5桁）、`final_val_loss`（その数値）、`n_val_points`、`val_curve`（logの評価の行の`[step, 値の文字列]`）、`final_train_time_s`、`step_seconds`（0より大きい最初の評価のstepからKまでの`train_time`の差÷step数。pair wで保存があるときは、その間の保存の秒数を引く。spec 14-1のR20）、`gpu_memory_used_max_mib`・`gpu_memory_samples`・`gpu_memory_note`（`track3_ledger.gpu_memory`。読めなくてもstatusを変えない）、`hparams`、`init_sha256`、`matrix_rows`、保存の行、`end_time`、`elapsed_s`、`torchrun_exit_code`、`stopped_cap`、`code_in_log_matches`。
- `train-blocked --stage <s> --test <t>`（改定2のR5を改めた改定3のR14。改定4のR16で広げた）：その手法にstep Kに届いたか発散した（ledgerの`diverged`が真、またはTrack 3のlogの評価の行にNaN・Inf）無効のrun（届いたか・発散したかが確かめられないものを含む）があり、それらの`invalidated_at`（時差付きの時刻）のいちばん遅いものより前に始まった（`start_epoch`がその時刻より後でない）有効なrunが残っている手法を、理由とともに1行ずつ出す。`invalidated_at`が読めなければ、その手法も出す。job idは比べない。`missing`・`retry`・`yes`の後の読み直しは、ここに出た手法のseedを投入しない（改定4のR20）。step Kに届いたかの確かめは`train-precheck`の(2)と同じ。
- `train-cluster`：`EXPECTED_CLUSTER`を出す（投入のスクリプトが比べる。改定4のR18）。
- 段階1の`s1-*`、`start`、`finish`、`run-id`、`cap-h`は変えない。`invalidate`はそのまま使う。ただし、そのjobにTODO12の学習のledger（段階2・3）があるときは、同じ段階・テストのjob（job名`exp03-todo12-s<stage>-<test>`）が`squeue -u $USER`にある間は拒む（queueが読めなければ拒む。何も書かない）。段階1のledgerには、この確かめを当てない（改定3のR14）。

## 5. 記録の確認：`scripts/track3_cmp_run_check.py`（標準ライブラリだけ）
- `python scripts/track3_cmp_run_check.py <SWEEP_OUT dir>`。`track3_sweep_check.py`と同じ項目を、写しの設定で確かめる（`track3_sweep_check.py`は変えない。`eval_steps`などの関数は読み込んで使ってよい）。
  - 設定：`hparams.json`の`cmp`に入っている`resolve`の戻り値と、各groupの`initial_lr`、`weight_decay`、`betas`、`eps`（補助AdamW）、`mu`（行列）、`hyperball`（pair h）が一致する。
  - lr：毎stepの全groupのlrが、`resolve`の戻り値の初期のlrとcooldownから、写しの`set_hparams`と同じ式・同じ演算の順で計算した値と`==`。pair wは1つの`cooldown_frac`、pair hはgroupごと（1節）。各stepにlrの行がちょうど1つ、step 0〜K−1でK行。
  - 評価のstep：`summary.json`の`config`の評価の間隔で`eval_steps(B, K, I)`を計算した列（step 0を含む）と一致し、各行のtokens＝step×B。
  - val lossがすべて有限。消費tokenがK×B（`summary.json`のshard planと、step Kの評価）。
  - 保存があれば、各stepの保存の行があり、ファイルがあり、ここで計算したSHA-256が行の値と一致する。
  - 72行列の記録（オンのとき）：`matrix_geometry.f64`の行数がKで、step列が0, 1, …, K−1とちょうど一致し、`matrix_geometry.json`の行数と一致する。
- 結果をJSONで出す。exit 0はすべて通るときだけ。

## 6. W&B：`scripts/upload_track3_cmp_wandb.py`
- 学習のrunのledgerもuploadできるようにする（足すだけ、段階1の動作は変えない）。group＝ledgerの`wandb_group`（段階2は`exp03-step6-muoncmp-s2`）、name・id＝run_id、`job_type`＝role。履歴：評価ごとのval lossと`train_time`、72行列のノルムと回転角の平均（段階1と同じ）。artifact：`hparams.json`、`matrix_geometry.json`、`pip_freeze.txt`、`gpu_memory.csv`、`run_check.json`。既存のrunは変えない。
- 学習のrunで`wandb_status`に`ok`を書くのは、W&Bのmodeがonline（offline・disabledでない）で、runのURLがあるときだけ。それ以外は`failed`と理由を書く（改定2のR11）。

## 7. 段階2の投入：`experiments/exp03_track3_baseline/todo12_s2_submit.sh`
- `[DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_s2_submit.sh all`：段階2の6本を、6つのjobとして投入する。各jobは`T12_STAGE=2`、`T12_TEST=repro`、`CMP_SETTING=rec`、`CMP_RECORD_MATRIX=1`、`T12_B=524288`、`T12_K=3250`、保存なし、`CAP_MIN=150`、job名`exp03-todo12-s2-repro`、`--time=02:30:00`、`--comment="<HEAD> <cmp_method> s<seed>"`。順はmuonwのseed 0、1、2、muonhのseed 0、1、2。段階2の有効なledgerが1つでもあるか、段階2のjobがqueueにあれば止まる。
- `[DRY_RUN=1] bash …/todo12_s2_submit.sh retry <jobid>`：そのjobのrunだけを同じ設定で投入する（`RETRY_OF=<jobid>`）。`train-precheck --retry-of-job`が拒むものと、`train-blocked`が挙げる手法のものは投入しない（改定4のR20）。
- `[DRY_RUN=1] bash …/todo12_s2_submit.sh missing`：6本のうち、有効なledgerがなく、queueにも同じ手法とseedのjob（`--comment`で見分ける）がないものだけを投入する（ledgerを書く前にjobが止まった場合、`sbatch`が1つ失敗した場合）。step Kの行が出たのに判定に使えないrunのseedは、その有効なledgerがあるので埋めない（改定2のR4）。`train-blocked`が出す手法のseedは投入しない（改定3のR14。改定2のR5を改めた）。
- 投入を拒む条件（`DRY_RUN=1`でも表示する）：`scontrol show config`のClusterNameが`track3_cmp_ledger.py`の`EXPECTED_CLUSTER`と違うか、読めない（改定4のR18）。投入した側のshellに`SWEEP_*`・`PROBE_*`・`CMP_*`・`T12_*`・`CUBLAS_WORKSPACE_CONFIG`・`TORCHDYNAMO_*`・`TORCH_COMPILE_*`・`TORCHINDUCTOR_*`・`NVIDIA_TF32_OVERRIDE`・`WANDB_MODE`・`PYTHONPATH`・`RETRY_OF`・`SUBMIT_COMMIT`・`CAP_MIN`がある（改定2のR7。投入のスクリプトが自分で渡すものは、shellから引き継いだものだけを見る）。作業ツリーがきれいでない。`logs/`がない。このツリーから走っている・待っているjob（`squeue -u $USER -h -o "%i %j %Z %k"`）のうち、TODO12の段階2の学習のjobでないものがある、または`--comment`のcommitがいまのHEADと違うものがある。
- 投入の前に表示する：`git status`、HEAD（`SUBMIT_COMMIT`）、`squeue -u $USER`、TODO12のjobのSU（sacctの、JobNameが`exp03-todo12-`で始まる2026-11-03以降の行。経過×GPU数×2）、段階2のjobの数と上限の合計（`all`は6×2.5時間×2 SU＝30 SU）、段階2の上限（todo12.mdの段階2「費用」、45 SU）に対する、これまでの段階2のjobの上限の合計。そのあと`yes`を求める（`echo yes |`で答えられる）。残りのSUとの比較はユーザーが行う（CLAUDE.md 4.4）。`yes`の答えの後にqueueとledgerを読み直し、投入しようとするjobと同じ手法・seedのjobがqueueにあるか、有効なledgerがあれば、そのjobを投入しない（`retry`は、`train-precheck --retry-of-job`をもう一度通す。どのモードでも、`train-blocked`が挙げる手法のseedは投入しない（改定4のR20）。改定2のR3）。
- `DRY_RUN=1`は確かめと`sbatch`のコマンドを表示し、何も投入しない。リポジトリの根（`~/soap-cbs-muoncmp`）から走らせる。
- 段階3の投入は作らない（段階3のspec）。

## 8. 段階2の判定：`scripts/track3_cmp_s2_check.py`（標準ライブラリだけ）
- `python scripts/track3_cmp_s2_check.py --ledger-dir <dir> --out <path>`。出力のJSONを上書きしない。
- 走らせる場所：段階2の6つのjobがすべて終わった後（`squeue -u $USER`に段階2のjob、job名`exp03-todo12-s2-repro`があれば走らない。改定2のR13）、Bridges-2のログインノードの`~/soap-cbs-muoncmp`で`$PROJECT/envs/soap/bin/python`を使う。出力は作業ツリーの外（`$PROJECT/runs/exp03/todo12_s2/`）に置く（作業ツリーを汚さない）。Macへは`ssh … cat`で写してSHA-256を両側で比べ、`experiments/exp03_track3_baseline/results/`に置いてcommitする（段階1と同じ）。
- 参照値（定数。todo12.mdの段階2「参照値」）：手法ごとに、公開記録の10本のlogのパス、そのSHA-256（`third_party/modded_nanogpt/SOURCE.md`の値）、step 3,250の値の文字列（下の表）、その平均の`Fraction`（MuonW 3278659/1000000、MuonH 655727/200000）。

| 手法 | 10本のstep 3,250の値（SOURCE.mdのlogの順） |
|---|---|
| MuonW（#36） | 3.27722、3.27941、3.27699、3.28091、3.27822、3.28034、3.27873、3.27932、3.27720、3.27825 |
| MuonH（#37） | 3.27796、3.27833、3.27826、3.27747、3.28087、3.27716、3.28056、3.27945、3.27802、3.27827 |

- 段階2のrun：`todo=todo12`、`stage=2`、`role=step6_muoncmp_s2_repro`、無効の印がないledger。
- 判定に使うrun（todo12.mdの段階2「判定」）：段階2のrunのうち、status `complete`、`cluster=bridges2`、`setting=rec`、`batch_tokens=524288`、`train_steps=3250`、`mu`がnull、`lr_mult`＝1、`record_matrix`＝1、`save_steps`が空、`code_sha256`の7つが`TRAIN_CODE_SHA256`と一致、`code_in_log_matches`が真、`run_check_ok`が真、`tree_changed`が真でない。手法ごとにseed 0、1、2を1本ずつ。同じ手法とseedに判定に使えるrunが2本以上あるときは、job idのいちばん小さいrunを使い、他は「重複」として外す（`excluded_runs`に理由を書く。エラーで止めない。改定2のR3）。
- 値：各runの`final_val_loss_text`を`Fraction`にする。
- 手法ごとの結果：
  - `stopped`：その手法の段階2のrunに、`diverged`が真のもの、完了していない有効なrunでTrack 3のlogの評価の行にNaN・Infがあるもの（`log_state`。改定2のR9）、またはstep Kの評価の行があるのに`run_check_ok`が偽のものが1本でもある。
  - `incomplete`（R4）：その手法に、step Kに届いたのに判定に使えない有効なrun（重複を除く）がある。そのrunとその理由を出力に書く。
  - `incomplete`（改定3のR14。改定2のR5を改めた。改定4のR16で広げた）：その手法にstep Kに届いたか発散した無効のrunがあり、判定に使うrunの`start_epoch`がすべて、それらの`invalidated_at`のいちばん遅いものより後、ではない。理由を書く。`invalidated_at`が読めなければ、判定を出さずに理由を書いて止まる（ユーザーに諮る）。job idは比べない。無効のrunが届いたか・発散したかが分からない（logが読めないなど）ときも、判定を出さずに止まる（R16）。
  - 判定の前に（改定4のR21）：数える無効のrunのそれぞれで、`invalidated_at`がそのrunの終わりの時刻（`end_time`。なければ`start_time`）より後であることを確かめる。そうでなければ、または終わりの時刻も始まりの時刻も読めなければ、判定を出さずに理由を書いて止まる（ユーザーに諮る。時計の大きなずれを拾う）。
  - step Kに届いたかは`train-precheck`の(2)と同じ確かめ（4節）。読めなければエラーで止まる（ユーザーに諮る）。
  - そうでなく3本そろうとき：平均、差（平均−参照値）、統計量|差|÷√(1/3＋1/10)（表示用のfloat）。判定は`Fraction`で、差²×30/13＜`Fraction(1, 250)`²を比べる（平方根の丸めを避ける）。`pass`（＜）か`fail`（≥、高い側でも低い側でも）。
  - そろわないとき：`incomplete`。
- 仕組みの判定（J3、todo12.mdの段階2「仕組みの判定」）：手法ごとに、判定に使ったrun（3本そろわなければ、あるものだけ）が、status `complete`、`run_check_ok`が真、`matrix_rows`＝3,250、`wandb_status`が`ok`で`wandb_url`がある（改定2のR11）をすべて満たすか。結果は`incomplete`（判定に使えるrunが3本そろわない、またはその手法のJ1が`stopped`か`incomplete`。これを先に返す。改定2のR6、改定3のR15）、`fail`（満たさないrunと項目を挙げる）、`pass`。満たさない項目は`incomplete`のときも`failed`に挙げる。J1が`pass`・`fail`のときは改定2のR6のまま。
- 記録だけ（判定に入れない）：各runの値、3本の標準偏差（n−1）、各値が公開の10本の範囲の内側か、経過時間、`step_seconds`、`gpu_memory_used_max_mib`、`val_curve`、各runのcommit、判定に使ったrunのcommitがすべて同じか（改定2のR13）。公開の10本との曲線の照合の図と表（todo12.mdの段階2のT17）は、結果の後にチャットのClaudeがコードで作る（このスクリプトでは作らない）。
- 出力：`verdicts`（`muonw`、`muonh`。J1）、`machinery`（`muonw`、`muonh`。J3）、`pairs`（`w`：muonwのJ1とJ3、`h`：muonhのJ1とJ3。両方が`pass`のときだけ段階3に進める）、判定に使ったrunのrun_idとledgerのSHA-256、外したrunとその理由、step Kに届いたのに判定に使えない有効なrun（`step_k_not_judged`、R4）とstep Kに届いたか発散した無効のrun（`invalid_step_k_or_diverged`、改定3のR14、改定4のR16）、参照値、このスクリプトのcommit。

## 9. CPUのテスト：`tests/test_cmp_s2.py`（CPU、ネットワークなし、GPUなし）
1. 参照値：10本の文字列の平均が定数の`Fraction`と一致する。logのパスとSHA-256が`third_party/modded_nanogpt/SOURCE.md`の記載と一致する（ファイルを読んで比べる）。
2. 判定：合成のledgerで、範囲の内側・外側（高い側・低い側）、比べる関数を直接呼んで統計量がちょうど0.004なら不合格、3本そろわない（`incomplete`）、発散したrunや記録の確認が通らないrunがあると`stopped`（走らせ直しで完了したrunがあっても）、無効の印・完了でない・`cluster`の違い・`mu`や`lr_mult`や保存や記録の違い・コードのSHA-256の違い・`tree_changed`のrunを数えない、同じseedの判定に使えるrunが2本以上ならjob idの小さい方を使い他を重複として外す（R3）、step Kに届いたのに判定に使えないrunがあると`incomplete`（R4）、step Kに届いたrunの1本だけを無効にして入れ直した手法は判定されず（無効にしたrunのjob idがいちばん小さい場合を含む）、3本とも新しく走らせた手法は判定される、`invalidated_at`が読めなければ判定を出さずに止まる（改定3のR14）、step Kの前に発散したrunを無効にしてそのseedだけを入れ直した手法も判定されない（改定4のR16）、`invalidated_at`がそのrunの終わりの時刻より前なら止まる（R21）、ledgerの終わりが書かれずlogにNaNがあるrunで`stopped`（R9）、設定の食い違いで`run_check_ok`が偽になり`stopped`（R12）、`squeue`に段階2のjobがあると走らない（R13）。仕組みの判定（J3）が、`wandb_status`が`ok`でない、`wandb_url`がない、`matrix_rows`が3,250でない、`run_check_ok`が偽のrunで`fail`になり、3本そろわなければ`incomplete`（R6、D3の場合を含む）、3本そろっていてもJ1が`stopped`か`incomplete`なら`incomplete`（改定3のR15。満たさない項目は挙げ続ける）、J1が`pass`・`fail`のときは今までどおり、すべて満たすと`pass`になること。`pairs`がJ1とJ3の両方の`pass`のときだけ進めると出すこと。
3. ledger：`train-precheck`（重複、retryの条件（改定1のR1の(1)〜(5)）：時間切れの印のない`failed`でstep Kの行がなく発散していないrunを通す。`complete`のrun、step Kの行があるrun（`tree_changed`のrunや`running`のままjobがqueueにないrunを含む）、`diverged`の印があるrun、印がなくてもlogの評価の行にNaN・Infがあるrun、queueにあるjobのrunを拒む。2回の上限、無効のledgerを数えない。logがなくても、ledger・`metrics.jsonl`・Slurmの出力のどれかにstep Kがあれば拒み、あるはずのものが読めなければ拒む（R8））、`train-blocked`（改定3のR14：時刻で比べ、無効にしたrunのjob idがいちばん小さい場合も止める。改定4のR16：発散した無効のrunも数える）、無効にしたrunも走らせ直しの数に入り、新しい世代では数え直すこと（R19）、段階2のjobがqueueにある間の段階2・3のledgerの`invalidate`の拒否と、段階1のledgerの`invalidate`が今までどおりであること（R14）、`train-start`の必須の項目と、null・空のlistでよいkey、空欄の拒否、`SLURM_CLUSTER_NAME`の違いで止まること（R10）、`env_snapshot`に秘密の値が入らないこと（R7）、`train-finish`が別のjob idで止まること（R10）、`train-finish`の完了の条件（step Kの行がない、NaN、記録の行数の違い、`code_in_log_matches`が偽）、`gpu_memory.csv`がなくてもstatusが変わらないこと、`final_val_loss_text`の読み方、`train_run_id`の長さ、`TRAIN_CODE_SHA256`の値が1節と一致。段階1のテスト（`tests/test_cmp_s1.py`）が変えずに通る。
4. 記録の確認：合成の`metrics.jsonl`と`hparams.json`で、pair w・pair hのlrの式（正しい例が通り、cooldownの取り違え、初期のlrの誤り、行の抜けと重複が落ちる）、評価のstep（step 0を含む）、記録の行。
5. job：`DRY_RUN=1`の表示（写しの選び方、学習の環境、`CUBLAS_WORKSPACE_CONFIG`がないこと、`--time`、job名）。7つのファイルのSHA-256が違う、`SUBMIT_COMMIT`が違う、表にない設定、範囲の外の値、8文字の`T12_TEST`、`T12_STAGE=2`での`CMP_MU`・`CMP_LR_MULT`・`T12_SAVE_STEPS`・`CMP_RECORD_MATRIX=0`で止まる。投入のスクリプトの`DRY_RUN=1`の表示（6本の環境と`--comment`、`yes`を求めること）と、拒む条件（shellに残った変数、R7の変数ごと、`--comment`のcommitの違い）、`missing`の選び方（R4、改定3のR14）、`yes`の後にqueueとledgerを読み直すこと（R3）、`retry`と`yes`の後の読み直しが`train-blocked`の手法を投入しないこと（改定4のR20）、クラスタ名の違い・読めないときに止まること（R18、`DRY_RUN=1`でも）。学習のjobがR7の変数で止まること、学習の後の`git status`の変化が`tree_changed`になること（R13）、stderrの警告だけでは`tree_changed`にならず、exitが0でなければなること（R17）。
6. W&B：段階2のledgerのgroup、name、`job_type`、artifactの一覧。offline・disabled・URLなしで`ok`にならないこと（R11）。

## 10. 文書（このブランチに含める）
- `experiments/exp03_track3_baseline/todo/todo12.md`：作業ツリーの根に置いた`todo12_s2_section.md`の中身（段階2の節）を、段階1の節の後、「## 改定の記録」の前に、中身を変えずに入れる（誤りを見つけたら変えずに報告する）。冒頭の状態の行の末尾に「段階2の事前登録は2026-11-04 17:18 ESTユーザー承認（「段階2」の節）。」を足す。`todo12_s2_section.md`は入れた後に消す（commitしない）。
- `experiments/exp03_track3_baseline/README.md`：「名前」の節にTODO12の段階2の名前（T12）を足す。
- notebook：commitの日の`notebook/YYYY-MM-DD.md`（commitは2026-11-05なので`notebook/2026-11-05.md`。`notebook/2026-11-04.md`は段階1の結果のcommit`5d17cbe`の中身のまま。改定4）に「TODO12 段階2: setup」の節（目的、仮説、変える変数、固定する条件、指標、判定の式と参照値、完成の条件、費用と上限、投入の前の確認のチェックボックス、todo12.mdへのリンク）。
- CLAUDE.md：変えない（spec 14-1のR2・R18。TODO12の名前と`~/soap-cbs-muoncmp`の行は、流れMのmergeのhashが届いてから）。

## 11. 報告（チャットに出す）
1. 変えたファイルの一覧（パスと行数の増減）。
2. `pytest`の出力の全文（既存のテストを含む全部）。
3. 1節の7つと2節のファイルのSHA-256が変わっていないこと。
4. `DRY_RUN=1`の表示（Macで出せる範囲。`squeue`がなければその旨）。
5. 5節で使った写しの式の行番号と、lrを計算し直す式。
6. Macに`~/Documents/modded-nanogpt-4ea6b93`があれば、20本のlogからstep 3,250の値を読み直し、8節の表と一致すること（なければ「確かめていない」）。
7. specと違う実装にした点、spec外で判断した点（なければ「なし」）。
8. CPUのテストでは確かめられないこと（`squeue`の`%l`・`%Z`・`%k`の形、Bridges-2での時間、`nvidia-smi`の出力など）。
9. `git status`と`git diff --stat main`。

## 12. 費用【推測】
- 1本約1:05〜1:15、約2.2〜2.5 SU。6本で約13〜15 SU。上限は1 job 2.5時間（5 SU）、段階2全体で45 SU（6本と走らせ直し3本）。Oceanは保存なしで、72行列の記録が1本約3.8 MB。

## 13. 作業の順序と受け入れ条件
1. Macの作業ツリー`~/Documents/soap-cbs-muoncmp`で、`git switch -c feat/14-3-muoncmp-train origin/main`（mainは`5d17cbe`）の後に`git branch --unset-upstream`。このspec（`specs/exp03/14-3_muoncmp_train.md`）とtodo12.mdの段階2の節（根の`todo12_s2_section.md`）は、チャットのClaudeが作業ツリーに置いてある（commitされていない）。
2. 4→5→3→7→8→6→10の順に実装し、9のテストを書く。
3. 受け入れ条件：テストがすべて通る。2節のファイルが変わっていない（1節の7つはSHA-256のまま）。11節の報告。
4. commit・merge・pushはしない（チャットのレビューの後に、ユーザーが行う）。

## 14. 開かないもの（流れM・流れKの結果）
- spec 14-1の16節と同じ。`scripts/track3_muonh_hparams.py`の値、`notebook/`の流れM・流れKの節、`todo/todo9.md`・`todo/todo10.md`の結果の節、流れM・流れKのledger・W&B・`logs/`・`results/`、claude.aiのプロジェクトの`claude/streamM_*`・`claude/streamK_*`・`claude/note_streamM_*`。
- `todo9_*`・`todo10_*`のjobのスクリプトは参考にしない（`todo8_run.sbatch`を手本にする）。

## 改定1（2026-11-04 21:00 EST、ユーザー承認、GPUのrunの前・結果を見る前）
実装の報告（Claude Code、2026-11-04）で見つかった、specと事前登録（todo12.mdの段階2）の食い違い2点。
- R1（走らせ直してよいrun、D1）：4節の`train-precheck`の(a)〜(c)を、事前登録の「判定」の範囲に合わせて改める。`--retry-of-job`のjobのledgerが、その識別の最新の有効なrunで、次をすべて満たすときだけ通す。(1) statusが`complete`でない。(2) Track 3のlogにstep Kの評価の行がない。(3) 発散していない（ledgerの`diverged`が真でなく、logの評価の行の値にNaN・Infがない。`train-finish`が走らなかったrunも、logを読んで確かめる）。(4) jobがqueueにない（`squeue -h -j <job>`が空）。(5) 同じ識別の走らせ直しが2回未満。理由（時間切れ、ノードの故障、学習の前にjobが止まった、学習の途中で作業ツリーのcommitが変わった）は表示と記録のためだけに使い、可否には使わない。step Kの行があるのに判定に使えないrun（学習の後に作業ツリーのcommitが変わった、`train-finish`が失敗した、出力が欠けたなど）は走らせ直さず、そのseedは「未完了」としてユーザーに諮る（事前登録の「判定」）。理由：step Kの行があるrunは最終lossがすでにlogに出ているので、走らせ直すと値を見てrunを差し替えられる（事前登録のT11）。改定前の(a)〜(c)は、チャットのClaudeが書いたspecの誤り。
- R2（J3で見るrun、D2）：8節のとおり、J3は判定に使ったrunだけを見る（事前登録の「判定に使う6本」）。そのため全体の流れでは`run_check_ok`の項目は必ず満たされ、記録の確認が通らないrunがあると、J1が`stopped`、J3が`incomplete`になる。9節2のJ3の`run_check_ok`の場合は、`j3()`を直接呼ぶテストで確かめる（実装済みのまま）。事前登録の「仕組みの判定」に、このときの読み方を1文足す（規則は変えない）。

## 改定2（2026-11-04 22:17 EST、ユーザー承認、GPUのrunの前・結果を見る前）
改定1の後のコードの独立レビュー（2回目、2026-11-04、経緯を渡さない。claude.aiのプロジェクトの`claude/14-3_review2_code_2026-11-04.md`）の指摘と、実装の報告のD3。
- R3（重複、E1）：同じ手法・seedに判定に使えるrunが2本以上あるとき、s2_checkはjob idのいちばん小さいrunを使い、他は「重複」として外す（`excluded_runs`に理由を書く。エラーで止めない）。投入のスクリプトは、`yes`の答えの後にqueueとledgerを読み直し、投入しようとするjobと同じ手法・seedのjobがqueueにあるか、有効なledgerがあれば、そのjobを投入しない。
- R4（step Kの行が出たのに判定に使えないrun、E2）：そのseedは、走らせ直しでも`missing`でも埋めない。その手法のJ1は「未完了」になる。進めるときは、改定の記録を書いてから、その手法の3本（seed 0、1、2）をすべて新しく走らせ、前のrunは理由を付けて無効にする（todo12.mdの段階2）。s2_checkは、そのようなrunとその理由を出力に書く。
- R5（無効にしたrunの入れ直し、レビュー3）：step Kに届いたrunを無効にした手法では、その手法の判定に使うrunのjob idが、その手法のstep Kに届いた無効のrunのjob idのどれよりも大きいときだけ判定する（3本とも新しく走らせたときだけ判定される）。そうでなければ、s2_checkはその手法を「未完了」とし、理由を書く。`missing`は、その手法にstep Kに届いた無効のrunより前のjob idの有効なrunが残っていれば、その手法のseedを投入しない。（注：このR5は、改定3のR14で改めた。job idでは比べず、時刻で比べる。）
- R6（D3）：j3()は、判定に使うrunが3本そろわないとき`incomplete`を先に返す。満たさない項目は`failed`に挙げ続け、表示する。
- R7（環境、レビュー2）：投入のスクリプトは、shellに次の変数があれば止まる：これまでのもの（`SWEEP_*`、`PROBE_*`、`CMP_*`、`T12_*`、`CUBLAS_WORKSPACE_CONFIG`）と、`TORCHDYNAMO_*`、`TORCH_COMPILE_*`、`TORCHINDUCTOR_*`、`NVIDIA_TF32_OVERRIDE`、`WANDB_MODE`、`PYTHONPATH`、`RETRY_OF`、`SUBMIT_COMMIT`、`CAP_MIN`（投入のスクリプトが自分で渡すものは除く）。学習のjobも、引き継いだ環境に`TORCHDYNAMO_*`、`TORCH_COMPILE_*`、`TORCHINDUCTOR_*`、`NVIDIA_TF32_OVERRIDE`、`WANDB_MODE`、`PYTHONPATH`があれば止まる（jobが学習のプロセスに自分で渡すcacheの変数は、この確かめの後に設定するので対象外）。`train-start`は、名前が`TORCH`、`PYTORCH`、`NVIDIA`、`CUDA`、`LD_`、`PYTHON`、`OMP_`、`WANDB_`、`SLURM_`で始まる環境変数の名前と値を`env_snapshot`に書く。名前に`KEY`、`TOKEN`、`SECRET`、`PASSWORD`を含むものは、値を書かず名前だけ書く。
- R8（retryの確かめ、レビュー4）：改定1のR1の(2)の「step Kの評価の行がある」は、Track 3のlogに加えて、ledgerの`final_step`がKであるか`final_val_loss_text`がある、`<SWEEP_OUT>/metrics.jsonl`にstep Kの評価の行がある、Slurmの出力（リポジトリの根の`logs/<job名>-<job id>.out`）にstep Kの評価の行がある、のどれかでも当たるとする。これらのうち、あるはずのものが読めなければ通さない（ユーザーに諮る。値は見えていない）。
- R9（止めた、レビュー5）：s2_checkの「止めた」は、完了していない有効なrunについても、logの評価の行にNaN・Infがあれば当たる（`log_state`を使う）。
- R10（job idとクラスタ、レビュー6）：`train-start`と`train-finish`は、`SLURM_JOB_ID`と`SLURM_CLUSTER_NAME`を記録する。`train-start`は`SLURM_CLUSTER_NAME`が期待する値でなければ止まり、`cluster`にその値を書く（定数を書かない）。期待する値は、Bridges-2のログインノードの`scontrol show config | grep -i ClusterName`で、投入の前に確かめる（違えばspecを直す）。`train-finish`は、`SLURM_JOB_ID`がledgerの`job_id`と違えば止まる（同じjobの中でしか書けない）。
- R11（W&B、レビュー7）：uploadが`wandb_status`に`ok`を書くのは、W&Bのmodeがonline（offline・disabledでない）で、runのURLがあるときだけ。それ以外は`failed`と理由を書く。J3は、`wandb_status`が`ok`で`wandb_url`があることを要る。
- R12（実際に走った設定、レビュー8）：`train-finish`は、`summary.json`の`config`（batch tokens、K、評価の間隔65,536,000、記録の間隔13,107,200、記録の有無、保存のstep）と、`hparams.json`の`cmp`の設定（method、setting、seed、mu、lr_mult、record_matrix）を、ledgerの識別と比べる。違えば`run_check_ok`を偽にし、理由を`run_check_note`に書く（判定では「止めた」：実装の不整合）。
- R13（安いもの）：s2_checkは、`squeue -u $USER`に段階2のjob（job名`exp03-todo12-s2-repro`）があれば走らない。出力に、判定に使ったrunのcommitがすべて同じかを書く（記録だけ）。学習のjobは、学習の後にHEADに加えて`git status --porcelain`も確かめ、変わっていれば`tree_changed`と同じに扱う。

## 改定3（2026-11-04 23:09 EST、ユーザー承認、GPUのrunの前・結果を見る前）
改定2の実装の報告（Claude Code、2026-11-04）のD4・D5。
- R14（無効にしたrunの入れ直し、D4。改定2のR5を改める）：step Kに届いた無効のrunがある手法では、その手法の判定に使うrunの`start_epoch`がすべて、その手法のstep Kに届いた無効のrunの`invalidated_at`（時差付きの時刻）のいちばん遅いものより後のときだけ判定する。そうでなければ、その手法のJ1は「未完了」とし、理由を書く。`invalidated_at`が読めなければ、s2_checkは判定を出さずに理由を書いて止まる（ユーザーに諮る）。`missing`は、その手法に、そのいちばん遅い`invalidated_at`より前に始まった（`start_epoch`）有効なrunがあれば、その手法のseedを投入しない。あわせて、`track3_cmp_ledger.py invalidate --job <job>`は、そのjobにTODO12の学習のledger（段階2・3）があるとき、同じ段階・テストのjob（job名`exp03-todo12-s<stage>-<test>`）が`squeue -u $USER`にある間は拒む（queueが読めなければ拒む）。段階1のledgerには、この確かめを当てない。理由：job idは投入の順でしかなく、3本を続けて投入すると、1本だけ無効にして入れ直したときも判定に使うrunがすべて無効のrunより大きなjob idになる（例：100・101・102のうち100を無効にして200を入れると、101・102・200がすべて100より大きい）。また、無効の印を付けた時点で他のseedのjobがqueueで待っていると、それらは印の後に始まるので、時刻の比較だけでは見分けられない。印をqueueが空のときに限れば、前の世代のrunはすべて印より前に始まっている。改定2のR5は、チャットのClaudeが書いたspecの誤り。（注：このR14は、改定4のR16で広げた。step Kに届いた無効のrunに加えて、発散した無効のrunも同じに扱う。）
- R15（J3、D5）：j3()は、その手法のJ1が`stopped`か`incomplete`のとき、`incomplete`を返す（満たさない項目は`failed`に挙げ続け、表示する）。J1が`pass`・`fail`のときは改定2のR6のまま。理由：判定に使うrunが3本そろっていてもJ1が止めた・未完了になる場合があり（R14の差し替え、前のrunの発散など）、todo12.mdの「J1が止めた・未完了ならJ3も未完了」が成り立たなかった。

## 改定4（2026-11-05 00:13 EST、ユーザー承認、GPUのrunの前・結果を見る前）
改定2・3の差分の独立レビュー（3回目、2026-11-05、経緯を渡さない。claude.aiのプロジェクトの`claude/14-3_review3_rev2-3_2026-11-05.md`）の指摘。
- R16（発散した無効のrun、F1。改定3のR14を広げる）：R14の判定と`train-blocked`（`missing`・`retry`の止め）で、無効のrunのうち、step Kに届いたものに加えて、発散したもの（ledgerの`diverged`が真、またはTrack 3のlogの評価の行にNaN・Inf）も同じに扱う。発散したかが分からない（logが読めない）ときは、step Kに届いたかが分からないときと同じに扱う（止めてユーザーに諮る）。理由：step Kの前に発散したrunを無効にすると、そのseedだけを入れ直せ、「止めた」（todo12.mdの段階2「判定」）が消えるため。改定3までの範囲（step Kに届いたものだけ）は、チャットのClaudeが書いたspecの不足。
- R17（学習の後の`git status`、F2）：学習の後の確かめでは、`git --no-optional-locks status --porcelain`のstdoutだけを比べる（stderrはSlurmの出力に残すだけ）。exitが0でなければ、変わったとみなす（`tree_changed`、理由を書く）。学習の前の確かめと同じ読み方にする。
- R18（クラスタ名）：投入のスクリプトは、`scontrol show config`のClusterNameを読み、`track3_cmp_ledger.py`の`EXPECTED_CLUSTER`と比べる。違うか読めなければ、`DRY_RUN=1`でも止まる。
- R19（走らせ直しの数）：同じ識別のrunは、有効・無効を問わず、全部で3本（最初の1本と走らせ直し2回）まで。R14・R16の新しい世代（その手法の、step Kに届いたか発散した無効のrunの、いちばん遅い`invalidated_at`より後に始まったrun）では数え直す。理由：有効なrunだけを数えると、無効にしてから入れ直すことで上限を超えられるため。
- R20（`train-blocked`の確かめ）：`retry`と、`yes`の後の読み直しでも、`train-blocked`が挙げる手法のseedは投入しない。
- R21（時計）：s2_checkは、R14・R16で数える無効のrunの`invalidated_at`が、そのrunの終わりの時刻（`end_time`。なければ`start_time`）より後であることを確かめる。そうでなければ、判定を出さずに理由を書いて止まる（ユーザーに諮る）。理由：ログインノードの時計の大きなずれを拾うため。
